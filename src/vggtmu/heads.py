import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Block

MAX_PAIRS = 2**18  # pairs of frames per chunk in the relative head


class CameraHead(nn.Module):
    """Per-frame pose encoding and camera feature from the camera and register tokens (VGGT-Omega)."""

    def __init__(self, dim: int, num_heads: int = 16, depth: int = 4) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(dim)
        self.trunk = nn.ModuleList(Block(dim, num_heads) for _ in range(depth))
        self.trunk_norm = nn.LayerNorm(dim)
        self.camera_branch = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 9))

    def forward(self, tokens: torch.Tensor, num_special: int, kv: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, N, P, C) tokens -> (B, N, 9) pose encoding and (B, N, C) camera feature. The keys and
        values of each block are appended to ``kv`` if given."""
        B, N, _, C = tokens.shape
        x = self.token_norm(tokens[:, :, :num_special].float()).reshape(B, N * num_special, C)
        for block in self.trunk:
            if kv is not None:
                kv.append(block.kv(x))
            x = block(x)
        return self._output(x.reshape(B, N, num_special, C))

    def query(self, tokens: torch.Tensor, num_special: int, kv: list) -> tuple[torch.Tensor, torch.Tensor]:
        """The same for (B, 1, P, C) tokens of a frame attending to cached frames."""
        B, N, _, C = tokens.shape
        x = self.token_norm(tokens[:, :, :num_special].float()).reshape(B, N * num_special, C)
        for block, block_kv in zip(self.trunk, kv):
            x = block.query(x, block_kv)
        return self._output(x.reshape(B, N, num_special, C))

    def _output(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.trunk_norm(x[:, :, 0])
        raw = self.camera_branch(feat)
        return torch.cat([raw[..., :7], F.relu(raw[..., 7:]) + 0.01], dim=-1), feat


class RelCameraHead(nn.Module):
    """For every ordered pair (i, j): the pose of camera j relative to camera i, the parameters of its
    6x6 information matrix and a confidence logit. The fov of (i, j) is the absolute fov of j."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.rel_backbone = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())
        self.fc_rel_t = nn.Linear(dim, 3)
        self.fc_rel_qvec = nn.Linear(dim, 4)
        self.fc_rel_l_params = nn.Linear(dim, 21)
        self.fc_rel_conf = nn.Linear(dim, 1)

    def forward(self, feat: torch.Tensor, pose_enc: torch.Tensor) -> dict[str, torch.Tensor]:
        B, N, _ = feat.shape
        feat = feat.float()
        off_diag = ~torch.eye(N, dtype=torch.bool, device=feat.device)
        t = feat.new_zeros(B, N, N, 3)
        q = feat.new_zeros(B, N, N, 4)
        q[..., 3] = torch.eye(N, device=feat.device)
        info = feat.new_zeros(B, N, N, 21)
        conf = feat.new_zeros(B, N, N)
        rows = max(1, MAX_PAIRS // N)
        for lo in range(0, N, rows):
            i, j = off_diag[lo : lo + rows].nonzero(as_tuple=True)
            i = i + lo
            if i.numel() == 0:
                continue
            x = self.rel_backbone(torch.cat([feat[:, i], feat[:, j]], dim=-1))
            t[:, i, j] = self.fc_rel_t(x)
            q[:, i, j] = self.fc_rel_qvec(x)
            info[:, i, j] = self.fc_rel_l_params(x)
            conf[:, i, j] = self.fc_rel_conf(x).squeeze(-1)
        fov = pose_enc[:, None, :, 7:9].float().expand(-1, N, -1, -1)
        return {"rel_pose_enc": torch.cat([t, q, fov], dim=-1), "rel_l_params": info, "rel_conf": conf}

    def query(self, feat: torch.Tensor, ref_feat: torch.Tensor, ref_pose_enc: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pairs (query, reference) for a (B, 1, C) query feature and (B, R, C) reference features."""
        B, R, _ = ref_feat.shape
        x = self.rel_backbone(torch.cat([feat.expand(-1, R, -1).float(), ref_feat.float()], dim=-1).reshape(B * R, -1))
        t, q, info = self.fc_rel_t(x).reshape(B, R, 3), self.fc_rel_qvec(x).reshape(B, R, 4), self.fc_rel_l_params(x).reshape(B, R, 21)
        rel_pose_enc = torch.cat([t, q, ref_pose_enc[..., 7:9].float()], dim=-1)
        return {"rel_pose_enc": rel_pose_enc, "rel_l_params": info, "rel_conf": self.fc_rel_conf(x).reshape(B, R)}


class ScaleHead(nn.Module):
    """Log of the metric size of the unit of the predicted trajectory."""

    def __init__(self, dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.mlp(feat.float().mean(dim=1)).squeeze(-1)
