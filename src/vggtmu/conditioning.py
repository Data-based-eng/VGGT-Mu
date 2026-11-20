"""Optional conditioning on known camera poses and focal lengths.

The known poses are expressed in the frame of the first known camera (the gauge), with translations
divided by ``scale``, the mean distance of the known cameras from it. The model then predicts the other
cameras in that frame and unit, and ``Conditioning.to_input_frame`` maps them back to the input's.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from .geometry import affine_inverse, camera_to_encoding, relative_encoding, trajectory_scale

MIN_SCALE = 1e-6
KNOWN_EDGE_CONF_LOGIT = 20.0
IDENTITY_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass
class Conditioning:
    pose_mask: torch.Tensor  # (B, N) bool: the pose of the frame is given
    fov_mask: torch.Tensor  # (B, N) bool: the field of view of the frame is given
    enc: torch.Tensor  # (B, N, 9) the given poses in the gauge frame and fovs (identity / 0 elsewhere)
    scale: torch.Tensor  # (B,) the translation unit, in the units of the given poses
    scale_known: torch.Tensor  # (B,) bool: the given poses are metric and the model is told the unit
    ref: torch.Tensor  # (B,) index of the gauge frame

    @property
    def known_edges(self) -> torch.Tensor:
        both = self.pose_mask[:, :, None] & self.pose_mask[:, None, :]
        return both & ~torch.eye(both.shape[-1], dtype=torch.bool, device=both.device)

    @classmethod
    def empty(cls, batch: int, frames: int, device: torch.device | str = "cpu") -> "Conditioning":
        enc = torch.tensor(IDENTITY_POSE + (0.0, 0.0), device=device).repeat(batch, frames, 1)
        no = torch.zeros(batch, frames, dtype=torch.bool, device=device)
        return cls(no, no.clone(), enc, torch.ones(batch, device=device), no.any(1), torch.zeros(batch, dtype=torch.long, device=device))

    def to(self, device: torch.device | str) -> "Conditioning":
        return Conditioning(*(t.to(device) for t in vars(self).values()))

    def to_input_frame(self, extrinsics: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        """Predicted (B, N, 3, 4) extrinsics -> the frame and units of the given (B, N, 4, 4) ``poses``."""
        out = torch.empty_like(extrinsics)
        for b in range(len(extrinsics)):
            E = torch.eye(4, dtype=extrinsics.dtype, device=extrinsics.device).repeat(extrinsics.shape[1], 1, 1)
            E[:, :3] = extrinsics[b]
            E[:, :3, 3] *= self.scale[b]
            r = int(self.ref[b])
            out[b] = (E @ affine_inverse(E[r]) @ poses[b, r].to(E))[:, :3]
        return out


def build_conditioning(
    poses: torch.Tensor,
    K: torch.Tensor,
    image_hw: tuple[int, int],
    pose_mask: torch.Tensor,
    fov_mask: torch.Tensor,
    metric: torch.Tensor | None = None,
) -> Conditioning:
    """``poses`` (B, N, 4, 4) camera-from-world and ``K`` (B, N, 3, 3); only the masked frames are read.

    Fewer than two known poses, or known cameras that coincide, give no pose conditioning.
    ``metric`` (B,) bool: the poses are in metres and the model is told the unit.
    """
    B = pose_mask.shape[0]
    poses = poses.float()
    pose_mask = pose_mask.clone()
    scale = trajectory_scale(poses).clone()
    extr = poses.clone()
    ref = torch.zeros(B, dtype=torch.long, device=poses.device)
    for b in range(B):
        members = pose_mask[b].nonzero().flatten()
        if len(members) < 2:
            pose_mask[b] = False
            continue
        r = members[0]
        rel = poses[b, members] @ affine_inverse(poses[b, r])
        s = (-(rel[:, :3, :3].mT @ rel[:, :3, 3:]).squeeze(-1)).norm(dim=-1).mean()
        if s < MIN_SCALE:
            pose_mask[b] = False
            continue
        rel[:, :3, 3] /= s
        extr[b, members] = rel
        scale[b], ref[b] = s, r
    enc = camera_to_encoding(extr, K, image_hw)
    enc = torch.cat(
        [
            torch.where(pose_mask[..., None], enc[..., :7], enc.new_tensor(IDENTITY_POSE)),
            torch.where(fov_mask[..., None], enc[..., 7:], torch.zeros_like(enc[..., 7:])),
        ],
        dim=-1,
    )
    metric = torch.zeros(B, dtype=torch.bool, device=poses.device) if metric is None else metric.to(poses.device)
    return Conditioning(pose_mask, fov_mask.clone(), enc, scale, metric & pose_mask.any(1), ref)


class PoseConditioner(nn.Module):
    """One embedding per frame, added to all its tokens; exactly zero when nothing is given."""

    def __init__(self, dim: int, hidden: int = 256) -> None:
        super().__init__()

        def mlp(inputs: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, dim))

        self.pose, self.fov, self.scale = mlp(7), mlp(2), mlp(1)
        self.markers = nn.Parameter(torch.zeros(3, dim))
        self.gate = nn.Parameter(torch.tensor(1.0))

    def forward(self, cond: Conditioning) -> torch.Tensor:
        pose = cond.pose_mask[..., None].float()
        fov = cond.fov_mask[..., None].float()
        scale = (cond.scale_known[:, None] & cond.pose_mask)[..., None].float()
        log_scale = cond.scale.clamp_min(MIN_SCALE).log()[:, None, None].expand(-1, cond.pose_mask.shape[1], 1)
        return self.gate * (
            pose * (self.pose(cond.enc[..., :7]) + self.markers[0])
            + fov * (self.fov(cond.enc[..., 7:9]) + self.markers[1])
            + scale * (self.scale(log_scale) + self.markers[2])
        )


def fix_known_edges(rel: dict, cond: Conditioning) -> dict:
    """Replace the predicted edges between known poses by the given ones, with full confidence."""
    known = cond.known_edges
    pose = rel["rel_pose_enc"].clone()
    pose[..., :7] = torch.where(known[..., None], relative_encoding(cond.enc)[..., :7].to(pose), pose[..., :7])
    conf = torch.where(known, torch.full_like(rel["rel_conf"], KNOWN_EDGE_CONF_LOGIT), rel["rel_conf"])
    return {**rel, "rel_pose_enc": pose, "rel_conf": conf}
