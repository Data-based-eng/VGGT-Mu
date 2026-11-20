from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..conditioning import Conditioning, build_conditioning
from ..geometry import (
    affine_inverse,
    encoding_to_hmat,
    information_matrix,
    mat_to_quat,
    normalized_encoding,
    relative_encoding,
    trajectory_scale,
)
from .data import Batch


@dataclass(frozen=True)
class LossConfig:
    feature_weight: float = 1.0
    pose_weight: float = 0.05
    scale_weight: float = 0.05
    fov_weight: float = 0.5
    close_deg: float = 5.0  # the NLL is applied to edges with rotation and translation-direction errors below this
    # Training-time conditioning: the share of sequences given anything, of those the share given poses
    # (of a random 20-80 % of the frames), and independently focal lengths.
    cond_prob: float = 0.5
    cond_pose_prob: float = 0.8
    cond_known_frac: tuple[float, float] = (0.2, 0.8)
    cond_fov_prob: float = 0.5
    cond_scale_prob: float = 0.5
    min_unit_ratio: float = 0.1  # no pose conditioning when the known cameras span less than this of the trajectory


def so3_log(R: torch.Tensor) -> torch.Tensor:
    q = mat_to_quat(R)
    half = torch.atan2(q[..., :3].norm(dim=-1, keepdim=True), q[..., 3:])
    return q[..., :3] / (0.5 * torch.sinc(half / torch.pi))


def hat(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(v.shape + (3,))


def se3_log(T: torch.Tensor) -> torch.Tensor:
    """(..., 4, 4) -> (..., 6) [rho, omega]."""
    omega = so3_log(T[..., :3, :3])
    theta = (omega**2).sum(-1).clamp_min(1e-6).sqrt()[..., None, None]
    W = hat(omega)
    V = torch.eye(3, device=T.device, dtype=T.dtype) + W * (1 - theta.cos()) / theta**2 + W @ W * (theta - theta.sin()) / theta**3
    return torch.cat([torch.linalg.solve(V, T[..., :3, 3:])[..., 0], omega], dim=-1)


def sample_conditioning(batch: Batch, cfg: LossConfig) -> Conditioning:
    B, N = batch.images.shape[:2]
    device = batch.images.device
    rand = lambda: torch.rand(B, device=device)
    active = (rand() < cfg.cond_prob) & (batch.group.amax(1) == batch.group.amin(1))
    want_pose = active & (rand() < cfg.cond_pose_prob) & (N >= 3)
    want_fov = active & ((rand() < cfg.cond_fov_prob) | ~want_pose)
    lo, hi = max(2, int(np.ceil(cfg.cond_known_frac[0] * N))), min(N - 1, int(cfg.cond_known_frac[1] * N))

    def subset(lo: int, hi: int) -> torch.Tensor:
        mask = torch.zeros(N, dtype=torch.bool, device=device)
        mask[torch.randperm(N, device=device)[: int(torch.randint(lo, hi + 1, ()))]] = True
        return mask

    pose_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
    fov_mask = torch.zeros_like(pose_mask)
    for b in want_pose.nonzero().flatten().tolist():
        pose_mask[b] = subset(lo, max(lo, hi))
    for b in want_fov.nonzero().flatten().tolist():
        fov_mask[b] = True if rand()[0] < 0.5 else subset(1, N)
    metric = (rand() < cfg.cond_scale_prob) & batch.metric
    cond = build_conditioning(batch.poses, batch.K, batch.images.shape[-2:], pose_mask, fov_mask, metric)
    degenerate = cond.pose_mask.any(1) & (cond.scale < cfg.min_unit_ratio * trajectory_scale(batch.poses))
    if degenerate.any():
        pose_mask[degenerate] = False
        cond = build_conditioning(batch.poses, batch.K, batch.images.shape[-2:], pose_mask, fov_mask, metric)
    return cond


def target_encoding(batch: Batch, scale: torch.Tensor) -> torch.Tensor:
    """GT poses in the frame of the first camera and in units of ``scale``; each scene of a mixed sequence on its own."""
    hw = batch.images.shape[-2:]
    target = normalized_encoding(batch.poses, batch.K, hw, scale)
    for b in (batch.group.amax(1) != batch.group.amin(1)).nonzero().flatten().tolist():
        for g in batch.group[b].unique():
            idx = (batch.group[b] == g).nonzero().flatten()
            target[b, idx] = normalized_encoding(batch.poses[b : b + 1, idx], batch.K[b : b + 1, idx], hw)[0]
    return target


def relative_pose_loss(out: dict, target: torch.Tensor, same: torch.Tensor, known: torch.Tensor, cfg: LossConfig) -> torch.Tensor:
    """Per edge: L1 of the SE(3) residual, the Gaussian NLL under the predicted information matrix on edges
    that are already close, the FoV L1, and the confidence trained towards 1 - normalized error (0 between
    scenes, 1 for edges given as input)."""
    N = target.shape[1]
    edges = ~torch.eye(N, dtype=torch.bool, device=target.device)[None]
    supervised = edges & same
    identity = target.new_tensor([0, 0, 0, 0, 0, 0, 1.0])
    gt = relative_encoding(target)
    gt = torch.cat([torch.where(same[..., None], gt[..., :7], identity), gt[..., 7:]], dim=-1)
    pred = out["rel_pose_enc"]
    pred_q = torch.where(edges[..., None], pred[..., 3:7], identity[3:])
    e = se3_log(affine_inverse(encoding_to_hmat(torch.cat([pred[..., :3], pred_q, pred[..., 7:]], -1))) @ encoding_to_hmat(gt))

    L, logdet = information_matrix(out["rel_l_params"])
    nll = ((L.mT @ e[..., None])[..., 0] ** 2).sum(-1) - logdet
    theta_r = e[..., 3:].norm(dim=-1).detach()
    theta_t = torch.acos(F.cosine_similarity(pred[..., :3], gt[..., :3], dim=-1, eps=1e-8).clamp(-1, 1)).detach()
    close_rad = np.deg2rad(cfg.close_deg)
    close = (theta_r < close_rad) & (theta_t < close_rad) & supervised & ~known
    conf_target = torch.where(same, 1 - ((theta_r + theta_t) / (2 * torch.pi)).clamp(0, 1), torch.zeros_like(theta_r))
    conf_target = torch.where(known, torch.ones_like(conf_target), conf_target)

    loss = (
        F.mse_loss(torch.sigmoid(out["rel_conf"]), conf_target, reduction="none")
        + torch.where(supervised, e.abs().sum(-1) + cfg.fov_weight * (pred[..., 7:9] - gt[..., 7:9]).abs().mean(-1), 0)
        + torch.where(close, nll, 0)
    )
    edges = edges.float()
    return ((loss * edges).sum((1, 2)) / edges.sum((1, 2))).mean()


def feature_loss(student: list[torch.Tensor], teacher: list[torch.Tensor]) -> torch.Tensor:
    """Smooth L1 between the layer-normalized features, summed over the layers."""
    norm = lambda x: F.layer_norm(x, x.shape[-1:])
    return sum(F.smooth_l1_loss(norm(s), norm(t)) for s, t in zip(student, teacher))


def scale_loss(log_scale: torch.Tensor, batch: Batch, unit: torch.Tensor) -> torch.Tensor:
    """L1 of the log metric scale of the unit, on the sequences with metric poses."""
    usable = batch.metric & (unit > 0.01)
    return ((log_scale - unit.clamp_min(0.01).log()).abs() * usable).sum() / usable.sum().clamp_min(1)


def loss(model, teacher, batch: Batch, steps: int, cfg: LossConfig) -> tuple[torch.Tensor, dict]:
    cond = sample_conditioning(batch, cfg)
    out = model(batch.images, cond, steps=steps)
    # The unit of the targets: that of the given poses, else the mean camera distance from the first camera.
    target = target_encoding(batch, cond.scale)
    terms = {
        "pose": relative_pose_loss(out, target, batch.group[:, :, None] == batch.group[:, None, :], cond.known_edges, cfg),
        "scale": scale_loss(out["log_scale"], batch, cond.scale),
        "feature": feature_loss(out["feats"], teacher.features(batch.images, batch.group)),
    }
    total = cfg.pose_weight * terms["pose"] + cfg.scale_weight * terms["scale"] + cfg.feature_weight * terms["feature"]
    return total, {k: v.item() for k, v in terms.items()}
