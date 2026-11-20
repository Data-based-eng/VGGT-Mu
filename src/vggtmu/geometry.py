"""Poses are camera-from-world. A pose encoding is [t(3), q(4, scalar last), fov_h, fov_w]."""

import torch
import torch.nn.functional as F


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    i, j, k, r = q.unbind(-1)
    s = 2.0 / (q * q).sum(-1)
    return torch.stack(
        (
            1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r),
            s * (i * j + k * r), 1 - s * (i * i + k * k), s * (j * k - i * r),
            s * (i * k - j * r), s * (j * k + i * r), 1 - s * (i * i + j * j),
        ),
        -1,
    ).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = R.reshape(R.shape[:-2] + (9,)).unbind(-1)
    q_abs = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    q_abs = torch.where(q_abs > 0, q_abs.clamp_min(1e-30).sqrt(), torch.zeros_like(q_abs))
    by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], -1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], -1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], -1),
        ],
        -2,
    )
    candidates = by_rijk / (2.0 * q_abs[..., None].clamp_min(0.1))
    q = candidates[F.one_hot(q_abs.argmax(-1), 4) > 0.5].reshape(R.shape[:-2] + (4,))[..., [1, 2, 3, 0]]
    return torch.where(q[..., 3:] < 0, -q, q)


def affine_inverse(T: torch.Tensor) -> torch.Tensor:
    Rt = T[..., :3, :3].mT
    inv = torch.zeros_like(T)
    inv[..., :3, :3] = Rt
    inv[..., :3, 3] = -(Rt @ T[..., :3, 3:]).squeeze(-1)
    inv[..., 3, 3] = 1
    return inv


def encoding_to_hmat(enc: torch.Tensor) -> torch.Tensor:
    T = torch.zeros(enc.shape[:-1] + (4, 4), device=enc.device, dtype=enc.dtype)
    T[..., :3, :3] = quat_to_mat(enc[..., 3:7])
    T[..., :3, 3] = enc[..., :3]
    T[..., 3, 3] = 1
    return T


def hmat_to_encoding(T: torch.Tensor, fov: torch.Tensor) -> torch.Tensor:
    return torch.cat([T[..., :3, 3], mat_to_quat(T[..., :3, :3]), fov], dim=-1)


def camera_to_encoding(extrinsics: torch.Tensor, K: torch.Tensor, image_hw: tuple[int, int]) -> torch.Tensor:
    H, W = image_hw
    fov_h = 2 * torch.atan(H / 2 / K[..., 1, 1])
    fov_w = 2 * torch.atan(W / 2 / K[..., 0, 0])
    return torch.cat([extrinsics[..., :3, 3], mat_to_quat(extrinsics[..., :3, :3]), fov_h[..., None], fov_w[..., None]], -1).float()


def encoding_to_camera(enc: torch.Tensor, image_hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., 9) -> extrinsics (..., 3, 4) and intrinsics (..., 3, 3) of an image of size ``image_hw``."""
    H, W = image_hw
    extrinsics = torch.cat([quat_to_mat(enc[..., 3:7]), enc[..., :3, None]], dim=-1)
    K = torch.zeros(enc.shape[:-1] + (3, 3), device=enc.device, dtype=enc.dtype)
    K[..., 0, 0] = W / 2 / torch.tan(enc[..., 8] / 2)
    K[..., 1, 1] = H / 2 / torch.tan(enc[..., 7] / 2)
    K[..., 0, 2], K[..., 1, 2], K[..., 2, 2] = W / 2, H / 2, 1
    return extrinsics, K


def relative_encoding(enc: torch.Tensor) -> torch.Tensor:
    """(B, N, 9) -> (B, N, N, 9): [b, i, j] maps camera i to camera j; the fov is the one of j."""
    T = encoding_to_hmat(enc)
    rel = T[:, None] @ affine_inverse(T)[:, :, None]
    fov = enc[:, None, :, 7:9].expand(-1, enc.shape[1], -1, -1)
    return torch.cat([rel[..., :3, 3], mat_to_quat(rel[..., :3, :3]), fov], -1)


def trajectory_scale(poses: torch.Tensor) -> torch.Tensor:
    """(B, N, 4, 4) -> (B,) mean distance of the camera centres from the first camera."""
    rel = poses @ affine_inverse(poses[:, :1])
    centres = -(rel[..., :3, :3].mT @ rel[..., :3, 3:]).squeeze(-1)
    return centres.norm(dim=-1).mean(1)


def normalized_encoding(poses: torch.Tensor, K: torch.Tensor, image_hw: tuple[int, int], scale: torch.Tensor | None = None) -> torch.Tensor:
    """Poses in the frame of the first camera, translations divided by ``scale`` (default: trajectory_scale)."""
    rel = (poses @ affine_inverse(poses[:, :1])).clone()
    scale = (trajectory_scale(poses) if scale is None else scale).clamp_min(1e-6)
    rel[..., :3, 3] /= scale[:, None, None]
    return camera_to_encoding(rel, K, image_hw)


def information_matrix(params: torch.Tensor, diag_eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """21 parameters -> lower-triangular Cholesky factor L of a 6x6 information matrix and log|L L^T|."""
    L = params.new_zeros(params.shape[:-1] + (6, 6))
    rows, cols = torch.tril_indices(6, 6, device=params.device)
    L[..., rows, cols] = params
    d = torch.arange(6, device=params.device)
    diag = F.softplus(L[..., d, d]) + diag_eps
    L[..., d, d] = diag
    return L, 2 * diag.log().sum(-1)
