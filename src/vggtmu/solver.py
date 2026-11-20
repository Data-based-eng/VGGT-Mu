"""Absolute poses from the predicted relative poses, with frame 0 at the identity.

``chaining``: frames are placed in order, each from a confidence-weighted average over its
best already-placed neighbours. ``averaging``: rotation averaging (anisotropic coordinate
descent) and weighted least-squares translation averaging, weighted by the predicted
information matrices.
"""

from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import encoding_to_hmat, hmat_to_encoding, information_matrix, quat_to_mat

Solver = Literal["chaining", "averaging"]


def _quat_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    px, py, pz, pw = np.moveaxis(p, -1, 0)
    qx, qy, qz, qw = np.moveaxis(q, -1, 0)
    return np.stack((
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
        pw * qw - px * qx - py * qy - pz * qz,
    ), axis=-1)


@torch.no_grad()
def chaining(rel_pose: torch.Tensor, rel_conf: torch.Tensor, topk: int = 10) -> torch.Tensor:
    """(B, N, N, 9) relative poses and (B, N, N) confidence logits -> (B, N, 9)."""
    B, N = rel_pose.shape[:2]
    device = rel_pose.device
    k = max(1, min(N - 1, topk))
    earlier = torch.ones(N, N, dtype=torch.bool, device=device).triu(1).mT  # [j, i]: i < j
    logits, idx = torch.topk(rel_conf.mT.masked_fill(~earlier, float("-inf")), k=k, dim=-1)
    w = torch.softmax(logits, dim=-1).nan_to_num(0.0)
    edge = rel_pose[torch.arange(B, device=device)[:, None, None], idx, torch.arange(N, device=device)[None, :, None]]
    fov = (w[..., None] * edge[..., 7:9]).sum(-2)
    fov[:, 0] = rel_pose[:, min(1, N - 1), 0, 7:9]

    # Sequential placement, on the CPU: thousands of tiny steps.
    idx, w, rel_R, rel_q, rel_t = (
        x.cpu().numpy() for x in (idx, w, quat_to_mat(edge[..., 3:7]), F.normalize(edge[..., 3:7], dim=-1), edge[..., :3])
    )
    abs_q = np.zeros((B, N, 4), dtype=rel_q.dtype)
    abs_q[..., 3] = 1
    abs_t = np.zeros((B, N, 3), dtype=rel_q.dtype)
    for b in range(B):
        for j in range(1, N):
            src = idx[b, j]
            q = _quat_multiply(rel_q[b, j], abs_q[b, src])
            q *= np.where(q @ q[0] < 0, -1.0, 1.0)[:, None]
            q = w[b, j] @ q
            abs_q[b, j] = q / max(np.linalg.norm(q), 1e-8)
            abs_t[b, j] = w[b, j] @ (np.einsum("kij,kj->ki", rel_R[b, j], abs_t[b, src]) + rel_t[b, j])

    T = torch.eye(4, device=device, dtype=rel_pose.dtype).repeat(B, N, 1, 1)
    T[..., :3, :3] = quat_to_mat(torch.from_numpy(abs_q).to(device))
    T[..., :3, 3] = torch.from_numpy(abs_t).to(device)
    return hmat_to_encoding(T, fov)


def _connect(valid: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
    """Add the most confident edges that join the components of ``valid`` (Kruskal)."""
    n, labels = connected_components(csr_matrix(valid.triu(1).cpu().numpy()), directed=False)
    if n == 1:
        return valid
    roots: dict[int, int] = {}
    parent = [roots.setdefault(label, node) for node, label in enumerate(labels.tolist())]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    labels = torch.from_numpy(labels)
    cand = torch.ones_like(valid).triu(1).cpu().nonzero()
    cand = cand[labels[cand[:, 0]] != labels[cand[:, 1]]].flip(0)
    conf = conf.cpu()
    cand = cand[torch.argsort(conf[cand[:, 0], cand[:, 1]], descending=True, stable=True)]
    out = valid.cpu().clone()
    added = 0
    for i, j in cand.numpy():
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        parent[rj] = ri
        out[i, j] = out[j, i] = True
        added += 1
        if added == n - 1:
            break
    return out.to(valid.device)


def _rotation_averaging(rel_R: torch.Tensor, precision: torch.Tensor, mask: torch.Tensor, max_iters: int = 1000) -> torch.Tensor:
    """Anisotropic coordinate descent (https://arxiv.org/abs/2506.01940). (N, N, 3, 3) -> (N, 3, 3)."""
    N = rel_R.shape[0]
    I3 = torch.eye(3, device=rel_R.device, dtype=rel_R.dtype)
    upper = mask & torch.ones_like(mask).triu(1)
    if not upper.any():
        return I3.expand(N, 3, 3).clone()
    trace = precision.diagonal(dim1=-2, dim2=-1).sum(-1)
    cost = ((trace[..., None, None] * I3 / 2 - precision) @ rel_R) * upper[..., None, None]
    cost = (cost + cost.permute(1, 0, 3, 2)) / 2 / upper.sum()
    C = cost.permute(0, 3, 1, 2).reshape(N, 3, 3 * N).cpu().numpy()
    has_neighbour = (upper | upper.T).any(1).cpu().numpy()

    def loss(R: np.ndarray) -> float:
        return -float(np.einsum("kij,kij->", C @ R.reshape(3 * N, 3), R))

    order = torch.Generator().manual_seed(0)
    R = np.zeros((N, 3, 3), dtype=C.dtype)
    current = loss(R)
    for _ in range(max_iters):
        R = R.copy()
        flat = R.reshape(3 * N, 3)
        for k in torch.randperm(N, generator=order).tolist():
            if not has_neighbour[k]:
                continue
            U, _, Vt = np.linalg.svd(C[k] @ flat)
            if np.linalg.det(U @ Vt) < 0:
                U[:, -1] *= -1
            R[k] = U @ Vt
        new = loss(R)
        delta = abs(new - current)
        converged = delta < 1e-12 or delta / max(abs(current), 1.0) < 1e-12
        current = new
        if converged:
            break
    return torch.from_numpy(R).to(rel_R.device)


def _translation_averaging(rel_t: torch.Tensor, R: torch.Tensor, precision: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Weighted least squares over t_j - R_ij t_i - t_ij with frame 0 at the origin. -> (N, 3)."""
    N = R.shape[0]
    i, j = (mask & ~torch.eye(N, dtype=torch.bool, device=mask.device)).nonzero(as_tuple=True)
    if N == 1 or i.numel() == 0:
        return R.new_zeros(N, 3)
    R_ij = R[j] @ R[i].mT
    I3 = torch.eye(3, device=R.device, dtype=R.dtype).expand_as(R_ij)
    Lam = precision[i, j]
    Lam = 0.5 * (Lam + Lam.mT) + 1e-6 * torch.eye(3, device=R.device, dtype=R.dtype)
    b = rel_t[i, j].unsqueeze(-1)
    H = torch.zeros(N, N, 3, 3, device=R.device, dtype=R.dtype)
    rhs = torch.zeros(N, 3, device=R.device, dtype=R.dtype)
    J = {"i": -R_ij, "j": I3}
    node = {"i": i, "j": j}
    for a in "ji":
        for c in "ji":
            H.index_put_((node[a], node[c]), J[a].mT @ Lam @ J[c], accumulate=True)
        rhs.index_put_((node[a],), (J[a].mT @ Lam @ b).squeeze(-1), accumulate=True)
    H = H.permute(0, 2, 1, 3).reshape(3 * N, 3 * N)[3:, 3:]
    H.diagonal().add_(1e-6)
    return torch.cat([R.new_zeros(3), torch.linalg.solve(H, rhs.reshape(3 * N)[3:])]).reshape(N, 3)


def _marginal(P: torch.Tensor, keep: list[int], drop: list[int]) -> torch.Tensor:
    return P[..., keep, :][..., keep] - P[..., keep, :][..., drop] @ torch.linalg.inv(P[..., drop, :][..., drop]) @ P[..., drop, :][..., keep]


@torch.no_grad()
def averaging(rel_pose: torch.Tensor, rel_conf: torch.Tensor, rel_info: torch.Tensor, conf_threshold: float = 0.9) -> torch.Tensor:
    """(B, N, N, 9) relative poses, (B, N, N) confidence logits and (B, N, N, 21) information parameters -> (B, N, 9).

    Edges with confidence below ``conf_threshold`` are dropped, except those needed to keep the graph connected.
    """
    B, N = rel_pose.shape[:2]
    rel = encoding_to_hmat(rel_pose)
    rel_R, rel_t = rel[..., :3, :3], rel[..., :3, 3]
    conf = torch.sigmoid(rel_conf)
    off_diag = ~torch.eye(N, dtype=torch.bool, device=rel_pose.device)
    valid = off_diag & (conf > conf_threshold)
    for b in range(B):
        valid[b] = _connect(valid[b], conf[b])

    L, _ = information_matrix(rel_info)
    info = L @ L.mT  # in the frame of camera i; the solvers measure residuals in the frame of camera j
    precision_r, precision_t = torch.zeros_like(info[..., :3, :3]), torch.zeros_like(info[..., :3, :3])
    R = rel_R[valid]
    precision_r[valid] = R @ _marginal(info[valid], [3, 4, 5], [0, 1, 2]) @ R.mT
    precision_t[valid] = R @ info[valid][..., :3, :3] @ R.mT

    T = torch.eye(4, device=rel_pose.device, dtype=rel_pose.dtype).repeat(B, N, 1, 1)
    fov = torch.zeros(B, N, 2, device=rel_pose.device, dtype=rel_pose.dtype)
    fov[:, 0] = rel_pose[:, min(1, N - 1), 0, 7:9]
    for b in range(B):
        abs_R = _rotation_averaging(rel_R[b], precision_r[b], valid[b])
        T[b, :, :3, :3] = abs_R @ abs_R[:1].mT
        T[b, :, :3, 3] = _translation_averaging(rel_t[b], T[b, :, :3, :3], precision_t[b], valid[b])
        w = conf[b] / conf[b].sum(0)
        fov[b, 1:] = torch.einsum("ij,ijc->jc", w, rel_pose[b, ..., 7:9])[1:]
    return hmat_to_encoding(T, fov)


def solve(rel: dict[str, torch.Tensor], method: Solver = "chaining") -> torch.Tensor:
    if method == "chaining":
        return chaining(rel["rel_pose_enc"], rel["rel_conf"])
    return averaging(rel["rel_pose_enc"], rel["rel_conf"], rel["rel_l_params"])
