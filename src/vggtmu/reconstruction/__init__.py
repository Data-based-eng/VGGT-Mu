"""Sparse reconstruction from VGGT-μ's cameras: LoMa matches, then triangulation and bundle adjustment on the GPU.

    from vggtmu import VGGTMu
    from vggtmu.reconstruction import reconstruct

    rec = reconstruct(VGGTMu.from_pretrained().cuda(), paths)
    rec.save("sparse")  # COLMAP text model
"""

import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ..geometry import mat_to_quat, quat_to_mat
from ..io import input_transform, load_images
from .matching import Features, PairMode, match_pairs, pose_scores, retrieval_scores, select_pairs
from .refinement import Cameras, Matches, refine

__all__ = ["Reconstruction", "load_colmap", "reconstruct"]


@dataclass
class Reconstruction:
    """``extrinsics`` (N, 3, 4) camera-from-world in metres and ``intrinsics`` (N, 3, 3) in pixels of the original
    images of ``sizes`` (N, 2) width and height; ``points`` (P, 3) with ``colors`` (P, 3) uint8, observed in
    ``observations`` (M, 2) [point, image] at pixels ``xy`` (M, 2); ``initial_extrinsics`` VGGT-μ's cameras; ``group``
    (N,) the camera of each image. ``names`` are the image paths relative to their common folder. ``distortion``
    (G,) is the radial coefficient of each group, or None for pinhole cameras."""

    names: list[str]
    sizes: np.ndarray
    extrinsics: np.ndarray
    intrinsics: np.ndarray
    group: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    observations: np.ndarray
    xy: np.ndarray
    initial_extrinsics: np.ndarray
    distortion: np.ndarray | None = None

    def save(self, folder: str | Path) -> None:
        """COLMAP text model (cameras.txt, images.txt, points3D.txt): one camera per group, SIMPLE_PINHOLE, or
        SIMPLE_RADIAL when ``distortion`` is set."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "cameras.txt", "w") as f:
            for g in np.unique(self.group):
                i = int(np.flatnonzero(self.group == g)[0])
                (w, h), K = self.sizes[i], self.intrinsics[i]
                if self.distortion is None:
                    f.write(f"{g + 1} SIMPLE_PINHOLE {w} {h} {K[0, 0]:.6f} {K[0, 2]:.6f} {K[1, 2]:.6f}\n")
                else:
                    f.write(f"{g + 1} SIMPLE_RADIAL {w} {h} {K[0, 0]:.6f} {K[0, 2]:.6f} {K[1, 2]:.6f} "
                            f"{self.distortion[g]:.8f}\n")
        point, image = self.observations.T
        order = np.lexsort((np.arange(len(image)), image))  # observations by image: their 2D point index
        index = np.empty(len(order), dtype=np.int64)
        starts = np.searchsorted(image[order], np.arange(len(self.names)))
        index[order] = np.arange(len(order)) - starts[image[order]]
        quats = mat_to_quat(torch.from_numpy(self.extrinsics[:, :, :3])).numpy()[:, [3, 0, 1, 2]]
        with open(folder / "images.txt", "w") as f:
            for i, name in enumerate(self.names):
                obs = order[image[order] == i]
                f.write(f"{i + 1} {' '.join(f'{v:.9f}' for v in (*quats[i], *self.extrinsics[i, :, 3]))} {self.group[i] + 1} {name}\n")
                f.write(" ".join(f"{x:.2f} {y:.2f} {p + 1}" for (x, y), p in zip(self.xy[obs], point[obs])) + "\n")
        tracks = np.split(np.argsort(point, kind="stable"), np.cumsum(np.bincount(point, minlength=len(self.points)))[:-1])
        with open(folder / "points3D.txt", "w") as f:
            for p, (X, c, obs) in enumerate(zip(self.points, self.colors, tracks)):
                track = " ".join(f"{image[o] + 1} {index[o]}" for o in obs)
                f.write(f"{p + 1} {X[0]:.6f} {X[1]:.6f} {X[2]:.6f} {c[0]} {c[1]} {c[2]} 0 {track}\n")


def load_colmap(folder: str | Path, device: str = "cuda") -> tuple[Cameras, list[str], np.ndarray]:
    """Cameras, image names and (width, height) sizes from a COLMAP text model (cameras.txt, images.txt):
    SIMPLE_PINHOLE or SIMPLE_RADIAL cameras; images sharing a camera share a group, and a radial coefficient
    becomes the fourth ``calib`` column (zero for pinhole cameras in a mixed model). Points are not read."""
    folder = Path(folder)
    cameras, radial = {}, False
    for line in (folder / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            f = line.split()
            params = [float(v) for v in f[4:]]
            if f[1] == "SIMPLE_PINHOLE":
                params.append(0.0)
            elif f[1] == "SIMPLE_RADIAL":
                radial = True
            else:
                raise ValueError(f"unsupported camera model {f[1]!r} in {folder / 'cameras.txt'}")
            cameras[int(f[0])] = (int(f[2]), int(f[3]), params)
    # two lines per image, the second (its 2D points) possibly empty: empty lines are part of the format
    lines = [line for line in (folder / "images.txt").read_text().splitlines() if not line.startswith("#")]
    while lines and not lines[-1]:
        lines.pop()
    ids = sorted(cameras)
    names, sizes, group, quats, trans = [], [], [], [], []
    for line in lines[::2]:
        f = line.split()
        w, h, params = cameras[int(f[8])]
        names.append(f[9])
        sizes.append((w, h))
        group.append(ids.index(int(f[8])))
        quats.append([float(v) for v in f[1:5]])
        trans.append([float(v) for v in f[5:8]])
    calib = torch.tensor([cameras[i][2] for i in ids], dtype=torch.float64)
    if not radial:
        calib = calib[:, :3]  # a pinhole model keeps the pinhole path, exactly as before
    R = quat_to_mat(torch.tensor(quats)[:, [1, 2, 3, 0]]).double()
    return (Cameras(R.to(device), torch.tensor(trans, dtype=torch.float64).to(device), calib.to(device),
                    torch.tensor(group).to(device)), names, np.array(sizes))


def initial_cameras(model, images: list, sizes: np.ndarray, shared_camera: bool) -> Cameras:
    """VGGT-μ's cameras for PIL ``images`` (downscaled originals of ``sizes``) in metres, with the intrinsics
    mapped to the original pixels: one focal length and principal point per image, or per image size with
    ``shared_camera`` (their medians)."""
    inputs = load_images(images)
    device = next(model.parameters()).device
    pred = model.predict(inputs.to(device))
    T = np.stack([input_transform(im.size, inputs.shape[-2:]) @ np.diag([im.width / w, im.height / h, 1]) for im, (w, h) in zip(images, sizes)])
    K = np.linalg.solve(T, pred["intrinsics"][0].double().cpu().numpy())
    calib = np.stack([K[:, :2, :2].diagonal(0, 1, 2).mean(1), K[:, 0, 2], K[:, 1, 2]], 1)
    group = np.unique(sizes, axis=0, return_inverse=True)[1].reshape(-1) if shared_camera else np.arange(len(images))
    calib = np.stack([np.median(calib[group == g], 0) for g in range(group.max() + 1)])
    E = pred["extrinsics"][0].double()
    return Cameras(E[:, :, :3], E[:, :, 3] * pred["scale"].double(), torch.from_numpy(calib).to(device), torch.from_numpy(group).to(device))


def reconstruct(model, paths: list, pairs: PairMode = "model", num_pairs: int = 20, num_keypoints: int = 4096,
                shared_camera: bool = True, matcher=None, distortion: bool = False, log=print) -> Reconstruction:
    """Reconstruct a set of images: VGGT-μ's cameras, LoMa matches between ``num_pairs`` partners of every image
    (``pairs``: the closest by VGGT-μ's cameras, by MegaLoc retrieval, or all pairs) and refinement by rounds of
    triangulation and bundle adjustment (:mod:`.refinement`). With ``shared_camera``, images of one size share a
    camera (focal length and principal point are refined), as for a video or a single camera; otherwise every image
    has its own focal length. With ``distortion``, a shared radial coefficient per camera group is refined as
    well, starting at zero (the images are the original, distorted ones). ``matcher``: a LoMa model (LoMa-B by
    default)."""
    from loma import LoMa, LoMaB

    tic = time.perf_counter()
    lap = lambda what: log(f"{what} ({time.perf_counter() - tic:.1f} s)")
    matcher = matcher or LoMa(LoMaB())
    feats = Features(matcher, paths, num_keypoints)
    lap(f"{len(paths)} images, {num_keypoints} keypoints each")
    cams = initial_cameras(model, feats.images, feats.sizes.cpu().numpy(), shared_camera)
    initial = torch.cat([cams.R, cams.t[..., None]], -1).cpu().numpy()
    lap("VGGT-μ cameras")
    if pairs == "model":
        scores = pose_scores(cams.centers, cams.R[:, 2])
    elif pairs == "retrieval":
        scores = retrieval_scores(feats.images, feats.xy.device)
    elif pairs == "exhaustive":
        scores = None
    else:
        raise ValueError(f'pairs must be "model", "retrieval" or "exhaustive", not {pairs!r}')
    pair_index = select_pairs(scores, len(paths), num_pairs, feats.xy.device)
    nodes1, nodes2 = match_pairs(matcher, feats, pair_index)
    lap(f"{len(pair_index)} pairs matched, {len(nodes1)} verified matches")
    matches = Matches(nodes1, nodes2, feats.xy.double(), feats.unit)
    if distortion:
        cams = replace(cams, calib=torch.cat([cams.calib, torch.zeros_like(cams.calib[:, :1])], 1))
    cams, X, obs = refine(cams, matches, "radial" if distortion else "all" if shared_camera else "focal", log=log)
    lap("refined")
    E = torch.cat([cams.R, cams.t[..., None]], -1).cpu().numpy()
    calib = cams.calib[cams.group].cpu().numpy()
    K = np.zeros((len(E), 3, 3))
    K[:, 0, 0] = K[:, 1, 1] = calib[:, 0]
    K[:, :2, 2], K[:, 2, 2] = calib[:, 1:3], 1
    first = torch.zeros(len(X), dtype=torch.long, device=X.device).scatter_reduce(
        0, obs.point, torch.arange(len(obs.point), device=X.device), "amin", include_self=False)
    colors = feats.colors.flatten(0, 1)[obs.node[first]]
    paths = [os.path.abspath(p) for p in paths]
    root = os.path.commonpath([os.path.dirname(p) for p in paths])
    return Reconstruction(
        names=[os.path.relpath(p, root) for p in paths], sizes=feats.sizes.cpu().numpy(), extrinsics=E, intrinsics=K,
        group=cams.group.cpu().numpy(), points=X.cpu().numpy(), colors=colors.cpu().numpy(),
        observations=torch.stack([obs.point, obs.image], 1).cpu().numpy(), xy=obs.xy.cpu().numpy(), initial_extrinsics=initial,
        distortion=None if not distortion else cams.calib[:, 3].cpu().numpy())
