"""Reconstruction on the 25 ETH3D high-resolution multi-view scenes (undistorted DSLR images), with Keystone's
protocol: relative pose AUC over all ordered image pairs (the larger of the rotation and translation-direction
errors), averaged over the scenes, for VGGT-μ's cameras and after the refinement."""

import time
from pathlib import Path

import numpy as np
import torch

from ..geometry import quat_to_mat
from ..reconstruction import reconstruct
from ..reconstruction.matching import PairMode

THRESHOLDS = (1, 3, 5)


def read_eth3d(scene: Path) -> tuple[list[Path], np.ndarray]:
    """Image paths and ground-truth camera-from-world (N, 3, 4) from ``dslr_calibration_undistorted``."""
    lines = [line.split() for line in (scene / "dslr_calibration_undistorted/images.txt").read_text().splitlines()
             if line and not line.startswith("#")][::2]
    lines.sort(key=lambda fields: fields[9])
    q = torch.tensor([[float(v) for v in fields[1:5]] for fields in lines], dtype=torch.float64)
    R = quat_to_mat(q[:, [1, 2, 3, 0]]).numpy()
    t = np.array([[float(v) for v in fields[5:8]] for fields in lines])
    return [scene / "images" / fields[9] for fields in lines], np.concatenate([R, t[..., None]], -1)


def pose_auc(pred: np.ndarray, gt: np.ndarray, thresholds=THRESHOLDS) -> list[float]:
    """AUC (percent) of max(rotation, translation-direction) errors of all ordered pairs of (N, 3, 4) cameras."""
    def relative(E):
        R = E[None, :, :, :3] @ E[:, None, :, :3].transpose(0, 1, 3, 2)  # [i, j] = R_j R_i^T
        return R, E[None, :, :, 3] - (R @ E[:, None, :, 3, None])[..., 0]

    (Rp, tp), (Rg, tg) = relative(pred), relative(gt)
    rot = np.rad2deg(np.arccos(np.clip((np.trace(Rp.transpose(0, 1, 3, 2) @ Rg, axis1=2, axis2=3) - 1) / 2, -1, 1)))
    cos = (tp * tg).sum(-1) / np.maximum(np.linalg.norm(tp, axis=-1) * np.linalg.norm(tg, axis=-1), 1e-10)
    errors = np.sort(np.maximum(rot, np.rad2deg(np.arccos(np.clip(cos, -1, 1))))[~np.eye(len(pred), dtype=bool)])
    aucs = []
    for threshold in thresholds:
        x = np.concatenate(([0], errors[errors <= threshold], [threshold]))
        recall = np.searchsorted(errors, x, side="right") / len(errors)
        aucs.append(float(np.trapezoid(recall, x) / threshold * 100))
    return aucs


def reconstruction_eth3d(model, root: str, pairs: PairMode = "model", num_pairs: int = 20, num_keypoints: int = 4096, out: str | None = None) -> dict:
    from loma import LoMa, LoMaB

    matcher, scenes = LoMa(LoMaB()), {}
    for scene in sorted(p for p in Path(root).iterdir() if (p / "dslr_calibration_undistorted").is_dir()):
        paths, gt = read_eth3d(scene)
        tic = time.perf_counter()
        rec = reconstruct(model, paths, pairs, num_pairs, num_keypoints, matcher=matcher, log=lambda s: print(f"  {s}", flush=True))
        seconds = time.perf_counter() - tic
        scenes[scene.name] = {"images": len(paths), "seconds": seconds, "points": len(rec.points),
                              "initial": pose_auc(rec.initial_extrinsics, gt), "refined": pose_auc(rec.extrinsics, gt)}
        print(scene.name, scenes[scene.name], flush=True)
        if out:
            rec.save(Path(out) / scene.name)
    mean = lambda key: [float(np.mean([s[key][i] for s in scenes.values()])) for i in range(len(THRESHOLDS))]
    return {"thresholds": THRESHOLDS, "initial": mean("initial"), "refined": mean("refined"),
            "seconds": float(np.mean([s["seconds"] for s in scenes.values()])), "scenes": scenes}
