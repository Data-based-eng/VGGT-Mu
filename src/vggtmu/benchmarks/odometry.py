"""Visual odometry on Cambridge Landmarks (8 sequences) and ETH3D SLAM (6 monocular training sequences).

Every frame is processed in order. Reported per sequence and dataset: the median camera-centre error ``t``
(m) and orientation error ``R`` (deg) after a RANSAC Sim(3) alignment to the ground truth (0.5 m threshold,
512 iterations), the ATE (m) after an all-pose Sim(3) alignment (on ETH3D, by the official evaluator), the
frames per second, the mean latency of a frame after initialization (ms) and the peak GPU memory (GiB).
Over sequences: the median of ``t`` and ``R``, the mean ATE, and the total frames over the total time.
Images are decoded and resized before timing.
"""

import platform
import re
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from ..io import crop_aspect, target_size, to_tensor
from ..odometry import Odometry, _non_collinear, _umeyama

# Cambridge: (scene, sequence, frames without ground truth), with the poses of the retriangulated COLMAP models.
CAMBRIDGE = (
    ("KingsCollege", "seq2", ()),
    ("KingsCollege", "seq3", ("frame00180.png", "frame00181.png")),
    ("OldHospital", "seq8", ()),
    ("ShopFacade", "seq1", ()),
    ("StMarysChurch", "seq9", ()),
    ("StMarysChurch", "seq13", ()),
    ("GreatCourt", "seq1", ()),
    ("GreatCourt", "seq4", ("frame00073.png",)),
)
ETH3D = ("mannequin_1", "large_loop_1", "kidnap_1", "einstein_global_light_changes_1", "sofa_shake", "planar_2")
ETH3D_URL = "https://www.eth3d.net/data/slam/datasets/{}_mono.zip"
EVALUATOR = "https://github.com/ETH3D/slam-evaluation.git"
EVALUATOR_COMMIT = "912b88320252cd122795f60277baa768d934e0db"
EIGEN = "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz"


def load_frames(paths: list[Path], resolution: int = 256) -> list[torch.Tensor]:
    """(3, H, W) frames in [0, 1], center-cropped to the aspect ratio of the first frame (within [1:2, 2:1])
    and resized to its long side at ``resolution``."""
    frames, size = [], None
    for path in paths:
        with Image.open(path) as image:
            image = crop_aspect(image.convert("RGB"))
            size = size or target_size(*image.size, resolution)
            aspect = size[0] / size[1]
            if image.height / image.width > aspect:
                ch = max(1, round(image.width * aspect))
                image = image.crop((0, (image.height - ch) // 2, image.width, (image.height - ch) // 2 + ch))
            elif image.height / image.width < aspect:
                cw = max(1, round(image.height / aspect))
                image = image.crop(((image.width - cw) // 2, 0, (image.width - cw) // 2 + cw, image.height))
            frames.append(to_tensor(image.resize(size[::-1], Image.Resampling.BICUBIC)))
    return frames


def align(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5, iterations: int = 512, seed: int = 0) -> np.ndarray:
    """``pred`` camera-to-world poses aligned to ``gt`` by a RANSAC Sim(3) on the camera centres, with a
    fallback on the rotation of the first cameras and the scale of the centre offsets from them."""
    a, b = pred[:, :3, 3], gt[:, :3, 3]

    def residuals(sim):
        R, t, s = sim
        return np.linalg.norm(s * (R @ a.T).T + t - b, axis=1)

    sim, best, best_key = None, None, None
    if len(a) >= 3 and _non_collinear(a) and _non_collinear(b):
        rng = np.random.default_rng(seed)
        for _ in range(iterations):
            sample = rng.choice(len(a), size=3, replace=False)
            if not _non_collinear(a[sample]) or not _non_collinear(b[sample]):
                continue
            try:
                r = residuals(_umeyama(a[sample], b[sample]))
            except (ValueError, np.linalg.LinAlgError):
                continue
            inliers = r <= threshold
            if inliers.sum() >= 3:
                key = (int(inliers.sum()), -float(np.median(r[inliers])), -float(np.mean(r[inliers])))
                if best_key is None or key > best_key:
                    best, best_key = inliers, key
    if best is not None:
        inliers = best
        for _ in range(2):
            if inliers.sum() < 3 or not _non_collinear(a[inliers]):
                break
            inliers = residuals(_umeyama(a[inliers], b[inliers])) <= threshold
        else:
            if inliers.sum() >= 3:
                sim = _umeyama(a[inliers], b[inliers])
    if sim is None:
        R = gt[0, :3, :3] @ pred[0, :3, :3].T
        da, db = (R @ (a - a[0]).T).T, b - b[0]
        s = float((np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)).sum() / np.square(da).sum())
        sim = (R, b[0] - s * R @ a[0], s)
    R, t, s = sim
    out = pred.copy()
    out[:, :3, :3] = R @ pred[:, :3, :3]
    out[:, :3, 3] = s * (R @ a.T).T + t
    return out


def ate(pred: np.ndarray, gt: np.ndarray) -> float:
    """RMSE of the camera centres (m) after an all-pose Sim(3) alignment."""
    R, t, s = _umeyama(pred[:, :3, 3], gt[:, :3, 3])
    return float(np.sqrt(np.mean(np.sum(np.square(s * (R @ pred[:, :3, 3].T).T + t - gt[:, :3, 3]), axis=1))))


def pose_errors(pred: np.ndarray, gt: np.ndarray, seed: int) -> dict[str, float]:
    aligned = align(pred, gt, seed=seed)
    cos = (np.trace(np.einsum("nij,njk->nik", np.swapaxes(aligned[:, :3, :3], 1, 2), gt[:, :3, :3]), axis1=1, axis2=2) - 1) / 2
    return {
        "t": float(np.median(np.linalg.norm(aligned[:, :3, 3] - gt[:, :3, 3], axis=1))),
        "R": float(np.median(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))),
    }


def run(model, frames: list[torch.Tensor], seed: int = 0, **kwargs) -> tuple[np.ndarray, dict[str, float]]:
    """Camera-to-world poses of the frames, with the speed and memory of producing them."""
    vo = Odometry(model, seed=seed, **kwargs)
    vo.warmup(frames[0])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    latencies = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for image in frames:
        initialized = vo.initialized
        tic = time.perf_counter()
        vo.add(image)
        torch.cuda.synchronize()
        if initialized:
            latencies.append(time.perf_counter() - tic)
    poses = vo.finish()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return poses, {"seconds": seconds, "latencies": latencies, "peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def summarize(sequences: dict[str, dict]) -> dict:
    frames = sum(s["frames"] for s in sequences.values())
    latencies = [x for s in sequences.values() for x in s.pop("latencies")]
    return {
        "t": float(np.median([s["t"] for s in sequences.values()])),
        "R": float(np.median([s["R"] for s in sequences.values()])),
        "ate": float(np.mean([s["ate"] for s in sequences.values()])),
        "fps": frames / sum(s["seconds"] for s in sequences.values()),
        "latency_ms": 1000 * float(np.mean(latencies)),
        "peak_gib": max(s["peak_gib"] for s in sequences.values()),
        "sequences": sequences,
    }


def _natural(path: Path) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name.casefold()))


def read_colmap_poses(model: Path) -> dict[str, np.ndarray]:
    """Image name -> (4, 4) camera-to-world pose, from a COLMAP ``images.txt``."""
    lines = [line for line in (model / "images.txt").read_text().splitlines() if not line.startswith("#")]
    poses = {}
    for line in lines[::2]:  # every image line is followed by its (here empty) points line
        _, w, x, y, z, *t, _, name = line.split(maxsplit=9)
        w, x, y, z = map(float, (w, x, y, z))
        T = np.eye(4)
        T[:3, :3] = [
            [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2],
        ]
        T[:3, 3] = list(map(float, t))
        poses[name] = np.linalg.inv(T)
    return poses


def odometry_cambridge(
    model, root: str = "data/cambridge", gt_root: str | None = None, resolution: int = 256, seed: int = 0, **kwargs
) -> dict:
    """``root/<scene>/<sequence>/frame*.png`` from the official release, and the ground truth
    ``gt_root/<scene>/empty_all`` (by default ``root/CambridgeLandmarks_Colmap_Retriangulated_1024px``)."""
    root = Path(root)
    gt_root = Path(gt_root) if gt_root else root / "CambridgeLandmarks_Colmap_Retriangulated_1024px"
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    sequences = {}
    for scene, sequence, missing in CAMBRIDGE:
        paths = sorted((p for p in (root / scene / sequence).iterdir() if p.suffix == ".png" and p.name not in missing), key=_natural)
        gt_poses = read_colmap_poses(gt_root / scene / "empty_all")
        gt = np.stack([gt_poses[f"{sequence}/{p.name}"] for p in paths])
        poses, stats = run(model, load_frames(paths, resolution), seed, **kwargs)
        name = f"{scene}/{sequence}"
        sequences[name] = {"frames": len(paths), **pose_errors(poses, gt, seed), "ate": ate(poses, gt), **stats}
        print(f"{name}: t {sequences[name]['t']:.3f} m, R {sequences[name]['R']:.2f} deg, ATE {sequences[name]['ate']:.3f} m")
    return summarize(sequences)


def odometry_eth3d(model, root: str = "data/eth3d-slam", resolution: int = 256, seed: int = 0, **kwargs) -> dict:
    """The training sequences in ``root/training`` and the official evaluator, from ``setup_eth3d(root)``."""
    root = Path(root)
    evaluator = root / "slam-evaluation" / "build" / "ETH3DSLAMEvaluation"
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    sequences = {}
    for name in ETH3D:
        folder = root / "training" / name
        rows = [line.split() for line in (folder / "rgb.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
        timestamps = np.array([float(row[0]) for row in rows])
        poses, stats = run(model, load_frames([folder / row[1] for row in rows], resolution), seed, **kwargs)
        trajectory = root / "results" / f"{name}.txt"
        trajectory.parent.mkdir(parents=True, exist_ok=True)
        q = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
        trajectory.write_text("".join(" ".join(f"{v:.17g}" for v in (t, *p[:3, 3], *qi)) + "\n" for t, p, qi in zip(timestamps, poses, q)))
        max_gap = 1 / 11.25 if name.startswith("sfm_") else 1 / 75
        files = [evaluator, folder / "groundtruth.txt", trajectory, folder / "rgb.txt"]
        args = [str(f.resolve()) for f in files] + ["--sim3", "--max_interpolation_timespan", str(max_gap)]
        output = subprocess.run(args, cwd=trajectory.parent, check=True, capture_output=True, text=True).stdout
        ate_m = float(re.search(r"^SIM3_ATE_RMSE\[cm\]:\s+(\S+)$", output, re.MULTILINE).group(1)) / 100
        frames, gt = _eth3d_ground_truth(folder / "groundtruth.txt", timestamps, max_gap)
        sequences[name] = {"frames": len(rows), **pose_errors(poses[frames], gt, seed), "ate": ate_m, **stats}
        print(f"{name}: t {sequences[name]['t']:.3f} m, R {sequences[name]['R']:.2f} deg, ATE {ate_m:.3f} m")
    return summarize(sequences)


def _eth3d_ground_truth(path: Path, timestamps: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """The frames with ground truth, and its poses interpolated at their timestamps (as the evaluator does)."""
    rows = np.loadtxt(path, comments="#", ndmin=2)
    left = np.clip(np.searchsorted(rows[:, 0], timestamps, side="right") - 1, 0, len(rows) - 1)
    right = np.clip(left + 1, 0, len(rows) - 1)
    span = rows[right, 0] - rows[left, 0]
    valid = (timestamps >= rows[0, 0]) & (timestamps < rows[-1, 0]) & (span <= max_gap)
    frames, left, right, span = np.flatnonzero(valid), left[valid], right[valid], span[valid]
    w = np.divide(timestamps[valid] - rows[left, 0], span, out=np.zeros(len(frames)), where=span > 0)
    poses = np.broadcast_to(np.eye(4), (len(frames), 4, 4)).copy()
    poses[:, :3, 3] = (1 - w[:, None]) * rows[left, 1:4] + w[:, None] * rows[right, 1:4]
    a, b = Rotation.from_quat(rows[left, 4:8]), Rotation.from_quat(rows[right, 4:8])
    poses[:, :3, :3] = (a * Rotation.from_rotvec((a.inv() * b).as_rotvec() * w[:, None])).as_matrix()
    return frames, poses


def setup_eth3d(root: str = "data/eth3d-slam") -> None:
    """Downloads the sequences and builds the official evaluator (needs git, CMake and a C++ compiler)."""
    root = Path(root)
    for name in ETH3D:
        if not (root / "training" / name / "rgb.txt").exists():
            archive = root / f"{name}.zip"
            archive.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(ETH3D_URL.format(name), archive)
            zipfile.ZipFile(archive).extractall(root / "training")
            archive.unlink()
    source = root / "slam-evaluation"
    if not source.exists():
        subprocess.run(["git", "clone", EVALUATOR, str(source)], check=True)
        subprocess.run(["git", "checkout", EVALUATOR_COMMIT], cwd=source, check=True)
        if platform.machine() not in ("x86_64", "AMD64"):  # the flags are x86 only
            cmake = source / "CMakeLists.txt"
            cmake.write_text(cmake.read_text().replace("-msse2 -msse3 ", ""))
    if not (root / "eigen-3.4.0").exists():
        subprocess.run(f"curl -sL {EIGEN} | tar xz -C {root}", shell=True, check=True)
    build = source / "build"
    eigen = f"-DEIGEN3_INCLUDE_DIR={(root / 'eigen-3.4.0').resolve()}"
    subprocess.run(["cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", eigen], check=True)
    subprocess.run(["cmake", "--build", str(build), "--parallel"], check=True)
