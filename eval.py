"""Evaluate VGGT-mu; ``--weights`` takes a local file instead of the released weights.

    uv run --extra eval eval.py relpose
    uv run --extra eval eval.py visloc --cond poses+focals
    uv run --extra sfm eval.py sfm --colmap /path/to/colmap
    uv run --extra odometry eval.py odometry --dataset eth3d
    uv run --extra reconstruction eval.py reconstruction
    uv run --extra eval eval.py complexity
"""

import json
from pathlib import Path
from typing import Literal

import tyro

from vggtmu import VGGTMu
from vggtmu.benchmarks.complexity import complexity as measure
from vggtmu.reconstruction.matching import PairMode


def save(name: str, result: dict, out: str) -> None:
    print(json.dumps(result, indent=2))
    (path := Path(out) / f"{name}.json").parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))


def relpose(root: str = "data/re10k_test", weights: str | None = None, out: str = "results") -> None:
    """Multi-view relative pose on RealEstate10K."""
    from vggtmu.benchmarks.relpose import relpose_re10k

    save("relpose_re10k", relpose_re10k(VGGTMu.from_pretrained(weights).cuda(), root), out)


def visloc(
    root: str = "data/cambridge", cond: Literal["poses", "poses+focals"] = "poses+focals", weights: str | None = None, out: str = "results"
) -> None:
    """Visual localization on Cambridge Landmarks."""
    from vggtmu.benchmarks.visloc import visloc_cambridge

    save(f"visloc_cambridge_{cond}", visloc_cambridge(VGGTMu.from_pretrained(weights).cuda(), root, cond), out)


def sfm(root: str = "data/imc2023/train/phototourism", colmap: str = "colmap", weights: str | None = None, out: str = "results") -> None:
    """Global SfM on IMC 2023: VGGT-mu poses refined by COLMAP triangulation and bundle adjustment."""
    from vggtmu.benchmarks.sfm import sfm_imc

    save("sfm_imc2023", sfm_imc(VGGTMu.from_pretrained(weights).cuda(), root, f"{out}/sfm", colmap), out)


def reconstruction(
    root: str = "data/eth3d", pairs: PairMode = "model", num_pairs: int = 20,
    num_keypoints: int = 4096, weights: str | None = None, out: str = "results",
) -> None:
    """Reconstruction (LoMa matches, GPU triangulation and bundle adjustment) on the ETH3D multi-view scenes."""
    from vggtmu.benchmarks.reconstruction import reconstruction_eth3d

    model = VGGTMu.from_pretrained(weights).cuda()
    name = f"reconstruction_eth3d_{pairs}"
    save(name, reconstruction_eth3d(model, root, pairs, num_pairs, num_keypoints, f"{out}/{name}"), out)


def odometry(
    dataset: Literal["cambridge", "eth3d"] = "eth3d", root: str | None = None, weights: str | None = None, out: str = "results"
) -> None:
    """Visual odometry on the Cambridge Landmarks sequences or ETH3D SLAM (downloaded, with its evaluator, on first use)."""
    from vggtmu.benchmarks.odometry import odometry_cambridge, odometry_eth3d, setup_eth3d

    model = VGGTMu.from_pretrained(weights).cuda()
    if dataset == "cambridge":
        save("odometry_cambridge", odometry_cambridge(model, root or "data/cambridge"), out)
    else:
        setup_eth3d(root := root or "data/eth3d-slam")
        save("odometry_eth3d", odometry_eth3d(model, root), out)


def complexity(frames: tuple[int, ...] = (1, 10, 50, 100, 200, 500, 1000), weights: str | None = None, out: str = "results") -> None:
    """Runtime and peak memory against the number of frames."""
    save("complexity", measure(VGGTMu.from_pretrained(weights).cuda(), frames), out)


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict({"relpose": relpose, "visloc": visloc, "sfm": sfm, "reconstruction": reconstruction, "odometry": odometry, "complexity": complexity})
