"""Cameras for a folder of images.

    uv run --extra eval demo.py <folder> [--solver chaining]
"""

from pathlib import Path

import numpy as np
import tyro

from vggtmu import VGGTMu, load_images
from vggtmu.solver import Solver


def main(folder: tyro.conf.Positional[str], solver: Solver = "averaging", out: str = "cameras.npz") -> None:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    model = VGGTMu.from_pretrained().cuda()
    pred = model.predict(load_images(paths).cuda(), solver=solver)
    extrinsics = pred["extrinsics"][0].cpu().numpy()
    extrinsics[:, :, 3] *= pred["scale"].item()  # metres
    np.savez(out, names=[p.name for p in paths], extrinsics=extrinsics, intrinsics=pred["intrinsics"][0].cpu().numpy())
    for name, E in zip(paths, extrinsics):
        print(f"{name.name}: camera centre {-E[:, :3].T @ E[:, 3]}")
    print(f"Saved {out}")


if __name__ == "__main__":
    tyro.cli(main)
