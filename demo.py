"""Cameras for a folder of images, or a sparse reconstruction of them (COLMAP model).

    uv run --extra eval demo.py <folder> [--solver chaining]
    uv run --extra reconstruction demo.py <folder> --reconstruct sparse  # COLMAP model in sparse/; --solver, --out unused
"""

from pathlib import Path

import numpy as np
import tyro

from vggtmu import VGGTMu, load_images
from vggtmu.solver import Solver


def main(folder: tyro.conf.Positional[str], solver: Solver = "averaging", out: str = "cameras.npz", reconstruct: str | None = None) -> None:
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    model = VGGTMu.from_pretrained().cuda()
    if reconstruct:
        from vggtmu.reconstruction import reconstruct as run

        run(model, paths).save(reconstruct)
        return
    pred = model.predict(load_images(paths).cuda(), solver=solver)
    extrinsics = pred["extrinsics"][0].cpu().numpy()
    extrinsics[:, :, 3] *= pred["scale"].item()  # metres
    np.savez(out, names=[p.name for p in paths], extrinsics=extrinsics, intrinsics=pred["intrinsics"][0].cpu().numpy())
    for name, E in zip(paths, extrinsics):
        print(f"{name.name}: camera centre {-E[:, :3].T @ E[:, 3]}")
    print(f"Saved {out}")


if __name__ == "__main__":
    tyro.cli(main)
