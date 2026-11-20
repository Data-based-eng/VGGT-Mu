"""Visual localization on Cambridge Landmarks with the protocol of Reloc3r: each test image is localized
from its 10 nearest training images (NetVLAD), whose poses are known, in one forward pass.

The model is given the reference poses (``cond="poses"``) and also the focal lengths of all images,
including the query (``"poses+focals"``), and predicts the query pose directly in the frame of the
references. Reported: the median translation (m) and rotation (deg) errors per scene, the share of queries
within (0.5 m, 5 deg), and the mean over the scenes.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from ..conditioning import build_conditioning
from ..io import ImageMode, load_images, to_tensor
from ..solver import Solver
from .metrics import rotation_error
from .netvlad import NetVLAD

SCENES = ("GreatCourt", "KingsCollege", "OldHospital", "ShopFacade", "StMarysChurch")
Cond = Literal["poses", "poses+focals"]


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_nvm(scene: Path) -> dict[str, tuple[np.ndarray, float]]:
    """Image name -> (4, 4) camera-from-world pose and focal length (pixels at full resolution)."""
    lines = (scene / "reconstruction.nvm").read_text().splitlines()
    cameras = {}
    for line in lines[3 : 3 + int(lines[2])]:
        v = line.split()
        T = np.eye(4)
        T[:3, :3] = quat_to_rot(np.array(v[2:6], dtype=float))
        T[:3, 3] = -T[:3, :3] @ np.array(v[6:9], dtype=float)
        cameras[v[0].replace(".jpg", ".png")] = (T, float(v[1]))
    return cameras


def split(scene: Path, name: str) -> list[str]:
    return sorted(line.split()[0] for line in (scene / f"dataset_{name}.txt").read_text().splitlines()[3:])


def retrieval_image(path: Path) -> torch.Tensor:
    """BGR, min-max normalized: the input of Reloc3r's retrieval."""
    x = to_tensor(Image.open(path).convert("RGB"))[[2, 1, 0]]
    return (x - x.min()) / (x.max() - x.min())


@torch.no_grad()
def localize_scene(model, scene: Path, cond: Cond, topk: int, resolution: int, mode: ImageMode, solver: Solver):
    device = next(model.parameters()).device
    cameras = read_nvm(scene)
    db, queries = split(scene, "train"), split(scene, "test")
    netvlad = NetVLAD().to(device).eval()
    describe = lambda names: torch.cat([netvlad(retrieval_image(scene / n)[None].to(device)) for n in names])
    db_desc = describe(tqdm(db, desc=f"{scene.name}: database"))
    t_err, r_err = [], []
    for query in tqdm(queries, desc=f"{scene.name}: queries"):
        refs = [db[i] for i in (describe([query]) @ db_desc.T)[0].topk(topk).indices.tolist()]
        names = refs + [query]
        images = load_images([scene / n for n in names], resolution, mode).to(device)
        poses = torch.tensor(np.stack([cameras[n][0] for n in names]), dtype=torch.float32)[None]
        W, H = Image.open(scene / query).size
        h, w = images.shape[-2:]
        K = torch.zeros(1, len(names), 3, 3)
        K[..., 0, 0] = torch.tensor([cameras[n][1] for n in names]) * w / W
        K[..., 1, 1] = torch.tensor([cameras[n][1] for n in names]) * h / H
        known = torch.arange(len(names))[None] < topk
        c = build_conditioning(poses, K, (h, w), known, torch.full_like(known, cond == "poses+focals"), torch.tensor([True]))
        E = c.to_input_frame(model.predict(images, c, solver=solver)["extrinsics"].cpu(), poses)[0, -1].double().numpy()
        c2w_R, c2w_t = E[:, :3].T, -E[:, :3].T @ E[:, 3]
        gt = np.linalg.inv(cameras[query][0])
        t_err.append(float(np.linalg.norm(c2w_t - gt[:3, 3])))
        r_err.append(rotation_error(c2w_R, gt[:3, :3]))
    return np.array(t_err), np.array(r_err)


def visloc_cambridge(
    model,
    root: str = "data/cambridge",
    cond: Cond = "poses+focals",
    topk: int = 10,
    resolution: int = 256,
    mode: ImageMode = "max_size",
    solver: Solver = "averaging",
    scenes: tuple[str, ...] = SCENES,
) -> dict:
    """``root`` holds the scenes of the official release: ``<Scene>/{dataset_train.txt, dataset_test.txt,
    reconstruction.nvm, seq*/frame*.png}``."""
    per_scene = {}
    for name in scenes:
        t, r = localize_scene(model, Path(root) / name, cond, topk, resolution, mode, solver)
        per_scene[name] = {"t_m": float(np.median(t)), "r_deg": float(np.median(r)), "acc": float(np.mean((t < 0.5) & (r < 5)))}
        print(name, per_scene[name])
    return {k: float(np.mean([s[k] for s in per_scene.values()])) for k in ("t_m", "r_deg", "acc")} | {"per_scene": per_scene}
