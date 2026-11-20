"""Multi-view relative pose on RealEstate10K: 10 random frames of each test sequence in one forward pass,
scored by the AUC of max(rotation error, translation-direction error) over all frame pairs, averaged over
the sequences (the protocol of VGGT and pi3)."""

import gzip
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..io import ImageMode, load_images
from ..solver import Solver
from .metrics import auc, relative_pose_errors

THRESHOLDS = (30, 15, 5, 3)
ANNOTATIONS_URL = "https://github.com/davnords/storage/releases/download/vggtmu-v1.0/re10k_test.jgz"


def relpose_re10k(
    model,
    root: str = "data/re10k_test",
    num_frames: int = 10,
    resolution: int = 256,
    mode: ImageMode = "max_size",
    solver: Solver = "averaging",
    seed: int = 0,
) -> dict[str, float]:
    """``root`` holds the frames of the test sequences as ``<sequence>/images/0000.png, 0001.png, ...``; the
    annotations (sequence -> frames with ``filepath``, ``extri`` (3, 4) camera-from-world and ``intri``) are downloaded."""
    rng = np.random.RandomState(seed)
    device = next(model.parameters()).device
    annotations = Path(torch.hub.get_dir()) / "vggtmu" / "re10k_test.jgz"
    if not annotations.exists():
        annotations.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(ANNOTATIONS_URL, str(annotations))
    with gzip.open(annotations) as f:
        sequences = [seq for seqs in json.load(f).values() for seq in seqs if len(seq) >= num_frames]
    aucs = []
    for seq in tqdm(sequences, desc="RE10K"):
        frames = [seq[i] for i in rng.choice(len(seq), num_frames, replace=False)]
        images = load_images([Path(root) / f["filepath"] for f in frames], resolution, mode).to(device)
        pred = model.predict(images, solver=solver)["extrinsics"][0].cpu().numpy()
        r, t = relative_pose_errors(pred, np.array([f["extri"] for f in frames]))
        aucs.append([auc(np.maximum(r, t), k) for k in THRESHOLDS])
    return {f"AUC@{k}": float(v) for k, v in zip(THRESHOLDS, np.mean(aucs, axis=0))}
