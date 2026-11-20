"""MegaDepth sequences for training.

A sequence is grown by a random walk over the covisibility graph of a scene. Every batch has one
sequence length N and one image size, and about ``frames_per_gpu`` images in total. Some sequences
mix frames of several scenes, so the model learns which frames belong together.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

# MegaDepth scenes left out: the test scenes of LoFTR, those it could not preprocess, and the IMC 2021 scenes.
EXCLUDED = {
    "0015", "0022",
    "0121", "0133", "0168", "0178", "0229", "0349", "0412", "0430", "0443", "1001", "5014", "5015", "5016",
    "0008", "0019", "0021", "0024", "0025", "0032", "0063", "1589",
}


@dataclass
class Batch:
    images: torch.Tensor  # (B, N, 3, H, W)
    poses: torch.Tensor  # (B, N, 4, 4) camera-from-world
    K: torch.Tensor  # (B, N, 3, 3)
    group: torch.Tensor  # (B, N) the scene of every frame
    metric: torch.Tensor  # (B,) the poses are in metres (never for MegaDepth)

    def to(self, device) -> "Batch":
        return Batch(*(t.to(device, non_blocking=True) for t in vars(self).values()))

    @staticmethod
    def collate(items: list["Batch"]) -> "Batch":
        return Batch(*(torch.stack(ts) for ts in zip(*(vars(i).values() for i in items))))


@dataclass(frozen=True)
class DataConfig:
    root: str = "data/megadepth"
    seq_len: tuple[int, int] = (2, 24)
    frames_per_gpu: int = 96
    resolution: int = 256  # long side
    aspects: tuple[float, float] = (0.33, 1.33)  # height / width
    mix_prob: float = 0.3
    mix_scenes: tuple[int, int] = (2, 3)
    alpha: float = 0.75  # scenes are drawn with probability ~ (number of pairs) ** (1 - alpha)
    num_workers: int = 8


class Scene:
    def __init__(self, info: dict, min_overlap: float, max_pairs: int = 100_000) -> None:
        self.images, self.K, self.poses = info["image_paths"], info["intrinsics"], info["poses"]
        pairs = info["pairs"][(info["overlaps"] > min_overlap) & (info["overlaps"] < 1.0)]
        if len(pairs) > max_pairs:
            pairs = pairs[np.random.choice(len(pairs), max_pairs, replace=False)]
        self.num_pairs = len(pairs)
        # The covisibility graph as compact arrays (CSR): Python lists would be copied into every data worker.
        n = int(pairs.max()) + 1 if len(pairs) else 1
        both = np.concatenate([pairs, pairs[:, ::-1]]).astype(np.int64)
        keys = np.unique(both[:, 0] * n + both[:, 1])
        self.indices = (keys % n).astype(np.int32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(keys // n, minlength=n))])
        self.nodes = np.flatnonzero(np.diff(self.indptr)).astype(np.int32)

    def neighbours(self, i: int) -> list[int]:
        return self.indices[self.indptr[i] : self.indptr[i + 1]].tolist()

    def walk(self, n: int, rng: np.random.Generator) -> list[int]:
        seq = [int(rng.choice(self.nodes))]
        frontier = set(self.neighbours(seq[0]))
        while len(seq) < n and frontier:
            nxt = int(rng.choice(sorted(frontier)))
            seq.append(nxt)
            frontier.discard(nxt)
            frontier.update(c for c in self.neighbours(nxt) if c not in seq)
        if len(seq) < n:  # the component is too small: fill with random frames of the scene
            rest = [x for x in self.nodes.tolist() if x not in seq]
            rng.shuffle(rest)
            seq += rest[: n - len(seq)]
        return seq


def resize_crop(image: Image.Image, K: np.ndarray, hw: tuple[int, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Aspect-preserving resize to cover ``hw`` with a random margin, then a crop around the principal point (VGGT)."""
    th, tw = hw
    image = np.asarray(image.convert("RGB"))
    H, W = image.shape[:2]
    margin = 4.0 + float(rng.triangular(0.0, 0.0, 0.3)) * max(th, tw)
    scale = max((th + margin) / H, (tw + margin) / W)
    h, w = int(H * scale), int(W * scale)
    image = np.asarray(Image.fromarray(image).resize((w, h), Image.LANCZOS if scale < 1 else Image.BICUBIC))
    K = K.copy()
    K[:2, 2] += 0.5
    K[:2] *= max(h / H, w / W)
    K[:2, 2] -= 0.5
    r = max(0, math.floor(K[1, 2]) - math.floor(min(th / 2, K[1, 2])))
    c = max(0, math.floor(K[0, 2]) - math.floor(min(tw / 2, K[0, 2])))
    image = image[r : r + th, c : c + tw]
    K[1, 2] -= r
    K[0, 2] -= c
    image = np.pad(image, ((0, th - image.shape[0]), (0, tw - image.shape[1]), (0, 0)))
    return np.ascontiguousarray(image), K


class MegaDepthSequences(torch.utils.data.Dataset):
    def __init__(self, cfg: DataConfig, length: int = 10_000) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.length = length
        self.scenes = []
        for path in sorted((self.root / "prep_scene_info").glob("*.npy")):
            if path.stem in EXCLUDED:
                continue
            info = np.load(path, allow_pickle=True).item()
            self.scenes += [Scene(info, 0.01), Scene(info, 0.35)]
        weights = torch.tensor([s.num_pairs ** (1 - cfg.alpha) for s in self.scenes], dtype=torch.float)
        self.cum_weights = weights.cumsum(0) / weights.sum()
        self.augment = T.Compose([
            T.RandomApply([T.ColorJitter(0.5, 0.5, 0.5, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.1),
        ])

    def __len__(self) -> int:
        return self.length

    def sequence(self, idx: int, n: int, hw: tuple[int, int], rng: np.random.Generator) -> Batch:
        scene = self.scenes[int(torch.searchsorted(self.cum_weights, (idx + 0.5) / len(self)))]
        if len(scene.nodes) < n:
            return self.sequence(int(rng.integers(len(self))), n, hw, rng)
        frames = scene.walk(n, rng)
        images, Ks = [], []
        for i in frames:
            image, K = resize_crop(Image.open(self.root / scene.images[i]), scene.K[i].reshape(3, 3), hw, rng)
            images.append(self.augment(torch.from_numpy(image).permute(2, 0, 1).float() / 255))
            Ks.append(torch.from_numpy(K).float())
        poses = torch.tensor(np.stack([scene.poses[i] for i in frames])).float()
        return Batch(torch.stack(images), poses, torch.stack(Ks), torch.zeros(n, dtype=torch.long), torch.tensor(False))

    def __getitem__(self, index: tuple[int, int, int, int]) -> Batch:
        idx, n, h, w = index
        rng = np.random.default_rng()
        if n < 4 or rng.random() >= self.cfg.mix_prob:
            return self.sequence(idx, n, (h, w), rng)
        k = min(int(rng.integers(self.cfg.mix_scenes[0], self.cfg.mix_scenes[1] + 1)), n // 2)
        sizes = 2 + np.bincount(rng.integers(k, size=n - 2 * k), minlength=k)
        parts = [self.sequence(int(rng.integers(len(self))), int(s), (h, w), rng) for s in sizes]
        order = torch.as_tensor(rng.permutation(n))
        cat = lambda key: torch.cat([getattr(p, key) for p in parts])[order]
        group = torch.cat([torch.full((len(p.images),), g) for g, p in enumerate(parts)])[order]
        return Batch(cat("images"), cat("poses"), cat("K"), group, torch.tensor(False))


class BatchSampler(torch.utils.data.Sampler):
    """Batches of (index, N, H, W) with one N and one image size per batch, the same on every rank."""

    def __init__(self, cfg: DataConfig, length: int, rank: int, world_size: int, seed: int = 0) -> None:
        self.cfg, self.length, self.rank, self.world_size, self.seed = cfg, length, rank, world_size, seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = iter(torch.randperm(self.length, generator=g)[self.rank :: self.world_size].tolist())
        rng = random.Random(self.seed + self.epoch)
        while True:
            n = rng.choice(range(self.cfg.seq_len[0], self.cfg.seq_len[1] + 1))
            aspect = rng.uniform(*self.cfg.aspects)
            r = self.cfg.resolution
            short = max(16, round(r * min(aspect, 1 / aspect) / 16) * 16)
            h, w = (short, r) if aspect <= 1 else (r, short)
            batch = [(i, n, h, w) for _, i in zip(range(max(1, self.cfg.frames_per_gpu // n)), indices)]
            if not batch:
                return
            yield batch


def loader(cfg: DataConfig, rank: int, world_size: int, seed: int) -> tuple[torch.utils.data.DataLoader, BatchSampler]:
    dataset = MegaDepthSequences(cfg)
    sampler = BatchSampler(cfg, len(dataset), rank, world_size, seed)
    return torch.utils.data.DataLoader(
        dataset, batch_sampler=sampler, num_workers=cfg.num_workers, collate_fn=Batch.collate, pin_memory=True
    ), sampler
