"""Keypoints, image pairs and verified matches, on the GPU: LoMa keypoints and matches (``pip install lomatch``),
pairs from VGGT-μ's cameras, MegaLoc retrieval or all pairs, and RANSAC verification of every pair."""

from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import torch
import torch.nn.functional as F
from PIL import Image

from ..io import to_tensor
from .refinement import RANSAC_ERROR, verify

PairMode = Literal["model", "retrieval", "exhaustive"]


def _load(path, long_side: int) -> tuple[Image.Image, tuple[int, int]]:
    """The image with the long side ``long_side`` and both sides multiples of 8, and its original (width, height).
    JPEGs are decoded at a reduced size when they are much larger."""
    with Image.open(path) as image:
        size = image.size
        scale = long_side / max(size)
        w, h = int(size[0] * scale) // 8 * 8, int(size[1] * scale) // 8 * 8
        image.draft("RGB", (w, h))
        return image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), size


class Features:
    """LoMa keypoints of every image: ``keypoints`` (N, K, 2) normalized, ``descriptors`` (N, K, D), ``xy``
    (N, K, 2) in pixels of the original images, ``colors`` (N, K, 3) uint8, ``sizes`` (N, 2) width and height,
    and the decoded ``images`` (PIL, long side ``long_side``), which every later step reuses."""

    @torch.no_grad()
    def __init__(self, matcher, paths: list, num_keypoints: int = 4096, long_side: int = 1024, batch: int = 8, workers: int = 8):
        from loma.loma import amp_dtype, to_pixel_coords

        device = next(matcher.parameters()).device
        keypoints, descriptors, colors, sizes, self.images = [], [], [], [], []

        def extract(images):  # as LoMa's detect_and_describe from a path: detect at long_side, describe at 784 x 784
            x = torch.stack([to_tensor(im) for im in images]).to(device)
            kpts = matcher.detect(x, num_keypoints)["keypoints"]
            square = F.interpolate(x, (784, 784), mode="bilinear", antialias=True)
            descriptors.extend(matcher._descriptor.describe_keypoints(square, kpts)["descriptions"].to(amp_dtype))
            keypoints.extend(kpts)
            rgb = F.grid_sample(x, kpts[:, None].float(), align_corners=False)[:, :, 0].mT
            colors.extend((rgb * 255).round().to(torch.uint8))

        with ThreadPoolExecutor(workers) as pool:
            pending = []
            for image, size in pool.map(lambda p: _load(p, long_side), paths):  # batches of images of one size
                if pending and (image.size != pending[0].size or len(pending) == batch):
                    extract(pending)
                    pending = []
                pending.append(image)
                self.images.append(image)
                sizes.append(size)
            extract(pending)
        self.keypoints, self.descriptors, self.colors = torch.stack(keypoints), torch.stack(descriptors), torch.stack(colors)
        self.sizes = torch.tensor(sizes, device=device)
        self.xy = torch.stack([to_pixel_coords(k, h, w).float() for k, (w, h) in zip(self.keypoints, sizes)])

    @property
    def unit(self) -> torch.Tensor:
        """Pixel scale of each image relative to a 1600 px long side, for the pixel thresholds."""
        from .refinement import REFERENCE_SIZE

        return self.sizes.max(1).values.double() / REFERENCE_SIZE


def pose_scores(centers: torch.Tensor, axes: torch.Tensor, degrees_per_unit: float = 10.0) -> torch.Tensor:
    """Pair scores (N, N) from predicted cameras: close centres, in units of the median distance between
    nearest cameras, viewing in similar directions (``axes`` (N, 3), ``degrees_per_unit`` degrees count as one
    unit)."""
    dist = torch.cdist(centers, centers)
    scale = dist.topk(2, largest=False).values[:, 1].median().clamp_min(1e-9)
    angle = torch.rad2deg(torch.arccos((axes @ axes.T).clamp(-1, 1)))
    return -(dist / scale) - angle / degrees_per_unit


@torch.no_grad()
def retrieval_scores(images: list[Image.Image], device, long_side: int = 448) -> torch.Tensor:
    """Cosine similarities (N, N) of MegaLoc descriptors (torch.hub ``gmberton/MegaLoc``)."""
    model = torch.hub.load("gmberton/MegaLoc", "get_trained_model").to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    small = lambda im: to_tensor(im.resize((round(im.width * long_side / max(im.size)), round(im.height * long_side / max(im.size))), Image.Resampling.BILINEAR))
    desc = torch.cat([model(((small(im).to(device) - mean) / std)[None]) for im in images])
    desc = F.normalize(desc, dim=-1)
    return desc @ desc.T


def select_pairs(scores: torch.Tensor | None, num_images: int, num_pairs: int, device=None) -> torch.Tensor:
    """Pairs (E, 2), i < j: every image with its ``num_pairs`` highest-scoring others, or all pairs without
    ``scores``."""
    if scores is None or num_pairs >= num_images - 1:
        return torch.combinations(torch.arange(num_images, device=device))
    scores = scores.float().clone().fill_diagonal_(-torch.inf)
    nn = scores.topk(num_pairs, dim=1).indices
    pairs = torch.stack([torch.arange(num_images, device=nn.device).repeat_interleave(num_pairs), nn.flatten()], 1)
    return torch.unique(pairs.sort(1).values, dim=0)


@torch.no_grad()
def match_pairs(matcher, feats: Features, pairs: torch.Tensor, batch: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Verified matches as keypoint ids (image * K + keypoint) of both images, from LoMa and RANSAC."""
    from loma.loma import filter_matches

    K = feats.keypoints.shape[1]
    unit = feats.unit.float()
    nodes1, nodes2 = [], []
    for chunk in pairs.split(batch):
        i, j = chunk.T
        scores = matcher(feats.keypoints[i], feats.keypoints[j], feats.descriptors[i], feats.descriptors[j])["scores"]
        m = filter_matches(scores.float(), matcher.cfg.filter_threshold)[0]  # (B, K), -1 unmatched
        order = torch.argsort((m < 0).byte(), dim=1, stable=True)[:, : int((m >= 0).sum(1).max())]
        m = m.gather(1, order)
        valid = m >= 0
        x1 = feats.xy[i].gather(1, order[..., None].expand(-1, -1, 2))
        x2 = feats.xy[j].gather(1, m.clamp_min(0)[..., None].expand(-1, -1, 2))
        inliers = verify(x1, x2, valid, RANSAC_ERROR * torch.maximum(unit[i], unit[j]))
        b, k = inliers.nonzero(as_tuple=True)
        nodes1.append(i[b] * K + order[b, k])
        nodes2.append(j[b] * K + m[b, k])
    return torch.cat(nodes1), torch.cat(nodes2)
