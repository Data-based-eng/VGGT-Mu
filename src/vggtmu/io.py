from contextlib import nullcontext
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ImageMode = Literal["max_size", "balanced"]


def to_tensor(image: Image.Image) -> torch.Tensor:
    """(3, H, W) in [0, 1] from an RGB image, as ``torchvision.transforms.functional.to_tensor``."""
    return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).contiguous().float().div(255)


def target_size(width: int, height: int, resolution: int = 256, mode: ImageMode = "max_size") -> tuple[int, int]:
    """(height, width), multiples of 16: the longer side at ``resolution`` (``max_size``) or about
    ``(resolution / 16) ** 2`` patches (``balanced``)."""
    aspect = height / max(width, 1)
    if mode == "balanced":
        tokens = (resolution // 16) ** 2
        w = max(1, int(np.round(np.sqrt(tokens / aspect))))
        h = max(1, int(np.round(tokens / np.sqrt(tokens / aspect))))
        return 16 * h, 16 * w
    short = max(16, int(np.round(resolution * min(aspect, 1 / aspect) / 16)) * 16)
    return (resolution, short) if aspect >= 1 else (short, resolution)


def crop_box(width: int, height: int, lo: float = 0.5, hi: float = 2.0) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the center crop to aspect ratios (height / width) in [lo, hi]."""
    if height / width < lo:
        cw = min(width, max(1, round(height / lo)))
        return (width - cw) // 2, 0, (width - cw) // 2 + cw, height
    if height / width > hi:
        ch = min(height, max(1, round(width * hi)))
        return 0, (height - ch) // 2, width, (height - ch) // 2 + ch
    return 0, 0, width, height


def crop_aspect(image: Image.Image, lo: float = 0.5, hi: float = 2.0) -> Image.Image:
    box = crop_box(*image.size, lo, hi)
    return image if box == (0, 0, *image.size) else image.crop(box)


def input_transform(size: tuple[int, int], input_hw: tuple[int, int], resolution: int = 256, mode: ImageMode = "max_size") -> np.ndarray:
    """(3, 3) map from the pixels of an original image of ``size`` (width, height) to those of its ``load_images``
    input of ``input_hw``: the aspect crop, resize and padding."""
    left, top, right, bottom = crop_box(*size)
    h, w = target_size(right - left, bottom - top, resolution, mode)
    sx, sy = w / (right - left), h / (bottom - top)
    pad_x, pad_y = (input_hw[1] - w) // 2, (input_hw[0] - h) // 2
    return np.array([[sx, 0, pad_x - sx * left], [0, sy, pad_y - sy * top], [0, 0, 1]])


def load_images(paths: list, resolution: int = 256, mode: ImageMode = "max_size") -> torch.Tensor:
    """(N, 3, H, W) in [0, 1] from image files or PIL images. Aspect ratios are center-cropped to [1:2, 2:1];
    images of different sizes are centered on a white canvas of the largest one."""
    images = []
    for path in paths:
        with nullcontext(path) if isinstance(path, Image.Image) else Image.open(path) as image:
            if image.mode == "RGBA":
                image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image)
            image = crop_aspect(image.convert("RGB"))
        h, w = target_size(*image.size, resolution, mode)
        images.append(to_tensor(image.resize((w, h), Image.Resampling.BICUBIC)))
    H, W = max(i.shape[1] for i in images), max(i.shape[2] for i in images)
    pad = lambda i, dh, dw: F.pad(i, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=1.0)
    return torch.stack([pad(i, H - i.shape[1], W - i.shape[2]) for i in images])
