import math

import numpy as np
import torch
from PIL import Image

from vggtmu.io import input_transform, load_images
from vggtmu.reconstruction.refinement import Cameras, Matches, _so3_exp, refine, verify


def synthetic_scene(num_images: int = 12, num_points: int = 2000, seed: int = 0):
    """Cameras on a circle around a point cloud, all points seen by all cameras (1600 x 1200 px)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(num_points, 3, generator=g, dtype=torch.float64)
    angle = torch.linspace(0, math.pi / 2, num_images, dtype=torch.float64)
    C = torch.stack([6 * torch.sin(angle), torch.zeros_like(angle), -6 * torch.cos(angle)], 1)
    z = torch.nn.functional.normalize(-C, dim=-1)
    x = torch.nn.functional.normalize(torch.cross(torch.tensor([0.0, 1, 0], dtype=torch.float64).expand_as(z), z, dim=-1), dim=-1)
    R = torch.stack([x, torch.cross(z, x, dim=-1), z], 1)
    t = -(R @ C[..., None])[..., 0]
    calib = torch.tensor([[1200.0, 800, 600]], dtype=torch.float64).repeat(num_images, 1)
    p = torch.einsum("nij,pj->npi", R, X) + t[:, None]
    xy = 1200 * p[..., :2] / p[..., 2:] + torch.tensor([800.0, 600], dtype=torch.float64)
    return Cameras(R, t, calib, torch.arange(num_images)), X, xy, g


def test_verify() -> None:
    _, _, xy, g = synthetic_scene()
    x1, x2 = xy[0].float()[None], xy[3].float()[None]
    outlier = torch.rand(x2.shape[1], generator=g) < 0.3
    x2[0, outlier] = torch.rand(int(outlier.sum()), 2, generator=g) * 1600
    inliers = verify(x1, x2, torch.ones_like(x1[..., 0], dtype=torch.bool), torch.tensor([4.0]))[0]
    assert (inliers == ~outlier).float().mean() > 0.97


def test_verify_chunks() -> None:
    """Chunked ``verify`` returns exactly the unchunked inliers, also in the edge cases: the RANSAC samples
    are drawn in one call and sliced per chunk, so no chunk size (or device generator) can change them."""
    _, _, xy, g = synthetic_scene()
    pairs = []
    for k in range(13):  # 13 pairs: not divisible by the chunk sizes below
        x1, x2 = xy[k % 12].float(), xy[(k + 3) % 12].float().clone()
        outlier = torch.rand(x2.shape[0], generator=g) < 0.3
        x2[outlier] = torch.rand(int(outlier.sum()), 2, generator=g) * 1600
        pairs.append((x1, x2))
    x1 = torch.stack([pair[0] for pair in pairs])
    x2 = torch.stack([pair[1] for pair in pairs])
    valid = torch.ones_like(x1[..., 0], dtype=torch.bool)
    threshold = torch.full((len(pairs),), 4.0)
    whole = verify(x1, x2, valid, threshold, chunk=len(pairs))
    for chunk in (1, 3, 8, 100):
        assert torch.equal(verify(x1, x2, valid, threshold, chunk=chunk), whole), chunk
    assert torch.equal(verify(x1[:1], x2[:1], valid[:1], threshold[:1]), whole[:1])
    empty = verify(x1[:0], x2[:0], valid[:0], threshold[:0])
    assert empty.shape == valid[:0].shape and empty.dtype == torch.bool and not empty.any()
    assert not verify(x1[:, :0], x2[:, :0], valid[:, :0], threshold).any()
    for bad in (0, -1):
        try:
            verify(x1, x2, valid, threshold, chunk=bad)
            raise AssertionError(f"chunk={bad} did not raise")
        except ValueError:
            pass
    for bad in (None, 2.5, "8", True):
        try:
            verify(x1, x2, valid, threshold, chunk=bad)
            raise AssertionError(f"chunk={bad!r} did not raise")
        except TypeError:
            pass


def test_refine() -> None:
    """Perturbed cameras (2 degrees, 5 % translation and focal) are refined to the truth."""
    cams, _, xy, g = synthetic_scene()
    N, P = xy.shape[:2]
    noisy_xy = xy + 0.5 * torch.randn(xy.shape, generator=g, dtype=torch.float64)
    i, j = torch.triu_indices(N, N, 1)
    p = torch.arange(P)
    matches = Matches((i[:, None] * P + p).flatten(), (j[:, None] * P + p).flatten(), noisy_xy, torch.ones(N, dtype=torch.float64))
    noise = torch.randn(N, 3, generator=g, dtype=torch.float64)
    R0 = _so3_exp(torch.deg2rad(torch.tensor(2.0)) * torch.nn.functional.normalize(noise, dim=-1)) @ cams.R
    R0[0] = cams.R[0]
    t0 = cams.t + 0.3 * torch.randn(N, 3, generator=g, dtype=torch.float64)
    t0[0] = cams.t[0]
    calib0 = cams.calib * torch.tensor([1.05, 1, 1], dtype=torch.float64)
    out, _, obs = refine(Cameras(R0, t0, calib0, cams.group), matches, rounds=3)
    rot_err = torch.rad2deg(torch.arccos(((out.R.mT @ cams.R).diagonal(dim1=-2, dim2=-1).sum(-1) - 1).div(2).clamp(-1, 1)))
    assert rot_err.max() < 0.05, rot_err
    assert (out.calib[:, 0] / 1200 - 1).abs().max() < 0.01, out.calib[:, 0]
    assert len(obs.point) > 0.95 * N * P


def test_refine_distortion() -> None:
    """A scene observed through a SIMPLE_RADIAL lens (k = 0.05) by one shared camera: from a pinhole camera
    with k = 0, refinement with "radial" recovers the poses, the focal length, the principal point and the
    coefficient. The camera path leaves the plane of ``synthetic_scene``: on a coplanar arc a free principal
    point trades against rotation (the "all" mode drifts there too), so it could not be checked."""
    g = torch.Generator().manual_seed(0)
    N, P = 12, 2000
    X = torch.randn(P, 3, generator=g, dtype=torch.float64)
    angle = torch.linspace(0, math.pi / 2, N, dtype=torch.float64)
    C = torch.stack([6 * torch.sin(angle), 1.5 * torch.sin(2 * angle), -6 * torch.cos(angle)], 1)
    z = torch.nn.functional.normalize(-C, dim=-1)
    x = torch.nn.functional.normalize(torch.cross(torch.tensor([0.0, 1, 0], dtype=torch.float64).expand_as(z), z, dim=-1), dim=-1)
    R = torch.stack([x, torch.cross(z, x, dim=-1), z], 1)
    t = -(R @ C[..., None])[..., 0]
    p = torch.einsum("nij,pj->npi", R, X) + t[:, None]
    norm = p[..., :2] / p[..., 2:]
    xy = 1200 * norm * (1 + 0.05 * norm.square().sum(-1, keepdim=True)) + torch.tensor([800.0, 600], dtype=torch.float64)
    noisy_xy = xy + 0.5 * torch.randn(xy.shape, generator=g, dtype=torch.float64)
    i, j = torch.triu_indices(N, N, 1)
    points = torch.arange(P)
    matches = Matches((i[:, None] * P + points).flatten(), (j[:, None] * P + points).flatten(), noisy_xy,
                      torch.ones(N, dtype=torch.float64))
    noise = torch.randn(N, 3, generator=g, dtype=torch.float64)
    R0 = _so3_exp(torch.deg2rad(torch.tensor(2.0)) * torch.nn.functional.normalize(noise, dim=-1)) @ R
    R0[0] = R[0]
    t0 = t + 0.3 * torch.randn(N, 3, generator=g, dtype=torch.float64)
    t0[0] = t[0]
    calib0 = torch.tensor([[1200.0 * 1.05, 800, 600, 0.0]], dtype=torch.float64)
    out, _, obs = refine(Cameras(R0, t0, calib0, torch.zeros(N, dtype=torch.long)), matches, "radial", rounds=3)
    rot_err = torch.rad2deg(torch.arccos(((out.R.mT @ R).diagonal(dim1=-2, dim2=-1).sum(-1) - 1).div(2).clamp(-1, 1)))
    assert rot_err.max() < 0.25, rot_err
    assert (out.calib[0, 0] / 1200 - 1).abs() < 0.01, out.calib
    assert (out.calib[0, 1:3] - torch.tensor([800.0, 600], dtype=torch.float64)).abs().max() < 5, out.calib
    assert (out.calib[0, 3] - 0.05).abs() < 0.005, out.calib
    assert len(obs.point) > 0.95 * N * P


def test_input_transform() -> None:
    """``input_transform`` maps a pixel of the original image to the same content in ``load_images``' input,
    through the aspect crop, the resize and the padding onto the canvas of a differently sized image."""
    wide = Image.new("RGB", (3000, 1000), "black")
    wide.paste((255, 0, 0), (1980, 280, 2020, 320))  # red square centred at (2000, 300)
    tall = Image.new("RGB", (800, 1200), "black")
    inputs = load_images([wide, tall])
    u, v, _ = input_transform(wide.size, inputs.shape[-2:]) @ np.array([2000.0, 300.0, 1.0])
    red = (inputs[0, 0] > 0.5) & (inputs[0, 1] < 0.5)
    y, x = red.nonzero(as_tuple=True)
    assert abs(x.float().mean() + 0.5 - u) < 1 and abs(y.float().mean() + 0.5 - v) < 1, (x.float().mean(), y.float().mean(), u, v)


if __name__ == "__main__":
    test_verify()
    test_verify_chunks()
    test_refine()
    test_refine_distortion()
    test_input_transform()
