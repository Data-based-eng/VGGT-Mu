import torch

from vggtmu import VGGTMu, build_conditioning


def test_predict() -> None:
    torch.manual_seed(0)
    model = VGGTMu().eval()
    images = torch.rand(5, 3, 64, 96)
    for solver in ("chaining", "averaging"):
        out = model.predict(images, solver=solver)
        assert out["extrinsics"].shape == (1, 5, 3, 4)
        assert out["intrinsics"].shape == (1, 5, 3, 3)
        assert torch.allclose(out["extrinsics"][0, 0], torch.eye(4)[:3], atol=1e-5)


def test_conditioning() -> None:
    """Chaining reproduces the given poses exactly (pose averaging fits them jointly with the other edges)."""
    torch.manual_seed(0)
    model = VGGTMu().eval()
    poses = torch.eye(4).repeat(1, 5, 1, 1)
    poses[0, :, 0, 3] = torch.arange(5.0)
    K = torch.tensor([[50.0, 0, 48], [0, 50.0, 32], [0, 0, 1]]).repeat(1, 5, 1, 1)
    known = torch.tensor([[True, True, True, False, False]])
    cond = build_conditioning(poses, K, (64, 96), known, torch.ones_like(known))
    out = model.predict(torch.rand(5, 3, 64, 96), cond, solver="chaining")
    world = cond.to_input_frame(out["extrinsics"], poses)
    assert torch.allclose(world[0, :3], poses[0, :3, :3], atol=1e-4)


if __name__ == "__main__":
    test_predict()
    test_conditioning()
