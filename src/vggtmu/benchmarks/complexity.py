"""Runtime and peak GPU memory of a forward pass with pose solving, on square images, against the
number of frames: the median over ``iters`` runs after ``warmup`` runs."""

import statistics
import time

import torch

from ..solver import Solver


@torch.inference_mode()
def complexity(
    model,
    frames: tuple[int, ...] = (1, 10, 25, 50, 100, 200, 300, 400, 500, 1000),
    resolution: int = 256,
    solver: Solver = "chaining",
    warmup: int = 2,
    iters: int = 5,
) -> dict[int, dict[str, float]]:
    results = {}
    for n in frames:
        images = torch.rand(1, n, 3, resolution, resolution, device="cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(warmup):
                model.predict(images, solver=solver)
            times = []
            for _ in range(iters):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model.predict(images, solver=solver)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        except torch.cuda.OutOfMemoryError:
            results[n] = {"oom": True}
            print(f"{n:5d} frames: out of memory")
            continue
        results[n] = {"seconds": statistics.median(times), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        print(f"{n:5d} frames: {results[n]['seconds']:.3f} s, {results[n]['peak_gib']:.2f} GiB")
    return results
