"""Train VGGT-mu on MegaDepth, distilling VGGT-Omega.

    torchrun --nproc-per-node 4 train.py --name megadepth --dinov3 <dinov3_vitb16.pth> --teacher <vggt_omega_1b_256_text.pt>
"""

import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import tyro
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from vggtmu import VGGTMu
from vggtmu.dinov3 import DINOv3
from vggtmu.train.data import DataConfig, loader
from vggtmu.train.loss import LossConfig, loss
from vggtmu.train.teacher import Teacher


@dataclass(frozen=True)
class Config:
    name: str
    dinov3: str  # dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
    teacher: str  # vggt_omega_1b_256_text.pt
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    lr: float = 2e-4
    num_steps: int = 1_000_000
    epoch_steps: int = 1000
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    ckpt_every: int = 2000
    log_every: int = 100
    seed: int = 1337
    out_dir: str = "runs"


def sample_steps(step: int, lo: int, hi: int) -> int:
    """Loop steps for a training step: lo + Beta(2, 1) * (hi - lo), the same on every rank."""
    e = torch.empty(3).exponential_(generator=torch.Generator().manual_seed(0x5EED + step))
    return lo + min(round((e[:2].sum() / e.sum()).item() * (hi - lo)), hi - lo)


def main(cfg: Config) -> None:
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True

    model = VGGTMu(encoder=DINOv3.from_checkpoint(cfg.dinov3))
    model.feature_projectors = nn.ModuleList(nn.Linear(2 * model.cfg.dim, 2 * model.cfg.teacher_dim) for _ in range(model.cfg.num_feature_layers))
    model = model.to(device)
    ddp = nn.parallel.DistributedDataParallel(model) if distributed else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_steps)
    scaler = torch.amp.GradScaler(init_scale=65536, growth_interval=2000, backoff_factor=1 - 1e-8, growth_factor=1 + 1e-8)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)
    teacher = Teacher(cfg.teacher, device)

    run = Path(cfg.out_dir) / cfg.name
    step = 0
    if (run / "last.pt").exists():
        state = torch.load(run / "last.pt", map_location="cpu")
        for obj, key in ((model, "model"), (ema, "ema"), (optimizer, "optimizer"), (scheduler, "scheduler"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        step = state["step"]
        print(f"Resumed {run} at step {step}")
    elif rank == 0:
        run.mkdir(parents=True, exist_ok=True)

    data, sampler = loader(cfg.data, rank, world, cfg.seed)
    while step < cfg.num_steps:
        sampler.set_epoch(step // cfg.epoch_steps)
        for _, batch in zip(range(cfg.epoch_steps - step % cfg.epoch_steps), data):
            start = time.perf_counter()
            model.train()
            total, terms = loss(ddp, teacher, batch.to(device), sample_steps(step, *model.cfg.train_steps), cfg.loss)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            ema.update_parameters(model)
            step += 1
            if rank == 0 and step % cfg.log_every == 0:
                stats = " ".join(f"{k} {v:.4f}" for k, v in terms.items())
                print(f"step {step} loss {total.item():.4f} {stats} grad {grad_norm:.2f} {time.perf_counter() - start:.2f} s", flush=True)
            if rank == 0 and (step % cfg.ckpt_every == 0 or step == cfg.num_steps):
                state = dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), step=step, cfg=asdict(cfg))
                torch.save(state, run / "last.tmp")
                (run / "last.tmp").replace(run / "last.pt")
                weights = {k.removeprefix("module."): v for k, v in ema.state_dict().items() if k.startswith("module.") and "feature_projectors" not in k}
                torch.save(weights, run / "vggtmu.pt")
            if step >= cfg.num_steps:
                break
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(tyro.cli(Config))
