"""Training on TPUs with PyTorch/XLA, one process per chip.

    python -m voicemodel.train_xla --config configs/gpu_small.yaml --manifest data/stage1/manifest.jsonl --out runs/tpu

Same model, losses and checkpoint (``<out>/last.pt``) as ``voicemodel.train``,
so a run can move between a GPU and a TPU in either direction. What differs:

* batches have a few fixed shapes (``data/buckets.py``), because XLA compiles
  a program for every new shape;
* every chip computes on its own batch and the gradients are averaged, so a
  step sees ``chips x --max-frames`` frames;
* matrix maths runs in bfloat16 (TPUs have it natively; no loss scaling).

``--init`` starts from another run's weights (and its step count, so the
learning-rate schedule continues) without its optimizer state. Off a TPU it
runs on one CPU XLA device, which is how it is tested: ``PJRT_DEVICE=CPU``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data.buckets import DEFAULT_BUCKETS, FixedShapeBatchSampler, FixedShapeDataset, collate_fixed
from .model import ModelConfig, VoiceModel
from .train import lr_at, update_ema

DEFAULTS = {"lr": 3e-4, "warmup_steps": 1000, "max_steps": 100_000, "max_frames": 6000, "grad_clip": 1.0,
            "ema_decay": 0.999, "weight_decay": 0.01, "log_every": 50, "eval_every": 1000, "save_every": 500,
            "num_workers": 2, "seed": 0}


def seed_worker(worker_id: int) -> None:
    """Each data-loader worker gets its own random stream for the text augmentation."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng.seed(info.seed)


def train(index: int, args: argparse.Namespace) -> None:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl
    import torch_xla.runtime as xr

    device = torch_xla.device()
    rank, world = xr.global_ordinal(), xr.world_size()
    master = rank == 0
    say = (lambda *a: print(*a, flush=True)) if master else (lambda *a: None)

    conf = yaml.safe_load(open(args.config))
    tc = {**DEFAULTS, **conf.get("train", {})}
    for key in ("max_steps", "max_frames", "lr", "warmup_steps", "num_workers", "log_every", "eval_every",
                "save_every"):
        if getattr(args, key) is not None:
            tc[key] = getattr(args, key)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(tc["seed"])          # the same initial weights on every chip
    cfg = ModelConfig(**conf.get("model", {}))
    model = VoiceModel(cfg)
    ema = copy.deepcopy(model).requires_grad_(False)
    step, optimizer_state = 0, None
    last = out / "last.pt"
    source = last if last.exists() else (Path(args.init) if args.init else None)
    if source:
        state = torch.load(source, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state.get("ema", state["model"]))
        step = state.get("step", 0)
        if source == last:
            optimizer_state = state.get("optimizer")
        say(f"{'resumed' if source == last else 'initialised'} from {source} at step {step}")
    model.to(device)
    ema.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=(0.9, 0.98),
                                  weight_decay=tc["weight_decay"])
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)
    torch.manual_seed(tc["seed"] + 1009 * rank + step)   # but different noise and masks on each chip
    # bfloat16 matrix maths on TPUs; the CPU backend (used for tests) rejects mixed-precision programs.
    bf16 = xm.xla_device_hw(device) == "TPU"
    say(f"device={xm.xla_device_hw(device)} chips={world} bf16={bf16} "
        f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    buckets = tuple(args.buckets) if args.buckets else DEFAULT_BUCKETS
    train_set = FixedShapeDataset(args.manifest, "train", augment=True, buckets=buckets, seed=tc["seed"] + rank)
    sampler = FixedShapeBatchSampler(train_set, tc["max_frames"], world, rank, seed=tc["seed"], start=step)
    workers = tc["num_workers"]
    loader = DataLoader(train_set, batch_sampler=sampler, collate_fn=collate_fixed, num_workers=workers,
                        worker_init_fn=seed_worker, persistent_workers=workers > 0,
                        prefetch_factor=4 if workers > 0 else None)
    kept = sum(b >= 0 for b in train_set.bucket_of)
    say(f"train={kept}/{len(train_set)} clips in buckets {buckets}, {len(sampler)} steps an epoch, "
        f"{tc['max_frames']} frames per chip per step")
    eval_loader = None
    if master:
        eval_set = FixedShapeDataset(args.manifest, "eval", augment=False, buckets=buckets)
        # Only the two middle buckets, so evaluation compiles two more programs, not one per bucket.
        middle = set(buckets[len(buckets) // 2 - 1: len(buckets) // 2 + 1])
        eval_set.bucket_of = [b if b in middle else -1 for b in eval_set.bucket_of]
        eval_loader = DataLoader(eval_set, batch_sampler=FixedShapeBatchSampler(eval_set, tc["max_frames"],
                                 shuffle=False), collate_fn=collate_fixed)

    device_loader = pl.MpDeviceLoader(loader, device)
    log = open(out / "log.jsonl", "a") if master else None
    started = time.time()
    sums: dict[str, torch.Tensor] = {}
    window_n, window_t = 0, time.time()
    model.train()
    for batch in device_loader:
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, tc["lr"], tc["warmup_steps"], tc["max_steps"])
        with torch.autocast("xla", dtype=torch.bfloat16, enabled=bf16):
            losses = model(**batch)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        xm.reduce_gradients(optimizer)       # average the gradients of all chips
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        optimizer.step()
        update_ema(ema, model, min(tc["ema_decay"], (1 + step) / (10 + step)))
        step += 1
        for k, v in losses.items():   # kept on the device; reading a value would stall the chip
            sums[k] = sums[k] + v.detach() if k in sums else v.detach().clone()
        window_n += 1

        done = step >= tc["max_steps"]
        if step % tc["log_every"] == 0:
            # Every chip must stop at the same step, so they agree on the clock here.
            late = float(args.max_hours is not None and (time.time() - started) / 3600 >= args.max_hours)
            done = done or xm.all_reduce(xm.REDUCE_MAX, torch.tensor([late], device=device)).item() > 0
            record = {"step": step, **{k: round(float(v) / window_n, 4) for k, v in sums.items()},
                      "lr": round(optimizer.param_groups[0]["lr"], 6),
                      "sec_per_step": round((time.time() - window_t) / window_n, 3),
                      "hours": round((time.time() - started) / 3600, 3)}
            if master and step % tc["eval_every"] == 0:
                record.update({k: round(v, 4) for k, v in evaluate(ema, eval_loader, device, bf16).items()})
            if master:
                if step == tc["log_every"] or step % (tc["log_every"] * 10) == 0:
                    record["compiles"] = compile_count()
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                log.flush()
            sums, window_n, window_t = {}, 0, time.time()
        if step % tc["save_every"] == 0 or done:
            # Every chip takes part (the tensors are copied to the CPU); only the first writes.
            xm.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                     "step": step, "config": cfg.to_dict(), "train": tc}, str(out / "last.tmp"))
            if master:
                (out / "last.tmp").replace(last)
        if done:
            break
    say(f"finished at step {step}")


@torch.no_grad()
def evaluate(model: VoiceModel, loader: DataLoader, device, bf16: bool, max_batches: int = 20) -> dict:
    """Mean losses of the EMA weights on fixed validation batches (same noise every time)."""
    import torch_xla.core.xla_model as xm

    model.eval()
    rng = xm.get_rng_state(device)
    xm.set_rng_state(0, device)
    totals: dict[str, torch.Tensor] = {}
    count = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        with torch.autocast("xla", dtype=torch.bfloat16, enabled=bf16):
            out = model(**{k: v.to(device) for k, v in batch.items()})
        for k, v in out.items():
            totals[k] = totals[k] + v if k in totals else v
        count += 1
    model.train()
    xm.set_rng_state(rng, device)
    return {f"eval_{k}": float(v) / max(count, 1) for k, v in totals.items()}


def compile_count() -> int:
    """Programs XLA has compiled so far; it should stop growing once every bucket has been seen."""
    import torch_xla.debug.metrics as met

    data = met.metric_data("CompileTime")
    return data[0] if data else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from this checkpoint's weights (when <out>/last.pt does not exist)")
    ap.add_argument("--max-steps", dest="max_steps", type=int)
    ap.add_argument("--max-frames", dest="max_frames", type=int, help="mel frames per chip per step")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--warmup-steps", dest="warmup_steps", type=int)
    ap.add_argument("--num-workers", dest="num_workers", type=int, help="data-loader workers per chip")
    ap.add_argument("--log-every", dest="log_every", type=int)
    ap.add_argument("--eval-every", dest="eval_every", type=int)
    ap.add_argument("--save-every", dest="save_every", type=int)
    ap.add_argument("--max-hours", dest="max_hours", type=float, help="stop cleanly after this much wall-clock time")
    ap.add_argument("--buckets", type=int, nargs="*", help=f"mel-frame buckets (default {DEFAULT_BUCKETS})")
    ap.add_argument("--one-chip", action="store_true", help="train on a single chip (for a quick test)")
    args = ap.parse_args()

    import torch_xla

    if os.environ.get("PJRT_DEVICE", "TPU") == "CPU":
        train(0, args)   # one CPU "chip": for tests
    else:
        torch_xla.launch(train, args=(args,), debug_single_process=args.one_chip)


if __name__ == "__main__":
    main()
