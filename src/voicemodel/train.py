"""Training loop.

    python -m voicemodel.train --config configs/cpu_tiny.yaml --manifest data/processed/manifest.jsonl --out runs/tiny

Resumes automatically from ``<out>/last.pt``. Works on CPU and on a single GPU
(mixed precision is switched on when CUDA is available).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

# Lets the GPU allocator reuse memory freed by batches of different lengths.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from torch.utils.data import DataLoader

from .data.dataset import FrameBatchSampler, SpeechDataset, collate
from .model import ModelConfig, VoiceModel


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    """Linear warm-up then cosine decay to 10% of the base rate."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


@torch.no_grad()
def evaluate(model: VoiceModel, loader: DataLoader, device: torch.device, max_batches: int = 20) -> dict:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(0)  # same noise and masks every time, so numbers are comparable
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        out = model(**{k: v.to(device) for k, v in batch.items()})
        for k, v in out.items():
            totals[k] = totals.get(k, 0.0) + float(v)
        count += 1
    torch.random.set_rng_state(generator_state)
    model.train()
    return {f"eval_{k}": v / max(count, 1) for k, v in totals.items()}


def save_checkpoint(path: Path, model, ema, optimizer, step: int, cfg: ModelConfig, train_cfg: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "config": cfg.to_dict(), "train": train_cfg}, tmp)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, help="override the config")
    ap.add_argument("--max-frames", type=int, help="override the config's batch size (mel frames per batch)")
    ap.add_argument("--max-hours", type=float, help="stop cleanly after this much wall-clock time")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()

    conf = yaml.safe_load(open(args.config))
    tc = {"lr": 3e-4, "warmup_steps": 1000, "max_steps": 100_000, "max_frames": 6000, "grad_clip": 1.0,
          "ema_decay": 0.999, "weight_decay": 0.01, "log_every": 50, "eval_every": 1000, "save_every": 500,
          "num_workers": 2, "seed": 0, **conf.get("train", {})}
    if args.max_steps:
        tc["max_steps"] = args.max_steps
    if args.max_frames:
        tc["max_frames"] = args.max_frames
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(tc["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig(**conf.get("model", {}))
    model = VoiceModel(cfg).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], betas=(0.9, 0.98), weight_decay=tc["weight_decay"])
    step = 0
    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed from step {step}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params / 1e6:.2f}M", flush=True)

    train_set = SpeechDataset(args.manifest, "train", augment=True, seed=tc["seed"] + step)
    eval_set = SpeechDataset(args.manifest, "eval", augment=False)
    loader_args = dict(collate_fn=collate, num_workers=tc["num_workers"], persistent_workers=tc["num_workers"] > 0)
    train_loader = DataLoader(train_set, batch_sampler=FrameBatchSampler(train_set, tc["max_frames"], seed=step),
                              **loader_args)
    eval_loader = DataLoader(eval_set, batch_sampler=FrameBatchSampler(eval_set, tc["max_frames"], shuffle=False),
                             collate_fn=collate)
    print(f"train={len(train_set)} clips / {len(train_loader)} batches, eval={len(eval_set)} clips", flush=True)

    use_amp = device.type == "cuda"
    # Older GPUs (T4, P100) have no native bfloat16 (PyTorch emulates it, slowly); they get float16,
    # which is what the scaler is for. Native bfloat16 starts with compute capability 8 (A100, L4, ...).
    native_bf16 = use_amp and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    if use_amp:
        print(f"gpu={torch.cuda.get_device_name(device)} mixed precision={str(amp_dtype).split('.')[-1]}", flush=True)
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)
    log = open(out / "log.jsonl", "a")
    started = time.time()
    window: dict[str, float] = {}
    window_n, window_t = 0, time.time()
    model.train()
    done = False
    while not done:
        for batch in train_loader:
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, tc["lr"], tc["warmup_steps"], tc["max_steps"])
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                losses = model(**batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema, model, min(tc["ema_decay"], (1 + step) / (10 + step)))
            step += 1

            for k, v in losses.items():
                window[k] = window.get(k, 0.0) + float(v.detach())
            window_n += 1
            if step % tc["log_every"] == 0:
                record = {"step": step, **{k: round(v / window_n, 4) for k, v in window.items()},
                          "lr": round(optimizer.param_groups[0]["lr"], 6),
                          "sec_per_step": round((time.time() - window_t) / window_n, 3),
                          "hours": round((time.time() - started) / 3600, 3)}
                if step % tc["eval_every"] == 0:
                    record.update({k: round(v, 4) for k, v in evaluate(ema, eval_loader, device).items()})
                print(json.dumps(record), flush=True)
                log.write(json.dumps(record) + "\n")
                log.flush()
                window, window_n, window_t = {}, 0, time.time()
            out_of_time = args.max_hours is not None and (time.time() - started) / 3600 >= args.max_hours
            done = step >= tc["max_steps"] or out_of_time
            if step % tc["save_every"] == 0 or done:
                save_checkpoint(last, model, ema, optimizer, step, cfg, tc)
            if done:
                break
    print(f"finished at step {step}", flush=True)


if __name__ == "__main__":
    main()
