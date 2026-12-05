"""Shrink a training checkpoint to what inference needs.

    python -m voicemodel.export --ckpt runs/x/last.pt --out checkpoints/model.pt

Keeps only the averaged (EMA) weights, stored as 16-bit floats, plus the model
configuration. The result loads with ``Voice.load``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    state = torch.load(args.ckpt, map_location="cpu")
    weights = {k: (v.half() if v.is_floating_point() else v) for k, v in state["ema"].items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ema": weights, "config": state["config"], "step": state["step"]}, args.out)
    size = Path(args.out).stat().st_size / 1e6
    print(f"step {state['step']}: wrote {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
