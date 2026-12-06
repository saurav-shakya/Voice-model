"""Generate the benchmark sentences with our model (same layout as benchmarks/run_baseline.py in Kantha).

    python -m voicemodel.bench.run_ours --ckpt runs/x/last.pt --bench bench --out bench/out/ours
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch

from ..audio import SAMPLE_RATE
from ..infer import Voice


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--no-ref-text", action="store_true", help="clone from the style vector only")
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    bench, out = Path(args.bench), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    voice = Voice.load(args.ckpt)
    jobs = json.loads((bench / "jobs.json").read_text(encoding="utf-8"))
    timings = {}
    voice.clone("warm up.", str(bench / jobs[0]["ref_wav"]), steps=2)  # loads the vocoder
    for job in jobs:
        started = time.time()
        wav = voice.clone(job["text"], str(bench / job["ref_wav"]),
                          None if args.no_ref_text else job["ref_text"],
                          steps=args.steps, guidance=args.guidance, seed=0)
        seconds = time.time() - started
        sf.write(out / job["wav"], wav.numpy(), SAMPLE_RATE)
        timings[job["id"]] = {"seconds": round(seconds, 2), "audio_seconds": round(wav.numel() / SAMPLE_RATE, 2)}
        print(job["id"], timings[job["id"]], flush=True)
    (out / "timings.json").write_text(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
