"""Score benchmark outputs and print a comparison table.

    python -m voicemodel.eval.score --bench bench --systems ours f5_hindi chatterbox

Reads ``bench/out/<system>/*.wav`` and writes ``bench/out/<system>/scores.json``
(cached: only missing clips are transcribed) and ``bench/results.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import soundfile as sf
import torch

from .metrics import error_rates, speaker_similarity, transcribe

BUCKETS = ["hi", "hinglish_roman", "hinglish_mixed", "en_in"]


def similarity(bench: Path, job: dict, wav_path: Path) -> float:
    wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    ref, ref_sr = sf.read(bench / job["ref_wav"], dtype="float32", always_2d=True)
    return speaker_similarity(torch.from_numpy(wav).mean(1), sr, torch.from_numpy(ref).mean(1), ref_sr)


def score_system(bench: Path, system: str, jobs: list[dict], redo_similarity: bool = False) -> dict:
    out = bench / "out" / system
    cache_file = out / "scores.json"
    scores = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    if redo_similarity:  # keep the cached transcripts, recompute only the speaker similarity
        for job in jobs:
            if job["id"] in scores and not scores[job["id"]].get("failed"):
                scores[job["id"]]["sim"] = similarity(bench, job, out / job["wav"])
    timings = json.loads((out / "timings.json").read_text()) if (out / "timings.json").exists() else {}
    for job in jobs:
        wav_path = out / job["wav"]
        if job["id"] in scores:
            continue
        if not wav_path.exists() or sf.info(wav_path).duration < 0.2:
            # No usable audio counts as a complete miss.
            scores[job["id"]] = {"wer": 1.0, "cer": 1.0, "sim": None, "failed": True}
            continue
        hypothesis = transcribe(str(wav_path), job["bucket"])
        row = error_rates(job["text"], hypothesis, job["bucket"])
        row["sim"] = similarity(bench, job, wav_path)
        row["asr"] = hypothesis
        scores[job["id"]] = row
        cache_file.write_text(json.dumps(scores, ensure_ascii=False, indent=1))
    cache_file.write_text(json.dumps(scores, ensure_ascii=False, indent=1))
    for job_id, row in scores.items():
        row.update({k: v for k, v in timings.get(job_id, {}).items() if k in ("seconds", "audio_seconds")})
    return scores


def summarise(scores: dict, jobs: list[dict]) -> dict:
    def avg(rows: list[dict], key: str) -> float | None:
        values = [r[key] for r in rows if r.get(key) is not None]
        return mean(values) if values else None

    rows = [(job, scores[job["id"]]) for job in jobs if job["id"] in scores]
    summary = {"n": len(rows), "failed": sum(bool(r.get("failed")) for _, r in rows)}
    for bucket in BUCKETS:
        subset = [r for j, r in rows if j["bucket"] == bucket]
        summary[f"cer_{bucket}"], summary[f"wer_{bucket}"] = avg(subset, "cer"), avg(subset, "wer")
    summary["cer_all"] = avg([r for _, r in rows], "cer")
    summary["sim_seen"] = avg([r for j, r in rows if j["seen"]], "sim")
    summary["sim_unseen"] = avg([r for j, r in rows if not j["seen"]], "sim")
    timed = [r for _, r in rows if r.get("seconds") and r.get("audio_seconds")]
    summary["rtf"] = sum(r["seconds"] for r in timed) / sum(r["audio_seconds"] for r in timed) if timed else None
    return summary


def table(summaries: dict[str, dict]) -> str:
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.1f}"

    def num(x):
        return "n/a" if x is None else f"{x:.2f}"

    lines = ["| System | CER % Hindi | CER % Hinglish (Roman) | CER % Hinglish (mixed) | CER % Indian English | "
             "Similarity, seen speakers | Similarity, unseen speakers | Failed clips |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {pct(s['cer_hi'])} | {pct(s['cer_hinglish_roman'])} | "
                     f"{pct(s['cer_hinglish_mixed'])} | {pct(s['cer_en_in'])} | {num(s['sim_seen'])} | "
                     f"{num(s['sim_unseen'])} | {s['failed']}/{s['n']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--redo-similarity", action="store_true",
                    help="recompute speaker similarity for clips that are already scored")
    args = ap.parse_args()
    bench = Path(args.bench)
    jobs = json.loads((bench / "jobs.json").read_text(encoding="utf-8"))
    summaries = {system: summarise(score_system(bench, system, jobs, args.redo_similarity), jobs) for system in args.systems}
    (bench / "results.json").write_text(json.dumps(summaries, indent=1))
    text = table(summaries)
    (bench / "results.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
