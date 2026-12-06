"""Package benchmark results for the web page: scores as JSON, audio as small MP3s.

    python -m voicemodel.bench.publish --bench bench --out ../Kantha/web/bench \\
        --systems ours f5_hindi chatterbox xtts_v2 --audio ours f5_hindi chatterbox

``--systems`` are the systems to list (each needs ``bench/out/<system>/scores.json``
from ``voicemodel.eval.score``). ``--audio`` are the ones whose clips are also
published; leave out a system whose licence restricts sharing its output.
Needs ``ffmpeg``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from ..eval.score import summarise

SYSTEMS = {
    "ours": {"name": "Kantha 8.6M (browser model)", "size": "8.6M", "licence": "MIT",
             "url": "https://huggingface.co/sauravssss/voice-model/blob/main/cpu_small.pt"},
    "ours_70m": {"name": "Kantha 70M", "size": "70M", "licence": "MIT",
                 "url": "https://huggingface.co/sauravssss/voice-model/blob/main/gpu_small.pt"},
    "f5_hindi": {"name": "F5-Hindi", "size": "151M", "licence": "CC BY 4.0",
                 "url": "https://huggingface.co/SPRINGLab/F5-Hindi-24KHz"},
    "chatterbox": {"name": "Chatterbox Multilingual", "size": "0.5B", "licence": "MIT",
                   "url": "https://huggingface.co/ResembleAI/chatterbox"},
    "xtts_v2": {"name": "XTTS-v2", "size": "0.47B", "licence": "Coqui CPML (non-commercial)",
                "url": "https://huggingface.co/coqui/XTTS-v2"},
}


def to_mp3(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(source), "-ac", "1", "-ar", "24000",
                    "-codec:a", "libmp3lame", "-b:a", "48k", str(target)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--audio", nargs="*", default=[])
    ap.add_argument("--speed", help="directory of <system>/timings.json from an undisturbed timing run; "
                                    "used for the speed figure instead of the benchmark run's own timings")
    args = ap.parse_args()
    bench, out = Path(args.bench), Path(args.out)
    jobs = json.loads((bench / "jobs.json").read_text(encoding="utf-8"))
    if (out / "audio").exists():
        shutil.rmtree(out / "audio")

    scores = {s: json.loads((bench / "out" / s / "scores.json").read_text(encoding="utf-8")) for s in args.systems}
    systems = []
    for system in args.systems:
        summary = summarise(scores[system], jobs)
        timings = Path(args.speed) / system / "timings.json" if args.speed else bench / "out" / system / "timings.json"
        timed = [t for t in json.loads(timings.read_text()).values() if "seconds" in t] if timings.exists() else []
        # seconds of computing per second of audio produced
        summary["rtf"] = sum(t["seconds"] for t in timed) / sum(t["audio_seconds"] for t in timed) if timed else None
        systems.append({"id": system, **SYSTEMS.get(system, {"name": system}), "has_audio": system in args.audio,
                        "summary": summary})

    clips = []
    for job in jobs:
        row = {"id": job["id"], "bucket": job["bucket"], "text": job["text"], "voice": job["ref"],
               "seen": job["seen"], "scores": {}}
        for system in args.systems:
            s = scores[system].get(job["id"], {})
            row["scores"][system] = {"cer": s.get("cer"), "sim": s.get("sim"), "heard": s.get("asr")}
            source = bench / "out" / system / job["wav"]
            if system in args.audio and source.exists():
                to_mp3(source, out / "audio" / system / f"{job['id']}.mp3")
        clips.append(row)

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"systems": systems, "clips": clips}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {out} ({len(clips)} sentences, {len(systems)} systems, {size:.1f} MB)")


if __name__ == "__main__":
    main()
