"""Build the benchmark job list: every test sentence paired with a reference voice.

    python -m voicemodel.bench.make_jobs --manifest data/processed/manifest.jsonl --out bench

Writes ``bench/refs/*.wav`` (24 kHz) and ``bench/jobs.json``. Two references are
held-out clips of speakers the model trained on ("seen"), two are speakers it
never heard ("unseen"), fetched from public corpora.
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import soundfile as sf

from ..audio import SAMPLE_RATE
from ..data.dataset import read_manifest
from ..data.prepare import clean_audio
from ..eval.testset import items

ROWS_API = "https://datasets-server.huggingface.co/rows?dataset={repo}&config=default&split=train&offset={offset}&length={length}"
# (name, language, repo, first row to look at, transcript column)
UNSEEN = [
    ("unseen_hi_male", "hi", "SayantanJoker/SYSPIN_Hindi_Male_TTS", 500, "transcription"),
    ("unseen_en_speaker", "en", "SPRINGLab/IndicTTS-English", 140000, "text"),
]
SEEN = [("seen_hi_female", "indictts_hi_female"), ("seen_hi_male", "indictts_hi_male")]


def fetch_unseen(repo: str, offset: int, column: str) -> tuple[bytes, str]:
    """First 5-9 second clip with a plain transcript, via the dataset viewer API."""
    url = ROWS_API.format(repo=repo, offset=offset, length=20)
    rows = json.load(urllib.request.urlopen(url, timeout=60))["rows"]
    for row in rows:
        text = row["row"][column]
        if any(c in text for c in "{}|0123456789"):
            continue
        data = urllib.request.urlopen(row["row"]["audio"][0]["src"], timeout=60).read()
        info = sf.info(io.BytesIO(data))
        if 5.0 <= info.duration <= 9.0:
            return data, text
    raise RuntimeError(f"no suitable clip in {repo} at offset {offset}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "refs").mkdir(parents=True, exist_ok=True)
    root = Path(args.manifest).parent
    refs = []
    held_out = read_manifest(args.manifest, "eval")
    for name, speaker in SEEN:
        row = next(r for r in held_out if r["speaker"] == speaker and 5.0 <= r["duration"] <= 9.0)
        data, sr = sf.read(root / row["audio"], dtype="float32")
        sf.write(out / "refs" / f"{name}.wav", data, sr)
        refs.append({"ref": name, "ref_wav": f"refs/{name}.wav", "ref_text": row["text"], "seen": True,
                     "source": row["id"]})
    for name, _, repo, offset, column in UNSEEN:
        raw, text = fetch_unseen(repo, offset, column)
        data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        sf.write(out / "refs" / f"{name}.wav", clean_audio(data, sr).numpy(), SAMPLE_RATE)
        refs.append({"ref": name, "ref_wav": f"refs/{name}.wav", "ref_text": text, "seen": False, "source": repo})
    jobs = []
    for i, item in enumerate(items()):
        ref = refs[i % len(refs)]  # rotate, so every bucket meets every reference
        jobs.append({**item, **ref, "lang": "en" if item["bucket"] == "en_in" else "hi",
                     "wav": f"{item['id']}.wav"})
    (out / "jobs.json").write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")
    for ref in refs:
        print(ref)
    print(f"{len(jobs)} jobs -> {out / 'jobs.json'}")


if __name__ == "__main__":
    main()
