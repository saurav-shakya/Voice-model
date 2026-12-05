"""Turn raw speech corpora into the training format.

For every utterance this resamples to 24 kHz mono, trims silence, normalises
loudness and text, drops clips that fail basic quality checks, and writes

* ``audio/<source>/<id>.flac``  - cleaned audio,
* ``mel/<source>/<id>.npy``     - cached log-mel (float16) so training never decodes audio,
* ``manifest.jsonl``            - one JSON row per kept utterance.

Usage::

    python -m voicemodel.data.prepare --source indictts_hi --lang hi \\
        --parquet "raw/indictts_hi/*.parquet" --out data/processed
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..audio import HOP_LENGTH, SAMPLE_RATE, LogMel
from ..text import normalize
from ..text.tokenizer import VOCAB

MIN_SECONDS, MAX_SECONDS = 1.0, 15.0
MIN_CHARS_PER_SECOND, MAX_CHARS_PER_SECOND = 4.0, 25.0
TARGET_PEAK = 0.9
_VOCAB = set(VOCAB)


def trim_silence(wav: torch.Tensor, top_db: float = 40.0, margin: float = 0.1) -> torch.Tensor:
    """Cut leading/trailing audio quieter than ``top_db`` below the peak, keeping a margin."""
    frame = 512
    if wav.numel() < frame * 2:
        return wav
    energy = wav[: wav.numel() // frame * frame].view(-1, frame).pow(2).mean(1)
    loud = (10 * torch.log10(energy / energy.max().clamp(min=1e-10) + 1e-10)) > -top_db
    idx = loud.nonzero().flatten()
    if idx.numel() == 0:
        return wav
    pad = int(margin * SAMPLE_RATE)
    return wav[max(0, int(idx[0]) * frame - pad): min(wav.numel(), (int(idx[-1]) + 1) * frame + pad)]


def clean_audio(data: np.ndarray, sr: int) -> torch.Tensor:
    import torchaudio

    wav = torch.from_numpy(data.astype(np.float32))
    if wav.dim() == 2:
        wav = wav.mean(1)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    wav = trim_silence(wav - wav.mean())
    return wav * (TARGET_PEAK / wav.abs().max().clamp(min=1e-5))


def reject_reason(text_norm: str, seconds: float) -> str | None:
    """Why an utterance is unusable, or ``None`` if it passes."""
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        return "duration"
    letters = [c for c in text_norm if c not in " .,?!'-"]
    if len(letters) < 3:
        return "empty_text"
    if any(c not in _VOCAB for c in text_norm):
        return "foreign_chars"
    if not MIN_CHARS_PER_SECOND <= len(text_norm) / seconds <= MAX_CHARS_PER_SECOND:
        return "speaking_rate"
    return None


def process_parquet(path: str, source: str, lang: str, out: str, speaker_from: str, licence: str) -> list[dict]:
    """Process one parquet shard; returns manifest rows (rejected rows carry ``reject``)."""
    import pyarrow.parquet as pq
    import soundfile as sf

    torch.set_num_threads(1)
    logmel = LogMel()
    rows: list[dict] = []
    audio_dir, mel_dir = Path(out, "audio", source), Path(out, "mel", source)
    audio_dir.mkdir(parents=True, exist_ok=True)
    mel_dir.mkdir(parents=True, exist_ok=True)
    shard = Path(path).stem.split("-of-")[0].replace("train-", "")
    pf = pq.ParquetFile(path)
    index = 0
    for batch in pf.iter_batches(batch_size=32):
        for rec in batch.to_pylist():
            index += 1
            utt_id = f"{source}_{shard}_{index:05d}"
            text = (rec.get("text") or "").strip()
            row = {"id": utt_id, "source": source, "lang": lang, "licence": licence, "text": text}
            try:
                data, sr = sf.read(io.BytesIO(rec["audio"]["bytes"]), dtype="float32")
                wav = clean_audio(data, sr)
            except Exception as err:  # corrupt audio in the source corpus
                rows.append({**row, "reject": f"decode:{type(err).__name__}"})
                continue
            seconds = wav.numel() / SAMPLE_RATE
            # Roman-script sentences in a Hindi corpus are English, read digits accordingly.
            text_norm = normalize(text)
            if speaker_from == "gender":
                gender = rec.get("gender")
                gender = {0: "female", 1: "male"}.get(gender, gender)
                speaker = f"{source}_{gender}"
            elif speaker_from == "path":
                name = os.path.basename(rec["audio"].get("path") or "")
                speaker = f"{source}_{name.rsplit('_', 1)[0] or shard}"
            else:
                speaker = f"{source}_{shard}"
            row.update(speaker=speaker, text_norm=text_norm, duration=round(seconds, 3),
                       src_sr=sr, src_path=rec["audio"].get("path"))
            reason = reject_reason(text_norm, seconds)
            if reason:
                rows.append({**row, "reject": reason})
                continue
            mel = logmel(wav).numpy().astype(np.float16)
            sf.write(audio_dir / f"{utt_id}.flac", wav.numpy(), SAMPLE_RATE, subtype="PCM_16")
            np.save(mel_dir / f"{utt_id}.npy", mel)
            row.update(audio=f"audio/{source}/{utt_id}.flac", mel=f"mel/{source}/{utt_id}.npy",
                       n_frames=int(mel.shape[0]))
            rows.append(row)
    return rows


def split_of(utt_id: str, eval_percent: float = 2.0) -> str:
    """Deterministic train/eval split by hashing the utterance id."""
    bucket = int(hashlib.md5(utt_id.encode()).hexdigest(), 16) % 10000
    return "eval" if bucket < eval_percent * 100 else "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="short corpus name, e.g. indictts_hi")
    ap.add_argument("--lang", required=True, choices=["hi", "en", "hinglish"])
    ap.add_argument("--parquet", required=True, help="glob of parquet shards with audio + text columns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speaker-from", default="shard", choices=["gender", "path", "shard"])
    ap.add_argument("--licence", default="unknown")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--delete-source", action="store_true", help="remove each shard after processing")
    args = ap.parse_args()

    files = sorted(glob.glob(args.parquet))
    if not files:
        raise SystemExit(f"no files match {args.parquet}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    kept = rejected = 0
    seconds = 0.0
    reasons: dict[str, int] = {}
    with ProcessPoolExecutor(args.workers) as pool, \
            open(Path(args.out, "manifest.jsonl"), "a", encoding="utf-8") as manifest, \
            open(Path(args.out, "rejected.jsonl"), "a", encoding="utf-8") as rejects:
        futures = [(f, pool.submit(process_parquet, f, args.source, args.lang, args.out,
                                   args.speaker_from, args.licence)) for f in files]
        for path, future in futures:
            for row in future.result():
                if "reject" in row:
                    rejected += 1
                    reasons[row["reject"]] = reasons.get(row["reject"], 0) + 1
                    rejects.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    row["split"] = split_of(row["id"])
                    kept += 1
                    seconds += row["duration"]
                    manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{Path(path).name}: kept {kept}, rejected {rejected}, {seconds / 3600:.2f} h so far", flush=True)
            if args.delete_source:
                os.remove(path)
    print(json.dumps({"source": args.source, "kept": kept, "rejected": rejected,
                      "hours": round(seconds / 3600, 2), "reject_reasons": reasons}))


if __name__ == "__main__":
    main()
