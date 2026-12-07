"""Download a prepared dataset from Hugging Face into the training layout.

    python -m voicemodel.data.from_hub --repo sauravssss/voice-model-starter --out data/processed

The dataset holds cleaned 24 kHz audio and normalised text (made by
``voicemodel.data.prepare`` and uploaded with ``scripts/publish_hf.py``), so
this only has to unpack the audio and compute the spectrogram cache. It is
several times faster than rebuilding from the source corpora and needs about
9 GB of disk for the 34-hour starter set. Finished shards are skipped when
the command is run again.
"""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SPLITS = {"train": "train", "validation": "eval"}
COLUMNS = ["id", "source", "lang", "licence", "text", "speaker", "text_norm", "duration"]


def process_shard(repo: str, name: str, out: str, keep_audio: bool = True) -> int:
    """Unpack one parquet shard; returns the number of clips written."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from huggingface_hub import hf_hub_download

    from ..audio import SAMPLE_RATE, LogMel

    root = Path(out)
    done = root / "shards" / (Path(name).name + ".jsonl")
    if done.exists():
        return sum(1 for _ in open(done, encoding="utf-8"))
    torch.set_num_threads(1)
    split = SPLITS[Path(name).name.split("-")[0]]
    path = hf_hub_download(repo, name, repo_type="dataset", local_dir=root / "download")
    logmel, rows = LogMel(), []
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(batch_size=64):
        for item in batch.to_pylist():
            source, utt = item["source"], item["id"]
            audio, mel_path = f"audio/{source}/{utt}.flac", f"mel/{source}/{utt}.npy"
            if keep_audio:
                (root / audio).parent.mkdir(parents=True, exist_ok=True)
            (root / mel_path).parent.mkdir(parents=True, exist_ok=True)
            data = item["audio"]["bytes"]
            wav, sr = sf.read(io.BytesIO(data), dtype="float32")
            if sr != SAMPLE_RATE or wav.ndim != 1:
                raise ValueError(f"{utt}: expected {SAMPLE_RATE} Hz mono, got {sr} Hz, shape {wav.shape}")
            mel = logmel(torch.from_numpy(wav)).numpy().astype(np.float16)
            if keep_audio:
                (root / audio).write_bytes(data)
            np.save(root / mel_path, mel)
            rows.append({**{c: item[c] for c in COLUMNS}, "audio": audio if keep_audio else None, "mel": mel_path,
                         "n_frames": int(mel.shape[0]), "split": split})
    done.parent.mkdir(parents=True, exist_ok=True)
    tmp = done.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(done)
    Path(path).unlink()
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="sauravssss/voice-model-starter")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", help="only shards whose name contains this text (for a quick trial)")
    ap.add_argument("--no-audio", action="store_true",
                    help="keep only the spectrograms (training needs nothing else; saves the audio's disk space)")
    args = ap.parse_args()

    from huggingface_hub import list_repo_files

    shards = sorted(f for f in list_repo_files(args.repo, repo_type="dataset")
                    if f.endswith(".parquet") and Path(f).name.split("-")[0] in SPLITS
                    and (not args.only or args.only in f))
    if not shards:
        raise SystemExit(f"no parquet shards found in {args.repo}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name, count in zip(shards, pool.map(process_shard, [args.repo] * len(shards), shards,
                                                [args.out] * len(shards), [not args.no_audio] * len(shards))):
            print(f"{name}: {count} clips", flush=True)
    rows = [line for shard in sorted((out / "shards").glob("*.jsonl"))
            for line in open(shard, encoding="utf-8")]
    (out / "manifest.jsonl").write_text("".join(rows), encoding="utf-8")
    print(f"manifest: {out / 'manifest.jsonl'} ({len(rows)} clips)")


if __name__ == "__main__":
    main()
