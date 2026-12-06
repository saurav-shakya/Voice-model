"""Publish the weights and the dataset to Hugging Face.

    export HF_TOKEN=hf_...                      # a token with write access
    python scripts/publish_hf.py weights --onnx-dir ../Kantha/web/models   # checkpoint, ONNX graphs, model card
    python scripts/publish_hf.py dataset --data data/processed    # audio + transcripts, dataset card

Repositories are created private if they do not exist. ``--dry-run`` prepares
everything and prints what would be uploaded without contacting the Hub.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["id", "text", "text_norm", "lang", "speaker", "source", "duration", "licence"]


def weight_files(onnx_dir: Path | None) -> dict[str, Path]:
    """Path in the model repository -> local file. The ONNX graphs live with the website
    (``web/models`` in https://github.com/saurav-shakya/Kantha); without ``onnx_dir`` they are left out."""
    files = {"README.md": ROOT / "hf/model/README.md", "cpu_small.pt": ROOT / "checkpoints/cpu_small.pt",
             "config.yaml": ROOT / "configs/cpu_small.yaml"}
    if onnx_dir:
        files.update({f"onnx/{p.name}": p for p in sorted(Path(onnx_dir).iterdir())})
    return files


def publish_weights(repo: str, dry_run: bool, onnx_dir: Path | None = None) -> None:
    files = weight_files(onnx_dir)
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    for name, path in files.items():
        print(f"{name:22s} {path.stat().st_size / 1e6:7.2f} MB")
    if dry_run:
        return
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.create_commit(repo, repo_type="model", commit_message="Publish cpu_small weights",
                      operations=[CommitOperationAdd(name, str(path)) for name, path in files.items()])
    print(f"https://huggingface.co/{repo}")


def load_rows(data: Path, limit: int | None) -> dict[str, list[dict]]:
    """Manifest rows by split, each with the path of its audio file."""
    splits: dict[str, list[dict]] = {"train": [], "validation": []}
    with open(data / "manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            audio = data / "audio" / row["source"] / f"{row['id']}.flac"
            if not audio.exists():
                raise SystemExit(f"audio file missing: {audio}")
            split = "train" if row.get("split", "train") == "train" else "validation"
            if limit is None or len(splits[split]) < limit:
                splits[split].append({"audio": str(audio), **{c: row.get(c) for c in COLUMNS}})
    return splits


def publish_dataset(repo: str, data: Path, dry_run: bool, limit: int | None) -> None:
    from datasets import Audio, Dataset, DatasetDict

    splits = load_rows(data, limit)
    dataset = DatasetDict({name: Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=24_000))
                           for name, rows in splits.items() if rows})
    for name, part in dataset.items():
        print(f"{name:10s} {len(part):6d} clips  {sum(part['duration']) / 3600:6.2f} hours")
    if dry_run:
        return
    from huggingface_hub import HfApi

    dataset.push_to_hub(repo, private=True, max_shard_size="500MB")
    HfApi().upload_file(path_or_fileobj=str(ROOT / "hf/dataset/README.md"), path_in_repo="README.md",
                        repo_id=repo, repo_type="dataset", commit_message="Dataset card")
    print(f"https://huggingface.co/datasets/{repo}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["weights", "dataset"])
    ap.add_argument("--model-repo", default="sauravssss/voice-model")
    ap.add_argument("--dataset-repo", default="sauravssss/voice-model-starter")
    ap.add_argument("--data", default="data/processed", help="output directory of voicemodel.data.prepare")
    ap.add_argument("--limit", type=int, help="clips per split, for a trial upload")
    ap.add_argument("--onnx-dir", help="folder of ONNX graphs to publish too (web/models in the Kantha repository)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.what == "weights":
        publish_weights(args.model_repo, args.dry_run, args.onnx_dir)
    else:
        publish_dataset(args.dataset_repo, Path(args.data), args.dry_run, args.limit)


if __name__ == "__main__":
    main()
