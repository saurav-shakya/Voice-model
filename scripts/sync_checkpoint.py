"""Keep a training run's checkpoint on Hugging Face, so free GPU sessions can resume.

    export HF_TOKEN=hf_...                                  # write access
    python scripts/sync_checkpoint.py pull  --run runs/gpu_small     # before training: fetch last.pt if there is one
    python scripts/sync_checkpoint.py watch --run runs/gpu_small &   # during: upload last.pt whenever it changes
    python scripts/sync_checkpoint.py push  --run runs/gpu_small     # after: upload once

The files go to ``<repo>/<run name>/`` in a private model repository. Only the
latest upload is kept (history is squashed), so the repository stays the size
of one checkpoint.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

FILES = ["last.pt", "log.jsonl"]
OPTIONAL = ["gpu_small.pt", "gpu_base.pt"]   # exported checkpoints, uploaded when present


def pull(api, repo: str, run: Path) -> bool:
    """Download the saved run unless a local checkpoint already exists. True if one is now present."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    if (run / "last.pt").exists():
        print(f"{run / 'last.pt'} already exists; not downloading")
        return True
    run.mkdir(parents=True, exist_ok=True)
    try:
        for name in FILES:
            hf_hub_download(repo, f"{run.name}/{name}", local_dir=run.parent)
    except (EntryNotFoundError, RepositoryNotFoundError):
        print(f"no saved checkpoint for {run.name} in {repo}; training starts from scratch")
        return False
    print(f"downloaded {run.name}/last.pt from {repo}")
    return True


def push(api, repo: str, run: Path) -> None:
    from huggingface_hub import CommitOperationAdd

    present = [name for name in FILES + OPTIONAL if (run / name).exists()]
    if "last.pt" not in present:
        print("no last.pt yet")
        return
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.create_commit(repo, repo_type="model", commit_message=f"{run.name}: latest checkpoint",
                      operations=[CommitOperationAdd(f"{run.name}/{name}", str(run / name)) for name in present])
    api.super_squash_history(repo, repo_type="model", commit_message="Latest checkpoints")
    print(f"uploaded {run.name}/last.pt ({(run / 'last.pt').stat().st_size / 1e6:.0f} MB) to {repo}", flush=True)


def watch(api, repo: str, run: Path, every: float) -> None:
    """Upload ``last.pt`` each time it has changed, checking every ``every`` seconds. Runs until killed."""
    uploaded = None
    while True:
        checkpoint = run / "last.pt"
        stamp = checkpoint.stat().st_mtime if checkpoint.exists() else None
        if stamp is not None and stamp != uploaded:
            try:
                push(api, repo, run)
                uploaded = stamp
            except Exception as error:  # a failed upload must not stop the next attempt
                print(f"upload failed, will retry: {error}", flush=True)
        time.sleep(every)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["pull", "push", "watch"])
    ap.add_argument("--run", required=True, help="training output directory; its name is the folder in the repository")
    ap.add_argument("--repo", default="sauravssss/voice-model-runs")
    ap.add_argument("--every", type=float, default=1800, help="seconds between checks in watch mode")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api, run = HfApi(), Path(args.run)
    if args.what == "pull":
        pull(api, args.repo, run)
    elif args.what == "push":
        push(api, args.repo, run)
    else:
        watch(api, args.repo, run, args.every)


if __name__ == "__main__":
    main()
