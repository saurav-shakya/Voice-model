"""Train on a Kaggle TPU v5e-8, unattended (pushed with `kaggle kernels push --accelerator TpuV5E8`).

Downloads the stage 1 dataset from Hugging Face and turns it into spectrograms,
continues from a checkpoint attached as an input (any last.pt, from a GPU or a
TPU run), trains on all 8 chips until MAX_HOURS, and leaves last.pt, log.jsonl
and the exported model in /kaggle/working. See kaggle/README.md.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

MAX_HOURS = float(os.environ.get("VM_MAX_HOURS", "7.5"))   # a TPU session is cut off at 9 hours
CONFIG = os.environ.get("VM_CONFIG", "configs/gpu_small.yaml")
FRAMES_PER_CHIP = int(os.environ.get("VM_FRAMES", "12000"))   # mel frames per chip per step
DATA_REPO = os.environ.get("VM_DATA", "sauravssss/voice-model-stage1")
ONLY = os.environ.get("VM_ONLY", "")       # a shard-name filter, for a quick trial
BRANCH = "main"

WORK = "/kaggle/working"
CODE, DATA, RUN = "/tmp/Voice-model", "/tmp/data", f"{WORK}/runs/tpu"
started = time.time()


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def hf_token() -> None:
    """A private dataset needs a token: a Kaggle secret named HF_TOKEN, if one is attached."""
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        print("using the HF_TOKEN secret", flush=True)
    except Exception as err:
        print(f"no HF_TOKEN secret ({type(err).__name__}); the dataset must be public", flush=True)


sh("nproc; free -g | head -2; df -h /tmp | tail -1")
shutil.rmtree(CODE, ignore_errors=True)
sh(f"git clone -q --depth 1 -b {BRANCH} https://github.com/saurav-shakya/Voice-model {CODE}")
# --no-deps: keep the TPU image's own torch and torch_xla.
sh(f"cd {CODE} && git log -1 --format='code: %h %s' && pip install -q --no-deps -e . "
   "&& pip install -q numba soundfile pyyaml pyarrow huggingface_hub hf_xet")
sh("python -c 'import torch, torch_xla; print(\"torch\", torch.__version__, \"torch_xla\", torch_xla.__version__)'")
hf_token()
only = f"--only {ONLY}" if ONLY else ""
sh(f"cd {CODE} && python -m voicemodel.data.from_hub --repo {DATA_REPO} --out {DATA} --no-audio "
   f"--workers {os.cpu_count()} {only} | tail -3")
print(f"data ready after {(time.time() - started) / 60:.1f} min", flush=True)
sh(f"du -sh {DATA}; df -h /tmp | tail -1")

os.makedirs(RUN, exist_ok=True)
previous = sorted(glob.glob("/kaggle/input/**/last.pt", recursive=True))
if previous and not os.path.exists(f"{RUN}/last.pt"):
    source = os.path.dirname(previous[0])
    for name in ("last.pt", "log.jsonl"):
        if os.path.exists(f"{source}/{name}"):
            shutil.copy(f"{source}/{name}", f"{RUN}/{name}")
    print(f"continuing from {previous[0]}", flush=True)
elif not previous:
    print("no previous checkpoint attached: starting from scratch", flush=True)

hours_left = MAX_HOURS - (time.time() - started) / 3600
sh(f"cd {CODE} && python -m voicemodel.train_xla --config {CONFIG} --manifest {DATA}/manifest.jsonl --out {RUN} "
   f"--max-frames {FRAMES_PER_CHIP} --max-hours {hours_left:.2f} --num-workers 4")
sh(f"cd {CODE} && python -m voicemodel.export --ckpt {RUN}/last.pt --out {RUN}/model.pt")
sys.exit(0)
