"""Train gpu_small on a Kaggle GPU, unattended (pushed with `kaggle kernels push`).

Each run continues from the checkpoint of the previous run when that is
attached as an input (a dataset or this kernel's own earlier output holding
last.pt), trains until MAX_HOURS, and leaves last.pt, gpu_small.pt and
log.jsonl in /kaggle/working for download. See kaggle/README.md.
"""
import glob
import os
import shutil
import subprocess
import sys

MAX_HOURS = float(os.environ.get("VM_MAX_HOURS", "10.5"))   # a GPU session is cut off at 12 hours
TARGET_STEPS = 50_000
MAX_FRAMES = 8_000           # batch size in spectrogram frames; 16,000 ran out of memory on a T4 (15 GB)
BRANCH = "main"

WORK = "/kaggle/working"
CODE, DATA, RUN = "/tmp/Voice-model", "/tmp/data", f"{WORK}/runs/gpu_small"


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
shutil.rmtree(CODE, ignore_errors=True)   # so "Run All" can be pressed again in the same session
sh(f"git clone -q --depth 1 -b {BRANCH} https://github.com/saurav-shakya/Voice-model {CODE}")
sh(f"cd {CODE} && git log -1 --format='code: %h %s' && pip install -q -e '.[data]'")
sh(f"cd {CODE} && python -m voicemodel.data.from_hub --out {DATA} --workers 4 | tail -1")

os.makedirs(RUN, exist_ok=True)
previous = sorted(glob.glob("/kaggle/input/**/last.pt", recursive=True))
if previous and not os.path.exists(f"{RUN}/last.pt"):
    source = os.path.dirname(previous[0])
    for name in ("last.pt", "log.jsonl"):
        if os.path.exists(f"{source}/{name}"):
            shutil.copy(f"{source}/{name}", f"{RUN}/{name}")
    print(f"continuing from {previous[0]}", flush=True)
else:
    print("no previous checkpoint attached: starting from scratch", flush=True)

sh(f"cd {CODE} && python -m voicemodel.train --config configs/gpu_small.yaml --manifest {DATA}/manifest.jsonl "
   f"--out {RUN} --max-frames {MAX_FRAMES} --max-steps {TARGET_STEPS} --max-hours {MAX_HOURS}")
sh(f"cd {CODE} && python -m voicemodel.export --ckpt {RUN}/last.pt --out {RUN}/gpu_small.pt")
sh(f"cd {CODE} && python -m voicemodel.infer --ckpt {RUN}/gpu_small.pt --ref web/voices/unseen_hi_male.wav "
   f"--text 'Kal subah 10 baje meeting hai, please time pe aa jaana.' --out {WORK}/sample.wav")
sys.exit(0)
