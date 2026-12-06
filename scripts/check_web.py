"""Check that the browser demo produces the same audio as PyTorch.

    python scripts/check_web.py --ckpt checkpoints/cpu_small.pt

Serves the repository locally, opens ``web/index.html`` in headless Chromium,
feeds it the same starting noise as the PyTorch sampler, and compares the two
waveforms. Needs Node with Playwright, and ``web/models`` exported from the
same checkpoint (``python -m voicemodel.export_onnx``).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

from voicemodel.infer import Voice
from voicemodel.text import encode, normalize
from voicemodel.text.chunk import split_sentences

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    {"text": "Kal subah 10 baje meeting hai, please time pe aa jaana.", "voice": "unseen_hi_male", "use_ref_text": True},
    {"text": "इस महीने का बिल ₹2,45,000 है।", "voice": "seen_hi_female", "use_ref_text": False},
    {"text": "The train to Bengaluru leaves at 6:45 in the evening.", "voice": None, "use_ref_text": False},
]


class Handler(http.server.SimpleHTTPRequestHandler):
    isolated = False

    def end_headers(self) -> None:
        if self.isolated:  # lets the page use several threads
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--isolated", action="store_true", help="serve with cross-origin isolation (multi-threaded)")
    ap.add_argument("--base", help="load models and text code from this URL instead of the local copy")
    ap.add_argument("--page", default="web/index.html", help="page to open, relative to the repository root")
    ap.add_argument("--screenshot", help="also click through the page once and save a screenshot here")
    args = ap.parse_args()

    Handler.isolated = args.isolated
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(ROOT)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/{args.page}" + (f"?base={args.base}" if args.base else "")

    voice = Voice.load(args.ckpt)
    voice.model.float()
    voices = {v["id"]: v for v in json.loads((ROOT / "web/voices/voices.json").read_text())}
    randn, captured = torch.randn, []
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for n, case in enumerate(CASES):
            ref = voices.get(case["voice"])
            ref_wav = str(ROOT / "web/voices" / ref["file"]) if ref else None
            ref_text = ref["text"] if ref and case["use_ref_text"] else None
            captured.clear()
            torch.randn = lambda *a, **k: captured.append(randn(*a, **k)) or captured[-1]
            try:
                want = voice.clone(case["text"], ref_wav, ref_text, seed=n).numpy()
            finally:
                torch.randn = randn
            noise = Path(tmp) / "noise.f32"
            noise.write_bytes(captured[0].numpy().astype("<f4").tobytes())
            job = {"text": case["text"], "ref_wav": ref_wav, "ref_text": ref_text, "noise": str(noise),
                   "steps": 16, "guidance": 2.0, "speed": 1.0,
                   "screenshot": args.screenshot if n == 0 else None}
            (Path(tmp) / "job.json").write_text(json.dumps(job))
            out = Path(tmp) / "out.f32"
            run = subprocess.run(["node", str(ROOT / "web/check.mjs"), url, str(Path(tmp) / "job.json"), str(out)],
                                 capture_output=True, text=True)
            if run.returncode:
                raise SystemExit(f"browser run failed:\n{run.stdout}\n{run.stderr}")
            info = json.loads(run.stdout.strip().splitlines()[-1])
            got = np.frombuffer(out.read_bytes(), dtype="<f4")

            expected_tokens = [list(encode(c, normalized=True)) for c in split_sentences(normalize(case["text"]))]
            browser_tokens = [[c["ids"], c["tags"]] for c in info["frontend"]]
            if browser_tokens != expected_tokens:
                raise SystemExit(f"case {n}: the browser tokenised the text differently")
            if got.shape != want.shape:
                raise SystemExit(f"case {n}: browser made {got.size} samples, PyTorch {want.size}")
            diff = float(np.abs(got - want).max())
            worst = max(worst, diff)
            print(f"case {n}: {got.size / 24000:.2f} s of audio, browser took {info['seconds']:.1f} s "
                  f"on {info['threads']} thread(s), largest sample difference {diff:.1e}")
    server.shutdown()
    if worst > 2e-2:
        raise SystemExit("browser output does not match PyTorch")
    print("browser output matches PyTorch")


if __name__ == "__main__":
    main()
