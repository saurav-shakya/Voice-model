"""Generate the benchmark sentences with an open-weight baseline model.

Standalone on purpose: each baseline needs its own virtualenv (they pin
incompatible torch versions), so this file imports nothing from voicemodel.

    python scripts/run_baseline.py --system f5_hindi --bench bench --out bench/out/f5_hindi

Text is passed raw, exactly as a user would type it; each model applies its own
text handling. Existing outputs are skipped, so the run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import soundfile as sf


def load_f5_hindi():
    from cached_path import cached_path
    from f5_tts.api import F5TTS

    ckpt = str(cached_path("hf://SPRINGLab/F5-Hindi-24KHz/model_2500000.safetensors"))
    vocab = str(cached_path("hf://SPRINGLab/F5-Hindi-24KHz/vocab.txt"))
    tts = F5TTS(model="F5TTS_Small", ckpt_file=ckpt, vocab_file=vocab, device="cpu")

    def synth(job, ref_wav, out_wav):
        tts.infer(ref_file=ref_wav, ref_text=job["ref_text"], gen_text=job["text"], file_wave=out_wav, seed=0)

    return synth


def load_chatterbox():
    import torchaudio as ta
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")

    def synth(job, ref_wav, out_wav):
        wav = model.generate(job["text"], language_id=job["lang"], audio_prompt_path=ref_wav)
        ta.save(out_wav, wav, model.sr)

    return synth


def load_xtts_v2():
    from TTS.api import TTS

    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")

    def synth(job, ref_wav, out_wav):
        tts.tts_to_file(text=job["text"], speaker_wav=ref_wav, language=job["lang"], file_path=out_wav)

    return synth


def load_omnivoice():
    import torch
    from omnivoice import OmniVoice

    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cpu", dtype=torch.float32)

    def synth(job, ref_wav, out_wav):
        audio = model.generate(text=job["text"], language=job["lang"], ref_audio=ref_wav,
                               ref_text=job["ref_text"], num_step=16)
        sf.write(out_wav, audio[0], 24000)

    return synth


SYSTEMS = {"f5_hindi": load_f5_hindi, "chatterbox": load_chatterbox, "xtts_v2": load_xtts_v2,
           "omnivoice": load_omnivoice}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--bench", required=True, help="directory holding jobs.json and refs/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="only the first N jobs")
    args = ap.parse_args()

    bench, out = Path(args.bench), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((bench / "jobs.json").read_text(encoding="utf-8"))[: args.limit]
    timings_file = out / "timings.json"
    timings = json.loads(timings_file.read_text()) if timings_file.exists() else {}

    started = time.time()
    synth = SYSTEMS[args.system]()
    print(f"loaded {args.system} in {time.time() - started:.1f} s", flush=True)
    for job in jobs:
        out_wav = out / job["wav"]
        if out_wav.exists() and job["id"] in timings:
            continue
        started = time.time()
        try:
            synth(job, str(bench / job["ref_wav"]), str(out_wav))
            seconds = time.time() - started
            timings[job["id"]] = {"seconds": round(seconds, 2), "audio_seconds": round(sf.info(out_wav).duration, 2)}
        except Exception as err:  # a model that cannot handle an input is a result, not a crash
            timings[job["id"]] = {"error": f"{type(err).__name__}: {err}"[:300]}
        print(job["id"], timings[job["id"]], flush=True)
        timings_file.write_text(json.dumps(timings, indent=1))


if __name__ == "__main__":
    main()
