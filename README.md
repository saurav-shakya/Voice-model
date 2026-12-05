# Voice model

Zero-shot voice cloning text-to-speech, built from scratch, for **Hindi**,
**Hinglish** (Roman and mixed script) and **Indian English**.

```python
from voicemodel.infer import Voice

voice = Voice.load("checkpoints/cpu_small.pt")
wav = voice.clone("kal subah meeting hai, please time pe aa jana.",
                  ref_wav="speaker.wav", ref_text="what the speaker says in that clip")
```

## Status

RESULTS_PLACEHOLDER

## What is here

| Path | What it does |
|---|---|
| `src/voicemodel/text/` | Normalisation (numbers, rupees, lakh/crore, dates, abbreviations), Devanagari-to-Roman spelling, per-word language tagging, character tokenizer |
| `src/voicemodel/model/` | Text encoder, monotonic alignment, duration predictor, flow-matching decoder |
| `src/voicemodel/data/` | Corpus preparation and the training dataset |
| `src/voicemodel/train.py`, `infer.py`, `export.py` | Training loop, cloning API and command line, checkpoint export |
| `src/voicemodel/eval/`, `src/voicemodel/bench/`, `scripts/run_baseline.py` | Benchmark sentences, metrics, runners for our model and for open-weight baselines |
| `app/` | Gradio demo (also runs as a Hugging Face Space) |
| `configs/` | `cpu_small` (8.6M parameters), `gpu_small` (70M), `gpu_base` (211M) |
| `docs/` | [Plan](docs/PLAN.md), [datasets](docs/DATASETS.md), [competitors](docs/COMPETITORS.md), full research notes |

## How the text handling works

```
"Dr. Sharma ने ₹1,25,000 दिए"   ->  doctor sharma ने एक लाख पच्चीस हज़ार रुपये दिए
"kal meeting hai 5 baje"        ->  kal[Hindi] meeting[English] hai[Hindi] five[English] baje[Hindi]
```

Every word is tagged Devanagari, English or romanised Hindi, and the model
gets that tag with each character. Roman Hinglish is learned by re-spelling
Hindi transcripts in Roman script during training ("मुझे नहीं पता" becomes
"mujhe nahi pata"), because no Roman-script Hinglish speech corpus exists.

## Run it

```bash
pip install -e ".[data,eval,serve,dev]"
pytest                                        # 46 tests

# 1. data: download parquet shards of a corpus, then
python -m voicemodel.data.prepare --source indictts_hi --lang hi --speaker-from gender \
    --parquet "raw/indictts_hi/*.parquet" --out data/processed

# 2. train (resumes from <out>/last.pt)
python -m voicemodel.train --config configs/gpu_small.yaml \
    --manifest data/processed/manifest.jsonl --out runs/gpu_small

# 3. speak
python -m voicemodel.infer --ckpt runs/gpu_small/last.pt --ref speaker.wav \
    --ref-text "transcript of speaker.wav" --text "नमस्ते, kal meeting hai." --out out.wav

# 4. benchmark against open models
python -m voicemodel.bench.make_jobs --manifest data/processed/manifest.jsonl --out bench
python -m voicemodel.bench.run_ours --ckpt runs/gpu_small/last.pt --bench bench --out bench/out/ours
python scripts/run_baseline.py --system f5_hindi --bench bench --out bench/out/f5_hindi
python -m voicemodel.eval.score --bench bench --systems ours f5_hindi

# 5. demo
python app/app.py
```

## Responsible use

Clone only voices you have permission to use. See the end of [docs/PLAN.md](docs/PLAN.md).
