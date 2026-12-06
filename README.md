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

Stage 0 is done: the whole system works end to end, from raw corpora to a
trained checkpoint, a benchmark against open-weight models, and a demo.

- **Try it**: [browser demo](https://huggingface.co/spaces/sauravssss/voice-model-demo)
  (Hugging Face Space; the model runs on your own device), or `python app/app.py` locally.
- **Checkpoint**: `checkpoints/cpu_small.pt`, 8.6M parameters, 17 MB. The copy in the repository is an earlier
  snapshot; the final one replaces it when the training run ends.
- **Data**: 21,915 clips, 33.7 hours, 5 speakers (Hindi and Indian English);
  card at [sauravssss/voice-model-starter](https://huggingface.co/datasets/sauravssss/voice-model-starter).

### Benchmark

40 sentences (10 each: Hindi, Roman Hinglish, mixed-script Hinglish, Indian
English) and four reference voices, two of them never seen in training. The
language columns are character error rates of Whisper large-v3-turbo listening
to the output, so lower is better. Similarity is the cosine between ECAPA
speaker embeddings of the output and the reference, so higher is better; for
scale, two real recordings of one speaker average 0.71 and two different
speakers 0.15.

<!-- results:start -->
<!-- results:end -->

The table is filled in when the final checkpoint has been scored.

You can listen to every clip side by side in the demo's "Listen and compare" section.

### What this checkpoint is not

It was trained on a 4-core CPU because no GPU was available, with five
speakers. It proves the design and the pipeline; it is not a finished voice.
The next step is one command on a GPU (`configs/gpu_small.yaml`, 70M
parameters) on the stage 1 data in [docs/DATASETS.md](docs/DATASETS.md);
[docs/PLAN.md](docs/PLAN.md) has the stages and what each should cost.

## What is here

| Path | What it does |
|---|---|
| `src/voicemodel/text/` | Normalisation (numbers, rupees, lakh/crore, dates, abbreviations), Devanagari-to-Roman spelling, per-word language tagging, character tokenizer |
| `src/voicemodel/model/` | Text encoder, monotonic alignment, duration predictor, flow-matching decoder |
| `src/voicemodel/data/` | Corpus preparation and the training dataset |
| `src/voicemodel/train.py`, `infer.py`, `export.py`, `export_onnx.py` | Training loop, cloning API and command line, checkpoint export, ONNX export |
| `src/voicemodel/eval/`, `src/voicemodel/bench/`, `scripts/run_baseline.py` | Benchmark sentences, metrics, runners for our model and for open-weight baselines |
| `web/` | Browser demo: the model running client-side with ONNX, plus the benchmark listening page ([details](web/README.md)) |
| `app/` | Gradio demo for a local machine or a paid Space |
| `hf/` | Model and dataset cards as published on Hugging Face |
| `configs/` | `cpu_small` (8.6M parameters), `gpu_small` (70M), `gpu_base` (211M) |
| `notebooks/`, `scripts/get_data.sh` | Train on a free Kaggle or Colab GPU; download and prepare the starter data |
| `docs/` | [Plan](docs/PLAN.md), [datasets](docs/DATASETS.md), [competitors](docs/COMPETITORS.md), full research notes |

## How the text handling works

```
"Dr. Sharma ने ₹1,25,000 दिए"   ->  doctor sharma ने एक लाख पच्चीस हज़ार रुपये दिए
"kal meeting hai 5 baje"        ->  kal[Hindi] meeting[English] hai[Hindi] paanch[Hindi] baje[Hindi]
```

Every word is tagged Devanagari, English or romanised Hindi, and the model
gets that tag with each character. Roman Hinglish is learned by re-spelling
Hindi transcripts in Roman script during training ("मुझे नहीं पता" becomes
"mujhe nahi pata"), because no Roman-script Hinglish speech corpus exists.

A sentence that mixes scripts ("कल meeting है") is read with its Hindi words
spelled in Roman ("kal meeting hai"). The current training data has no
Devanagari sentences with English words inside, and on the benchmark this cut
character errors on such sentences from 43% to 36% (measured at step 17,750).

## Run it

```bash
pip install -e ".[data,eval,serve,dev]"
pytest                                        # 53 tests

# 1. data: the stage 0 set (34 hours, open, no token). For another corpus,
#    download its parquet shards and call voicemodel.data.prepare the same way.
bash scripts/get_data.sh data

# 2. train (resumes from <out>/last.pt). No GPU of your own?
#    notebooks/train_on_free_gpu.ipynb does steps 1 to 3 on Kaggle or Colab.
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

# 5. demo: Gradio app, or the browser version
python app/app.py
python -m voicemodel.export_onnx --ckpt runs/gpu_small/last.pt --out web/models
python -m http.server 8000     # then open http://localhost:8000/web/
```

## Responsible use

Clone only voices you have permission to use. See the end of [docs/PLAN.md](docs/PLAN.md).
