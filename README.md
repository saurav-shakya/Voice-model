# Voice model

Zero-shot voice cloning text-to-speech, built from scratch, for **Hindi**,
**Hinglish** (Roman and mixed script) and **Indian English**.

```python
from voicemodel.infer import Voice

voice = Voice.load("checkpoints/cpu_small.pt")
wav = voice.clone("kal subah meeting hai, please time pe aa jana.",
                  ref_wav="speaker.wav")
```

## Status

Stage 0 is done: the whole system works end to end, from raw corpora to a
trained checkpoint, a benchmark against open-weight models, and a demo.

- **Try it**: [browser demo](https://huggingface.co/spaces/sauravssss/voice-model-demo)
  (Hugging Face Space; the model runs on your own device), or `python app/app.py` locally.
- **Checkpoint**: `checkpoints/cpu_small.pt`, 8.6M parameters, 17 MB, trained for
  33,153 steps (about 5.7 hours on four CPU cores).
  Also on Hugging Face with its ONNX export: [sauravssss/voice-model](https://huggingface.co/sauravssss/voice-model).
- **Data**: 21,915 clips, 33.7 hours, 5 speakers (Hindi and Indian English);
  audio and transcripts at [sauravssss/voice-model-starter](https://huggingface.co/datasets/sauravssss/voice-model-starter).

### Benchmark

40 sentences (10 each: Hindi, Roman Hinglish, mixed-script Hinglish, Indian
English) and four reference voices, two of them never seen in training. The
language columns are character error rates of Whisper large-v3-turbo listening
to the output, so lower is better. Similarity is the cosine between ECAPA
speaker embeddings of the output and the reference, so higher is better; for
scale, two real recordings of one speaker average 0.71 and two different
speakers 0.15.

<!-- results:start -->
| Model | Size | Hindi | Hinglish (Roman) | Hinglish (mixed) | Indian English | Similarity: trained voices | Similarity: new voices | Speed vs real time, 4 CPU cores |
|---|---|---|---|---|---|---|---|---|
| **Voice-model (this project)** | 8.6M | 16% | 22% | 24% | 8% | 0.59 | 0.21 | 7.3x faster |
| F5-Hindi | 151M | 8% | 79% | 47% | 87% | 0.68 | 0.39 | 6.5x slower |
| Chatterbox Multilingual | 0.5B | 4% | 15% | 10% | 2% | 0.78 | 0.73 | 2.9x slower |
| XTTS-v2 | 0.47B | 9% | 31% | 40% | 3% | 0.71 | 0.64 | 1.1x slower |
<!-- results:end -->

How to read it:

- **Hinglish**, the reason this project exists: fewer errors than XTTS-v2 and
  F5-Hindi, at a fraction of their size. Chatterbox is still clearly better.
- **Plain Hindi and English**: the larger models are clearer (F5-Hindi is a
  Hindi-only model, hence its English column).
- **Speed**: the only one of the four that runs faster than real time on a CPU.
- **Cloning a new voice** is the big gap: 0.21 against 0.39 to 0.73 means it
  does not yet copy the identity of a speaker it has not heard. Five training
  speakers cannot teach that; more speakers is the fix (stage 1).

Our row clones from a style vector of the reference alone. Continuing from the
reference recording with its transcript scored 15%, 26%, 26%, 6% and 0.54 /
0.23, at less than half the speed, so it is not the default. Forty sentences is
a small test and a speech recogniser is not a human listener.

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

# 1. data: the stage 0 set (34 hours, open, no token), already prepared on Hugging Face.
#    scripts/get_data.sh rebuilds the same set from the source corpora; for another
#    corpus, download its parquet shards and call voicemodel.data.prepare the same way.
python -m voicemodel.data.from_hub --out data/processed

# 2. train (resumes from <out>/last.pt). No GPU of your own?
#    notebooks/train_on_free_gpu.ipynb does steps 1 to 3 on Kaggle or Colab and
#    keeps the checkpoint on Hugging Face between sessions.
python -m voicemodel.train --config configs/gpu_small.yaml \
    --manifest data/processed/manifest.jsonl --out runs/gpu_small

# 3. speak
python -m voicemodel.infer --ckpt runs/gpu_small/last.pt --ref speaker.wav \
    --text "नमस्ते, kal meeting hai." --out out.wav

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

## Licence

The code and the trained weights are under the [MIT licence](LICENSE). The
training data and the sample voices keep the licences of their sources
(IndicTTS, IIT Madras; SYSPIN, CC BY 4.0), and the Vocos vocoder is MIT.
