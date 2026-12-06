# Voice model

The model behind [Kantha](https://github.com/saurav-shakya/Kantha): zero-shot
voice cloning text-to-speech, built from scratch, for **Hindi**, **Hinglish**
(Roman and mixed script) and **Indian English**.

This repository holds only the model: text front end, network, training,
inference, export and the evaluation code. The website and live demo, research
notes, benchmark results and plan are in
[saurav-shakya/Kantha](https://github.com/saurav-shakya/Kantha).

```python
from voicemodel.infer import Voice

voice = Voice.load("checkpoints/cpu_small.pt")
wav = voice.clone("kal subah meeting hai, please time pe aa jana.",
                  ref_wav="speaker.wav")
```

## Status

Stage 0 is done: the whole system works end to end, from raw corpora to a
trained checkpoint, a benchmark against open-weight models, and a demo.

- **Try it**: the [Kantha website](https://github.com/saurav-shakya/Kantha) or the
  [Hugging Face Space](https://huggingface.co/spaces/sauravssss/voice-model-demo)
  (the model runs on your own device).
- **Checkpoint**: `checkpoints/cpu_small.pt`, 8.6M parameters, 17 MB, trained for
  33,153 steps (about 5.7 hours on four CPU cores).
  Also on Hugging Face with its ONNX export: [sauravssss/voice-model](https://huggingface.co/sauravssss/voice-model).
- **70M checkpoint** (`gpu_small.pt`, 140 MB): trained for 39,729 steps (4 hours on a
  free Kaggle T4). On the same benchmark it cuts Hindi errors from 16% to 8% and
  mixed-script Hinglish from 24% to 16%, and similarity on trained voices rises
  from 0.59 to 0.69; cloning unseen voices is unchanged (0.20), because that
  needs more speakers, not more steps. It is on Hugging Face next to the small one.
- **Data**: 21,915 clips, 33.7 hours, 5 speakers (Hindi and Indian English);
  audio and transcripts at [sauravssss/voice-model-starter](https://huggingface.co/datasets/sauravssss/voice-model-starter).

### Benchmark

On 40 Hindi, Hinglish and Indian English sentences with four reference voices,
this 8.6M-parameter checkpoint makes fewer errors on Hinglish than XTTS-v2 and
F5-Hindi and is the only model tested that runs faster than real time on a CPU;
cloning a voice it has never heard is the big gap. The full table, how to read
it and every clip are in [Kantha's benchmark](https://github.com/saurav-shakya/Kantha/tree/main/benchmarks).

### What this checkpoint is not

It was trained on a 4-core CPU because no GPU was available, with five
speakers. It proves the design and the pipeline; it is not a finished voice.
The next step is one command on a GPU (`configs/gpu_small.yaml`, 70M
parameters) on the stage 1 data in [Kantha's dataset notes](https://github.com/saurav-shakya/Kantha/blob/main/research/DATASETS.md);
[the plan](https://github.com/saurav-shakya/Kantha/blob/main/docs/PLAN.md) has the stages and what each should cost.

## What is here

| Path | What it does |
|---|---|
| `src/voicemodel/text/` | Normalisation (numbers, rupees, lakh/crore, dates, abbreviations), Devanagari-to-Roman spelling, per-word language tagging, character tokenizer |
| `src/voicemodel/model/` | Text encoder, monotonic alignment, duration predictor, flow-matching decoder |
| `src/voicemodel/data/` | Corpus preparation and the training dataset |
| `src/voicemodel/train.py`, `infer.py`, `export.py`, `export_onnx.py` | Training loop, cloning API and command line, checkpoint export, ONNX export |
| `src/voicemodel/eval/`, `src/voicemodel/bench/` | Benchmark sentences, metrics, our model's runner and the packager for the website |
| `hf/` | Model and dataset cards as published on Hugging Face |
| `configs/` | `cpu_small` (8.6M parameters), `gpu_small` (70M), `gpu_base` (211M) |
| `notebooks/`, `kaggle/`, `scripts/get_data.sh` | Train on a free Kaggle or Colab GPU; download and prepare the starter data |
| `samples/` | A reference voice for quick checks after training |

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

# 4. export to ONNX for the website (web/models in the Kantha repository)
python -m voicemodel.export_onnx --ckpt runs/gpu_small/last.pt --out ../Kantha/web/models
```

The benchmark (our runner here, open-weight baselines in Kantha) is described in
[Kantha's benchmarks/](https://github.com/saurav-shakya/Kantha/tree/main/benchmarks).

## Responsible use

Clone only voices you have permission to use. See the end of [the plan](https://github.com/saurav-shakya/Kantha/blob/main/docs/PLAN.md).

## Licence

The code and the trained weights are under the [MIT licence](LICENSE). The
training data and the sample voices keep the licences of their sources
(IndicTTS, IIT Madras; SYSPIN, CC BY 4.0), and the Vocos vocoder is MIT.
