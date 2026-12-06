---
license: mit
language:
- hi
- en
pipeline_tag: text-to-speech
tags:
- voice-cloning
- hindi
- hinglish
- indian-english
- flow-matching
datasets:
- sauravssss/voice-model-starter
---

# Voice-model (cpu_small, stage 0)

Voice-cloning text-to-speech for **Hindi**, **Hinglish** (Roman and mixed
script) and **Indian English**, built from scratch. Give it a few seconds of a
voice and a sentence; it speaks the sentence in that voice.

This is the first, deliberately small checkpoint: 8.6 million parameters,
trained on a 4-core CPU for under six hours (33,153 steps) on 34 hours of speech from five
speakers. It exists to prove the whole system end to end. It is intelligible
but not yet natural, and it does not yet copy the identity of a voice it has
not heard in training. The same code trains the 70M and 211M configurations on a GPU.

- Code and training recipe: https://github.com/saurav-shakya/Voice-model
- Website, benchmark and research: https://github.com/saurav-shakya/Kantha
- Try it in the browser (runs on your device): https://huggingface.co/spaces/sauravssss/voice-model-demo
- Weights in this repository: `gpu_small.pt` (70M parameters, 140 MB, 39,729 steps on a Kaggle T4; config `gpu_small.yaml`), `cpu_small.pt` (PyTorch, 17 MB) and `onnx/` (five ONNX graphs for the browser or any ONNX runtime)

## Use

```bash
pip install "voicemodel @ git+https://github.com/saurav-shakya/Voice-model"
```

```python
from huggingface_hub import hf_hub_download
from voicemodel.infer import Voice
import soundfile as sf

voice = Voice.load(hf_hub_download("sauravssss/voice-model", "cpu_small.pt"))
wav = voice.clone("Kal subah 10 baje meeting hai, please time pe aa jaana.",
                  ref_wav="speaker.wav")
sf.write("out.wav", wav.numpy(), 24000)
```

## How it works

Text is normalised (numbers, rupees, lakh and crore, times, abbreviations),
split into characters, and each word is tagged Devanagari, English or
romanised Hindi. A transformer text encoder predicts a rough spectrogram per
character; monotonic alignment search turns that into durations; a
flow-matching transformer then fills in the spectrogram, conditioned on a
style vector of the reference recording (and, optionally, continuing from the
recording itself) so the output keeps its voice. The pretrained Vocos
vocoder (MIT) turns the spectrogram into 24 kHz audio.

Roman-script Hinglish has no speech corpus, so the model learns it from Hindi
transcripts re-spelled in casual Roman during training.

## Results

40 sentences (10 each: Hindi, Roman Hinglish, mixed-script Hinglish, Indian
English), four reference voices, two of them never seen in training. The
language columns are character error rates of Whisper large-v3-turbo listening
to the output (lower is better). Similarity is the cosine between ECAPA
speaker embeddings of output and reference (higher is better); for scale, two
real recordings of one speaker average 0.71 and two different speakers 0.15.

<!-- results:start -->
| Model | Size | Hindi | Hinglish (Roman) | Hinglish (mixed) | Indian English | Similarity: trained voices | Similarity: new voices | Speed vs real time, 4 CPU cores |
|---|---|---|---|---|---|---|---|---|
| **Voice-model (this project)** | 8.6M | 16% | 22% | 24% | 8% | 0.59 | 0.21 | 7.3x faster |
| **Voice-model gpu_small** | 70M | 8% | 22% | 16% | 9% | 0.69 | 0.20 | about 1.5x slower |
| F5-Hindi | 151M | 8% | 79% | 47% | 87% | 0.68 | 0.39 | 6.5x slower |
| Chatterbox Multilingual | 0.5B | 4% | 15% | 10% | 2% | 0.78 | 0.73 | 2.9x slower |
| XTTS-v2 | 0.47B | 9% | 31% | 40% | 3% | 0.71 | 0.64 | 1.1x slower |
<!-- results:end -->

On Hinglish it makes fewer errors than XTTS-v2 and F5-Hindi at a fraction of
their size, and it is the only one of the four that runs faster than real time
on a CPU. Chatterbox is better on every measure except speed, the larger
models are clearer on plain Hindi and English, and all three copy a new voice
far better.

Read these with care: 40 sentences is a small test, an automatic recogniser is
not a human listener, and the open models were built for larger hardware than
the CPU they were timed on here.

## Limits

- Five training speakers, so a voice it has not heard is not copied faithfully (similarity 0.21).
- Read speech only: no emotion control, no conversational style.
- Long text is split into sentences and synthesised piece by piece.
- Trained on studio recordings; noisy reference clips work poorly.

## Responsible use

Clone only voices you have permission to use. Do not use this model to
impersonate anyone or to deceive.

## Credits

Training audio: IndicTTS (TTS Consortium, IIT Madras). Vocoder: Vocos
(charactr, MIT). Design draws on Matcha-TTS, P-Flow, Voicebox and F5-TTS.
