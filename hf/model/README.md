---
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
trained on a 4-core CPU for about nine hours on 34 hours of speech from five
speakers. It exists to prove the whole system end to end. It is intelligible
but not yet natural, and it clones the voices it trained on far better than
new ones. The same code trains the 70M and 211M configurations on a GPU.

- Code, training recipe, benchmark: https://github.com/saurav-shakya/Voice-model
- Try it in the browser (runs on your device): https://huggingface.co/spaces/sauravssss/voice-model-demo
- Weights: `checkpoints/cpu_small.pt` (17 MB) and `web/models/*.onnx` in the GitHub repository

## Use

```bash
pip install "voicemodel @ git+https://github.com/saurav-shakya/Voice-model"
```

```python
from voicemodel.infer import Voice
import soundfile as sf

voice = Voice.load("checkpoints/cpu_small.pt")
wav = voice.clone("Kal subah 10 baje meeting hai, please time pe aa jaana.",
                  ref_wav="speaker.wav", ref_text="what the speaker says in that clip")
sf.write("out.wav", wav.numpy(), 24000)
```

## How it works

Text is normalised (numbers, rupees, lakh and crore, times, abbreviations),
split into characters, and each word is tagged Devanagari, English or
romanised Hindi. A transformer text encoder predicts a rough spectrogram per
character; monotonic alignment search turns that into durations; a
flow-matching transformer then fills in the spectrogram, continuing from the
reference recording so the output keeps its voice. The pretrained Vocos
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
| F5-Hindi | 151M | 8% | 79% | 47% | 87% | 0.94 | 0.93 | 32.8x slower |
<!-- results:end -->

Read these with care: 40 sentences is a small test, an automatic recogniser is
not a human listener, and the open models were built for larger hardware than
the CPU they were timed on here.

## Limits

- Five training speakers, so cloning a new voice captures pitch and pace more than identity.
- Read speech only: no emotion control, no conversational style.
- Long text is split into sentences and synthesised piece by piece.
- Trained on studio recordings; noisy reference clips work poorly.

## Responsible use

Clone only voices you have permission to use. Do not use this model to
impersonate anyone or to deceive.

## Credits

Training audio: IndicTTS (TTS Consortium, IIT Madras). Vocoder: Vocos
(charactr, MIT). Design draws on Matcha-TTS, P-Flow, Voicebox and F5-TTS.
