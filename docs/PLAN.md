# Plan

Goal: a zero-shot voice-cloning text-to-speech model, built from scratch, for
Hindi, Hinglish (Roman and mixed script) and Indian English.

## Why these three, and where the opening is

The research in [research/models.md](research/models.md) found that, as of December 2026:

- No open-weight model publishes any result on Roman-script Hinglish. Models
  trained on Devanagari garble Latin-script words.
- No open model normalises Hindi numbers, rupee amounts, lakh/crore or
  abbreviations properly.
- The best open Hindi cloners are non-commercial (OmniVoice, XTTS-v2, Fish),
  gated (IndicF5), retired (Chatterbox) or need a large GPU (VoxCPM2, Maya2).
- Nobody measures Indian English.
- No small cloner is proven for Hindi at real-time speed on a CPU.

So the target is a small, permissively trainable model whose text handling is
built for how Indians actually type.

## Design

```
text ─► normalise ─► characters + per-word language tag ─► text encoder ─► per-character mel guess
                                                                │
reference clip ─► prompt encoder ─► style vector ───────────────┤
                                                                ▼
                               monotonic alignment (training) / duration predictor (inference)
                                                                │
reference mel (in context) ─► flow-matching transformer ─► mel ─► Vocos vocoder ─► 24 kHz audio
```

| Part | Choice | Reason |
|---|---|---|
| Text units | Characters (Devanagari + Latin), fixed vocabulary of 102 | No phonemiser to break on code-mixed text; no vocabulary file to lose |
| Language tag | Each word tagged Devanagari / English / romanised Hindi | The same Latin letters are read differently ("to", "main", "are") |
| Hinglish data | Hindi transcripts re-spelled in Roman script at random during training | No Roman-script Hinglish speech corpus exists; the audio is the same, only the spelling changes |
| Alignment | Monotonic alignment search plus a duration predictor | Learns alignment in the first few thousand steps, cannot skip or repeat words, gives speed control |
| Acoustic model | Flow-matching transformer that fills in a masked spectrogram | The unmasked part is the voice prompt, so cloning needs no speaker labels |
| Vocoder | Pretrained Vocos, 24 kHz (MIT licence) | The one part not trained here; replaceable later |

The alternative was the F5-TTS design (no explicit alignment). It is simpler,
but F5-Hindi needed eight A100s for about a week to learn alignment from
scratch. Explicit alignment is the cheaper route for a small team.

## Stages

| Stage | Data | Model | Hardware | Status |
|---|---|---|---|---|
| 0. Pipeline proof | 34 h, 5 studio speakers | `cpu_small` (8.6M) | 4 CPU cores, one night | Done, see README |
| 1. First real model | Stage 0 data + SYSPIN Hindi (110 h) + IndicVoices-R Hindi (70 h) + more IndicTTS English speakers | `gpu_small` (70M) | 1 GPU with 24 GB | Next; needs a GPU |
| 2. Zero-shot quality | 1,500+ h, thousands of speakers (Vaani, IndicVoices, Numo, Kathbath, NPTEL, OpenSLR 104) | `gpu_base` (211M) | 4 to 8 GPUs | After stage 1 metrics |
| 3. Product | Streaming, distilled few-step sampling, consent and watermarking | | | Later |

Deployment is already in place for every stage: `voicemodel.export_onnx`
turns any checkpoint into ONNX graphs, and the page in `web/` runs them in the
browser with no server. `cpu_small` is a 100 MB download and runs on a laptop
CPU; `gpu_small` will be about 350 MB, so from stage 1 the page should
use WebGPU or the model should sit behind a small GPU server (`app/`).

What stage 0 can and cannot show: it proves every step runs and that the text
frontend works. It cannot clone unseen voices, because five speakers are far
too few to learn what a voice is.

## What decides quality from here

1. **Speakers.** Cloning quality follows the number of distinct training
   speakers. Stage 1 has a few hundred, stage 2 thousands.
2. **Clean audio.** Crowd data needs filtering (noise, bandwidth, transcript
   agreement); the dataset notes estimate 40 to 60% survives.
3. **Balance.** 160 of the 250 clean Hindi hours come from 4 voices. Their
   sampling weight must be capped or every output drifts towards them.
4. **Real code-mixed audio.** OpenSLR 104 (90 h) and lecture data add natural
   switching, on top of the spelling augmentation.

5. **Boundary tokens.** Every clip keeps 0.1 s of silence at each end, and the
   aligner has to assign it to the first and last character, which blurs how
   sentences start. Inference works around this by generating a short pause
   first and cutting it off (character error rate 0.23 to 0.16 on a 16-sentence
   check). The next training run should add explicit start and end tokens instead.

## Compute

Measured: `cpu_small` trains at about 0.6 s per step on 3 CPU cores.

Not measured: GPU speed. The only hard reference is F5-Hindi (151M
parameters, about 1,300 A100-hours). Run `gpu_small` for ten minutes, read
`sec_per_step` from the log and multiply by `max_steps` before committing money.

## Responsible use

Voice cloning can be used to impersonate people. Before any public release:
collect consent for every cloned voice, watermark generated audio, and block
cloning of public figures.
