# Datasets

Full inventory with licences, sizes, gating and download URLs, checked live on
2026-12-05: [research/datasets.md](research/datasets.md). This page is the short version.

## In use now (stage 0)

| Corpus | Language | Hours kept | Speakers | Licence | Source |
|---|---|---|---|---|---|
| IndicTTS Hindi | Hindi | 20.9 | 2 (1 F, 1 M) | IIT Madras licence, commercial use allowed | `SPRINGLab/IndicTTS-Hindi` |
| IndicTTS English (2 of 28 shards) | Indian English | 12.8 | 3 | same | `SPRINGLab/IndicTTS-English` |

`python -m voicemodel.data.prepare` resamples to 24 kHz, trims silence,
normalises loudness and text, and drops clips outside 1 to 15 seconds, with
text outside the vocabulary, or with an implausible speaking rate. On this
data it kept 21,915 of 22,657 clips; 98% train, 2% held out.

## Next (stage 1): open without a token

| Corpus | What it adds | Hours | Source |
|---|---|---|---|
| SYSPIN Hindi | 2 more studio voices | 110 | `SayantanJoker/SYSPIN_Hindi_Male_TTS`, `nikk13/iisc_syspin_tts_hindi-female` |
| IndicVoices-R Hindi | Hundreds of speakers, restored to 48 kHz | about 70 | `SPRINGLab/IndicVoices-R_Hindi` |
| IndicTTS English, remaining shards | About 20 more Indian English speakers | about 190 | `SPRINGLab/IndicTTS-English` |
| OpenSLR 104 | Real Hindi-English code-mixed speech, 250+ speakers | 90 | `dianavdavidson/MUCS-Hinglish` |

## Stage 2: needs the access form accepted on Hugging Face

These are free but gated. Open each page while logged in and accept the form:
`ai4bharat/indicvoices_r`, `ai4bharat/IndicVoices`, `ai4bharat/Rasa`,
`ai4bharat/Kathbath`, `ARTPARK-IISc/Vaani`, `psdn-ai/numo-indic-speech`,
`ai4bharat/NPTEL`.

Keep for evaluation only, never train on: `ai4bharat/Svarah` (Indian English),
`ai4bharat/Lahaja` (Hindi accents), FLEURS `hi_in` test, OpenSLR 104 test.

## Things to know

- There is no Roman-script Hinglish speech corpus. Every code-mixed corpus is
  Devanagari with embedded English words. Roman input is learned by
  re-spelling transcripts (`voicemodel.text.romanize`).
- Non-commercial, avoid for a product: Gram Vaani, L2-ARCTIC, AccentDB, the original Emilia.
- Emilia has no Hindi. FLEURS has no Indian English.
- OpenSLR 104 is CC BY-SA: usable commercially, but check the share-alike terms.
- `SPRINGLab/IndicTTS-English` has no speaker column; the speaker is in the file name.
