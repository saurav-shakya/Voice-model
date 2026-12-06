---
language:
- hi
- en
task_categories:
- text-to-speech
tags:
- hindi
- hinglish
- indian-english
- voice-cloning
size_categories:
- 10K<n<100K
pretty_name: Voice-model starter set (Hindi + Indian English)
---

# Voice-model starter set (stage 0)

The training set behind the first checkpoint of
[Voice-model](https://github.com/saurav-shakya/Voice-model), a voice-cloning
text-to-speech model for Hindi, Hinglish and Indian English.

| | Clips | Hours | Speakers |
|---|---|---|---|
| Hindi (IndicTTS Hindi) | 11,154 | 20.9 | 2 (1 female, 1 male) |
| Indian English (IndicTTS English, 2 of 28 shards) | 10,761 | 12.8 | 3 |
| **Total** | **21,915** | **33.7** | **5** |

Split: 21,474 train, 441 held out (2%, chosen by a hash of the clip id, so it is stable).

## What was done to the audio and text

`python -m voicemodel.data.prepare` (in the repository):

- resampled to 24 kHz mono, silence trimmed, peak-normalised
- text normalised: numbers, currency, times and abbreviations written out as words
- dropped clips shorter than 1 s or longer than 15 s, clips with characters
  outside the model's vocabulary, and clips with an implausible speaking rate
  (742 of 22,657 dropped)

Each row of the manifest has: `id`, `source`, `lang`, `speaker`, `split`,
`duration`, `n_frames`, `text` (original), `text_norm` (what the model reads),
`src_path` (file name in the source corpus) and `licence`.

## Hinglish

No open speech corpus has Roman-script Hinglish transcripts. The model learns
Roman input by re-spelling these Devanagari transcripts in casual Roman
spellings during training (`voicemodel.text.romanize`), so this set also
serves as the Hinglish training data. Real code-switched speech
(OpenSLR 104) is the next corpus on the plan.

## Files

- `data/`: Parquet shards with the audio (FLAC, 24 kHz mono) and the columns
  `id`, `text`, `text_norm`, `lang`, `speaker`, `source`, `duration`,
  `licence`, in a `train` and a `validation` split.
- The same manifest (`starter_v0.jsonl.gz`, 1.3 MB) is in the GitHub
  repository under `manifests/`, and `scripts/get_data.sh` rebuilds the set
  from the source corpora.

```python
from datasets import load_dataset
ds = load_dataset("sauravssss/voice-model-starter")
```

## Sources and licence

All audio comes from [IndicTTS](https://www.iitm.ac.in/donlab/indictts/database)
(TTS Consortium, IIT Madras), through the mirrors `SPRINGLab/IndicTTS-Hindi`
and `SPRINGLab/IndicTTS-English`. The IIT Madras licence allows commercial use
and redistribution of derived works; please credit IndicTTS when you use this set.

## Planned growth

| Stage | Adds | Hours |
|---|---|---|
| 1 | SYSPIN Hindi, IndicVoices-R Hindi, the rest of IndicTTS English, OpenSLR 104 code-switched | about 460 |
| 2 | Gated AI4Bharat and Vaani corpora (need the access form accepted) | 1,000+ |
