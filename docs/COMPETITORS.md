# Open-weight models to beat

Full survey with sources, checked live on 2026-12-05: [research/models.md](research/models.md).
Measured numbers from our own benchmark are in the README.

## Open weights with Hindi and zero-shot cloning

| Model | Size | Weights licence | Hindi | Indian English | Hinglish | Published Hindi result | Catch |
|---|---|---|---|---|---|---|---|
| SPRING_F5 (IIT Madras) | 330M | Apache-2.0 | yes | yes | one sample, no numbers | paper only | 5.4 GB checkpoint, slow on CPU |
| F5-Hindi-24KHz (IIT Madras) | 151M | CC-BY-4.0 | yes | no | no | none | Devanagari only; "primarily for research" |
| IndicF5 (AI4Bharat) | 300M | MIT | yes | no | garbles Latin words | last in AI4Bharat's human study | gated |
| Chatterbox Multilingual (Resemble) | 500M | MIT | yes | accent follows reference | not claimed | none | retired Aug 2026; watermarks output |
| ZONOS3-Mini (Zyphra) | 800M, 100M active | Apache-2.0 | yes | no | not claimed | WER 12.1, similarity 77 to 84 | no Hindi text normalisation; three weeks old |
| VoxCPM2 (OpenBMB) | 2B | Apache-2.0 | yes | no | not claimed | WER 19.7, similarity 85.6 | needs a GPU |
| Maya2 (Maya Research) | 2.5B | Apache-2.0 | yes | yes | claimed, CER 10.6% self-reported | CER 1.5 to 2% self-reported | NVIDIA GPU only, 9 GB |
| OmniVoice (Xiaomi) | 600M | CC-BY-NC | yes (117 h of 581k) | no | not claimed | WER 12.4, similarity 88.8 | non-commercial |
| XTTS-v2 (Coqui) | 467M | non-commercial | yes | no | not claimed | none | licensor no longer exists |
| Fish S2-Pro / Drama-3 | 4.4B / 35B | research only | lowest tier | no | not claimed | WER 13.0 / 9.2 | non-commercial, GPU |

WER and similarity figures are from Zyphra's ZTTS2-Eval and the VoxCPM
README. Hindi ground-truth recordings score 13 to 15% WER on that benchmark,
so those numbers cannot rank good systems against each other.

## Hindi but no open cloning

Indic Parler-TTS and Indic-Speak (gated), Veena, Kokoro, Supertonic 3, Piper, MMS-TTS.

## No Hindi at all

Qwen3-TTS, CosyVoice 2/3, IndexTTS-2, VibeVoice (base), Dia, Spark-TTS,
MegaTTS3, OuteTTS, Kyutai, Sesame CSM, NeuTTS, Fish S1-mini.

## Closed APIs (for context)

Sarvam Bulbul, ElevenLabs v3, Cartesia Sonic (sells Latin-script Hinglish),
Smallest Lightning, Google Chirp 3 HD and Gemini TTS, Azure, Murf, Gnani.
Sarvam, Smallest, Krutrim and Gnani have released no open TTS weights.

## Where nobody is good yet

1. Roman-script Hinglish: no open model reports a number.
2. Code-switch pronunciation: the best open Indic model reports 10 to 17% CER.
3. Hindi number, currency, date and abbreviation reading: missing or partial everywhere.
4. A permissive, ungated, small Hindi cloner: none.
5. Indian English: never measured.
6. Real-time cloning on CPU for Hindi: unproven.
7. A public Hinglish benchmark: does not exist.
