# Open-weight TTS / voice cloning for Hindi, Hinglish and Indian English — competitive landscape

Research date: 2026-12-05. Target reader: someone building a zero-shot voice-cloning TTS for Hindi (Devanagari), Hinglish (Roman + mixed script) and Indian-accented English.

## 0. Method and how to read this file

- Every Hugging Face repo listed with `gated`, licence, created / lastModified, downloads was checked today with `curl -s https://huggingface.co/api/models/<repo_id>` (raw JSON kept in `<scratch>/hf/`).
- Model cards (raw `README.md`), GitHub READMEs, `pyproject.toml` files and the published PyPI wheels were downloaded and read (kept in `<scratch>/gh/` and `<scratch>/dl/`). Function signatures in section 4 were read from the wheel that `pip` actually installs, not only from the README.
- Tags used below:
  - **[live]** verified today on the model page / API / source file.
  - **[run]** executed on this box (4 cores, 15 GB RAM, no GPU, no HF token) today.
  - **[3p]** third-party / web-search source, not confirmed on a primary page.
  - **[recalled]** from memory, not re-verified today.
- "Commercial?" refers to the WEIGHTS licence, not the code licence.
- Gated repos: I did not request access on anyone's behalf. For gated models, the card text comes from the public HTML page and the GitHub README, not from the weights repo files.

---

## 1. Comparison tables

### 1A. Open weights that do Hindi AND zero-shot voice cloning

| Model | Org | Released / last update | Architecture | Params | Training data | Hindi | Indian English | Code-mix / Roman Hinglish | Cloning (reference) | Weights licence (commercial?) | HF repo | Gated | Published Hindi metrics | CPU 4-core / 15 GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chatterbox Multilingual (V2 on PyPI, V3 on GitHub master) | Resemble AI | 2025-04-24 / 2026-06-10; repo declared "retired research, no longer maintained" as of Aug 2026 | Llama-style T3 token LM + S3Gen flow-matching decoder | 0.5B | 0.5M h (multilingual) | yes (`hi`, 1 of 23) | no specific accent control (accent follows reference) | not claimed | yes, ~10 s clip, no transcript | MIT (yes); PerTh watermark in all outputs | `ResembleAI/chatterbox` | no | none on card; not in ZTTS2-Eval | yes, see section 4 |
| Chatterbox-Multilingual-hi (single-language finetune) | Resemble AI | 2026-04-22 | same | 0.5B | undisclosed | yes | no | not claimed | yes | MIT (yes) | `ResembleAI/Chatterbox-Multilingual-hi` | no | none | only via the Space's bundled code (not the pip package) |
| OmniVoice | k2-fsa (Xiaomi) | 2026-03-30 / 2026-11-20 | "diffusion language model-style" masked codec LM on Qwen3-0.6B | ~0.6B backbone | 581k h, 646 languages; Hindi only 117.17 h | yes (`language="hi"`) | no dedicated | not claimed; cross-lingual clone keeps accent | yes, 3-10 s + transcript (auto-ASR if omitted) | card: code Apache-2.0, **weights CC-BY-NC** (no) | `k2-fsa/OmniVoice` | no | ZTTS2-Eval clean WER 12.4 / SIM 88.8 (with ref text); 81.6 WER without ref text | yes, see section 4 |
| VoxCPM2 | OpenBMB | 2026-04-03 / 2026-11-09 | tokenizer-free diffusion autoregressive (MiniCPM-4 backbone), 48 kHz | 2B | 2M+ h, 30 languages | yes (no language tag needed) | no dedicated | not claimed | yes: reference-only ("controllable") or prompt + transcript ("ultimate") | Apache-2.0 (yes) | `openbmb/VoxCPM2` | no | Minimax-MLS Hindi WER 19.70 / SIM 85.6; ZTTS2 clean WER 10.2 / SIM 81.8 | loads (5 GB) but expected far slower than real time; GPU ~8 GB VRAM, RTF ~0.30 on RTX 4090 |
| ZONOS3-Mini | Zyphra | 2026-11-09 / 2026-11-17 | latent MoE AR (Gated DeltaNet + attention) + 15 Hz dual codec ZAC-1, 44.1 kHz | 800M total, ~100M active | undisclosed | yes (1 of 43; also bn ta te mr gu kn ml pa or ur) | no dedicated | not claimed; **no text normalisation for Hindi** | yes, clip up to 60 s (no transcript) or 192-d speaker embedding | Apache-2.0 (yes) | `Zyphra/ZONOS3-Mini` | no | ZTTS2 clean WER 12.1-12.5 / SIM 77.3-83.9 | designed for it: C++/ggml build, ~1.16 GB GGUF (not run here) |
| SPRING_F5 | SPRING Lab, IIT Madras | 2026-08-14 / 2026-11-15 | F5-TTS Base (flow-matching DiT) | ~330M | ~3,220 h (Rasa, IndicTTS, IndicVoices-R) | yes (23 Indian languages + English) | yes (English in training set from Indian corpora) | code-mix sample shipped (`codemix_hi.wav`); numbers to Indic words via `lang` | yes, ref audio + transcript | Apache-2.0 (yes) | `SPRINGLab/SPRING_F5` | no | paper (ACL anthology 2026.multilll-1.6); no Hindi numbers on card | plausible (F5 Base on CPU is slow); 5.4 GB pickle checkpoint, not run here |
| F5-Hindi-24KHz | SPRING Lab, IIT Madras | 2024-11-27 / 2025-01-01 | F5-TTS Small (flow-matching DiT) | 151M | IndicTTS-Hindi + IndicVoices-R Hindi | yes (Hindi only) | no | no | yes, ref audio + transcript (<= ~12 s) | CC-BY-4.0 (yes, attribution); card says "primarily intended for research" | `SPRINGLab/F5-Hindi-24KHz` | no | none | yes, see section 4 |
| IndicF5 | AI4Bharat | 2025-03-11 / 2026-10-06 | F5-TTS (flow-matching DiT) | ~0.3B | 1,417 h (Rasa, IndicTTS, LIMMITS, IndicVoices-R) | yes (11 Indian languages, no English) | no | weak: Latin-script words come out garbled (third-party evidence) | yes, ref audio + transcript | MIT (yes) | `ai4bharat/IndicF5` | **yes (auto)** | none on card; last place (805.75) in the AI4Bharat human study arXiv 2604.21481 | needs HF token; ungated mirror `Aditya02/IndicF5` exists (third party) |
| XTTS-v2 | Coqui (defunct), maintained by idiap fork | 2023-10-31 / 2023-12-11 | GPT-style AR + HiFi-GAN | ~467M [recalled] | undisclosed | yes (`hi`, 1 of 17) | no dedicated | not claimed | yes, ~6 s clip, cross-lingual | Coqui Public Model License (non-commercial; licensor no longer exists) | `coqui/XTTS-v2` | no | none | yes (CPU usable, ~1.9 GB), not run here |
| Maya2 (native) | Maya Research | 2026-10-26 / 2026-11-03 | Qwen3-1.7B backbone + depth decoder + Mimi 12.5 Hz | 2.50B | undisclosed | yes (11 Indian languages + English) | yes | yes (code-mix claimed, own normaliser) | yes, 3-10 s + exact transcript, cross-lingual | Apache-2.0 (yes) | `maya-research/maya2-native` | no | self-reported Hindi CER 1.52-2.05%, code-mix CER 10.6% (v1 scorer) / 3.5% (v2) | **no**: Linux + NVIDIA CUDA 12.8, ~9.2 GB VRAM |
| Indic-Mio | SPRING Lab | 2026-05-26 | MioTTS-0.6B LLM + MioCodec (speaker embedding), 44 kHz | 0.6B | IndicTTS, Rasa, Syspin, LibriTTS, Expresso, SPICOR | yes (22 scheduled languages + English) | yes (SPICOR) | "works well for code-mixed sentences" (claim) | yes via codec speaker embedding (ref <= 20 s) through the MioTTS-Inference server | Apache-2.0 (yes) | `SPRINGLab/Indic-Mio` | no | none | needs vLLM / Ollama + inference server; not a pip one-liner |
| snorTTS-Indic-v0 | Snorbyte | 2025-07-09 / 2026-11-18 | Orpheus-style Llama-3.2-3B + SNAC | 3B | undisclosed on card summary | yes (9 Indic languages) | no | claims code switching | claims voice cloning | Apache-2.0 (yes) | `snorbyte/snorTTS-Indic-v0` | no | none found | 9.5 GB, 3B LLM: impractical on 4-core CPU |
| Svara TTS v1 | Kenpath | 2025-10-26 | Orpheus-style 3B (built on canopylabs 3b-hi-ft) + SNAC | 3B | 2,000+ h (SYSPIN, Rasa, IndicTTS, SPICOR) | yes (19 languages) | yes | "code-switch aware" (claim) | ~50 fixed speakers; only "zero-shot adaptation paths" mentioned | Apache-2.0 (yes) | `kenpath/svara-tts-v1` | no | none found | 13.2 GB: impractical on CPU |
| Fish Audio S2-Pro | Fish Audio | 2026-03-09 | dual-AR (4B slow + 400M fast) | 4.4B | 10M+ h | yes, lowest "other supported" tier of 80+ languages | no | not claimed | yes | Fish Audio Research License (non-commercial) | `fishaudio/s2-pro` | no | Minimax-MLS Hindi WER 14.64 / SIM 82.1; ZTTS2 clean WER 13.0 / SIM 82.3 | no (11 GB, GPU) |
| Fish Audio Drama-3 | Fish Audio | 2026-10-01 | MoE, 35B total / 3B active | 35B | undisclosed | yes (83 languages) | no | not claimed | yes | Fish Audio Research License (non-commercial) | `fishaudio/drama-3` | no | ZTTS2 clean WER 9.2 / SIM 83.7 (best open Hindi WER there) | no |
| Higgs TTS 3 | Boson AI | 2026-06-04 / 2026-09-04 | LLM + audio tokenizer | ~4B | undisclosed | yes (102 languages; Hindi in "WER/CER < 5" tier) | no | not claimed | yes | Boson research and non-commercial licence | `bosonai/higgs-tts-3-4b` | no | ZTTS2 clean WER 13.8 / SIM 79.3 | no (9.3 GB, GPU) |
| VibeVoice Hindi finetunes (community) | tarun7r | 2025-10/11 | VibeVoice 1.5B / 7B finetune | 1.5B / 7B | undisclosed | yes | no | not evaluated | yes (VibeVoice prompt) | MIT | `tarun7r/vibevoice-hindi-1.5B`, `tarun7r/vibevoice-hindi-7b` | no | none (ZTTS2 lists base `vibevoice-7b` at Hindi clean WER 13.3 / SIM 83.8) | no |

### 1B. Hindi-capable open weights WITHOUT (open) voice cloning

| Model | Org | Date | Architecture / size | Languages | Voices | Weights licence | HF repo | Gated | Notes |
|---|---|---|---|---|---|---|---|---|---|
| Indic Parler-TTS | AI4Bharat + HF | 2024-10-28 / 2026-10-06 | Parler-TTS ~0.9B | 21 languages + English (incl. Indian English) | description-prompted, named speakers (Hindi: Rohit, Divya, Aman, Rani) | Apache-2.0 | `ai4bharat/indic-parler-tts` | yes (auto) | 1,806 h; card reports NSS Hindi 84.79 +/- 2.09; no cloning |
| Indic-Speak | Bodhan AI (AI4Bharat-affiliated) | 2026-08-31 / 2026-09-07 | Llama-3.2-3B + SNAC + finetuned Vocos, 3.78B | 22 Indian languages + English | fixed voices, "No voice cloning" | Indic Open Model License v1.0 (commercial with conditions; sign-off to host as an API; separate licence above 500M MAU / $250M revenue) | `bodhan-ai/indic-speak` | yes (auto) | code-mixing in one voice; overall WER/CER 26.49/17.86, MOS 4.46 (not Hindi-specific) |
| Veena | Maya Research | 2025-06-24 / 2025-10-05 | Llama 3B + SNAC | Hindi + English, code-mixed | 4 fixed voices | Apache-2.0 | `maya-research/Veena` | no | 7.6 GB; no cloning |
| Orpheus Hindi | Canopy Labs | 2025-04-08 | Llama-3.2-3B + SNAC | Hindi | fixed voices | Apache-2.0 (finetune) / llama3.2 (pretrain) | `canopylabs/3b-hi-ft-research_release`, `canopylabs/3b-hi-pretrain-research_release` | yes (auto) | research release |
| Voxtral TTS | Mistral | 2025-11-17 / 2026-03-31 | 4B | 9 languages incl. Hindi | 20 preset voices; cloning only in Mistral AI Studio | CC-BY-NC-4.0 | `mistralai/Voxtral-4B-TTS-2603` | no | >= 16 GB GPU; ZTTS2 Hindi clean WER 60.8 (in-the-wild 7.3) |
| Supertonic 3 | Supertone | 2026-05-06 | ~99M ONNX, CPU real time | 31 languages incl. Hindi | preset voices; custom voices via paid Voice Builder | OpenRAIL-M | `Supertone/supertonic-3` | no | `pip install supertonic` |
| Kokoro-82M | hexgrad | 2024-12-26 / 2025-04-10 | StyleTTS2-derived, 82M | incl. Hindi (`lang_code='h'`) | hf_alpha, hf_beta, hm_omega, hm_psi (grade C) | Apache-2.0 | `hexgrad/Kokoro-82M` | no | 327 MB, CPU real time, needs espeak-ng; ZTTS2 Hindi clean WER 9.7 (SIM 29.5: no cloning) |
| Libra-TTS | Ekam | 2026-11-19 | 0.3B distilled from Qwen3-TTS, ONNX | 16 languages incl. hi, pa, bn, ur | 8 voices | Apache-2.0 | `Ekam/Libra-TTS` | no | CPU 2.4x real time (card claim) |
| Mithi-tiny | Oomni | 2026-11-28 | 13.2M | 11 Indian languages | 2 voices | Apache-2.0 | `Oomni/mithi-tiny` | no | tiny on-device |
| MMS-TTS Hindi | Meta | 2023-09 | VITS | Hindi | single voice | CC-BY-NC-4.0 | `facebook/mms-tts-hin` | no | |
| Piper hi_IN | rhasspy / OHF | ongoing | VITS (ONNX) | Hindi | pratham, priyamvada, rohan | MIT repo (per-voice dataset licences vary) | `rhasspy/piper-voices` | no | CPU real time |
| Bark | Suno | 2023-04 | GPT-style | incl. Hindi | presets | MIT | `suno/bark` | no | old, slow, hallucinates |
| MeloTTS | MyShell | 2024 | VITS-based | no Hindi; English with `EN_INDIA` accent | fixed | MIT | `myshell-ai/MeloTTS-English` | no | only Indian-English accent option among classic small models |

### 1C. Candidates checked and ruled out for Hindi (per card language tags / card text) [live]

| Model | HF repo | Licence | Languages on card | Note |
|---|---|---|---|---|
| F5-TTS v1 Base | `SWivid/F5-TTS` | CC-BY-NC-4.0 | zh, en | base for all Hindi F5 finetunes |
| Qwen3-TTS 0.6B / 1.7B | `Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Apache-2.0 | zh en ja ko de fr ru pt es it | ZTTS2 Hindi clean WER 22.2-22.5 (out-of-language) |
| CosyVoice 2 / Fun-CosyVoice 3 | `FunAudioLLM/CosyVoice2-0.5B`, `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | Apache-2.0 | zh en fr es ja ko it ru de | ZTTS2 Hindi in-the-wild WER 99.1 |
| IndexTTS-2 / 2.5 | `IndexTeam/IndexTTS-2`, `IndexTeam/IndexTTS-2.5` | none listed / bilibili model licence | en zh / zh en ja es ar | |
| Higgs Audio v2 | `bosonai/higgs-tts-2-3b-base` | other | en zh de ko | superseded by Higgs TTS 3 (has Hindi, non-commercial) |
| VibeVoice 1.5B / Realtime 0.5B | `microsoft/VibeVoice-1.5B`, `microsoft/VibeVoice-Realtime-0.5B` | MIT | en zh / en | card: other languages unsupported |
| Dia / Dia2 | `nari-labs/Dia-1.6B`, `nari-labs/Dia2-2B` | Apache-2.0 | en | |
| Zonos v0.1 | `Zyphra/Zonos-v0.1-transformer`, `Zyphra/Zonos-v0.1-hybrid` | Apache-2.0 | (espeak languages; no Hindi training claim) | superseded by ZONOS3-Mini |
| Spark-TTS | `SparkAudio/Spark-TTS-0.5B` | CC-BY-NC-SA-4.0 | en zh | |
| MegaTTS3 | `ByteDance/MegaTTS3` | Apache-2.0 | en zh | |
| OuteTTS 1.0 | `OuteAI/OuteTTS-1.0-0.6B`, `OuteAI/Llama-OuteTTS-1.0-1B` | Apache-2.0 / CC-BY-NC-SA-4.0 | many, no Hindi | |
| Kyutai TTS 1.6B / Pocket TTS | `kyutai/tts-1.6b-en_fr`, `kyutai/pocket-tts` (gated auto) | CC-BY-4.0 | en fr / en fr de pt it es | community Hindi port: `saryps-labs/pocket-tts-hindi` |
| NeuTTS Air | `neuphonic/neutts-air` (gated auto) | Apache-2.0 | English | |
| Sesame CSM | `sesame/csm-1b` (gated auto) | Apache-2.0 | en | |
| Fish Speech 1.5 / S1-mini | `fishaudio/fish-speech-1.5`, `fishaudio/s1-mini` (gated auto) | CC-BY-NC-SA-4.0 | 13 languages, no Hindi | Hindi arrives with S2-Pro |
| Chatterbox Turbo / Nano | `ResembleAI/chatterbox-turbo`, `ResembleAI/chatterbox-nano` | MIT | en | |
| VoxCPM 0.5B / 1.5 | `openbmb/VoxCPM-0.5B`, `openbmb/VoxCPM1.5` | Apache-2.0 | en zh | Hindi arrives with VoxCPM2 |
| Breeze-TTS-2, Llasa-3B, Maya1 | `BreezeBlue/Breeze-TTS-2`, `HKUSTAudio/Llasa-3B`, `maya-research/maya1` | NC / CC-BY-NC / Apache | en zh / zh en / English voice design | |
| Sarvam, Smallest.ai, Krutrim, Gnani | (no TTS weight repos found on HF under the org names tried) | n/a | n/a | API-only for TTS as far as could be found |

---

## 2. Per-model notes (with sources)

### Chatterbox Multilingual — Resemble AI
- HF: https://huggingface.co/ResembleAI/chatterbox — gated false, licence MIT, created 2025-04-24, lastModified 2026-06-10, 3,364,742 downloads, 1,940 likes [live].
- GitHub: https://github.com/resemble-ai/chatterbox — README banner: "As of August 2026, Chatterbox is retired research and is no longer maintained" (archive stays under MIT) [live].
- 0.5B Llama-backbone T3 + S3Gen; 23 languages including `hi`; card says trained on 0.5M hours; every output carries the PerTh neural watermark [live].
- PyPI `chatterbox-tts` 0.1.7 (uploaded 2026-03-26; `requires-python >=3.10`; pins `torch==2.6.0`, `torchaudio==2.6.0`, `transformers==5.2.0`) [live].
- IMPORTANT discrepancy [live, read from the wheel]: the README shows `ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")`, but PyPI 0.1.7's `from_pretrained(cls, device)` has no `t3_model` argument and always loads `t3_mtl23ls_v2.safetensors`. V3 (`t3_mtl23ls_v3.safetensors`, default `repetition_penalty=1.2` instead of 2.0) needs `pip install git+https://github.com/resemble-ai/chatterbox.git`.
- Card tip: if the reference clip's language differs from the language tag, set `cfg_weight=0` to avoid accent transfer [live].
- Hindi finetune https://huggingface.co/ResembleAI/Chatterbox-Multilingual-hi (MIT, ungated, created 2026-04-22; `t3_hi.safetensors` 2.14 GB + `s3gen_v3.pt`) is only wired up in the Space code https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-hi (its own bundled `chatterbox/src`), not in the pip package [live]. Not run.
- No published Hindi WER / SIM. Not included in ZTTS2-Eval.

### OmniVoice — k2-fsa
- HF: https://huggingface.co/k2-fsa/OmniVoice — gated false, licence field empty in card metadata; README text: code Apache-2.0, "pre-trained model is licensed under the CC-BY-NC" because of training data such as Emilia [live]. Created 2026-03-30, lastModified 2026-11-20, 4,280,671 downloads.
- GitHub: https://github.com/k2-fsa/OmniVoice ; paper arXiv 2604.00688 [live].
- 646 languages, 581k h in total; per-language hours in `docs/languages.md`: Hindi 117.17 h, Bengali 271.76, Tamil 423.09, Telugu 230.21, Marathi 156.71, Gujarati 91.18, Urdu 211.27, English 206,061 [live].
- PyPI `omnivoice` 0.2.1 (2026-07-16; `requires-python >=3.10`; torch >= 2.4, transformers >= 5.3.0) [live].
- Text normalisation: `normalize_text=True` needs `pip install "omnivoice[tn]"`; WeTextProcessing covers zh/en, other languages get integer expansion through num2words only [live, source].
- ZTTS2-Eval Hindi: with reference transcript WER 12.4 / SIM 88.8 (clean), 8.8 / 74.9 (in-the-wild); WITHOUT reference transcript 81.6 / 47.5 WER. Always pass `ref_text`.

### VoxCPM2 — OpenBMB
- HF: https://huggingface.co/openbmb/VoxCPM2 — gated false, Apache-2.0 ("free for commercial use" on card), created 2026-04-03, lastModified 2026-11-09, 1,095,010 downloads [live].
- GitHub: https://github.com/OpenBMB/VoxCPM — 2B params, 30 languages including Hindi, 2M+ hours, 48 kHz output, ~8 GB VRAM, RTF ~0.30 on RTX 4090; "Python >= 3.10 (<3.13), PyTorch >= 2.5.0, CUDA >= 12.0" [live].
- PyPI `voxcpm` 2.0.3 (2026-05-11) [live].
- Published Hindi numbers (GitHub README tables) [live]: Minimax-MLS test, WER Hindi — VoxCPM2 19.699, Fish Audio S2 14.640, MiniMax 6.962, ElevenLabs 5.827. SIM Hindi — VoxCPM2 85.6, Fish S2 82.1, MiniMax 81.8, ElevenLabs 73.0. Internal 30-language benchmark (Gemini 3.1 Flash Lite as ASR): Hindi CER VoxCPM2 0.79% vs Fish S2-Pro 0.91%.
- Community CPU ports named in the README: llama.cpp-omni, VoxCPM.cpp, audio.cpp, VoxCPM-ONNX (not evaluated).

### ZONOS3-Mini — Zyphra
- HF: https://huggingface.co/Zyphra/ZONOS3-Mini — gated false, Apache-2.0, created 2026-11-09, 314,494 downloads; paper arXiv 2611.16525 [live].
- GitHub: https://github.com/Zyphra/ZONOS3-Mini — 800M total / ~100M active parameters (latent mixture-of-experts), 44.1 kHz, 43 languages including Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Urdu [live].
- Cloning from a reference clip up to 60 s (no transcript) or a saved 192-d speaker embedding [live].
- Text normalisation (NeMo) exists only for en, zh, ja, ko, de, es, fr, it, pt — "other languages pass through as written" [live]. Hindi digits, dates, currency and abbreviations are therefore the caller's problem.
- CPU path is a C++/ggml runtime (`servers/ggml`), no Python needed for inference.

### SPRING_F5 and F5-Hindi-24KHz — SPRING Lab, IIT Madras
- https://huggingface.co/SPRINGLab/F5-Hindi-24KHz — CC-BY-4.0, ungated, 151M F5-TTS Small trained from scratch (8x A100, about a week) on IndicTTS-Hindi + IndicVoices-R Hindi; "primarily intended for research purposes"; no metrics [live]. Card only says to clone https://github.com/rumourscape/F5-TTS ; the upstream F5-TTS repo lists it in `src/f5_tts/infer/SHARED.md` with the config `{"dim": 768, "depth": 18, "heads": 12, "ff_mult": 2, "text_dim": 512, "text_mask_padding": False, "conv_layers": 4, "pe_attn_head": 1}` = upstream `F5TTS_Small` [live].
- https://huggingface.co/SPRINGLab/SPRING_F5 — Apache-2.0, ungated, created 2026-08-14; F5-TTS Base (~330M), 23 Indian languages + English, ~3,220 h (Rasa, IndicTTS, IndicVoices-R), 2x H200 for two weeks; ships a Hindi code-mix sample; `lang` argument drives number-to-words via indic-numtowords. Paper: https://aclanthology.org/2026.multilll-1.6 [live]. Code: https://github.com/ArigalaAdarsh/SPRING_F5 .
- https://huggingface.co/SPRINGLab/Indic-Mio — Apache-2.0, ungated; finetune of `Aratako/MioTTS-0.6B`; 22 scheduled languages + English at 44 kHz; "Zero-shot voice cloning supported via speaker embeddings in the codec. Also works well for code-mixed sentences"; trained in < 6 h on one A6000 on IndicTTS, Rasa, Syspin, LibriTTS, Expresso, SPICOR (Indian English) [live]. Runs through vLLM / Ollama + https://github.com/Aratako/MioTTS-Inference .

### IndicF5, Indic Parler-TTS, Indic-Speak — AI4Bharat / Bodhan AI
- https://huggingface.co/ai4bharat/IndicF5 — gated "auto" (login + accept), MIT, created 2025-03-11, lastModified 2026-10-06, 49,343 downloads; 1,417 h; 11 Indian languages; page now points people to Indic-Speak [live]. GitHub README: https://github.com/AI4Bharat/IndicF5 (`conda create -n indicf5 python=3.10`, `pip install git+https://github.com/ai4bharat/IndicF5.git`, `AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)`; `setup.py` pins `numpy<=1.26.4`).
- Human evaluation arXiv 2604.21481 (AI4Bharat / IIT Madras / Josh Talks; ~120K pairwise comparisons over 10 Indic languages, includes code-mixed and symbol-heavy subsets): Gemini 2.5 Pro TTS 1128.53, ElevenLabs v3 1056.28, Cartesia Sonic 3 1050.83, ..., IndicF5 last at 805.75 ("consistently ranks at or near the bottom") [live].
- https://huggingface.co/ai4bharat/indic-parler-tts — gated auto, Apache-2.0, ~0.9B, 1,806 h, 21 languages + English, description-prompted, no cloning [live].
- https://huggingface.co/bodhan-ai/indic-speak — gated auto, "Indic Open Model License v1.0", Llama-3.2-3B + SNAC + Vocos (3.78B), 22 Indian languages + English, "No voice cloning" [live].

### XTTS-v2 — Coqui
- https://huggingface.co/coqui/XTTS-v2 — gated false, licence `coqui-public-model-license` (CPML: non-commercial; Coqui shut down so no commercial licence can be bought), lastModified 2023-12-11, 4,429,748 downloads [live]. 17 languages including Hindi, 6-second reference clip, 24 kHz.
- Maintained fork: https://github.com/idiap/coqui-ai-TTS — PyPI `coqui-tts` 0.28.0 (2026-10-19), Python >= 3.10, < 3.15; torch is no longer bundled since 0.27.4 [live].

### Maya2 / Veena — Maya Research
- https://huggingface.co/maya-research/maya2-native — gated false, Apache-2.0 (Mimi codec CC-BY-4.0), created 2026-10-26; 2.50B params; 11 Indian languages + English; 20 built-in voices; zero-shot and cross-lingual cloning (3-10 s reference + exact transcript); streaming; built-in normaliser [live]. Requires Linux, Python 3.10-3.12, NVIDIA GPU with CUDA 12.8, ~9.2 GB peak VRAM.
- Self-reported [live, vendor numbers]: Hindi CER 1.52% (own ASR) / 2.05% (Qwen3-ASR); code-mix CER 10.60% (scorer v1) / 3.51% (scorer v2); heavy code-mix 16.74% / 4.11%; web addresses 29.06% / 20.34%; mean ECAPA similarity 0.778 for built-in voices (no zero-shot cloning benchmark published); RTF 0.13 single stream on H100; TTFA ~14 ms.
- VoiceArena Hindi real-time leaderboard as reproduced on the Maya2 card (checked there 2026-11-03): Cartesia Sonic-3.6 1094, Maya2 1047 +/- 11, Sonic-3.5 1035, Smallest Lightning 3.1 Pro 1024, Murf Falcon 2 1021, Sonic-3 961, Sarvam Bulbul-V3 957, xAI Grok TTS 890, Azure Dragon HD Omni 855 [live on the card; the VoiceArena dashboard itself could not be scraped].
- Third-party LoRA card (`hereandnowai/...`) reports Maya2 reads only 15.4% of Indian numeric expressions correctly from raw text and 76.6% with its own normaliser [live on that card, third-party measurement].
- https://huggingface.co/maya-research/Veena — Apache-2.0, 3B Llama + SNAC, Hindi + English code-mixed, 4 fixed voices, no cloning [live].

### Others
- Fish Audio: https://huggingface.co/fishaudio/s2-pro and https://huggingface.co/fishaudio/drama-3 — "Fish Audio Research License" (non-commercial without a paid licence) [live].
- Boson: https://huggingface.co/bosonai/higgs-tts-3-4b — research and non-commercial licence [live].
- Mistral: https://huggingface.co/mistralai/Voxtral-4B-TTS-2603 — CC-BY-NC-4.0; open weights ship preset voices only [live].
- Community Hinglish / Hindi finetunes, all ungated [live]: `Tharshan/indicf5_hindi-english_code_switch` (Apache-2.0; IndicF5 + OpenSLR-104; its card documents that base IndicF5 turns Latin-script English words into nonsense and that pure-English CER only improves 0.725 -> 0.209), `Saravananravi/indicf5-hinglish` (Apache-2.0), `SwarajSolanke-turtle/F5-TTS-Hinglish` (CC-BY-4.0; finetune of F5-Hindi on OpenSLR-104 with a Roman-script example, no evaluation), `saryps-labs/pocket-tts-hindi` (CC-BY-4.0, 109.5M, 932 h IndicVoices + Kathbath, CPU real time, "trained without meaningful punctuation coverage"), `Aditya02/IndicF5` (third-party MIT mirror of the gated IndicF5 weights), `dheeyantra/dhee-indic-f5` (CC-BY-NC-4.0), `Turtlemint-India/Hindi_Text_To_Speech` (CC-BY-4.0), `5ivatej/hindi-tts-190M` (MIT), `reenigne314/chatterbox-indic-lora` (MIT), `tarun7r/vibevoice-hindi-1.5B` / `-7b` (MIT).

---

## 3. Independent benchmark data for Hindi

### 3.1 ZTTS2-Eval (Zyphra) — https://zyphra.github.io/ZTTS2-Eval/ (data: `api/snapshot.json`) [live]
Clean = FLEURS-R Hindi (n = 1256); in-the-wild = VoxBlink2 Hindi (n = 1489). WER via Qwen3-ASR / Whisper-large-v3 routing, SIM via ReDimNet2, quality via MSR-UTMOS. Note the benchmark is run by a model vendor (Zyphra).

Ground-truth floors: clean GT WER 14.6 / UTMOS 3.14; in-the-wild GT WER 13.2 / SIM 78.0 / UTMOS 2.23. Several systems score BELOW ground truth, so Hindi ASR-WER is a noisy ranking signal.

| System | Clean WER % | Clean SIM | Clean UTMOS | Wild WER % | Wild SIM |
|---|---|---|---|---|---|
| fish drama-3 | 9.2 | 83.7 | 3.05 | 7.5 | 71.1 |
| kokoro (no cloning) | 9.7 | 29.5 | 3.46 | 7.6 | 21.1 |
| zonos2_accurate | 10.0 | 75.0 | 3.01 | 8.9 | 54.2 |
| voxcpm2 | 10.2 | 81.8 | 2.86 | 8.8 | 72.7 |
| voxcpm2 + ref text | 10.3 | 86.7 | 2.86 | 9.2 | 76.6 |
| gemini 3.8 flash (no cloning) | 11.4 | 23.8 | 3.43 | 10.8 | 19.5 |
| zonos3-mini (reference) | 12.1 | 77.3 | 2.88 | 9.7 | 55.0 |
| omnivoice + ref text | 12.4 | 88.8 | 2.86 | 8.8 | 74.9 |
| zonos3-mini (embedding) | 12.5 | 83.9 | 2.97 | 10.5 | 73.9 |
| fish s2-pro | 13.0 | 82.3 | 3.07 | 10.3 | 69.1 |
| vibevoice-7b | 13.3 | 83.8 | 3.06 | n/a | n/a |
| higgs-audio-v3 | 13.8 | 79.3 | 2.88 | 20.6 | 66.1 |
| moss-tts-v1.5 | 14.3 | 82.7 | 2.98 | n/a | n/a |
| qwen3-tts-1.7b | 22.2 | 74.5 | 3.37 | 9.9 | 67.5 |
| qwen3-tts-0.6b | 22.5 | 77.1 | 3.35 | n/a | n/a |
| voxtral-tts | 60.8 | 17.7 | 3.45 | 7.3 | 22.8 |
| omnivoice, no ref text | 81.6 | 84.4 | 2.94 | 47.5 | n/a |
| cosyvoice3 | n/a | n/a | n/a | 99.1 | 43.5 |

Held-out-speaker SIM (Hindi): voxcpm2 + ref text 65.4, omnivoice + ref text 64.4, zonos3-mini embedding 63.1, drama-3 61.7, fish s2-pro 59.7.

Not in this benchmark: Chatterbox, IndicF5, SPRING_F5, XTTS-v2, Maya2, Indic-Mio. There is no independent Hindi number for any of the India-built open cloners.

### 3.2 VoxCPM README, Minimax-MLS test (Hindi) [live]
| System | WER % | SIM |
|---|---|---|
| ElevenLabs | 5.827 | 73.0 |
| MiniMax | 6.962 | 81.8 |
| Fish Audio S2 | 14.640 | 82.1 |
| VoxCPM2 | 19.699 | 85.6 |

### 3.3 AI4Bharat human pairwise study, arXiv 2604.21481 [live]
Closed systems lead (Gemini 2.5 Pro TTS 1128.53, ElevenLabs v3 1056.28, Sonic 3 1050.83); IndicF5 is last (805.75).

---

## 4. Runnable on a 4-core CPU / 15 GB RAM box without a HF token

Box used for checks: 4 cores, 15 GB RAM, no GPU, default `python3` = 3.13.18; `/usr/bin/python3.11` (3.11.18) and `/usr/bin/python3.12` (3.12.3) also present; `uv`, cmake, cargo, gcc, ffmpeg present. `/usr/bin/time` is NOT installed.

General setup used for every Python baseline (one venv each; they pin incompatible torch / transformers versions, so do not share a venv):

```bash
uv venv --python 3.11 venv_NAME
uv pip install --python venv_NAME/bin/python <packages> \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
export HF_HOME=/some/cache/dir      # no HF_TOKEN needed for anything in this section
```

Resolution check (`uv pip compile` dry run against the CPU torch index) succeeded on Python 3.11, 3.12 and 3.13 for chatterbox-tts 0.1.7, omnivoice 0.2.1, voxcpm 2.0.3, f5-tts 1.2.0, coqui-tts 0.28.0, supertonic 1.3.1, kokoro 0.9.4 [run]. Real installs into Python 3.11 venvs were done for f5-tts, omnivoice and chatterbox-tts [run].

All three cloning baselines below need a reference WAV plus (for F5 / OmniVoice) its exact transcript. For a neutral reference without sourcing a human recording, OmniVoice voice design can synthesise one (`model.generate(text=..., language="hi", instruct="female")`).

### 4.0 What was actually executed on this box today (and what was not)

Inference runs were stopped early at the coordinator's request because they competed with a training job for the 4 cores. All timings below were taken WHILE another 2-core job was running, so they are pessimistic by roughly 2x; treat them as order-of-magnitude.

| Baseline | Install | Model load | Inference | Result |
|---|---|---|---|---|
| F5-Hindi-24KHz via `f5-tts` 1.2.0 (4.2) | ran, with one fix (torchcodec, below) | 6.4 s (after download) | **full cloning call ran end to end**: 69.1 s for 3.02 s of 24 kHz audio = RTF ~23 (contended), nfe_step 32 | peak RSS 1,995 MB; wav written. Audio was not listened to or ASR-checked |
| OmniVoice 0.2.1 (4.1) | ran, no fixes | 16.4 s (3.1 GB downloaded in ~15 s without a token) | `from_pretrained(device_map="cpu", dtype=torch.float32)` and `generate(text=..., language="hi", instruct="female")` (voice design, 32 steps) ran: 350 s for 4.96 s of audio = RTF ~70 (contended). **The cloning call (`ref_audio=`, `ref_text=`) was started but killed after ~5 min before finishing, so it is NOT confirmed end to end** | RSS ~2.9 GB observed while generating |
| Chatterbox Multilingual 0.1.7 (4.3) | ran (`chatterbox-tts` resolves to torch 2.6.0+cpu, transformers 5.2.0, numpy 1.26.4 on Python 3.11) | not run | not run | signature read from the installed wheel only |
| XTTS-v2, VoxCPM2, ZONOS3-Mini, SPRING_F5, community models (4.4-4.9) | dependency resolution dry run only (coqui-tts, voxcpm) or nothing | not run | not run | snippets copied from official README / card and checked against wheel source where a wheel exists |

Lessons from the runs:

1. **torchcodec pitfall (F5-TTS, and anything else on torchaudio >= 2.9).** `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu` followed by `pip install f5-tts` pulls `torchcodec 1.0.0` from PyPI, whose default wheel links CUDA libraries. On a CPU-only box `torchaudio.load()` then fails inside `tts.infer` with `OSError: libnvrtc.so.13: cannot open shared object file` / `Could not load this library: .../torchcodec/libtorchcodec_image.so`. Fix that worked: `uv pip install --reinstall-package torchcodec torchcodec --index-url https://download.pytorch.org/whl/cpu` (gives `torchcodec 1.0.0+cpu`). Cleaner: install `torch torchaudio torchcodec` together from the CPU index first, then `f5-tts`.
   OmniVoice (reads audio with soundfile / librosa) and Chatterbox 0.1.7 (librosa, torch 2.6) do not go through torchcodec (source check).
2. **CPU speed.** With the default 32 steps, flow-matching / masked-diffusion cloners are far from real time on 4 shared cores: F5 Small (151M) RTF ~23, OmniVoice (0.6B) RTF ~70 under contention. Budget minutes per sentence, use `num_step=16` (OmniVoice) or `nfe_step=16` (F5), keep test sets small (tens of sentences), or run baselines when the training job is idle. VoxCPM2 (2B) on this box is not realistic.
3. **RAM is not the constraint.** ~2 GB peak for F5-Hindi, ~3 GB for OmniVoice in float32.
4. **No token needed** for any download performed (OmniVoice, F5-Hindi, Vocos); HF only prints an unauthenticated-rate-limit warning.
5. `/usr/bin/time` is not installed; use `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` inside the script for peak RSS.

Artefacts left in place (nothing deleted):
- venvs (Python 3.11, CPU torch): `<scratch>/smoke/venv_f5` (f5-tts 1.2.0, torch 2.15.0+cpu, torchaudio 2.11.1+cpu, torchcodec 1.0.0+cpu), `<scratch>/smoke/venv_omni` (omnivoice 0.2.1, torch 2.15.0+cpu, transformers 5.26.0), `<scratch>/smoke/venv_cbx` (chatterbox-tts 0.1.7, torch 2.6.0+cpu; model NOT downloaded).
- HF cache (3.7 GB; use `HF_HOME=<scratch>/smoke/hf_cache`): `k2-fsa/OmniVoice`, `SPRINGLab/F5-Hindi-24KHz`, `charactr/vocos-mel-24khz`.
- Scripts: `<scratch>/smoke/scripts/f5_test.py` (ran OK), `<scratch>/smoke/scripts/omni_test.py` (partially ran), `<scratch>/smoke/scripts/cbx_test.py` (never run). Each takes the output directory as its only argument.
- Outputs: `<scratch>/smoke/out/ref_hi.wav` (4.96 s synthetic female Hindi reference made by OmniVoice voice design; transcript: "नमस्ते, मेरा नाम अनीता है और मैं दिल्ली में रहती हूँ। आज मौसम बहुत सुहावना है।"), `<scratch>/smoke/out/f5_hindi_clone.wav`, logs `f5.log` and `omni.log` in the same directory.
- The scratchpad is session-specific and can be cleared; copy anything worth keeping.

### 4.1 OmniVoice (`k2-fsa/OmniVoice`) — weights CC-BY-NC, baseline use only. PARTIALLY RUN: load + reference-free generate ran; the cloning call below was not confirmed to completion
- Python >= 3.10 (run on 3.11). Download: `model.safetensors` 2,450 MB + audio tokenizer 806 MB, about 3.1 GB in cache. If `ref_text` is omitted it additionally pulls `openai/whisper-large-v3-turbo`.
- Install that worked: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu` then `pip install omnivoice` (0.2.1). Optional normaliser: `pip install "omnivoice[tn]"`.
- README snippet (GPU form), with the CPU substitution used here:

```python
from omnivoice import OmniVoice
import soundfile as sf
import torch

model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="cpu",          # README: device_map="cuda:0"
    dtype=torch.float32,       # README: dtype=torch.float16
)

audio = model.generate(
    text="कल सुबह दस बजे हमारी मीटिंग है, कृपया समय पर पहुँचें।",
    language="hi",                         # optional; README says quality is slightly better when given
    ref_audio="ref.wav",
    ref_text="Transcription of the reference audio.",
    num_step=32,                           # 16 is the faster setting
)   # returns list[np.ndarray] at 24 kHz
sf.write("out.wav", audio[0], 24000)
```

- Signature in the 0.2.1 wheel: `generate(text, language=None, ref_text=None, ref_audio=None, voice_clone_prompt=None, instruct=None, duration=None, speed=None, generation_config=None, normalize_text=False, **kwargs) -> list[np.ndarray]`.

### 4.2 F5-Hindi-24KHz (`SPRINGLab/F5-Hindi-24KHz`) — CC-BY-4.0. RUN END TO END (Python API form)
- Download: `model_2500000.safetensors` 632 MB + `vocab.txt` + vocoder `charactr/vocos-mel-24khz` (ungated). If `ref_text` is empty, f5-tts transcribes the reference with whisper-large-v3-turbo (extra ~1.6 GB), so pass it.
- Install that worked on this CPU-only box (f5-tts 1.2.0; no `requires-python` in metadata; run on 3.11):

```bash
pip install torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cpu   # torchcodec MUST come from the CPU index, see 4.0
pip install f5-tts
```

- CLI (read from `infer_cli.py`, which resolves `hf://` paths itself; this CLI form was NOT run, only the Python API below was):

```bash
f5-tts_infer-cli --model F5TTS_Small \
  --ckpt_file hf://SPRINGLab/F5-Hindi-24KHz/model_2500000.safetensors \
  --vocab_file hf://SPRINGLab/F5-Hindi-24KHz/vocab.txt \
  --ref_audio ref.wav --ref_text "<exact transcript of ref.wav>" \
  --gen_text "कल सुबह दस बजे हमारी मीटिंग है।" --device cpu
```

- Python API, exactly what ran today (the `F5TTS` class does NOT resolve `hf://`; use `cached_path`, which f5-tts already depends on):

```python
from cached_path import cached_path
from f5_tts.api import F5TTS

ckpt  = str(cached_path("hf://SPRINGLab/F5-Hindi-24KHz/model_2500000.safetensors"))
vocab = str(cached_path("hf://SPRINGLab/F5-Hindi-24KHz/vocab.txt"))
tts = F5TTS(model="F5TTS_Small", ckpt_file=ckpt, vocab_file=vocab, device="cpu")
wav, sr, spec = tts.infer(
    ref_file="ref.wav",
    ref_text="<exact transcript of ref.wav>",
    gen_text="कल सुबह दस बजे हमारी मीटिंग है।",
    file_wave="out.wav",
    seed=None,
)   # defaults: nfe_step=32, cfg_strength=2, speed=1.0; sr = 24000
```

- Trained on Devanagari Hindi corpora only (IndicTTS-Hindi, IndicVoices-R); Latin-script input was not tested and should be expected to fail (inference from the training data, not measured).

### 4.3 Chatterbox Multilingual (`ResembleAI/chatterbox`) — MIT. INSTALLED, NOT RUN (signature read from the installed 0.1.7 wheel)
- Python >= 3.10 (installed on 3.11; the package pins torch 2.6.0 and numpy < 2 on Python < 3.13). Download about 3.2 GB: `t3_mtl23ls_v2.safetensors` 2,144 MB + `s3gen.pt` 1,057 MB + `ve.pt` 5.7 MB + tokenizer.
- Install (V2 model): `pip install chatterbox-tts --extra-index-url https://download.pytorch.org/whl/cpu` (0.1.7; with uv add `--index-strategy unsafe-best-match`). Reference audio is read with librosa, so the torchcodec pitfall does not apply.
- Install (V3 model, needs GitHub master): `pip install git+https://github.com/resemble-ai/chatterbox.git`.
- README snippet with the CPU substitution:

```python
import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
# GitHub master only (TypeError on PyPI 0.1.7):
# model = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")

wav = model.generate(
    "कल सुबह दस बजे हमारी मीटिंग है, कृपया समय पर पहुँचें।",
    language_id="hi",
    audio_prompt_path="ref.wav",     # ~10 s clip, no transcript needed
)   # defaults: exaggeration=0.5, cfg_weight=0.5, temperature=0.8
ta.save("out.wav", wav, model.sr)
```

- Output is watermarked (PerTh). Project is unmaintained since August 2026.

### 4.4 XTTS-v2 (`coqui/XTTS-v2`) — CPML non-commercial. Signature-checked, NOT run today
- Python >= 3.10, < 3.15. Download `model.pth` 1,868 MB (+ config, vocab, speakers). The package fetches from the ungated `tts-hub/XTTS-v2` mirror and asks for licence agreement interactively unless `COQUI_TOS_AGREED=1` is set.
- Install (torch is no longer a dependency of the package):

```bash
pip install torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cpu
pip install coqui-tts
export COQUI_TOS_AGREED=1
```

```python
from TTS.api import TTS
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
tts.tts_to_file(
    text="कल सुबह दस बजे हमारी मीटिंग है।",
    speaker_wav="ref.wav",
    language="hi",
    file_path="output.wav",
)
```

- `model.pth` is a pickle checkpoint.

### 4.5 VoxCPM2 (`openbmb/VoxCPM2`) — Apache-2.0. Signature-checked, NOT run on CPU today
- README: Python >= 3.10 (< 3.13), PyTorch >= 2.5; targets CUDA. Download `model.safetensors` 4,580 MB + `audiovae.pth` 377 MB. A 2B model in float32 needs roughly 9-10 GB RAM; expect many times slower than real time on 4 cores. Treat as a GPU baseline unless one of the community C++ / ONNX ports is used.
- Install: `pip install voxcpm` (2.0.3).

```python
from voxcpm import VoxCPM
import soundfile as sf

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
# CPU attempt (arguments exist in the 2.0.3 wheel, behaviour untested):
# model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False, device="cpu")

# controllable cloning: reference audio only
wav = model.generate(text="कल सुबह दस बजे हमारी मीटिंग है।", reference_wav_path="ref.wav")

# "ultimate cloning": prompt audio + exact transcript (+ the same clip as reference)
wav = model.generate(
    text="कल सुबह दस बजे हमारी मीटिंग है।",
    prompt_wav_path="ref.wav",
    prompt_text="<exact transcript of ref.wav>",
    reference_wav_path="ref.wav",
)
sf.write("out.wav", wav, model.tts_model.sample_rate)   # 48 kHz
```

- `generate` defaults in the wheel: `cfg_value=2.0, inference_timesteps=10, normalize=False, denoise=False, retry_badcase=True`.

### 4.6 ZONOS3-Mini (`Zyphra/ZONOS3-Mini`) — Apache-2.0. From the ggml README, NOT built today
- No Python needed; needs CMake, a C++ compiler, a Rust toolchain and ffmpeg (all present on this box). Download about 1.16 GB: `gguf/backbone-ptq.gguf` 663 MB, `gguf/zac-keep2.gguf` 452 MB, `gguf/spk-encoder.gguf` 45 MB.

```bash
git clone https://github.com/Zyphra/ZONOS3-Mini.git     # README text says git@github.com:Zyphra/ZONOS3.git
cd ZONOS3-Mini/servers/ggml
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
hf download Zyphra/ZONOS3-Mini gguf/backbone-ptq.gguf gguf/zac-keep2.gguf gguf/spk-encoder.gguf --local-dir .
./build/zonos3-cli gguf/backbone-ptq.gguf --tts 'Hello again.' clone.wav \
  --clone ref.wav --save-speaker-embedding voice-emb.npy --seed 1
```

- Open point: I found no language flag for the CLI in the README; the HTTP server's `/v2/generate` takes a `"language"` field (`hi` is in `model/src/zonos3/registries/languages.json`). Check `./build/zonos3-cli --help` before relying on Hindi output.

### 4.7 SPRING_F5 (`SPRINGLab/SPRING_F5`) — Apache-2.0. From the model card, NOT run today
- Card uses Python 3.10 (`conda create -n springf5 python=3.10 -y`); `setup.py` pins `numpy<=1.26.4`. Download: `checkpoints/model_170000.pt` 5.4 GB (pickle) + vocoder. Uses `trust_remote_code=True` (review the repo code first).

```bash
pip install git+https://github.com/ArigalaAdarsh/SPRING_F5.git
```

```python
from transformers import AutoModel
import numpy as np, soundfile as sf

model = AutoModel.from_pretrained("SPRINGLab/SPRING_F5", trust_remote_code=True)
audio = model(
    "<text to speak>",
    ref_audio_path="prompt_audios/example1_hi.wav",
    ref_text="<exact transcript of the reference>",
    lang="hi",
)
if audio.dtype == np.int16:
    audio = audio.astype(np.float32) / 32768.0
sf.write("out.wav", np.array(audio, dtype=np.float32), samplerate=24000)
```

### 4.8 Community Hinglish finetune (`Tharshan/indicf5_hindi-english_code_switch`) — Apache-2.0. From the card, NOT run
- Self-contained repo, about 1.35 GB; `trust_remote_code=True`.

```bash
pip install torch torchaudio torchdiffeq x-transformers vocos librosa soundfile transformers
```

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("Tharshan/indicf5_hindi-english_code_switch", trust_remote_code=True)
ref, ref_text = model.voice("ritu_hinglish")
audio, sr = model.generate("मैं आज office जा रहा हूँ, ...", ref_audio=ref, ref_text=ref_text)
```

- The only ungated model found whose card targets mixed-script Hinglish specifically; single-speaker-scale finetune on OpenSLR-104, no chunking, English still unreliable per its own card.

### 4.9 Other CPU options (card instructions, NOT run)
- `saryps-labs/pocket-tts-hindi` (CC-BY-4.0, 109.5M, cloning, CPU real time, needs CMake 3.28+):
  `hf download saryps-labs/pocket-tts-hindi --include "onnx/*" --local-dir pocket-tts-hindi` then
  `python pocket-tts-hindi/onnx/run_onnx.py --voice ./your_hindi_voice.wav --text "..." --output hindi-output.wav`.
- `Aditya02/IndicF5` (third-party ungated mirror of IndicF5, MIT, 1.4 GB): `uv venv --python 3.10`; `uv pip install git+https://github.com/ai4bharat/IndicF5.git --torch-backend=cpu`; `uv pip install torchcodec transformers==4.50.0 --torch-backend=cpu`. It is not the official repo; uses `trust_remote_code`.
- No-cloning quality anchors that run in real time on CPU: Kokoro (`pip install "kokoro>=0.9.2" soundfile`, `apt-get install espeak-ng`, `lang_code='h'`, voices `hf_alpha`, `hf_beta`, `hm_omega`, `hm_psi`), Supertonic 3 (`pip install supertonic`), Piper `hi_IN` voices.

### 4.10 NOT runnable under these constraints
- `ai4bharat/IndicF5`, `ai4bharat/indic-parler-tts`, `bodhan-ai/indic-speak`, Canopy Orpheus Hindi: gated, need a HF token and accepted terms.
- `maya-research/maya2-native`: NVIDIA GPU with CUDA 12.8 and ~9.2 GB VRAM. For reference: `pip install "maya3[server] @ git+https://github.com/MayaResearch/maya2-native" --extra-index-url https://download.pytorch.org/whl/cu128`; `from maya3 import Maya3TTS; tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1); tts.register_voice("my_voice", ref_audio="reference.wav", ref_text="...", lang="hi"); audio = tts.generate("...", lang="hi", voice="my_voice", normalize=True)`.
- Fish S2-Pro / Drama-3, Higgs TTS 3, Svara, snorTTS, Veena: 3B+ parameter LLM stacks, GPU only in practice.

---

## 5. Where the gaps are

1. **Roman-script Hinglish is unmeasured and mostly unsupported in open weights.** No open model publishes a Roman-script Hinglish metric. Devanagari-trained F5 models have no usable Latin coverage: the `Tharshan/indicf5_hindi-english_code_switch` card shows base IndicF5 rendering Latin-script English words as nonsense and its finetune only improving pure-English CER from 0.725 to 0.209. The only Roman-Hinglish artefacts are tiny community finetunes on OpenSLR-104 with no evaluation (`SwarajSolanke-turtle/F5-TTS-Hinglish`). Among closed APIs, Cartesia Sonic 3.6 and Sarvam Bulbul explicitly sell Latin-script / native Hinglish handling.
2. **Code-switch pronunciation is weak even in the best open Indic model.** Maya2 self-reports code-mix CER 10.6% and heavy code-mix 16.7% with a standard scorer (3.5-4.1% only after a lenient "v2" scorer) and notes English words inside Indic sentences vary by voice. Multilingual foundation cloners (OmniVoice, VoxCPM2, ZONOS3, Chatterbox) make no code-mix claim at all, and OmniVoice / Chatterbox document accent carry-over in cross-lingual cloning.
3. **Number, date, currency and abbreviation normalisation for Hindi is absent.** ZONOS3-Mini normalises 9 languages, none Indic ("other languages pass through as written"). OmniVoice only expands plain integers for non-zh/en. Chatterbox, VoxCPM2, F5-Hindi: none. Maya2 raw text gets 15.4% of Indian numerics right, 76.6% with its own normaliser (third-party test); web addresses 20-29% CER. SPRING_F5 has number-to-words only. Lakh/crore, rupee amounts, phone numbers, dates and English abbreviations inside Hindi sentences are an open differentiator.
4. **Licence / availability: there is no clean option.** Best-scoring Hindi cloners are non-commercial (OmniVoice CC-BY-NC, Fish S2-Pro / Drama-3 research licence, Higgs TTS 3, XTTS-v2 CPML, Voxtral CC-BY-NC). IndicF5 is MIT but gated and ranked last by humans. Chatterbox is MIT but retired (Aug 2026) and watermarks all output. Permissive + ungated + Hindi + cloning leaves VoxCPM2 (2B, GPU), ZONOS3-Mini (Apache, 3 weeks old, no Hindi normalisation), SPRING_F5 / F5-Hindi (research-grade, Devanagari), Indic-Mio (tiny finetune), Maya2 (Apache but NVIDIA-only, undisclosed data).
5. **Hindi quality still trails closed systems and Hindi data is thin in "massively multilingual" models.** VoxCPM2 Hindi WER 19.7% vs ElevenLabs 5.8% on Minimax-MLS; OmniVoice has 117 h of Hindi out of 581k h; Fish S2-Pro puts Hindi in its lowest support tier. In the AI4Bharat human study all open Indic models sit below Gemini, ElevenLabs and Cartesia.
6. **Indian English is almost nobody's target.** Only Svara, Indic-Mio (SPICOR), SPRING_F5, Indic Parler-TTS (no cloning) and Maya2 train on Indian-English speech. Global cloners reproduce accent only as far as the reference clip carries it; none report Indian-English WER or accent-preservation metrics (Svarah-style evaluation is absent).
7. **Evaluation itself is a gap.** In ZTTS2-Eval the Hindi ground-truth recordings score 13-15% WER, worse than several TTS systems, so ASR-based Hindi WER cannot rank good systems; no public benchmark covers Hinglish, Roman script, numerics or Indian English; no India-built open cloner (IndicF5, SPRING_F5, Maya2 cloning, Chatterbox-hi) has an independent SIM number. A credible released test set + human evaluation would be a contribution by itself.
8. **Latency / footprint.** Real-time CPU models with Hindi (Kokoro, Supertonic 3, Piper, Libra-TTS, Mithi) do not clone; cloning models were 20-70x slower than real time on this (shared) 4-core box at default step counts (section 4.0: F5 Small 151M RTF ~23, OmniVoice RTF ~70) or need a GPU (Maya2 RTF 0.13 on H100, VoxCPM2 RTF 0.30 on RTX 4090). The exceptions are brand new and unproven for Hindi: ZONOS3-Mini (ggml, ~100M active params) and `saryps-labs/pocket-tts-hindi` (109.5M). A small (< 200M) streaming Hindi/Hinglish cloner with normalisation would be alone in its class.
9. **Reference-transcript dependence.** F5-family models, OmniVoice (WER 81.6% without it) and VoxCPM2 "ultimate" mode need an exact transcript of the reference; Hindi auto-transcription via Whisper is error-prone, which silently degrades cloning. Transcript-free cloners (Chatterbox, ZONOS3, XTTS) avoid this.

---

## 6. Closed API competitors (brief)

Pricing below is from vendor pages or third-party summaries found by web search today; several sources conflict, so treat prices as indicative [3p unless noted].

| Product | Hindi / Hinglish claim | Pricing found |
|---|---|---|
| Sarvam Bulbul v3 | 11 Indian languages, native code-mixing / Hinglish | about Rs 30 per 10k characters |
| Sarvam Bulbul V4 Flash (latest, launched Sept-Oct 2026) | 10-11 languages incl. "English-Hindi", < 250 ms time to first audio | about Rs 20 per 10k characters |
| ElevenLabs v3 (a v4 is reported to exist; sources conflict) | Hindi among 70+ languages; top closed system in Hindi WER on Minimax-MLS (5.8%) | roughly $0.08-0.10 per 1k characters depending on plan |
| Cartesia Sonic 3.6 | 44 languages; Hindi plus Latin-script Hinglish; #1 on VoiceArena Hindi real-time list (1094) | about 1 credit per character; roughly $0.037 per 1k characters on Scale (competitor estimate) |
| Smallest.ai Lightning v3.1 / v3.1 Pro | Hindi and Indian English; Pro Hindi in preview | about Rs 14.5 ($0.175) per 10k characters; Pro about $0.195 per 10k |
| Google Chirp 3 HD | hi-IN and en-IN voices, instant custom voice (allow-listed) | $30 per 1M characters |
| Google Gemini TTS (3.8 Flash TTS preview) | multilingual incl. Hindi; best in AI4Bharat human study (Gemini 2.5 Pro TTS) | $0.50 per 1M input text tokens, $9 per 1M audio output tokens |
| Azure Neural / Dragon HD Omni | hi-IN, en-IN; multilingual HD voices | HD about $22 per 1M characters |
| Murf Falcon 2 | Hindi, Indian English; on VoiceArena (1021) | not found |
| Gnani Vachana | Indic languages, enterprise voice agents | not found |
| MiniMax Speech | Hindi (WER 6.96% on its own MLS test) | not checked |

No open TTS weights were found on Hugging Face for Sarvam, Smallest.ai, Krutrim or Gnani.

---

## 7. Verification status

- **Verified live today (API / page / source file):** every `gated`, licence, date and download figure in tables 1A-1C; all model-card facts tagged [live]; PyPI versions and `requires-python`; function signatures (read from the wheels pip installs: chatterbox-tts 0.1.7, omnivoice 0.2.1, voxcpm 2.0.3, f5-tts 1.2.0); the Chatterbox `t3_model="v3"` PyPI-vs-GitHub mismatch; ZTTS2-Eval numbers (from its JSON); VoxCPM README benchmark tables; arXiv 2604.21481 ranking.
- **Executed on this box today:** only what section 4.0 lists: F5-Hindi-24KHz cloning end to end (Python API); OmniVoice model load + reference-free generation (its cloning call was killed before completing); installs of f5-tts, omnivoice, chatterbox-tts. No output audio was listened to or scored.
- **Read from official instructions but NOT executed:** Chatterbox Multilingual inference, the `f5-tts_infer-cli` form, OmniVoice cloning to completion, XTTS-v2, VoxCPM2 on CPU, ZONOS3-Mini ggml build, SPRING_F5, Chatterbox-Multilingual-hi via Space code, Tharshan / pocket-tts-hindi / Aditya02 community models, Maya2.
- **Third-party or conflicting:** closed-API prices; VoiceArena scores (taken from the Maya2 card's reproduction); Maya2 metrics (vendor self-report); the numerics test on Maya2 (third-party LoRA card).
- **Recalled, not re-verified:** XTTS-v2 parameter count (~467M); F5-TTS Base parameter count (~330M as quoted by the SPRING card is live, upstream exact figure not re-checked).
- **Could not access:** gated repo files (IndicF5, Indic Parler-TTS, Indic-Speak, Orpheus Hindi) — card text only from public HTML pages.
