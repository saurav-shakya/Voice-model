# Speech datasets for a zero-shot voice-cloning TTS: Hindi, Hinglish, Indian English

Research date: 2026-12-05. All Hugging Face facts below were pulled live from
`https://huggingface.co/api/datasets/<repo>` (anonymous), the dataset page / README, and
`https://datasets-server.huggingface.co` on that date.

Legend for the "how do I know" column:

- **V** = verified live today (API field, card text, page text, or HTTP probe)
- **E** = estimated by me from verified numbers (e.g. utterance count x mean duration from the datasets-server partial statistics, or bytes / bitrate)
- **R** = recalled from memory / paper, NOT re-verified today

`gated` values are the literal API value: `false`, `"auto"` (click-through form, instant approval), `"manual"` (owner approves by hand).

Note on access: the Hugging Face account connected to this session (`sauravssss`) is **not** yet on the access list of the gated AI4Bharat / ARTPARK repos (a token-authenticated read of `ARTPARK-IISc/Vaani` and `ai4bharat/indicvoices_r` returned "not in the authorized list"). The forms have to be accepted on the website before a token will work.

---

## 1. Master table

Hours columns: **Hi** = Hindi, **EnIN** = Indian-accented English, **CM** = Hindi-English code-mixed.

### 1a. Core, first-party corpora

| # | Dataset | Owner | Hours (Hi / EnIN / CM) | Speakers | Sample rate / quality | Transcripts | License (commercial?) | Location | `gated` |
|---|---|---|---|---|---|---|---|---|---|
| 1 | IndicVoices-R | AI4Bharat (IIT Madras) | Total 1,704 h, 22 langs (V). Hi ~70 h (E: 26,318 train utts x 9.63 s) / 0 / 0 | 10,496 total (V); Hindi several hundred (213 unique in the first 20% of rows, V) | 48 kHz, ASR crowd audio restored (demix + dereverb + enhance) (V) | Yes, verbatim + normalized (V) | CC-BY-4.0, commercial OK (V) | `ai4bharat/indicvoices_r` | `"auto"` (V) |
| 2 | IndicVoices | AI4Bharat | Total 23.7K h, 11.2K h transcribed (V, card update 2025-12-23). Hi ~650-800 h (E: 445,160 train segments) | 51K total (V) | Crowd, phone/app, read 8% / extempore 76% / conversational 15% (V); native rate R: 16 kHz | Yes (verbatim, normalized) | CC-BY-4.0, commercial OK (V) | `ai4bharat/IndicVoices` + ungated full-length tarballs (see sec. 3) | `"auto"` (V) |
| 3 | Rasa (expressive) | AI4Bharat | Total 1,145.44 h, 44 speaker-language pairs (V). Hi 50.83 h (27.05 F + 23.78 M) (V) | 2 Hindi voices (1 F, 1 M) (V) | 48 kHz mono studio, neutral + 6 Ekman emotions + commands + conversation + news + books (V) | Yes | CC-BY-4.0, commercial OK (V) | `ai4bharat/Rasa` | `"auto"` (V) |
| 4 | Kathbath (IndicSUPERB) | AI4Bharat | Total 1,684 h, 12 langs, 1,218 contributors (V). Hi ~135-150 h (E from 91,752 train utts; 150 h is R) | 1,218 total (V) | Read speech, crowd, phone mics; rate R: 16 kHz | Yes | Card metadata says cc-by-4.0, card body says CC0 (V, inconsistent). Either way commercial OK | `ai4bharat/Kathbath`; ungated tars on object store (sec. 3) | `"auto"` (V) |
| 5 | Shrutilipi | AI4Bharat | Total 6,400+ h, 12 langs (V). Hi ~1,620 h (R); 734,675 segments, 94.8 GB (V) | Unknown (radio newsreaders, few) | All India Radio news bulletins, broadcast quality, 16 kHz (R) | Yes (mined/aligned, not human-verified) | CC-BY-4.0 (V). Underlying audio is AIR broadcast: provenance risk for commercial use | `ai4bharat/Shrutilipi`; ungated full copy `skesiraju/Shrutilipi` | `"auto"` (V) |
| 6 | Svarah | AI4Bharat | 0 / 9.6 h / 0 (V) | 117 speakers, 65 districts, 19 states (V) | Crowd, read + spontaneous | Yes | Card body: CC BY 4.0; API license field is empty (V) | `ai4bharat/Svarah` (only `test` split, 6,656 rows, 1.1 GB) | `"auto"` (V) |
| 7 | Lahaja | AI4Bharat | 12.5 h Hi (multi-accent) (V) | 132 speakers, 83 districts (V) | Crowd, read + extempore | Yes | Card body CC BY 4.0, API field says `mit` (V, inconsistent) | `ai4bharat/Lahaja` (only `test`, 6,152 rows, 1.42 GB) | `"auto"` (V) |
| 8 | BhasaAnuvaad: NPTEL subset | AI4Bharat | EnIN: 1,586,872 English lecture segments (`en2indic`), hours not stated (V count). Hi: 521,028 Hindi lecture segments (`indic2en`/`hindi`), heavily code-mixed in practice | Hundreds of lecturers (R) | Lecture audio (YouTube/NPTEL), 16 kHz (R) | Yes, forced-aligned with `alignment_score` (V) | CC-BY-4.0 on the card (V); underlying NPTEL video licence is CC BY-SA / CC BY-NC-SA depending on course (R): check | `ai4bharat/NPTEL` (121 GB total) | `"auto"` (V) |
| 9 | BhasaAnuvaad: other subsets | AI4Bharat | `Spoken-Tutorial` hindi 36,613 segs (CM-heavy technical tutorials); `Mann-ki-Baat` hindi 19,357 segs + en2indic 22,494 segs; `WordProject` hindi 88,566 segs; `SeamlessAlign` hindi 1,021,145 segs; `UGCE-Resources` en2indic 163,121; `Vanipedia` en2indic 67,839 (all V counts) | Few (broadcast/narration) | Mixed web audio | Aligned | CC-BY-4.0 (V) | `ai4bharat/Spoken-Tutorial`, `ai4bharat/Mann-ki-Baat`, `ai4bharat/WordProject`, `ai4bharat/SeamlessAlign`, `ai4bharat/UGCE-Resources`, `ai4bharat/Vanipedia`, `ai4bharat/IndicVoices-ST` | all `"auto"` (V) |
| 10 | Rural Women ASR v2 | AI4Bharat | Hi ~87 h (E: 30,827 utts x 10.2 s); also Bhojpuri 33,616 utts | Rural women; 299 unique in first 5.9K rows (V) | 48 kHz WAV, mobile field recordings (V) | Yes, human-verified (V) | CC-BY-4.0 in README body; API license field empty (V) | `ai4bharat/Rural_Women_ASR_v2` (split `Hindi`, 31.4 GB) | `false` (V) |
| 11 | Vaani | ARTPARK + IISc (Google-funded) | Total 31,278 h, 156K speakers, 165 districts, 105 langs, 2,122 h transcribed (V). **Hi 14,923.7 h audio / 1,003.8 h transcribed. English 336.8 h audio / 22.5 h transcribed** (V: summed from the card tables) | 156,208 total (V) | Spontaneous image-prompted speech, phone; 16 kHz (V via mirror card) | Only the transcribed part | CC-BY-4.0, commercial OK (V) | `ARTPARK-IISc/Vaani` (7.21 TB; Hindi folder 1,705 GB, English 38.6 GB); `ARTPARK-IISc/Vaani-transcription-part` (Hindi 114.9 GB, English 2.6 GB) | `"auto"` (V) |
| 12 | SYSPIN_S1.0 | SPIRE Lab, IISc | **Hi 109.9 h human-checked (M 54:57:49 + F 54:54:44) + 9.4 h non-checked** (V, AIKosh page) | 2 Hindi voice artists (1 M, 1 F) (V) | Studio, 48 kHz 24-bit (V via search of IISc page) | Yes | CC-BY-4.0, commercial OK (V, AIKosh) | https://aikosh.indiaai.gov.in/home/datasets/details/iisc_syspin_s1_0_corpus.html (login needed); https://syspin.iisc.ac.in/datasets (JS app, not machine-readable). HF mirrors in 1b | n/a |
| 13 | LIMMITS'24 challenge data | SPIRE Lab, IISc | Hindi_F 17.2 GB, Hindi_M 18.8 GB; English_F 10.4 GB, English_M 10.9 GB (Indian English) (V sizes). ~40 h per speaker is R. Hindi voices overlap with SYSPIN: do not double count | 14 voices, 7 languages (V) | Studio, 48 kHz (R) | Yes | cc-by-4.0 per the mirror card (V) | `iAkashPaul/limmits-2024` (230.8 GB). Original `https://ee.iisc.ac.in/limmitsdataset/download/*.tar.gz` now returns **404** (V) | `false` (V) |
| 14 | IndicTTS (IIT Madras) | TTS Consortium / IIT Madras | Hi mono: card says 10.33 h (5.16 M + 5.18 F) but the hosted data measures ~26 h (E: 11,825 utts x 7.95 s; first 7,097 rows alone = 15.7 h). EnIN: ~200 h (E: 151,640 utts x 4.85 s) across the English recordings of all the regional speakers | 2 Hindi; ~26 for English (R); mirror has NO speaker column for English (V) | Studio, 48 kHz (V) | Yes | IITM EULA: perpetual, royalty-free, sub-licensable; licensee owns and may freely distribute/sell derivative works (V, read the licence PDF). AIKosh lists the Hindi female set as CC BY 4.0 (V). Commercial OK | `SPRINGLab/IndicTTS-Hindi` (8.2 GB), `SPRINGLab/IndicTTS-English` (78.2 GB). Official https://www.iitm.ac.in/donlab/indictts/database timed out from here (V: no response) | `false` (V) |
| 15 | OpenSLR 103 (MUCS subtask 1) | Microsoft / Navana et al. | Hi 95.05 h train + 5.55 h test (V) | 59 train + 19 test (V) | **8 kHz**, 16-bit, read stories (V) | Yes | Custom MSR licence; the licence link on the page is **dead (HTTP 502)** (V) | https://www.openslr.org/103/ (`Hindi_train.tar.gz` 4.4 GB) | n/a (open) |
| 16 | OpenSLR 104 (MUCS subtask 2) | IIT Bombay spoken tutorials via MUCS | **CM 89.86 h train + 5.18 h test** Hindi-English (V) | 251+ train, 30 test (V, from mirror) | 16 kHz, technical tutorial narration (V) | Yes, mixed-script (Devanagari + Roman English words) (V) | CC BY-SA 4.0 (V). Commercial allowed, share-alike applies | https://www.openslr.org/104/ (`Hindi-English_train.tar.gz` 7.3 GB, test 443 MB) | n/a (open) |
| 17 | OpenSLR 118 Gram Vaani | Gram Vaani / IIT Madras | Hi 100 h labelled train + 5 h dev + 3 h eval; ~1,000 h unlabelled (V) | Many (community radio callers) | Telephone MP3, 61% 8 kHz, 34% 44 kHz (V) | Crowd-sourced, variable accuracy (V) | Academic use free; **commercial use needs written permission** (V) | https://www.openslr.org/118/ | n/a (open) |
| 18 | NPTEL2020 Indian English | AI4Bharat (community) | EnIN 15,700 h, 6.2M chunks (V) | Thousands of lecturers | YouTube lecture audio, 3-10 s chunks (V) | NPTEL subtitles, WER ~14.5% vs manual (V) | "Creative Commons" YouTube licence (V); no explicit dataset licence | Torrent https://academictorrents.com/details/cc9dc56afd3055c7e0f021ec4f1824021558926c (1.1 TB); pure set 189 MB on GitHub releases | n/a |
| 19 | Numo Indic Speech (new, Oct 2026) | Poseidon AI | **Hi 1,314.6 h, 101,450 recordings**; total 3,845.5 h (bn/hi/ta/te) (V) | Pseudonymous speaker IDs, count not stated | Crowd scripted read speech, WAV, rate per recording; keeps code-switched English terms (V) | Yes + per-clip WER/CER + synthetic-speech score (V) | CC-BY-4.0, "including commercially" (V) | `psdn-ai/numo-indic-speech` (1.23 TB; config `hindi`, split `data`) | `"auto"` (V) |
| 20 | SPRING-INX Hindi | SPRING Lab, IIT Madras | Hi ~350-510 h (E/R; AIKosh package is 37.87 GB) | Many | 16 kHz, monologue + conversational, **code-mixed transcriptions** (V) | Yes | CC BY 4.0 (V, AIKosh) | https://aikosh.indiaai.gov.in/home/datasets/details/spring_inx_hindi.html (login). `https://asr.iitm.ac.in/dataset` returned 404 to curl (V). Not on the SPRINGLab HF org (V) | n/a |
| 21 | Google FLEURS | Google | Hi 6.66 h train + 0.71 dev + 1.34 test (V, computed from TSVs). **No `en_in` config exists; only `en_us`** (V) | Not labelled | 16 kHz read; FLEURS-R is a 24 kHz restored version | Yes | CC-BY-4.0 (V) | `google/fleurs` (config `hi_in`), `google/fleurs-r` | `false` (V) |
| 22 | Mozilla Common Voice Hindi | Mozilla | v22: 22.7 h total, 14.2 h validated, 352 speakers (V, computed from TSVs) | 352 (V) | Crowd MP3 | Yes | CC0 (V) | Official: Mozilla Data Collective only since Oct 2025; `mozilla-foundation/common_voice_*` HF repos are now **empty stubs** (V). Mirror: `fsicoli/common_voice_22_0` | mirror `false` (V) |
| 23 | GLOBE (V1 / V2 / V3) | Wang et al. (from Common Voice) | EnIN ~20-55 h (E: "India and South Asia" accent = 4.2% of first 35.8K V2 train rows, 9.5% of V2 test, 5.6% of V3 predicted accents). Total 535 h, 23,519 speakers, 164 accents (V) | Thousands | V2 44.1 kHz enhanced; V3 24 kHz unenhanced with UTMOS/SNR (V) | Yes | CC0 (V) | `MushanW/GLOBE_V2` (76 GB), `MushanW/GLOBE_V3` (349 GB), `MushanW/GLOBE` | `false` (V) |
| 24 | VCTK 0.92 | CSTR Edinburgh | ~44 h total, 110 speakers (V); Indian-accent speakers exist (p248 confirmed; p251, p376 R), about 1 h | 3 Indian (R) | 48 kHz studio (V) | Yes | CC BY 4.0 (V) | https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip ; `CSTR-Edinburgh/vctk` | `false` (V) |
| 25 | L2-ARCTIC v5.0 | TAMU / Iowa State | 27.1 h scripted total, 24 speakers (V); Hindi-L1 group = ASI, RRBI, SVBI, TNI (zips present V; mapping R), ~4.5 h | 4 Hindi-L1 | 44.1 kHz (V) | Yes | **CC BY-NC 4.0, non-commercial** (V) | `chikingsley/l2-arctic-release-v5.0` (`false`), `KoelLabs/L2Arctic` (`"auto"`) | see cell |
| 26 | YODAS v1 / v2 / v3 Hindi | ESPnet / CMU | v1: `hi000` 480.79 h manual-caption + `hi100` 2.75 h auto (V). v2: same videos, 24 kHz unsegmented (270 GB). **v3 (June 2026): Hindi folder 3.57 TB, ~60-70K h (E at mean 120 kbps Opus); first 60,830 videos alone total 14,105 h (V)** | Unknown (YouTube) | v1 16 kHz; v2 24 kHz; v3 WebM/Opus stereo, 92% effective >= 32 kHz (V) | YouTube captions; 95% of v3 are ASR tracks (V) | Card says cc-by-4.0 (v1/v2/v3); uploader-declared CC-BY videos (V). Legally commercial, practically provenance risk | `espnet/yodas` (redirects to `espnet/yodas1.1`), `espnet/yodas2` (to `yodas2.1`), `espnet/yodas3.1`; restored 24 kHz: `sarulab-speech/yodas2_sidon` (`hi000` 140 GB, CC-BY-3.0) | `false` (V) |
| 27 | Emilia / Emilia-YODAS | Amphion | **No Hindi.** Only DE, EN, FR, JA, KO, ZH folders (V, file listing). 101K h + 114K h | n/a | 24 kHz MP3 | Whisper-style | Emilia CC BY-NC 4.0; Emilia-YODAS CC BY 4.0 (V) | `Amphion/Emilia-Dataset` | `"auto"` (V) |
| 28 | AccentDB | Ahamad et al. (LREC 2020) | 4 Indian-English accents (Bangla, Malayalam, Odiya, Telugu), a few hours (R) | Few | 22 kHz (R) | Read prompts | CC BY-NC 4.0 (search result, not opened) | https://accentdb.github.io | n/a |
| 29 | IITG-HingCoS, VITB-HEBiC, IIIT-H / Blizzard / CMU / Microsoft code-mixed | various | Small (tens of hours at most) | - | Phone / lab | Yes | By request / unclear | HingCoS: request form at iitg.ac.in. `PalashJain/VITB-HEBiC_Code-switch_corpus` returned 401 anonymously (private or removed). **No downloadable "HiACC" corpus or open IIIT-H/Blizzard Hinglish TTS corpus was found** | - |

### 1b. Ready-made mirrors and community repos on Hugging Face (all checked live)

| Repo | What it actually is | Size / hours | License field | `gated` |
|---|---|---|---|---|
| `SPRINGLab/IndicVoices-R_Hindi` | Ungated copy of IndicVoices-R Hindi `train` (26,318 rows, same columns incl. `speaker_id`, `snr`, `c50`, `cer`, `duration`) | 46.6 GB, ~70 h (E) | none set (source is CC-BY-4.0) | `false` |
| `Aditya02/Vaani-Hindi-raw` | Ungated filter of Vaani: Hindi rows that have a human transcript, 661,593 rows, "about 1003.8 hours" (V, card). Uploaded 2026-12-02 | 115 GB | cc-by-4.0 | `false` |
| `psk/vaani-asr` | Vaani transcribed subset, 16 kHz, per-language configs (`hindi`, `english` 9,719 clips = 22.4 h, ...) | 39.9 GB | none set | `false` |
| `SayantanJoker/SYSPIN_Hindi_Male_TTS` | SYSPIN Hindi male, 24,495 utts | 15.8 GB, ~55 h (E) | none set | `false` |
| `nikk13/iisc_syspin_tts_hindi-female` | SYSPIN Hindi female, 21,616 train + 442 test | 28.3 GB, ~54 h (E) | none set | `false` |
| `Ritwika03/syspin_hindi_merged` | SYSPIN Hindi M+F with Parler-style quality tags; 43,140 / 2,318 / 930 | 129 GB | none set | `false` |
| `shiprocket-ai/hindi-hindi_syspin` | SYSPIN Hindi re-pack | - | none | `"manual"` |
| `iAkashPaul/limmits-2024` | LIMMITS'24 tars incl. `Hindi_F/M`, `English_F/M` | 230.8 GB | cc-by-4.0 | `false` |
| `dianavdavidson/MUCS-Hinglish` | OpenSLR 104 Hindi-English as parquet with `speaker_id`, `ratio_english_words`; 52,825 train / 3,136 test | 10 GB | cc-by-4.0 (source is CC BY-SA 4.0) | `false` |
| `ujs/hinglish` | OpenSLR 104 Hindi-English, tar.gz + CSV | 7.75 GB | none set | `false` |
| `agarwalayushi/hinglish` | Aggregate "Hinglish Concatenated Audio Dataset": 815,171 clips, 2,264+ h, 6,304 speakers. 521,028 clips are AI4Bharat NPTEL Hindi lecture segments (mislabelled "Spoken Tutorial"), plus Kathbath, IndicTTS, MUCS, CV17 Hindi, Mann Ki Baat, several small personal/Orpheus voice sets | 243 GB | cc-by-4.0 claimed; constituent licences vary ("See source") | `false` |
| `RidheshBhati/Codemixed_New` | Multi-language code-mix aggregate; configs `Hindi_English_Mixed_Speech` (looks like MUCS, >= 44 h) and `Hindi_English_TTS_Clean` (19,286 clips, 29.9 h, mixed Hindi / English / code-mixed) | 104 GB total | none set | `false` |
| `skbose/indian-english-nptel-v0` | NPTEL Indian-English with `speaker_name` (lecturer) column; 435,332 train + 108,835 test, ~1,165 h (E) | 129.5 GB | none set | `false` |
| `SPRINGLab/Hindi-1482Hrs` | Unlabelled-provenance Hindi ASR mix, 904,440 train utts, 16 kHz, ~1,330-1,480 h; no card text | 159 GB | none set | `false` |
| `collabora/hindi-asr-wds` | WebDataset Hindi ASR mix, no card | 491 GB | cc-by-4.0 | `false` |
| `skesiraju/Shrutilipi` | Full unfiltered Shrutilipi (8 langs incl. Hindi), arrow files | 983 GB | cc-by-4.0 | `false` |
| `kalita11/Hindi-TTS-corpus` | 24 kHz re-pack of Rasa + SYSPIN + IndicTTS Hindi, 17 speaker IDs | 19.9 GB | cc-by-4.0 | `false` |
| `taresh18/indic-speech` | 24 kHz EN+HI: LibriTTS-R + IndicVoices-R Hindi + SYSPIN; ~175 h, 806 speakers | 29.8 GB | cc-by-4.0 | `false` |
| `sulabhkatiyar/indic-tts-multilingual-prepared` | Rasa (22 voices) + 2 IndicTTS English voices, 611.5 h, tar shards | 217.5 GB | other (mixed) | `false` |
| `ViuAI/ViuAI_Hindi_TTS_50h` | 24 kHz slices of SYSPIN/IndicTTS/FLEURS/IndicVoices | 12 GB | none set | `false` |
| `fhai50032/asr-hindi`, `asr-en-hi-400h`, `asr-en-hi-100h` | 16 kHz ASR mixes (IndicVoices, Vaani, Kathbath, Numo, Lahaja, Svarah...) | 6-36 GB | other / cc-by-4.0 | `false` |
| `equal-ai/conversational-hindi-large` | Looks like an IndicVoices Hindi copy (same columns), 383,004 train, ~586 h (E) | 40.3 GB | none set | `false` |
| `shiprocket-ai/700hrs-hindi-english-hinglish-high-quality-tts-data` | One password-protected `voice_data.zip` | 197 GB | apache-2.0 | `"manual"` |
| `Sheeba2026/bharatvani-hindi-speech-corpus` | "205-hour studio" corpus, proprietary commercial licence | 59 GB | other | `"manual"` |
| `naradatum/hinglish-code-switched-conversations-v1` | Tiny sample, 0.12 GB | - | cc-by-nc-4.0 | `"manual"` |
| `keplersystems/PAARI-Hindi-TTS` | PAARI articles as TTS chunks, 10,680 rows | 23 GB | none set | `"manual"` |
| `SpeechDataAI/hindi-conversational-speech` | Card only; 2,000 h sold commercially, no audio on HF | 0 | commercial | `false` |
| `HumynLabs/*-hinglish-audio` | 20 clips each (0.1 h) | tiny | cc-by-4.0 | `false` |
| `byan/cs-fleurs` | CS-FLEURS, 300 h read + synthetic code-switch, 52 langs | 40.7 GB | cc-by-nc-4.0 | `false` |
| `Praxel/codeswitch-pairs-lase-indian` | 1,600 **synthetic** ElevenLabs clips | 0.3 GB | cc-by-4.0 | `false` |
| `ai4bharat/IndicCMix` | TEXT resource: 104,800 Hindi rows with English / native-script code-mixed / full native / romanized-casual versions; audio is F5-TTS **English** only | 37.7 GB | mit | `"auto"` |
| `ai4bharat/SpeechArenaBench` | TTS human-preference benchmark, 10 langs incl. `hi`; normalized / symbolic / code-mixed prompt subsets, 7 systems | 259 GB (hi 34.9 GB) | mit | `"auto"` |
| `ARTPARK-IISc/Vaani-Benchmark-V1.0` | Test-only benchmark, configs `Hindi` (1.2 GB), `English` (0.3 GB) | - | cc-by-4.0 | `"auto"` |

Repo ids that do **not** exist (API returned 401 "Invalid username or password", which is what HF returns for missing/private repos): `ai4bharat/BhasaAnuvaad` (it is split into the per-source repos in row 8-9), `ai4bharat/indic-tts`, `ai4bharat/Kathbath_Hard`, `SPRINGLab/IndicTTS_Hindi` (the Hindi repo uses a hyphen: `SPRINGLab/IndicTTS-Hindi`; other languages use an underscore), `Shekharmeena/Hindi-Female-Single-Speaker-High-Quality-Speech`.

---

## 2. Per-dataset notes (configs, splits, sizes, caveats)

`datasets-server /splits` fails for every gated repo with "not accessible without authentication" (V for all 15 gated repos I tried). Config/split names for those come from `cardData.dataset_info` in the API.

**IndicVoices-R** (`ai4bharat/indicvoices_r`, lastModified 2025-03-06, 1.05 TB total)
- Load: `load_dataset("ai4bharat/indicvoices_r", "Hindi")`; splits `train` (26,318) and `test` (376). Hindi config download 47.2 GB.
- Columns: `text`, `verbatim`, `normalized`, `speaker_id`, `scenario`, `gender`, `age_group`, `state`, `district`, `audio` (48 kHz), `utterance_pitch_mean/std`, `snr`, `c50`, `speaking_rate`, `cer`, `duration`.
- 93.25% extempore. The `test` split is the paper's zero/few/many-shot speaker benchmark.
- The GitHub README still advertises `https://indic-tts-public.objectstore.e2enetworks.net/data/ivr/<Language>.tar.gz`: that URL now returns **403** (V). HF is the only official route.

**IndicVoices** (`ai4bharat/IndicVoices`, lastModified 2026-06-15, 745 GB)
- Config `hindi`; splits `train` (445,160) and `valid` (5,530); 36.3 GB download.
- Full-length (unsegmented) recordings with per-file JSON are on an open object store, no token needed: `https://iv-release.objectstore.e2enetworks.net/dmu_release/v{1..5}_Hindi_train.tgz` = 14.3 + 17.9 + 54.7 + 41.6 + 21.6 GB = 150 GB (V: all five return HTTP 200 with those content-lengths).
- Text-only companion: `ai4bharat/indicvoices-cleaned` (ungated, Gemini-cleaned transcripts, split `hin_Deva`).

**Rasa** (`ai4bharat/Rasa`, lastModified 2026-06-06, 388 GB)
- Config `Hindi`; `train` (25,713) / `test` (2,858); 17.65 GB. Columns: `filename`, `text`, `language`, `gender`, `style`, `duration`, `audio`.
- Only 2 voices per language: excellent for expressiveness and audio quality, useless for speaker diversity.

**Kathbath** (`ai4bharat/Kathbath`)
- Config `hindi`; `train` (91,752) / `valid` (3,151); 16.55 GB.
- Ungated originals (all 12 languages in one tar): `https://objectstore.e2enetworks.net/indic-superb/kathbath/clean/train_audio.tar` (91 GB), `valid_audio.tar` (3.6 GB), `testkn_audio.tar`, `testunk_audio.tar`, `transcripts_n2w.tar` (V: 200).

**Shrutilipi**: config `hindi`, split `train` (734,675), 94.8 GB. Newsreader speech: narrow style, few speakers, alignment-mined transcripts.

**Vistaar bundles** (AI4Bharat, MIT for the repo): ungated zips of the Hindi+11 language training sets in one normalised format: `https://indicwhisper.objectstore.e2enetworks.net/vistaar/{kathbath,kathbath_noisy,commonvoice,fleurs,indictts,mucs,gramvaani}.zip` (V: 200; mucs 3.7 GB, indictts 20 GB, kathbath 9.2 GB). Each inner dataset keeps its own licence.

**BhasaAnuvaad / NPTEL** (`ai4bharat/NPTEL`): `load_dataset("ai4bharat/NPTEL", "en2indic", split="en2indic")` for Indian-English lectures (46 GB); `load_dataset("ai4bharat/NPTEL", "indic2en", split="hindi")` for Hindi lectures. Gate asks Name / Email / Affiliation / Position.

**Vaani** (`ARTPARK-IISc/Vaani`, lastModified 2026-09-17)
- `load_dataset("ARTPARK-IISc/Vaani", "Hindi", token=...)` (config per language since the 2026 re-layout; also per-district folders). The card's snippet spells it `ARTPARK-IISc/VAANI`.
- For TTS only the transcribed part matters: `ARTPARK-IISc/Vaani-transcription-part`, config `Hindi`, splits `train` / `validation` / `test`.
- 93% of the Hindi audio (13,900 h) has no transcript: usable for SSL/codec pretraining or after pseudo-labelling.

**SYSPIN / LIMMITS**: official distribution moved to AIKosh (government portal, account required). The old `ee.iisc.ac.in/limmitsdataset` links are dead. Mirrors in 1b work anonymously.

**IndicTTS**: `SPRINGLab/IndicTTS-Hindi` columns `audio`, `text`, `gender`. `SPRINGLab/IndicTTS-English` has only `audio`, `text`: no speaker or gender label, so speakers must be recovered by clustering before it can be used for voice-cloning pairs. Hindi transcripts contain prosodic commas and occasional split words ("गं धर्व").

**OpenSLR 104**: text is mixed-script (Devanagari with Roman English words), e.g. "जब ऊपर की सारी conditions fail हो जाएँगी". Domain is narrow (software tutorials). The `subtask2_blindtest_wReadme.tar.gz` (1.0 GB) is an extra test set.

**Numo Indic Speech**: recordings average ~47 s (long read passages), so segmentation/alignment is needed. Has `wer`, `cer`, `synthetic_suspicion_score`, `sample_rate_hz`, `num_channels` per row for filtering.

**GLOBE**: filter `accent == "India and South Asia (India, Pakistan, Sri Lanka)"` (V2/V1) or `predicted_accent` / `common_voice_accents` (V3). Note the label lumps Pakistan and Sri Lanka in.

**YODAS v3**: `hf download espnet/yodas3.1 --repo-type dataset --include "data/hi/*"`; metadata config `hi_metadata`. Raw long-form YouTube with music/noise: needs a full Emilia-style pipeline (separation, diarization, VAD, ASR re-transcription, DNSMOS filter). Hindi YouTube audio is naturally Hinglish-heavy, so this is the largest potential code-mixed source.

---

## 3. Ungated, downloadable right now without a token

Each line was confirmed today with an anonymous ranged GET (`curl -r 0-1023 -L`): Hugging Face answered 302 (307 for renamed repos) and the CDN returned 206 with 1,024 bytes; non-HF hosts answered 200/206 directly.

| Dataset | Working example URL |
|---|---|
| IndicVoices-R Hindi (mirror) | https://huggingface.co/datasets/SPRINGLab/IndicVoices-R_Hindi/resolve/main/data/train-00000-of-00010.parquet |
| IndicVoices Hindi full-length audio (official object store) | https://iv-release.objectstore.e2enetworks.net/dmu_release/v1_Hindi_train.tgz |
| IndicTTS Hindi | https://huggingface.co/datasets/SPRINGLab/IndicTTS-Hindi/resolve/main/data/train-00000-of-00010.parquet |
| IndicTTS Indian English | https://huggingface.co/datasets/SPRINGLab/IndicTTS-English/resolve/main/data/train-00000-of-00028.parquet |
| Vaani Hindi, transcribed 1,004 h (mirror) | https://huggingface.co/datasets/Aditya02/Vaani-Hindi-raw/resolve/main/data/train-00000.parquet |
| Vaani transcribed incl. English (mirror) | https://huggingface.co/datasets/psk/vaani-asr/resolve/main/english/train-00000-of-00006.parquet |
| Rural Women ASR v2 (official AI4Bharat) | https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2/resolve/main/data/Bhojpuri-00000-of-00069.parquet |
| LIMMITS'24 Hindi / Indian English studio | https://huggingface.co/datasets/iAkashPaul/limmits-2024/resolve/main/Hindi_F.tar.gz |
| SYSPIN Hindi male | https://huggingface.co/datasets/SayantanJoker/SYSPIN_Hindi_Male_TTS/resolve/main/data/train-00000-of-00035.parquet |
| SYSPIN Hindi female | https://huggingface.co/datasets/nikk13/iisc_syspin_tts_hindi-female/resolve/main/data/train-00000-of-00056.parquet |
| Rasa (re-pack incl. Hindi, 24 voices) | https://huggingface.co/datasets/sulabhkatiyar/indic-tts-multilingual-prepared/resolve/main/data/rasa/008474450b57875e89baff02/00000.tar |
| Kathbath (official object store) | https://objectstore.e2enetworks.net/indic-superb/kathbath/clean/valid_audio.tar |
| Vistaar bundles (MUCS, Gram Vaani, IndicTTS, Kathbath...) | https://indicwhisper.objectstore.e2enetworks.net/vistaar/mucs.zip |
| Shrutilipi full (mirror) | https://huggingface.co/datasets/skesiraju/Shrutilipi/resolve/main/bengali/data-00000-of-00157.arrow |
| OpenSLR 104 Hindi-English code-switched | https://openslr.trmal.net/resources/104/Hindi-English_test.tar.gz |
| OpenSLR 104 as parquet | https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish/resolve/main/data/train-00000-of-00023.parquet |
| OpenSLR 104 (older mirror) | https://huggingface.co/datasets/ujs/hinglish/resolve/main/data/test.tar.gz |
| OpenSLR 103 Hindi (8 kHz) | https://openslr.trmal.net/resources/103/Hindi_test.tar.gz |
| OpenSLR 118 Gram Vaani | https://openslr.trmal.net/resources/118/GV_Dev_5h.tar.gz |
| Hinglish aggregate 2,264 h | https://huggingface.co/datasets/agarwalayushi/hinglish/resolve/main/data/train-00000-of-00816.parquet |
| Code-mix aggregate | https://huggingface.co/datasets/RidheshBhati/Codemixed_New/resolve/main/checkpoint_hub.json |
| NPTEL Indian English with speaker names | https://huggingface.co/datasets/skbose/indian-english-nptel-v0/resolve/main/data/test-00000-of-00054.parquet |
| NPTEL2020 pure (manually annotated) set | https://github.com/AI4Bharat/NPTEL2020-Indian-English-Speech-Dataset/releases/download/v0.1/nptel-pure-set.tar.gz |
| GLOBE V2 | https://huggingface.co/datasets/MushanW/GLOBE_V2/resolve/main/data/test-00000-of-00002.parquet |
| GLOBE V3 | https://huggingface.co/datasets/MushanW/GLOBE_V3/resolve/main/data/dev-00000-of-00003.parquet |
| FLEURS hi_in | https://huggingface.co/datasets/google/fleurs/resolve/main/data/hi_in/audio/dev.tar.gz |
| FLEURS-R hi_in | https://huggingface.co/datasets/google/fleurs-r/resolve/main/data/hi_in/audio/dev.tar.gz |
| Common Voice 22 Hindi (mirror) | https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/main/audio/hi/train/hi_train_0.tar |
| YODAS v1 Hindi | https://huggingface.co/datasets/espnet/yodas/resolve/main/data/hi000/audio/00000000.tar.gz |
| YODAS v2 Hindi | https://huggingface.co/datasets/espnet/yodas2/resolve/main/data/hi000/audio/00000000.tar.gz |
| YODAS v3 Hindi | https://huggingface.co/datasets/espnet/yodas3.1/resolve/main/data/hi/audio/0000.tar |
| YODAS2-Sidon Hindi (restored 24 kHz) | https://huggingface.co/datasets/sarulab-speech/yodas2_sidon/resolve/main/hi000/train-00000.tar.gz |
| VCTK 0.92 | https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip |
| L2-ARCTIC (Hindi-L1 speaker ASI) | https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/ASI.zip |
| Hindi studio 24 kHz re-pack | https://huggingface.co/datasets/kalita11/Hindi-TTS-corpus/resolve/main/data/train-00000-of-00015.parquet |
| EN+HI 24 kHz re-pack | https://huggingface.co/datasets/taresh18/indic-speech/resolve/main/data/test-00000-of-00001.parquet |
| SPRINGLab Hindi 1,482 h (16 kHz) | https://huggingface.co/datasets/SPRINGLab/Hindi-1482Hrs/resolve/main/data/train-00000-of-00035.parquet |
| collabora Hindi ASR WebDataset | https://huggingface.co/datasets/collabora/hindi-asr-wds/resolve/main/train/audio_0.tar |

Confirmed **blocked** without a token (HTTP 401 on a data file): `ai4bharat/indicvoices_r`, `ai4bharat/Rasa`. Same gate applies to every `"auto"` repo in section 1.

Caveat on mirrors: a third-party ungated copy of a gated CC-BY corpus is legal to redistribute under CC-BY, but it carries no guarantee of completeness or of matching the current official version, and several have no licence field. For anything going into a commercial model, take the official gated copy (the `"auto"` gate is a form, not a review) and use mirrors only to start work immediately.

---

## 4. Recommended training mix

Hour figures are raw available hours; expect to keep roughly 40-60% of crowd data after quality filtering (SNR / DNSMOS / bandwidth / ASR-agreement). "Tier A" is clean, wide-band speech suitable as a reconstruction target; "Tier B" is 16 kHz crowd speech that gives speaker and prosody diversity.

### (a) Commercially-clean model

Only CC-BY-4.0 / CC0 / the IITM EULA, taken from the owners' own distributions.

| Bucket | Datasets | Raw hours |
|---|---|---|
| Hindi, Tier A (studio / restored, 48 kHz) | IndicVoices-R Hindi ~70; Rasa Hindi 50.8; SYSPIN Hindi 110 (+9 unchecked); IndicTTS Hindi 10-26 | **~240-265 h** |
| Hindi, Tier B (crowd, mostly 16 kHz) | Numo Hindi 1,315; Vaani Hindi transcribed 1,004; IndicVoices Hindi ~650-800; Kathbath Hindi ~140; Rural Women Hindi ~87; SPRING-INX Hindi ~350-510; Common Voice Hindi 14 | **~3,560-3,870 h** raw, plan on ~1,500-2,000 h after filtering |
| Hindi, optional | Shrutilipi Hindi ~1,620 h (newsreader style; AIR broadcast provenance, get a legal view first) | +1,620 h |
| Hinglish / code-mixed | OpenSLR 104 Hindi-English 89.9 h (CC BY-SA: allowed, but confirm share-alike position with counsel); AI4Bharat `Spoken-Tutorial` hindi 36.6K segments; AI4Bharat `NPTEL` indic2en hindi 521K segments (~1,000-1,400 h E, lecture Hinglish, check NPTEL course licences); the code-mixed fraction inside Numo, SPRING-INX and IndicVoices conversational | **~90 h** fully certain, **~1,000-1,500 h** lecture-style |
| Indian English | IndicTTS English ~200 (studio); LIMMITS'24 English M+F (studio, ~50-80 R); AI4Bharat `NPTEL` en2indic (1.59M segments; take a 500-1,000 h filtered subset); GLOBE India/South-Asia ~20-55 (CC0); Vaani English transcribed 22.5; VCTK Indian speakers ~1 | **~800-1,350 h** |
| General English backbone (so English phonetics do not rest on lecture audio) | LibriTTS-R, Emilia-YODAS EN (both CC BY 4.0), HiFiTTS-2 (CC BY 4.0) | as budget allows |
| Unlabelled, for codec / SSL pretraining | Vaani Hindi untranscribed 13,900 h; Vaani English 314 h | optional |

Things specific to this build:
- **Roman-script Hinglish has no speech corpus.** Every code-mixed speech set found uses Devanagari with embedded Roman English words (mixed-script). Roman-script Hinglish training text has to be produced by romanising the Devanagari side of existing transcripts (e.g. with a transliteration model) and training on both renderings of the same audio. `ai4bharat/IndicCMix` (MIT) supplies 104,800 parallel Hindi sentences in English / mixed-script / full Devanagari / casual Roman form to train and test that text front-end.
- **Voice cloning needs speaker labels.** Good: IndicVoices-R, IndicVoices, Kathbath, Rural Women, Numo, OpenSLR 104 (via the `dianavdavidson` parquet), GLOBE, skbose NPTEL (lecturer name). Missing: IndicTTS-English mirror, Shrutilipi, Vaani mirrors, most aggregates.
- Tier A Hindi is only ~250 h from roughly 500 distinct voices, and 160 h of it comes from 4 voices (Rasa + SYSPIN). Cap those 4 voices' sampling weight or the model will collapse towards them.

### (b) Research-only model

Everything in (a), plus:

| Bucket | Added datasets | Raw hours |
|---|---|---|
| Hindi | YODAS v1 `hi000` 481 h (or the Sidon-restored 24 kHz copy); YODAS v3 Hindi ~60-70K h raw YouTube (realistically 5-15K h after an Emilia-style pipeline); Gram Vaani 100 h labelled + 1,000 h unlabelled (telephone); `SPRINGLab/Hindi-1482Hrs`; `collabora/hindi-asr-wds`; OpenSLR 103 only as 8 kHz text/prosody data | +1,600 h curated, +5-15K h mined |
| Hinglish | `agarwalayushi/hinglish` 2,264 h (convenient single download, mixed licences); `RidheshBhati/Codemixed_New` Hindi-English configs; Hinglish mined from YODAS v3 Hindi; CS-FLEURS (CC BY-NC, partly synthetic) | +2,000 h curated |
| Indian English | NPTEL2020 full 15,700 h or `skbose/indian-english-nptel-v0` ~1,165 h with speaker names; L2-ARCTIC Hindi-L1 ~4.5 h (CC BY-NC); AccentDB (CC BY-NC); Emilia EN (CC BY-NC) as backbone | +1,200 to 15,700 h |

Approximate totals: (a) ~250 h Tier-A Hindi + 1.5-2K h Tier-B Hindi + ~1-1.5K h code-mixed + ~0.8-1.3K h Indian English. (b) adds roughly 2K h curated Hindi/Hinglish, 1-15K h Indian English lectures, and an optional 5-15K h mined Hindi YouTube.

### Hold out for evaluation (never train on these)

| Target | Eval sets |
|---|---|
| Hindi intelligibility / WER | FLEURS `hi_in` test (418 utts, 1.34 h); Kathbath `testkn` / `testunk`; Vaani-Benchmark-V1.0 `Hindi` |
| Hindi zero-shot speaker similarity | IndicVoices-R `Hindi` `test` split (376 utts, built as the zero/few/many-shot benchmark); Lahaja (12.5 h, 132 speakers from 83 districts) for accent-diverse prompts; plus a speaker-disjoint slice (about 50 speakers) carved from IndicVoices-R before training |
| Hindi expressiveness | Rasa `Hindi` `test` (2,858 utts) |
| Hinglish | OpenSLR 104 Hindi-English test (5.18 h, 30 speakers) and blind test for mixed-script; SpeechArenaBench `hi` code-mixed and symbolic prompt subsets, which also give human-preference scores for 7 commercial/open systems to compare against; a Roman-script prompt set sampled from IndicCMix `romanized_casual` |
| Indian English | Svarah (9.6 h, 117 speakers, test-only by design); NPTEL2020 pure set (1K manually transcribed chunks); GLOBE V2 `test` India/South-Asia rows (480); Vaani-Benchmark-V1.0 `English` |

Svarah and Lahaja are published benchmarks: note that some of the community aggregates (`fhai50032/*`) include them, so check for leakage if any aggregate is used.

---

## 5. Surprises, traps, dead links

1. **Emilia has no Hindi** (and Emilia-YODAS has none either): six languages only.
2. **FLEURS has no `en_in`**: the only English config is `en_us`.
3. **Mozilla Common Voice left Hugging Face** in October 2025; the `mozilla-foundation/*` repos are 2-file stubs. Hindi is tiny anyway (14 h validated, and the official `train` split has 3 speakers).
4. **OpenSLR 103 Hindi is 8 kHz** and its licence link is dead (502). Not usable as TTS audio.
5. **Dead links**: IndicVoices-R object-store URLs from its GitHub README (403); LIMMITS `ee.iisc.ac.in/limmitsdataset` (404); `asr.iitm.ac.in/dataset` (404 to curl); `www.iitm.ac.in/donlab/indictts` (no response from this network). SYSPIN and SPRING-INX now live on AIKosh behind a login.
6. **`ai4bharat/BhasaAnuvaad` is not a repo**; the corpus is spread over 8 separate gated repos.
7. **Licence metadata disagreements on official cards**: Kathbath (cc-by-4.0 tag vs CC0 text), Lahaja (mit tag vs CC BY 4.0 text), Svarah (no tag vs CC BY 4.0 text). All still permit commercial use.
8. **IndicTTS Hindi card understates its size**: says 10.33 h, the hosted parquet measures about 26 h.
9. **IndicTTS licence is friendlier than its reputation**: the EULA grants a perpetual, royalty-free, sub-licensable licence and lets the licensee own and sell derivative works. (Read from the copy of `license.pdf` hosted in `thennal/indic_tts_ml`; the IITM original was unreachable.)
10. **Aggregates launder licences**: `agarwalayushi/hinglish` is tagged CC-BY-4.0 but includes sources marked only "See source", small personal voice sets, and "Orpheus TTS" sets that may be synthetic; its biggest component is mislabelled. Several "Hinglish TTS" repos are synthetic (ElevenLabs / F5-TTS output) or password-protected zips.
11. **Gram Vaani and L2-ARCTIC / AccentDB / original Emilia are non-commercial**; OpenSLR 104 is share-alike.
12. **New in 2026 and worth having**: Numo Indic Speech (1,315 h Hindi, explicitly commercial CC-BY), YODAS v3 (3.57 TB of Hindi), Vaani phase 2 with per-language configs (1,004 h transcribed Hindi), SpeechArenaBench and IndicCMix from AI4Bharat, and an ungated Vaani-Hindi mirror uploaded three days ago.
13. **No open, human-recorded, studio-quality Hinglish TTS corpus exists** as of today. The code-mixed bucket is 90 h of tutorial narration plus lecture audio; everything else must come from mining or from the code-mixed fraction of Hindi corpora.

---

## 6. What was verified versus recalled

Verified live today: every `gated` value, licence tag, lastModified date, config/split name, row count and byte size quoted from Hugging Face; card statements for IndicVoices-R, IndicVoices, Rasa (incl. the Hindi 27.05 + 23.78 h rows), Kathbath, Shrutilipi, Svarah, Lahaja, Vaani (Hindi/English hours summed from its two tables), Numo, IndicCMix, SpeechArenaBench, GLOBE, Emilia, YODAS; OpenSLR 103/104/118 page text and file sizes; SYSPIN hours and licence and the IndicTTS / SPRING-INX CC-BY listings on AIKosh; the IndicTTS EULA text; Common Voice 22 Hindi and FLEURS hi_in hours (computed from their metadata TSVs); every URL in section 3; every dead link in section 5.

Estimated (marked E): per-language hours derived from utterance counts and partial-index mean durations (IndicVoices-R Hindi, IndicVoices Hindi, Kathbath Hindi, IndicTTS, Rural Women, NPTEL mirrors, SYSPIN mirrors), GLOBE Indian-accent share, YODAS v3 Hindi total.

Recalled, not re-verified (marked R): Shrutilipi Hindi 1,620 h; Kathbath Hindi 150 h and 16 kHz; IndicVoices native sample rate; LIMMITS ~40 h per speaker; VCTK Indian speaker IDs beyond p248; L2-ARCTIC speaker-to-L1 mapping; AccentDB details; NPTEL underlying course licences; SPRING-INX Hindi hour figure.
