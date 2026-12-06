"""Objective metrics for synthesised speech.

* intelligibility - transcribe with Whisper and compare with the input text
  (word and character error rate);
* speaker similarity - cosine similarity between speaker embeddings of the
  reference clip and the output (ECAPA-TDNN speaker-verification model; two
  recordings of one speaker score about 0.7 or more, two different speakers
  about 0.3 or less);
* speed - real-time factor, measured by whoever generated the audio.

Error rates for Hindi and Hinglish are computed on a script-neutral form:
both sides are romanised and spelling variants are collapsed, so "मीटिंग",
"meeting" and "miting" are not counted as three different words.
"""

from __future__ import annotations

import re

import torch

from ..text import normalize, romanize

_ASR = None
_SPK = None


def canonical(text: str, bucket: str) -> str:
    """Comparable form of a sentence: lower-case, no punctuation, script-neutral for Hindi."""
    text = normalize(text)
    text = re.sub(r"[.,?!'\-]", " ", text)
    if bucket != "en_in":
        text = romanize(text)
        # Collapse common spelling variants of the same sound.
        for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v"), ("ph", "f"), ("chh", "ch"),
                     ("z", "j"), ("q", "k"), ("ai", "e"), ("au", "o")):
            text = text.replace(a, b)
        text = re.sub(r"(.)\1", r"\1", text)      # doubled letters
        text = re.sub(r"n(?=\s|$)", "", text)     # final nasal: "hain" / "hai", "nahin" / "nahi"
        text = re.sub(r"(?<=[bcdgjkpt])h", "", text)  # aspiration is spelled inconsistently
    return re.sub(r"\s+", " ", text).strip()


def error_rates(reference: str, hypothesis: str, bucket: str) -> dict[str, float]:
    import jiwer

    ref, hyp = canonical(reference, bucket), canonical(hypothesis, bucket)
    if not hyp:
        return {"wer": 1.0, "cer": 1.0}
    return {"wer": min(1.0, jiwer.wer(ref, hyp)), "cer": min(1.0, jiwer.cer(ref, hyp))}


def transcribe(wav_path: str, bucket: str, model_size: str = "large-v3-turbo") -> str:
    """Whisper transcript. Hindi and Hinglish are decoded as Hindi, English as English."""
    global _ASR
    if _ASR is None:
        from faster_whisper import WhisperModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _ASR = WhisperModel(model_size, device=device, compute_type="float16" if device == "cuda" else "int8")
    import soundfile as sf
    import torchaudio

    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    audio = torchaudio.functional.resample(torch.from_numpy(data).mean(1), sr, 16_000).numpy()
    segments, _ = _ASR.transcribe(audio, language="en" if bucket == "en_in" else "hi", beam_size=5,
                                  condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments)


def speaker_embedding(wav: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Unit-length speaker embedding of a mono waveform."""
    global _SPK
    import torchaudio

    if _SPK is None:
        from huggingface_hub import snapshot_download
        from speechbrain.inference.speaker import EncoderClassifier

        # ECAPA-TDNN trained on VoxCeleb. (WavLM-base-plus-sv was tried first and
        # scored two different men at 0.93, too close to the 0.97 of one speaker.)
        source = snapshot_download("speechbrain/spkrec-ecapa-voxceleb")
        _SPK = EncoderClassifier.from_hparams(source=source, savedir=source, run_opts={"device": "cpu"})
    if sample_rate != 16_000:
        wav = torchaudio.functional.resample(wav, sample_rate, 16_000)
    with torch.no_grad():
        emb = _SPK.encode_batch(wav[None]).squeeze()
    return torch.nn.functional.normalize(emb, dim=-1)


def speaker_similarity(wav_a: torch.Tensor, sr_a: int, wav_b: torch.Tensor, sr_b: int) -> float:
    return float(speaker_embedding(wav_a, sr_a) @ speaker_embedding(wav_b, sr_b))
