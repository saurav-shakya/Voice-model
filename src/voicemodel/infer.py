"""Inference: clone a voice from a short reference clip.

    python -m voicemodel.infer --ckpt runs/x/last.pt --ref ref.wav \\
        --ref-text "what the reference says" --text "नमस्ते, kal meeting hai." --out out.wav
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

from .audio import SAMPLE_RATE, LogMel, denormalize_mel, load_audio, mel_to_wav, normalize_mel
from .data.prepare import TARGET_PEAK, trim_silence
from .model import ModelConfig, VoiceModel
from .text import Lexicon, encode, normalize

MAX_REF_SECONDS = 12.0
MAX_CHUNK_CHARS = 160


def split_sentences(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split normalised text into chunks the model can say in one go."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    chunks: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_chars:  # very long sentence: break at a comma or space
            cut = max(sentence.rfind(", ", 0, max_chars), sentence.rfind(" ", 0, max_chars))
            cut = cut if cut > 0 else max_chars
            chunks.append(sentence[:cut].strip(" ,"))
            sentence = sentence[cut:].strip(" ,")
        if chunks and len(chunks[-1]) + len(sentence) + 1 <= max_chars // 2:
            chunks[-1] += " " + sentence  # merge very short neighbours
        else:
            chunks.append(sentence)
    return chunks


class Voice:
    """A loaded model. ``Voice.load(path).clone(text, ref_wav)`` returns audio."""

    def __init__(self, model: VoiceModel, device: str = "cpu", lexicon: Lexicon | None = None) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.lexicon = lexicon
        self.logmel = LogMel()

    @classmethod
    def load(cls, checkpoint: str | Path, device: str = "cpu", use_ema: bool = True) -> "Voice":
        state = torch.load(checkpoint, map_location="cpu")
        model = VoiceModel(ModelConfig(**state["config"]))
        model.load_state_dict(state["ema" if use_ema and "ema" in state else "model"])
        return cls(model, device)

    @classmethod
    def from_pretrained(cls, repo_id: str, filename: str = "model.pt", device: str = "cpu") -> "Voice":
        from huggingface_hub import hf_hub_download

        return cls.load(hf_hub_download(repo_id, filename), device)

    def _tokens(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids, tags = encode(text, self.lexicon, normalized=True)
        return torch.tensor(ids, device=self.device), torch.tensor(tags, device=self.device)

    def reference_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """Clean a reference waveform the same way training audio was cleaned."""
        wav = trim_silence(wav - wav.mean())[: int(MAX_REF_SECONDS * SAMPLE_RATE)]
        wav = wav * (TARGET_PEAK / wav.abs().max().clamp(min=1e-5))
        return normalize_mel(self.logmel(wav)).to(self.device)

    @torch.no_grad()
    def clone(self, text: str, ref_wav: torch.Tensor | str | None = None, ref_text: str | None = None,
              steps: int = 16, guidance: float = 2.0, speed: float = 1.0, seed: int | None = None,
              number_lang: str | None = None) -> torch.Tensor:
        """Speak ``text`` in the voice of ``ref_wav`` (a 24 kHz waveform or a file path).

        Giving ``ref_text`` (what the reference says) copies the voice much more
        closely. Returns a mono waveform at 24 kHz.
        """
        if seed is not None:
            torch.manual_seed(seed)
        if isinstance(ref_wav, (str, Path)):
            ref_wav = load_audio(str(ref_wav))
        ref_mel = self.reference_mel(ref_wav) if ref_wav is not None else None
        ref_ids = ref_tags = None
        if ref_mel is not None and ref_text:
            ref_ids, ref_tags = self._tokens(normalize(ref_text))
            if ref_ids.numel() == 0 or ref_ids.numel() + 1 > ref_mel.shape[0]:
                ref_ids = ref_tags = None  # transcript unusable: fall back to style only
        pause = torch.zeros(int(0.15 * SAMPLE_RATE))
        pieces: list[torch.Tensor] = []
        for chunk in split_sentences(normalize(text, number_lang)):
            ids, tags = self._tokens(chunk)
            if ids.numel() == 0:
                continue
            mel = self.model.synthesize(ids, tags, ref_mel, ref_ids, ref_tags, steps=steps,
                                        guidance=guidance, speed=speed)
            pieces += [mel_to_wav(denormalize_mel(mel), self.device).cpu(), pause]
        if not pieces:
            return torch.zeros(0)
        wav = torch.cat(pieces[:-1])
        return wav * min(1.0, TARGET_PEAK / wav.abs().max().clamp(min=1e-5).item())


def main() -> None:
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint file, or a Hugging Face repo id")
    ap.add_argument("--text", required=True)
    ap.add_argument("--ref", help="reference audio of the voice to clone")
    ap.add_argument("--ref-text", help="transcript of the reference (improves similarity)")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    voice = Voice.load(args.ckpt, device) if Path(args.ckpt).exists() else Voice.from_pretrained(args.ckpt, device=device)
    wav = voice.clone(args.text, args.ref, args.ref_text, args.steps, args.guidance, args.speed, args.seed)
    sf.write(args.out, wav.numpy(), SAMPLE_RATE)
    print(f"wrote {args.out} ({wav.numel() / SAMPLE_RATE:.2f} s)")


if __name__ == "__main__":
    main()
