"""Audio front end: 24 kHz log-mel spectrograms compatible with the Vocos vocoder."""

from __future__ import annotations

import torch
import torchaudio
from torch import nn

SAMPLE_RATE = 24_000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 100
FRAMES_PER_SECOND = SAMPLE_RATE / HOP_LENGTH

# Rough mean and standard deviation of log-mel values over peak-normalised speech, used to
# bring the flow-matching target close to unit scale.
MEL_MEAN = -2.0
MEL_STD = 3.5


class LogMel(nn.Module):
    """Same features as ``vocos.feature_extractors.MelSpectrogramFeatures``."""

    def __init__(self) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS,
            center=True, power=1,
        )

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """``wav`` [..., samples] in [-1, 1] -> log-mel [..., frames, N_MELS]."""
        mel = self.mel(wav).clamp(min=1e-7).log()
        return mel.transpose(-1, -2)


def normalize_mel(mel: torch.Tensor) -> torch.Tensor:
    return (mel - MEL_MEAN) / MEL_STD


def denormalize_mel(mel: torch.Tensor) -> torch.Tensor:
    return mel * MEL_STD + MEL_MEAN


def load_audio(path: str, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """Read an audio file as mono float32 at ``sample_rate``; returns [samples]."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).mean(dim=1)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav


_vocoder = None


def load_vocoder(device: str | torch.device = "cpu"):
    """The pretrained Vocos mel-to-waveform model (MIT licence), cached."""
    global _vocoder
    if _vocoder is None:
        from vocos import Vocos

        _vocoder = Vocos.from_pretrained("charactr/vocos-mel-24khz").eval()
    return _vocoder.to(device)


@torch.no_grad()
def mel_to_wav(mel: torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    """Log-mel [frames, N_MELS] or [batch, frames, N_MELS] -> waveform."""
    single = mel.dim() == 2
    if single:
        mel = mel.unsqueeze(0)
    wav = load_vocoder(device).decode(mel.transpose(1, 2).to(device))
    return wav[0] if single else wav
