"""Export a checkpoint to ONNX so it runs without PyTorch (for example in a browser).

    python -m voicemodel.export_onnx --ckpt checkpoints/cpu_small.pt --out onnx

The website (``web/models`` in https://github.com/saurav-shakya/Kantha) serves
these files.

Writes five graphs and a small JSON file:

    mel.onnx      waveform [1, samples]              -> normalised log-mel [1, frames, 100]
    style.onnx    reference mel [1, frames, 100]     -> style vector [1, style_dim]
    text.onnx     ids, tags [1, tokens], style       -> h, mu [1, tokens, .], log_dur [1, tokens]
    decoder.onnx  x, prompt, text [b, frames, .], t [b], style [b, .] -> velocity [b, frames, 100]
    vocoder.onnx  normalised log-mel [1, frames, 100] -> waveform [1, samples]
    meta.json     model configuration, the "no reference" style vector, audio constants

The sampling loop itself (durations, alignment, Euler steps, guidance) is a
few dozen lines of ordinary code; ``web/app.js`` in the Kantha
repository has the JavaScript version.
The Fourier transforms are written as convolutions with a fixed basis, so the
graphs need no STFT operator and run on any ONNX runtime.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .audio import HOP_LENGTH, MEL_MEAN, MEL_STD, N_FFT, N_MELS, SAMPLE_RATE, LogMel, load_vocoder
from .infer import Voice
from .model import VoiceModel
from .model.tts import LEAD_IN_IDS, LEAD_IN_KEEP_FRAMES

OPSET = 17


def _fourier_basis() -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of 2*pi*f*k/N, each [N/2 + 1, N]."""
    k = torch.arange(N_FFT, dtype=torch.float64)
    f = torch.arange(N_FFT // 2 + 1, dtype=torch.float64)
    angle = 2 * math.pi * f[:, None] * k[None, :] / N_FFT
    return angle.cos(), angle.sin()


class MelGraph(nn.Module):
    """``LogMel`` followed by normalisation, with the STFT as a convolution."""

    def __init__(self) -> None:
        super().__init__()
        cos, sin = _fourier_basis()
        window = torch.hann_window(N_FFT, dtype=torch.float64)
        self.register_buffer("basis", torch.cat((cos * window, -sin * window)).float().unsqueeze(1))
        self.register_buffer("filters", LogMel().mel.mel_scale.fb.clone())  # [bins, mels]

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = F.pad(wav.unsqueeze(1), (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.basis, stride=HOP_LENGTH)                     # [1, 2 * bins, frames]
        real, imag = spec.chunk(2, dim=1)
        magnitude = (real.square() + imag.square()).sqrt().transpose(1, 2)    # [1, frames, bins]
        mel = (magnitude @ self.filters).clamp(min=1e-7).log()
        return (mel - MEL_MEAN) / MEL_STD


class StyleGraph(nn.Module):
    def __init__(self, model: VoiceModel) -> None:
        super().__init__()
        self.encoder = model.prompt_encoder

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.encoder(mel, torch.ones_like(mel[:, :, 0], dtype=torch.bool))


class TextGraph(nn.Module):
    def __init__(self, model: VoiceModel) -> None:
        super().__init__()
        self.text_encoder, self.duration_predictor = model.text_encoder, model.duration_predictor

    def forward(self, ids: torch.Tensor, tags: torch.Tensor, style: torch.Tensor):
        mask = torch.ones_like(ids, dtype=torch.bool)
        h, mu = self.text_encoder(ids, tags, style, mask)
        return h, mu, self.duration_predictor(h, style, mask)


class DecoderGraph(nn.Module):
    def __init__(self, model: VoiceModel) -> None:
        super().__init__()
        self.decoder = model.decoder

    def forward(self, x, prompt, text, t, style):
        return self.decoder(x, prompt, text, t, style, torch.ones_like(x[:, :, 0], dtype=torch.bool))


class InverseSTFT(nn.Module):
    """``torch.istft`` (Hann window, centred) as a transposed convolution.

    Takes the real and imaginary parts stacked on the channel axis,
    [batch, 2 * bins, frames], and returns the waveform [batch, samples].
    """

    def __init__(self) -> None:
        super().__init__()
        cos, sin = _fourier_basis()
        # irfft: every bin except DC and Nyquist counts twice (its mirror image).
        weight = torch.full((N_FFT // 2 + 1, 1), 2.0, dtype=torch.float64)
        weight[0] = weight[-1] = 1.0
        window = torch.hann_window(N_FFT, dtype=torch.float64)
        basis = torch.cat((cos * weight, -sin * weight)) / N_FFT * window
        self.register_buffer("basis", basis.float().unsqueeze(1))             # [2 * bins, 1, N]
        self.register_buffer("window_sq", window.square().float()[None, None])

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        wav = F.conv_transpose1d(spec, self.basis, stride=HOP_LENGTH)
        envelope = F.conv_transpose1d(torch.ones_like(spec[:, :1]), self.window_sq, stride=HOP_LENGTH)
        half = N_FFT // 2
        return (wav / envelope)[:, 0, half:-half]


class VocoderGraph(nn.Module):
    """Vocos, taking normalised log-mel, with its inverse STFT as a convolution."""

    def __init__(self) -> None:
        super().__init__()
        vocos = load_vocoder()
        self.backbone, self.head, self.istft = vocos.backbone, vocos.head.out, InverseSTFT()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.head(self.backbone((mel * MEL_STD + MEL_MEAN).transpose(1, 2))).transpose(1, 2)
        log_magnitude, phase = x.chunk(2, dim=1)
        magnitude = log_magnitude.exp().clamp(max=1e2)
        return self.istft(torch.cat((magnitude * phase.cos(), magnitude * phase.sin()), dim=1))


def _export(module: nn.Module, args: tuple, path: Path, inputs: list[str], outputs: list[str],
            dynamic: dict[str, dict[int, str]]) -> None:
    torch.onnx.export(module.eval(), args, str(path), input_names=inputs, output_names=outputs,
                      dynamic_axes=dynamic, opset_version=OPSET, do_constant_folding=True, dynamo=False)


def export(checkpoint: str | Path, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = Voice.load(checkpoint).model.float().eval()
    cfg = model.cfg
    frames, tokens = 120, 30
    mel = torch.randn(1, frames, N_MELS)
    style = torch.randn(1, cfg.style_dim)
    ids = torch.randint(1, cfg.vocab_size, (1, tokens))
    tags = torch.randint(0, cfg.n_tags, (1, tokens))

    _export(MelGraph(), (torch.randn(1, SAMPLE_RATE),), out / "mel.onnx", ["wav"], ["mel"],
            {"wav": {1: "samples"}, "mel": {1: "frames"}})
    _export(StyleGraph(model), (mel,), out / "style.onnx", ["mel"], ["style"], {"mel": {1: "frames"}})
    _export(TextGraph(model), (ids, tags, style), out / "text.onnx", ["ids", "tags", "style"],
            ["h", "mu", "log_dur"],
            {name: {1: "tokens"} for name in ("ids", "tags", "h", "mu", "log_dur")})
    two = lambda x: x.repeat(2, *[1] * (x.dim() - 1))
    _export(DecoderGraph(model),
            (two(mel), two(mel), torch.randn(2, frames, cfg.text_dim), torch.rand(2), two(style)),
            out / "decoder.onnx", ["x", "prompt", "text", "t", "style"], ["velocity"],
            {**{name: {0: "batch", 1: "frames"} for name in ("x", "prompt", "text", "velocity")},
             "t": {0: "batch"}, "style": {0: "batch"}})
    _export(VocoderGraph(), (mel,), out / "vocoder.onnx", ["mel"], ["wav"],
            {"mel": {1: "frames"}, "wav": {1: "samples"}})

    meta = {
        "config": cfg.to_dict(),
        "null_style": [round(v, 6) for v in model.prompt_encoder.null.detach().tolist()],
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "space_id": 1,
        "lead_in_ids": list(LEAD_IN_IDS),
        "lead_in_keep_frames": LEAD_IN_KEEP_FRAMES,
    }
    (out / "meta.json").write_text(json.dumps(meta))
    return out


def check(checkpoint: str | Path, out_dir: str | Path) -> dict[str, float]:
    """Largest absolute difference between each ONNX graph and PyTorch, on fresh input sizes."""
    import numpy as np
    import onnxruntime as ort

    out = Path(out_dir)
    model = Voice.load(checkpoint).model.float().eval()
    cfg = model.cfg
    run = lambda name, feeds: ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"]).run(
        None, {k: v.numpy() for k, v in feeds.items()})
    worst = lambda got, want: float(np.abs(got - want.numpy()).max())
    torch.manual_seed(0)
    frames, tokens = 333, 71
    wav = torch.randn(1, 40_000) * 0.1
    mel = torch.randn(1, frames, N_MELS)
    style = torch.randn(1, cfg.style_dim)
    ids = torch.randint(1, cfg.vocab_size, (1, tokens))
    tags = torch.randint(0, cfg.n_tags, (1, tokens))
    ones = lambda x: torch.ones(x.shape[:2], dtype=torch.bool)
    diffs: dict[str, float] = {}
    with torch.no_grad():
        diffs["mel"] = worst(run("mel.onnx", {"wav": wav})[0], (LogMel()(wav) - MEL_MEAN) / MEL_STD)
        diffs["style"] = worst(run("style.onnx", {"mel": mel})[0], model.prompt_encoder(mel, ones(mel)))
        h, mu = model.text_encoder(ids, tags, style, ones(ids))
        got = run("text.onnx", {"ids": ids, "tags": tags, "style": style})
        diffs["text"] = max(worst(got[0], h), worst(got[1], mu),
                            worst(got[2], model.duration_predictor(h, style, ones(ids))))
        for batch in (1, 2):
            x, prompt = torch.randn(batch, frames, N_MELS), torch.randn(batch, frames, N_MELS)
            text, t = torch.randn(batch, frames, cfg.text_dim), torch.rand(batch)
            s = torch.randn(batch, cfg.style_dim)
            got = run("decoder.onnx", {"x": x, "prompt": prompt, "text": text, "t": t, "style": s})[0]
            diffs[f"decoder_batch{batch}"] = worst(got, model.decoder(x, prompt, text, t, s, ones(x)))
        real = (LogMel()(wav) - MEL_MEAN) / MEL_STD
        want = load_vocoder().decode((real * MEL_STD + MEL_MEAN).transpose(1, 2))
        diffs["vocoder"] = worst(run("vocoder.onnx", {"mel": real})[0], want)
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-check", action="store_true", help="skip the comparison against PyTorch")
    args = ap.parse_args()
    out = export(args.ckpt, args.out)
    for path in sorted(out.iterdir()):
        print(f"{path.name:14s} {path.stat().st_size / 1e6:6.1f} MB")
    if not args.no_check:
        diffs = check(args.ckpt, out)
        print("largest difference from PyTorch:", {k: f"{v:.1e}" for k, v in diffs.items()})
        if max(diffs.values()) > 5e-3:
            raise SystemExit("ONNX graphs do not match PyTorch")


if __name__ == "__main__":
    main()
