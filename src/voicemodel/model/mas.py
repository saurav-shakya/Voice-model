"""Monotonic alignment search: the most likely monotonic text-to-frame alignment."""

from __future__ import annotations

import numba
import numpy as np
import torch


@numba.njit(cache=True)
def _mas_one(logp: np.ndarray, n_tokens: int, n_frames: int, durations: np.ndarray) -> None:
    """Fill ``durations[:n_tokens]`` for one ``logp`` [tokens, frames] matrix."""
    neg = -1e30
    q = np.full((n_tokens, n_frames), neg, dtype=np.float32)
    q[0, 0] = logp[0, 0]
    for t in range(1, n_frames):
        lo = max(0, n_tokens - (n_frames - t))  # enough frames must remain
        hi = min(n_tokens - 1, t)
        for l in range(lo, hi + 1):
            stay = q[l, t - 1]
            move = q[l - 1, t - 1] if l > 0 else neg
            q[l, t] = logp[l, t] + (stay if stay > move else move)
    l = n_tokens - 1
    for t in range(n_frames - 1, -1, -1):
        durations[l] += 1
        if l > 0 and (l == t or q[l - 1, t - 1] > q[l, t - 1]):
            l -= 1


@numba.njit(parallel=True, cache=True)
def _mas_batch(logp: np.ndarray, token_lens: np.ndarray, frame_lens: np.ndarray) -> np.ndarray:
    durations = np.zeros((logp.shape[0], logp.shape[1]), dtype=np.int64)
    for b in numba.prange(logp.shape[0]):
        _mas_one(logp[b], token_lens[b], frame_lens[b], durations[b])
    return durations


@torch.no_grad()
def monotonic_alignment(mu: torch.Tensor, mel: torch.Tensor, token_lens: torch.Tensor,
                        frame_lens: torch.Tensor) -> torch.Tensor:
    """Frames per token, [batch, tokens], under a unit-variance Gaussian.

    ``mu`` [batch, tokens, dim] is the text encoder's per-token mel prediction
    and ``mel`` [batch, frames, dim] the target. Every token gets at least one
    frame, so each item needs ``frames >= tokens``.
    """
    mu, mel = mu.float(), mel.float()
    # log N(mel_t; mu_l, I) up to a constant: -0.5 * |mel_t - mu_l|^2
    logp = (mu @ mel.transpose(1, 2)
            - 0.5 * mu.pow(2).sum(-1, keepdim=True)
            - 0.5 * mel.pow(2).sum(-1).unsqueeze(1))
    if logp.device.type == "xla":
        # Run everything computed so far as one program and keep the results; otherwise XLA
        # would compute the encoders once for this copy to the CPU and again for the loss.
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    token_lens = token_lens.cpu().numpy().astype(np.int64)
    frame_lens = frame_lens.cpu().numpy().astype(np.int64)
    if (frame_lens < token_lens).any():
        raise ValueError("an utterance has fewer mel frames than text tokens")
    durations = _mas_batch(logp.cpu().numpy(), token_lens, frame_lens)
    return torch.from_numpy(durations).to(mu.device)
