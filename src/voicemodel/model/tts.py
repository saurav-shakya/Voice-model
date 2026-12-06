"""The voice-cloning model.

Text goes through a transformer encoder that predicts one mel frame per
character. Monotonic alignment search lines those predictions up with the real
spectrogram, which gives durations to train a duration predictor on. A
flow-matching transformer then fills in the masked part of the spectrogram,
conditioned on the aligned text and on the unmasked part (the voice prompt).

At inference the reference clip is the unmasked part and the new text is the
masked part, so the output continues in the reference speaker's voice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..audio import N_MELS
from ..text import NUM_TAGS, VOCAB, VOCAB_SIZE
from .mas import monotonic_alignment
from .modules import ConvStack, TimestepEmbedding, Transformer, lengths_to_mask


# At inference the model first "speaks" a comma and a space, and those frames are
# cut off. Without this lead-in the first word comes out clipped or garbled,
# because in training the leading silence of every clip is aligned to its
# first character. Measured on 16 benchmark sentences at step 21,250:
# character error rate 0.228 without, 0.155 with.
LEAD_IN_IDS = (VOCAB.index(","), VOCAB.index(" "))
LEAD_IN_KEEP_FRAMES = 8   # of the lead-in pause, this much stays in the output (85 ms)


@dataclass
class ModelConfig:
    n_mels: int = N_MELS
    vocab_size: int = VOCAB_SIZE
    n_tags: int = NUM_TAGS
    style_dim: int = 192
    # text encoder
    text_dim: int = 256
    text_depth: int = 6
    text_heads: int = 4
    # decoder
    dim: int = 512
    depth: int = 12
    heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.1
    # training
    mask_frac_min: float = 0.7      # share of frames the decoder must generate
    mask_frac_max: float = 1.0
    p_drop_prompt: float = 0.3      # train without the voice prompt
    p_drop_all: float = 0.2         # train fully unconditional (for guidance)
    crop_frames: int = 0            # decoder trains on a window this long; 0 = whole utterance
    duration_loss_weight: float = 1.0
    prior_loss_weight: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


class PromptEncoder(nn.Module):
    """Summarises the voice prompt into one style vector."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.inp = nn.Linear(cfg.n_mels, cfg.style_dim)
        self.convs = ConvStack(cfg.style_dim, depth=4)
        self.out = nn.Linear(cfg.style_dim, cfg.style_dim)
        self.null = nn.Parameter(torch.zeros(cfg.style_dim))

    def forward(self, mel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``mask`` [batch, frames] is True on prompt frames. No prompt -> learned null vector."""
        h = self.convs(self.inp(mel), mask)
        count = mask.sum(1, keepdim=True)
        pooled = self.out((h * mask.unsqueeze(-1)).sum(1) / count.clamp(min=1))
        return torch.where(count > 0, pooled, self.null.expand_as(pooled))


class TextEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.char = nn.Embedding(cfg.vocab_size, cfg.text_dim, padding_idx=0)
        self.tag = nn.Embedding(cfg.n_tags, cfg.text_dim)
        self.prenet = ConvStack(cfg.text_dim, depth=3, dropout=cfg.dropout)
        self.transformer = Transformer(cfg.text_dim, cfg.text_depth, cfg.text_heads, cfg.style_dim,
                                       dropout=cfg.dropout)
        self.norm = nn.LayerNorm(cfg.text_dim)
        self.to_mel = nn.Linear(cfg.text_dim, cfg.n_mels)

    def forward(self, ids, tags, style, mask):
        h = self.prenet(self.char(ids) + self.tag(tags), mask)
        h = self.norm(self.transformer(h, style, mask)) * mask.unsqueeze(-1)
        return h, self.to_mel(h)


class DurationPredictor(nn.Module):
    """Predicts log(frames) per character from the text encoding and the style."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.style = nn.Linear(cfg.style_dim, cfg.text_dim)
        self.convs = ConvStack(cfg.text_dim, depth=3, kernel=3, dropout=cfg.dropout)
        self.out = nn.Linear(cfg.text_dim, 1)

    def forward(self, h, style, mask):
        return self.out(self.convs(h + self.style(style).unsqueeze(1), mask)).squeeze(-1)


class Decoder(nn.Module):
    """Flow-matching transformer: predicts the velocity from noise to mel."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.inp = nn.Linear(cfg.n_mels * 2 + cfg.text_dim, cfg.dim)
        self.pos = nn.Conv1d(cfg.dim, cfg.dim, 31, padding=15, groups=16)
        self.time = TimestepEmbedding(cfg.dim)
        self.style = nn.Linear(cfg.style_dim, cfg.dim)
        self.transformer = Transformer(cfg.dim, cfg.depth, cfg.heads, cfg.dim, cfg.ff_mult, cfg.dropout)
        self.norm = nn.LayerNorm(cfg.dim)
        self.out = nn.Linear(cfg.dim, cfg.n_mels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, prompt, text, t, style, mask):
        h = self.inp(torch.cat((x, prompt, text), dim=-1)) * mask.unsqueeze(-1)
        h = h + F.gelu(self.pos(h.transpose(1, 2))).transpose(1, 2) * mask.unsqueeze(-1)
        cond = self.time(t) + self.style(style)
        return self.out(self.norm(self.transformer(h, cond, mask)))


def expand_by_duration(h: torch.Tensor, durations: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Repeat each token's vector for its number of frames -> [batch, n_frames, dim]."""
    ends = durations.cumsum(1)                                   # [batch, tokens]
    frame = torch.arange(n_frames, device=h.device)[None, :, None]   # [1, frames, 1]
    index = (frame >= ends[:, None, :]).sum(-1).clamp(max=h.shape[1] - 1)
    return h.gather(1, index.unsqueeze(-1).expand(-1, -1, h.shape[-1]))


class VoiceModel(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.prompt_encoder = PromptEncoder(self.cfg)
        self.text_encoder = TextEncoder(self.cfg)
        self.duration_predictor = DurationPredictor(self.cfg)
        self.decoder = Decoder(self.cfg)

    # ------------------------------------------------------------------ training
    def _sample_generate_mask(self, frame_lens: torch.Tensor, n_frames: int) -> torch.Tensor:
        """True on a random contiguous span of each utterance that the decoder must generate."""
        cfg, b, dev = self.cfg, frame_lens.shape[0], frame_lens.device
        frac = torch.empty(b, device=dev).uniform_(cfg.mask_frac_min, cfg.mask_frac_max)
        span = (frac * frame_lens).round().clamp(min=1)
        start = (torch.rand(b, device=dev) * (frame_lens - span + 1)).floor()
        pos = torch.arange(n_frames, device=dev)[None]
        return (pos >= start[:, None]) & (pos < (start + span)[:, None])

    def forward(self, ids, tags, text_lens, mel, mel_lens) -> dict[str, torch.Tensor]:
        """Training losses. ``mel`` [batch, frames, n_mels] is normalised log-mel."""
        cfg, b, dev = self.cfg, mel.shape[0], mel.device
        text_mask = lengths_to_mask(text_lens, ids.shape[1])
        mel_mask = lengths_to_mask(mel_lens, mel.shape[1])

        u = torch.rand(b, device=dev)
        drop_all = u < cfg.p_drop_all
        drop_prompt = u < cfg.p_drop_all + cfg.p_drop_prompt
        generate = self._sample_generate_mask(mel_lens, mel.shape[1]) | drop_prompt[:, None]
        prompt_mask = mel_mask & ~generate
        style = self.prompt_encoder(mel, prompt_mask)

        h, mu = self.text_encoder(ids, tags, style, text_mask)
        durations = monotonic_alignment(mu.detach(), mel, text_lens, mel_lens)

        log_dur = self.duration_predictor(h.detach(), style.detach(), text_mask)
        dur_loss = ((log_dur - durations.clamp(min=1).float().log()) ** 2 * text_mask).sum() / text_mask.sum()
        # Fitting log-durations alone under-predicts the total length (the mean
        # of logs is below the log of the mean), so also match the utterance length.
        total = (log_dur.clamp(max=6).exp() * text_mask).sum(1)
        dur_loss = dur_loss + ((total - mel_lens).abs() / mel_lens).mean()

        mu_frames = expand_by_duration(mu, durations, mel.shape[1])
        prior_loss = (((mel - mu_frames) ** 2) * mel_mask.unsqueeze(-1)).sum() / (mel_mask.sum() * cfg.n_mels)

        text_frames = expand_by_duration(h, durations, mel.shape[1])
        x1, loss_mask, dec_mask = mel, generate & mel_mask, mel_mask
        if cfg.crop_frames and mel.shape[1] > cfg.crop_frames:
            # Train the (expensive) decoder on a window; the encoder saw everything.
            n = cfg.crop_frames
            start = (torch.rand(b, device=dev) * (mel_lens - n).clamp(min=0)).long()
            index = start[:, None] + torch.arange(n, device=dev)[None]
            take = lambda x: x.gather(1, index.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
            x1, text_frames = take(mel), take(text_frames)
            loss_mask, dec_mask = loss_mask.gather(1, index), mel_mask.gather(1, index)
        prompt = x1 * (dec_mask & ~loss_mask).unsqueeze(-1)
        text_frames = text_frames * (~drop_all)[:, None, None]

        t = torch.rand(b, device=dev)
        x0 = torch.randn_like(x1)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        velocity = self.decoder(xt, prompt, text_frames, t, style, dec_mask)
        flow_loss = (((velocity - (x1 - x0)) ** 2) * loss_mask.unsqueeze(-1)).sum() / (
            loss_mask.sum().clamp(min=1) * cfg.n_mels)

        loss = flow_loss + cfg.prior_loss_weight * prior_loss + cfg.duration_loss_weight * dur_loss
        return {"loss": loss, "flow": flow_loss.detach(), "prior": prior_loss.detach(), "duration": dur_loss.detach()}

    # ----------------------------------------------------------------- inference
    @torch.no_grad()
    def synthesize(self, ids, tags, ref_mel=None, ref_ids=None, ref_tags=None, steps: int = 16,
                   guidance: float = 2.0, speed: float = 1.0, noise: float = 1.0,
                   lead_in: bool = True) -> torch.Tensor:
        """Generate normalised log-mel [frames, n_mels] for one utterance.

        ``ids``/``tags`` are the text to speak. ``ref_mel`` [frames, n_mels] is
        the voice to clone. If the reference transcript (``ref_ids``/``ref_tags``)
        is given, the reference is used as an in-context prompt, which copies the
        voice much more closely; otherwise only its style vector is used.
        """
        cfg, dev = self.cfg, ids.device
        one = lambda x: x.unsqueeze(0)
        in_context = ref_mel is not None and ref_ids is not None
        if ref_mel is None:
            n_ref, style = 0, self.prompt_encoder.null[None]
        else:
            n_ref = ref_mel.shape[0]
            style = self.prompt_encoder(one(ref_mel), torch.ones(1, n_ref, dtype=torch.bool, device=dev))

        lead = torch.tensor(LEAD_IN_IDS if lead_in else (), dtype=ids.dtype, device=dev)
        ids = torch.cat((lead, ids))
        tags = torch.cat((torch.zeros(lead.shape[0], dtype=tags.dtype, device=dev), tags))
        if in_context:
            space = torch.tensor([1], device=dev)  # id of " " in the vocabulary
            all_ids = torch.cat((ref_ids, space, ids))
            all_tags = torch.cat((ref_tags, torch.zeros(1, dtype=tags.dtype, device=dev), tags))
            n_ref_tokens = ref_ids.shape[0] + 1
        else:
            all_ids, all_tags, n_ref_tokens = ids, tags, 0
        text_mask = torch.ones(1, all_ids.shape[0], dtype=torch.bool, device=dev)
        h, mu = self.text_encoder(one(all_ids), one(all_tags), style, text_mask)
        log_dur = self.duration_predictor(h, style, text_mask)
        predicted = log_dur.exp() / speed
        if in_context:
            # The reference durations are known exactly: align its text to its audio.
            ref_dur = monotonic_alignment(mu[:, :n_ref_tokens], one(ref_mel),
                                          torch.tensor([n_ref_tokens]), torch.tensor([n_ref]))
            # Match the reference speaker's pace: scale by how far off the
            # predictor is on the part whose true length is known.
            pace = (n_ref / (predicted[:, :n_ref_tokens].sum() * speed)).clamp(0.6, 1.8)
            predicted = predicted * pace
        durations = predicted.round().clamp(min=1).long()
        if in_context:
            durations[:, :n_ref_tokens] = ref_dur
        else:
            n_ref = 0
        total = int(durations.sum())
        text_frames = expand_by_duration(h, durations, total)
        prompt = torch.zeros(1, total, cfg.n_mels, device=dev)
        if n_ref:
            prompt[:, :n_ref] = ref_mel
        mask = torch.ones(1, total, dtype=torch.bool, device=dev)
        null_style = self.prompt_encoder.null[None]

        x = torch.randn(1, total, cfg.n_mels, device=dev) * noise
        ts = torch.linspace(0, 1, steps + 1, device=dev)
        for i in range(steps):
            t = ts[i].expand(1)
            v = self.decoder(x, prompt, text_frames, t, style, mask)
            if guidance > 0:
                v_null = self.decoder(x, torch.zeros_like(prompt), torch.zeros_like(text_frames), t, null_style, mask)
                v = v + guidance * (v - v_null)
            x = x + (ts[i + 1] - ts[i]) * v
        start = n_ref
        if lead_in:  # drop the lead-in's frames, except a short pause before the first word
            lead_end = int(durations[0, : n_ref_tokens + lead.shape[0]].sum())
            start = max(n_ref, lead_end - LEAD_IN_KEEP_FRAMES)
        return x[0, start:]
