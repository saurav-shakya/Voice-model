import itertools

import torch

from voicemodel.model import ModelConfig, VoiceModel
from voicemodel.model.mas import monotonic_alignment
from voicemodel.model.tts import expand_by_duration
from voicemodel.text import encode

TINY = ModelConfig(style_dim=32, text_dim=64, text_depth=1, text_heads=2, dim=64, depth=2, heads=2, crop_frames=40)


def test_alignment_matches_brute_force():
    torch.manual_seed(0)
    for n_tokens, n_frames in [(3, 6), (4, 7), (5, 5)]:
        mu, mel = torch.randn(1, n_tokens, 3), torch.randn(1, n_frames, 3)
        found = monotonic_alignment(mu, mel, torch.tensor([n_tokens]), torch.tensor([n_frames]))[0].tolist()

        def score(durations):
            index = [i for i, d in enumerate(durations) for _ in range(d)]
            return -((mel[0] - mu[0][index]) ** 2).sum().item()

        options = (c for c in itertools.product(range(1, n_frames + 1), repeat=n_tokens) if sum(c) == n_frames)
        assert found == list(max(options, key=score))


def test_alignment_respects_padding():
    torch.manual_seed(0)
    mu, mel = torch.randn(2, 6, 4), torch.randn(2, 20, 4)
    durations = monotonic_alignment(mu, mel, torch.tensor([6, 3]), torch.tensor([20, 9]))
    assert durations.sum(1).tolist() == [20, 9]
    assert durations[1, 3:].sum() == 0 and (durations[1, :3] >= 1).all()


def test_expand_by_duration():
    h = torch.arange(3.0).view(1, 3, 1)
    out = expand_by_duration(h, torch.tensor([[2, 1, 3]]), 6)
    assert out.flatten().tolist() == [0, 0, 1, 2, 2, 2]


def _batch():
    torch.manual_seed(0)
    return dict(ids=torch.randint(1, 50, (3, 20)), tags=torch.randint(0, 4, (3, 20)),
                text_lens=torch.tensor([20, 15, 8]), mel=torch.randn(3, 90, 100),
                mel_lens=torch.tensor([90, 70, 30]))


def test_training_step_reduces_loss():
    model = VoiceModel(TINY)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    batch = _batch()
    first = None
    for _ in range(30):
        torch.manual_seed(1)  # same masks and noise, so the loss is comparable
        losses = model(**batch)
        optimizer.zero_grad()
        losses["loss"].backward()
        optimizer.step()
        first = first or float(losses["loss"].detach())
    assert all(torch.isfinite(v) for v in losses.values())
    assert float(losses["loss"].detach()) < 0.8 * first


def test_padding_does_not_change_losses():
    """An utterance must give the same loss alone and inside a padded batch."""
    model = VoiceModel(ModelConfig(**{**TINY.to_dict(), "crop_frames": 0, "p_drop_prompt": 0.0,
                                      "p_drop_all": 0.0, "mask_frac_min": 1.0})).eval()
    b = _batch()
    torch.manual_seed(2)
    alone = model(b["ids"][2:, :8], b["tags"][2:, :8], b["text_lens"][2:], b["mel"][2:, :30], b["mel_lens"][2:])
    # prior and duration losses are deterministic given the inputs
    index = [2]
    batched = model(b["ids"][index + [0]], b["tags"][index + [0]], b["text_lens"][index + [0]],
                    b["mel"][index + [0]], b["mel_lens"][index + [0]])
    only = model(b["ids"][[0]], b["tags"][[0]], b["text_lens"][[0]], b["mel"][[0]], b["mel_lens"][[0]])
    n2, n0 = 30 * 100, 90 * 100
    expected_prior = (alone["prior"] * n2 + only["prior"] * n0) / (n2 + n0)
    assert torch.allclose(batched["prior"], expected_prior, atol=1e-4)


def test_synthesize_modes():
    model = VoiceModel(TINY).eval()
    ids, tags = (torch.tensor(x) for x in encode("नमस्ते, kal meeting hai"))
    ref_ids, ref_tags = (torch.tensor(x) for x in encode("यह एक संदर्भ है"))
    ref = torch.randn(80, 100)
    in_context = model.synthesize(ids, tags, ref, ref_ids, ref_tags, steps=2)
    style_only = model.synthesize(ids, tags, ref, steps=2)
    no_ref = model.synthesize(ids, tags, steps=2)
    for mel in (in_context, style_only, no_ref):
        assert mel.dim() == 2 and mel.shape[1] == 100 and mel.shape[0] >= len(ids)
        assert torch.isfinite(mel).all()
    slow = model.synthesize(ids, tags, ref, steps=2, speed=0.5)
    assert slow.shape[0] > style_only.shape[0]
