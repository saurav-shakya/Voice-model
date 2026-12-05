import random

import torch

from voicemodel.audio import SAMPLE_RATE, LogMel
from voicemodel.data.dataset import tagged_text
from voicemodel.data.prepare import reject_reason, split_of, trim_silence
from voicemodel.infer import split_sentences
from voicemodel.text import DEVA, EN, HI_ROM, PUNCT


def test_logmel_matches_vocos_shape():
    mel = LogMel()(torch.randn(SAMPLE_RATE))
    assert mel.shape == (SAMPLE_RATE // 256 + 1, 100)


def test_trim_silence():
    tone = torch.sin(torch.arange(SAMPLE_RATE) * 0.05)
    wav = torch.cat((torch.zeros(SAMPLE_RATE), tone, torch.zeros(SAMPLE_RATE)))
    trimmed = trim_silence(wav)
    assert 1.1 * SAMPLE_RATE < trimmed.numel() < 1.3 * SAMPLE_RATE


def test_reject_reasons():
    assert reject_reason("नमस्ते आप कैसे हैं", 2.0) is None
    assert reject_reason("नमस्ते आप कैसे हैं", 0.5) == "duration"
    assert reject_reason("नमस्ते आप कैसे हैं", 14.0) == "speaking_rate"
    assert reject_reason("வணக்கம் நண்பர்களே", 2.0) == "foreign_chars"
    assert reject_reason("..", 2.0) == "empty_text"


def test_split_is_deterministic_and_small():
    ids = [f"utt_{i}" for i in range(5000)]
    share = sum(split_of(i) == "eval" for i in ids) / len(ids)
    assert 0.01 < share < 0.03
    assert [split_of(i) for i in ids[:50]] == [split_of(i) for i in ids[:50]]


def test_tagged_text_without_augmentation():
    text, tags = tagged_text("आज meeting है.", None, 0.15, 0.15)
    assert text == "आज meeting है ." and tags == [DEVA, EN, DEVA, PUNCT]


def test_tagged_text_romanises_whole_sentence():
    text, tags = tagged_text("आज meeting है.", random.Random(0), 1.0, 0.0)
    assert text == "aaj meeting hai ." and tags == [HI_ROM, EN, HI_ROM, PUNCT]


def test_split_sentences():
    chunks = split_sentences("यह पहला वाक्य है. " + "शब्द " * 60 + "अंत. ठीक?", max_chars=100)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks).replace(" ", "") == ("यह पहला वाक्य है. " + "शब्द " * 60 + "अंत. ठीक?").replace(" ", "")
