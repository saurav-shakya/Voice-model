import torch

from voicemodel.audio import HOP_LENGTH, MEL_MEAN, MEL_STD, N_FFT, LogMel
from voicemodel.export_onnx import InverseSTFT, MelGraph
from voicemodel.text.chunk import split_sentences


def test_mel_graph_matches_logmel():
    wav = torch.randn(1, 30_000) * 0.1
    want = (LogMel()(wav) - MEL_MEAN) / MEL_STD
    assert torch.allclose(MelGraph()(wav), want, atol=1e-4)


def test_inverse_stft_matches_torch():
    spec = torch.randn(1, N_FFT // 2 + 1, 40, dtype=torch.complex64)
    want = torch.istft(spec, N_FFT, HOP_LENGTH, N_FFT, torch.hann_window(N_FFT), center=True)
    got = InverseSTFT()(torch.cat((spec.real, spec.imag), dim=1))
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-4)


def test_split_sentences_keeps_every_word_and_respects_the_limit():
    text = "पहला वाक्य। " + "yeh ek bahut lamba sentence hai, " * 12 + "theek hai? Done."
    chunks = split_sentences(text, max_chars=80)
    assert all(len(chunk) <= 80 for chunk in chunks)
    assert " ".join(chunks).replace(",", "").split() == text.replace(",", "").split()


def test_split_sentences_merges_short_neighbours():
    assert split_sentences("Hi. Ok. Yes.") == ["Hi. Ok. Yes."]
