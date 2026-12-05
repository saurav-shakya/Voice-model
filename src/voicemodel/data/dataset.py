"""Training dataset: cached mels plus script-augmented text."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..audio import normalize_mel
from ..text import DEVA, EN, HI_ROM, PUNCT, encode, romanize_word, split_words
from ..text.script import word_script


def read_manifest(path: str | Path, split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return [r for r in rows if split is None or r.get("split") == split]


def tagged_text(text_norm: str, rng: random.Random | None, p_roman_sentence: float,
                p_roman_word: float) -> tuple[str, list[int]]:
    """Choose a spelling for a normalised sentence and tag every word.

    Devanagari words are sometimes re-spelled in Roman script, either the whole
    sentence (chat-style Hinglish) or word by word (mixed script), and are then
    tagged ``HI_ROM``. Latin words already in the transcript are English.
    """
    words = split_words(text_norm)
    mode = rng.random() if rng else 1.0
    out_words, tags = [], []
    for word in words:
        script = word_script(word)
        if script == DEVA:
            roman = rng is not None and (
                mode < p_roman_sentence
                or (mode < p_roman_sentence + p_roman_word and rng.random() < 0.5))
            if roman:
                word, script = romanize_word(word, rng), HI_ROM
        out_words.append(word)
        tags.append(script)
    return " ".join(out_words), tags


class SpeechDataset(Dataset):
    def __init__(self, manifest: str | Path, split: str | None = "train", augment: bool = True,
                 p_roman_sentence: float = 0.15, p_roman_word: float = 0.15, seed: int = 0) -> None:
        self.root = Path(manifest).parent
        self.rows = read_manifest(manifest, split)
        self.augment = augment
        self.p_roman_sentence, self.p_roman_word = p_roman_sentence, p_roman_word
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def frames(self, index: int) -> int:
        return self.rows[index]["n_frames"]

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        text, word_tags = tagged_text(row["text_norm"], self.rng if self.augment else None,
                                      self.p_roman_sentence, self.p_roman_word)
        # Punctuation tokens were given a script tag of PUNCT by word_script already.
        ids, tags = encode(text, word_tags=[PUNCT if t == PUNCT else t for t in word_tags], normalized=True)
        mel = torch.from_numpy(np.load(self.root / row["mel"]).astype(np.float32))
        return {"id": row["id"], "ids": torch.tensor(ids), "tags": torch.tensor(tags),
                "mel": normalize_mel(mel), "text": text}


def collate(items: list[dict]) -> dict:
    pad = torch.nn.utils.rnn.pad_sequence
    return {
        "ids": pad([i["ids"] for i in items], batch_first=True),
        "tags": pad([i["tags"] for i in items], batch_first=True),
        "text_lens": torch.tensor([len(i["ids"]) for i in items]),
        "mel": pad([i["mel"] for i in items], batch_first=True),
        "mel_lens": torch.tensor([i["mel"].shape[0] for i in items]),
    }


class FrameBatchSampler(Sampler[list[int]]):
    """Batches of similar-length clips holding at most ``max_frames`` padded frames."""

    def __init__(self, dataset: SpeechDataset, max_frames: int, shuffle: bool = True, seed: int = 0) -> None:
        self.shuffle, self.rng = shuffle, random.Random(seed)
        order = sorted(range(len(dataset)), key=dataset.frames)
        self.batches: list[list[int]] = []
        batch: list[int] = []
        for index in order:  # ascending length, so the newest clip is the longest
            if batch and dataset.frames(index) * (len(batch) + 1) > max_frames:
                self.batches.append(batch)
                batch = []
            batch.append(index)
        if batch:
            self.batches.append(batch)

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        if self.shuffle:
            self.rng.shuffle(self.batches)
        yield from self.batches
