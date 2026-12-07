"""Fixed-shape batches, for TPUs.

XLA compiles one program per input shape, and compiling takes minutes, so a
TPU must see few distinct shapes. Every clip goes into the smallest of a few
length buckets and is padded to it: the spectrogram to the bucket's frame
count and the text to a third of that (31 characters per second of audio;
training clips have at most 25). A bucket's batch size is fixed too, so each
bucket is one shape.

With several chips, every chip takes a batch from the same bucket at each
step, so all of them run the same program (they exchange gradients after it).
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler

from ..audio import normalize_mel
from ..text import PUNCT, encode
from .dataset import SpeechDataset, tagged_text

# Mel frames (93.75 a second). 1408 holds the longest training clip (15 s = 1407 frames).
DEFAULT_BUCKETS = (256, 384, 512, 768, 1024, 1408)


def text_len_for(frames: int) -> int:
    return frames // 3


class FixedShapeDataset(SpeechDataset):
    """``SpeechDataset`` whose clips each belong to a bucket; clips that fit none are left out."""

    def __init__(self, manifest, split="train", augment=True, buckets=DEFAULT_BUCKETS, seed=0, **kwargs) -> None:
        super().__init__(manifest, split, augment=augment, seed=seed, **kwargs)
        self.buckets = tuple(sorted(buckets))
        self.bucket_of: list[int] = []
        for row in self.rows:
            frames, tokens = row["n_frames"], len(self._encode(row["text_norm"], None)[0])
            fits = [b for b in self.buckets if frames <= b and tokens <= text_len_for(b) and tokens <= frames]
            self.bucket_of.append(fits[0] if fits else -1)

    @staticmethod
    def _encode(text_norm: str, rng, p_sentence: float = 0.0, p_word: float = 0.0) -> tuple[list[int], list[int]]:
        text, word_tags = tagged_text(text_norm, rng, p_sentence, p_word)
        return encode(text, word_tags=[PUNCT if t == PUNCT else t for t in word_tags], normalized=True)

    def __getitem__(self, index: int) -> dict:
        row, bucket = self.rows[index], self.bucket_of[index]
        if bucket < 0:
            raise IndexError(f"clip {row['id']} fits no bucket")
        ids, tags = self._encode(row["text_norm"], self.rng if self.augment else None,
                                 self.p_roman_sentence, self.p_roman_word)
        if len(ids) > min(text_len_for(bucket), row["n_frames"]):   # a Roman spelling came out too long
            ids, tags = self._encode(row["text_norm"], None)
        mel = torch.from_numpy(np.load(self.root / row["mel"]).astype(np.float32))
        return {"ids": torch.tensor(ids), "tags": torch.tensor(tags), "mel": normalize_mel(mel), "bucket": bucket}


def collate_fixed(items: list[dict]) -> dict:
    """Pad a batch from one bucket to exactly the bucket's shape."""
    frames = items[0]["bucket"]
    if any(i["bucket"] != frames for i in items):
        raise ValueError("a fixed-shape batch mixes buckets")
    tokens = text_len_for(frames)
    pad1 = lambda x, n: F.pad(x, (0, n - x.shape[0]))
    return {
        "ids": torch.stack([pad1(i["ids"], tokens) for i in items]),
        "tags": torch.stack([pad1(i["tags"], tokens) for i in items]),
        "text_lens": torch.tensor([len(i["ids"]) for i in items]),
        "mel": torch.stack([F.pad(i["mel"], (0, 0, 0, frames - i["mel"].shape[0])) for i in items]),
        "mel_lens": torch.tensor([i["mel"].shape[0] for i in items]),
    }


class FixedShapeBatchSampler(Sampler[list[int]]):
    """Batches of ``frames_per_batch // bucket`` clips from one bucket; this chip's share of each step.

    The order depends only on ``seed`` and the epoch, so every chip computes the
    same schedule and takes its own slot of each step. ``start`` skips that many
    steps (to resume a run where it stopped).
    """

    def __init__(self, dataset: FixedShapeDataset, frames_per_batch: int, world: int = 1, rank: int = 0,
                 seed: int = 0, shuffle: bool = True, start: int = 0) -> None:
        self.dataset, self.frames_per_batch = dataset, frames_per_batch
        self.world, self.rank, self.seed, self.shuffle = world, rank, seed, shuffle
        self.members: dict[int, list[int]] = {b: [] for b in dataset.buckets}
        for index, bucket in enumerate(dataset.bucket_of):
            if bucket >= 0:
                self.members[bucket].append(index)
        self.epoch, self.skip = divmod(start, max(1, len(self)))

    def batch_size(self, bucket: int) -> int:
        return max(1, self.frames_per_batch // bucket)

    def steps(self, epoch: int) -> list[list[list[int]]]:
        """The epoch's steps; each is one batch per chip, all from one bucket."""
        rng = random.Random(self.seed * 1_000_003 + epoch)
        steps = []
        for bucket, members in self.members.items():
            order = list(members)
            if self.shuffle:
                rng.shuffle(order)
            size = self.batch_size(bucket) * self.world
            for i in range(0, len(order) - size + 1, size):   # an incomplete last step is dropped
                chunk = order[i:i + size]
                steps.append([chunk[r::self.world] for r in range(self.world)])
        if self.shuffle:
            rng.shuffle(steps)
        return steps

    def __len__(self) -> int:
        return sum(len(m) // (self.batch_size(b) * self.world) for b, m in self.members.items())

    def __iter__(self):
        """Endless: epoch after epoch."""
        while True:
            for step in self.steps(self.epoch)[self.skip:]:
                yield step[self.rank]
            self.epoch, self.skip = self.epoch + 1, 0
