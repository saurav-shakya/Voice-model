import json
from collections import Counter

import numpy as np

from voicemodel.data.buckets import FixedShapeBatchSampler, FixedShapeDataset, collate_fixed, text_len_for

BUCKETS = (64, 128, 256)


def make_manifest(tmp_path, n=60):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        frames = int(rng.integers(20, 300))   # some longer than the largest bucket
        np.save(tmp_path / f"{i}.npy", rng.standard_normal((frames, 100)).astype(np.float16))
        rows.append({"id": f"u{i}", "text_norm": "नमस्ते दुनिया" if i % 2 else "hello world",
                     "mel": f"{i}.npy", "n_frames": frames, "split": "train"})
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return tmp_path / "manifest.jsonl", rows


def test_clips_go_to_the_smallest_bucket_that_fits(tmp_path):
    manifest, rows = make_manifest(tmp_path)
    ds = FixedShapeDataset(manifest, buckets=BUCKETS)
    for row, bucket in zip(rows, ds.bucket_of):
        fits = [b for b in BUCKETS if row["n_frames"] <= b]
        assert bucket == (fits[0] if fits else -1)


def test_every_chip_gets_the_same_bucket_and_no_clip_twice(tmp_path):
    manifest, _ = make_manifest(tmp_path)
    ds = FixedShapeDataset(manifest, buckets=BUCKETS)
    world = 4
    samplers = [FixedShapeBatchSampler(ds, 512, world, rank, seed=3) for rank in range(world)]
    steps = len(samplers[0])
    assert steps > 0 and all(len(s) == steps for s in samplers)
    streams = [iter(s) for s in samplers]
    seen = Counter()
    for _ in range(steps):   # one epoch
        batches = [next(s) for s in streams]
        buckets = {ds.bucket_of[i] for b in batches for i in b}
        assert len(buckets) == 1
        assert {len(b) for b in batches} == {512 // buckets.pop()}
        seen.update(i for b in batches for i in b)
    assert max(seen.values()) == 1


def test_resuming_skips_the_steps_already_taken(tmp_path):
    manifest, _ = make_manifest(tmp_path)
    ds = FixedShapeDataset(manifest, buckets=BUCKETS)
    full = iter(FixedShapeBatchSampler(ds, 512, seed=1))
    taken = [next(full) for _ in range(len(FixedShapeBatchSampler(ds, 512, seed=1)) + 3)]
    resumed = iter(FixedShapeBatchSampler(ds, 512, seed=1, start=2))
    assert [next(resumed) for _ in range(len(taken) - 2)] == taken[2:]


def test_batches_have_exactly_the_bucket_shape(tmp_path):
    manifest, _ = make_manifest(tmp_path)
    ds = FixedShapeDataset(manifest, buckets=BUCKETS)
    for batch in list(FixedShapeBatchSampler(ds, 512, seed=0).steps(0))[:5]:
        indices = batch[0]
        frames = ds.bucket_of[indices[0]]
        out = collate_fixed([ds[i] for i in indices])
        assert out["mel"].shape == (512 // frames, frames, 100)
        assert out["ids"].shape == out["tags"].shape == (512 // frames, text_len_for(frames))
        assert (out["mel_lens"] <= frames).all() and (out["text_lens"] <= out["mel_lens"]).all()
