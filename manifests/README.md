# Manifests

`starter_v0.jsonl.gz` lists every utterance of the stage 0 training set
(21,915 clips, 33.7 hours): source corpus, original file name, speaker,
train/eval split, duration, raw and normalised text.

It holds no audio. To rebuild the audio and mel cache, download the source
shards named in [docs/DATASETS.md](../docs/DATASETS.md) and run
`python -m voicemodel.data.prepare`; the processing and the split are deterministic.
