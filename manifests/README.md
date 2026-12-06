# Manifests

`starter_v0.jsonl.gz` lists every utterance of the stage 0 training set
(21,915 clips, 33.7 hours): source corpus, original file name, speaker,
train/eval split, duration, raw and normalised text.

It holds no audio. `bash scripts/get_data.sh` downloads the source shards and
rebuilds the audio and the mel cache; the processing and the split are
deterministic, so the result matches this manifest row for row.
