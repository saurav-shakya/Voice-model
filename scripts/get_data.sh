#!/bin/bash
# Download and prepare the stage 0 training set (21,915 clips, 33.7 hours).
#
#     bash scripts/get_data.sh [output-dir]        # default: data
#
# Needs about 25 GB free while it runs and leaves about 5 GB (FLAC audio,
# cached spectrograms, manifest). Both source corpora are open: no token.
# The raw shards are deleted as they are processed.
set -euo pipefail
OUT=${1:-data}
RAW=$OUT/raw
mkdir -p "$RAW/indictts_hi" "$RAW/indictts_en"

get() {  # repo  file  target-dir
  local out="$3/$(basename "$2")"
  [ -f "$out.done" ] && return 0
  for attempt in 1 2 3 4; do
    curl -sfL -C - -o "$out" "https://huggingface.co/datasets/$1/resolve/main/$2" && touch "$out.done" && return 0
    sleep $((attempt * 5))
  done
  echo "could not download $2" >&2
  return 1
}
export -f get

{
  for i in 0 1 2 3 4 5 6 7 8 9; do
    echo "SPRINGLab/IndicTTS-Hindi data/train-0000$i-of-00010.parquet $RAW/indictts_hi"
  done
  # Two of the 28 English shards (three speakers). Add more shard numbers for more speakers.
  for i in 00 14; do
    echo "SPRINGLab/IndicTTS-English data/train-000$i-of-00028.parquet $RAW/indictts_en"
  done
} | xargs -P 3 -L 1 bash -c 'get "$0" "$1" "$2"'

WORKERS=$(nproc)
python -m voicemodel.data.prepare --source indictts_hi --lang hi --speaker-from gender \
    --parquet "$RAW/indictts_hi/*.parquet" --out "$OUT/processed" \
    --licence "IndicTTS (IIT Madras)" --workers "$WORKERS" --delete-source
python -m voicemodel.data.prepare --source indictts_en --lang en --speaker-from path \
    --parquet "$RAW/indictts_en/*.parquet" --out "$OUT/processed" \
    --licence "IndicTTS (IIT Madras)" --workers "$WORKERS" --delete-source

echo "manifest: $OUT/processed/manifest.jsonl ($(wc -l < "$OUT/processed/manifest.jsonl") clips)"
