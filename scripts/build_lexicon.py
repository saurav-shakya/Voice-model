"""Build the romanised-Hindi lexicon from training transcripts.

    python scripts/build_lexicon.py --manifest data/processed/manifest.jsonl

Every Hindi word seen at least ``--min-count`` times is romanised (the default
spelling plus sampled variants) and added to the lexicon. A romanised form that
is also an English word is marked ambiguous, so the tagger only reads it as
Hindi inside a Hindi sentence; very common English words are left out. Needs ``pip install wordfreq``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from wordfreq import top_n_list, zipf_frequency

from voicemodel.text import romanize_word, split_words
from voicemodel.text.script import DEVA, Lexicon, word_script

ENGLISH_ZIPF = 3.0   # at or above this frequency a form counts as an English word
COMMON_ENGLISH_ZIPF = 4.0  # this common, and it stays English unless hand-listed ("bathroom", "artist")
VARIANTS = 12        # spelling samples per word
ENGLISH_WORDS = 40000  # size of the English word list stored with the lexicon


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "src/voicemodel/text/lexicon.json"))
    args = ap.parse_args()

    counts: Counter[str] = Counter()
    for line in open(args.manifest, encoding="utf-8"):
        row = json.loads(line)
        if row["lang"] != "en":
            counts.update(w for w in split_words(row["text_norm"]) if word_script(w) == DEVA)

    rng = random.Random(0)
    lexicon = Lexicon()
    seed = set(lexicon.hi_rom)
    seed_size = len(seed)
    for word, count in counts.items():
        if count < args.min_count:
            continue
        forms = {romanize_word(word)} | {romanize_word(word, rng) for _ in range(VARIANTS)}
        for form in forms:
            if form in seed:  # hand-checked: its ambiguity is set by hand too
                continue
            english = zipf_frequency(form, "en")
            if len(form) < 2 or english >= COMMON_ENGLISH_ZIPF:
                continue
            lexicon.hi_rom.add(form)
            if english >= ENGLISH_ZIPF:
                lexicon.ambiguous.add(form)
    lexicon.english = {w for w in top_n_list("en", ENGLISH_WORDS) if w.isascii() and w.isalpha()}
    lexicon.save(args.out)
    print(f"{len(counts)} distinct Hindi words -> {len(lexicon.hi_rom)} romanised forms "
          f"({seed_size} from the seed list), {len(lexicon.ambiguous)} ambiguous with English, "
          f"{len(lexicon.english)} English words -> {args.out}")


if __name__ == "__main__":
    main()
