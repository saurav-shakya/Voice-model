"""Character tokenizer with a fixed vocabulary.

The vocabulary is defined in code, not learned from data, so a checkpoint never
depends on a vocabulary file. Each character also carries the language tag of
its word (see :mod:`voicemodel.text.script`).
"""

from __future__ import annotations

import re

from .normalize import normalize
from .romanize import romanize_word
from .script import DEVA, EN, HI_ROM, PUNCT, Lexicon, tag_words

PAD = "<pad>"
_PUNCT = " .,?!'-"
_LATIN = "abcdefghijklmnopqrstuvwxyz"
_DEVANAGARI = (
    "ँंः"                                        # chandrabindu, anusvara, visarga
    "अआइईउऊऋऍऎएऐऑऒओऔ"                            # independent vowels
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलळवशषसह"          # consonants
    "़ािीुूृॅॆेैॉॊोौ्"                              # nukta, vowel signs, virama
)
VOCAB = [PAD] + list(_PUNCT) + list(_LATIN) + list(_DEVANAGARI)
VOCAB_SIZE = len(VOCAB)
_CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}
assert len(_CHAR_TO_ID) == VOCAB_SIZE, "duplicate character in vocabulary"

_RE_WORD = re.compile(r"[^\s.,?!]+|[.,?!]")


def encode(
    text: str,
    lexicon: Lexicon | None = None,
    word_tags: list[int] | None = None,
    normalized: bool = False,
    romanize_mixed: bool = True,
) -> tuple[list[int], list[int]]:
    """Convert text to ``(char_ids, tag_ids)`` of equal length.

    ``word_tags`` overrides the lexicon guess with known tags, one per
    whitespace/punctuation-separated word of the normalised text; training uses
    this because the language of every training sentence is known.

    With ``romanize_mixed`` (and no ``word_tags``), a sentence that mixes
    Devanagari with Latin-script words is read with its Hindi words spelled in
    Roman: "कल meeting है" becomes "kal meeting hai". The training data has no
    Devanagari sentences with English words inside, but it does teach Roman
    spellings, and on the benchmark this cut errors on such sentences.
    """
    if not normalized:
        text = normalize(text)
    words = _RE_WORD.findall(text)
    tags = list(word_tags) if word_tags is not None else tag_words(words, lexicon)
    if word_tags is None and romanize_mixed and DEVA in tags and (EN in tags or HI_ROM in tags):
        for i, tag in enumerate(tags):
            if tag == DEVA:
                words[i], tags[i] = romanize_word(words[i]), HI_ROM
    if len(tags) != len(words):
        raise ValueError(f"{len(tags)} tags for {len(words)} words")
    ids: list[int] = []
    tag_ids: list[int] = []
    for word, tag in zip(words, tags):
        is_punct = word in ".,?!"
        chars = [c for c in word if c in _CHAR_TO_ID]  # characters outside the vocabulary are dropped
        if not chars:
            continue
        if ids and not is_punct:
            ids.append(_CHAR_TO_ID[" "])
            tag_ids.append(PUNCT)
        for ch in chars:
            ids.append(_CHAR_TO_ID[ch])
            tag_ids.append(PUNCT if (is_punct or ch in "'-") else tag)
    return ids, tag_ids


def decode(ids: list[int]) -> str:
    return "".join(VOCAB[i] for i in ids if i != 0)


def split_words(normalized_text: str) -> list[str]:
    """The word segmentation :func:`encode` uses, for building ``word_tags``."""
    return _RE_WORD.findall(normalized_text)
