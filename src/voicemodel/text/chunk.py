"""Split long text into pieces the model can say in one go."""

from __future__ import annotations

import re

MAX_CHUNK_CHARS = 160


def split_sentences(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split normalised text at sentence ends, then at commas or spaces if still too long."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]
    chunks: list[str] = []
    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = max(sentence.rfind(", ", 0, max_chars), sentence.rfind(" ", 0, max_chars))
            cut = cut if cut > 0 else max_chars
            chunks.append(sentence[:cut].strip(" ,"))
            sentence = sentence[cut:].strip(" ,")
        if chunks and len(chunks[-1]) + len(sentence) + 1 <= max_chars // 2:
            chunks[-1] += " " + sentence  # merge very short neighbours
        else:
            chunks.append(sentence)
    return chunks
