"""Devanagari -> casual Roman ("Hinglish") transliteration.

This is the spelling people type in chats ("mujhe nahi pata"), not ISO 15919.
It is used two ways:

* training augmentation: Hindi transcripts are randomly re-spelled in Roman
  script so the model learns to read Roman Hinglish without Hinglish audio;
* evaluation: reference and ASR output are both romanised so that word error
  rate does not punish script differences ("मीटिंग" vs "meeting").

The rules handle inherent-schwa deletion ("करना" -> "karna", not "karana").
"""

from __future__ import annotations

import random
import re

VIRAMA, NUKTA, ANUSVARA, CHANDRABINDU, VISARGA = "्", "़", "ं", "ँ", "ः"

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "ळ": "l",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y"}
_INDEPENDENT = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o",
}
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e", "ॆ": "e", "ॊ": "o",
}
_LABIALS = set("पफबभम")
_GLIDES = {"y", "r", "l", "v"}

# Frequent words whose everyday spelling the rules do not produce. The first
# form is used in deterministic mode; all forms are sampled in augmentation.
_EXCEPTIONS: dict[str, tuple[str, ...]] = {
    "है": ("hai",), "हैं": ("hain",), "हूँ": ("hoon", "hu", "hun"), "हूं": ("hoon", "hu", "hun"),
    "में": ("mein", "me"), "मैं": ("main", "mai"), "नहीं": ("nahi", "nahin"),
    "वह": ("woh", "wo", "vo"), "यह": ("yeh", "ye"), "वो": ("wo", "vo", "woh"), "ये": ("ye", "yeh"),
    "क्यों": ("kyon", "kyun", "kyu"), "तो": ("toh", "to"), "कि": ("ki",),
    "अच्छा": ("accha", "acha", "achha"), "अच्छी": ("acchi", "achi", "achhi"), "अच्छे": ("acche", "ache", "achhe"),
    "कुछ": ("kuch", "kuchh"), "बहुत": ("bahut", "bohot", "bahot"), "ठीक": ("theek", "thik"),
    "हाँ": ("haan", "han"), "हां": ("haan", "han"), "हम": ("hum", "ham"),
    "वाला": ("wala",), "वाली": ("wali",), "वाले": ("wale",),
    "पहले": ("pehle", "pahle"), "पहला": ("pehla", "pahla"), "पहली": ("pehli", "pahli"),
    "कहाँ": ("kahan", "kaha"), "यहाँ": ("yahan", "yaha"), "वहाँ": ("wahan", "vahan", "waha"),
    "कहां": ("kahan", "kaha"), "यहां": ("yahan", "yaha"), "वहां": ("wahan", "vahan", "waha"),
    "गई": ("gayi", "gai"), "गए": ("gaye", "gae"), "गयी": ("gayi",), "गये": ("gaye",),
    "हुए": ("hue", "huye"), "क्योंकि": ("kyunki", "kyonki"), "इसलिए": ("isliye",),
    "ज़्यादा": ("zyada", "jyada"), "ज्यादा": ("zyada", "jyada"), "चाहिए": ("chahiye",),
    "कौन": ("kaun", "kon"), "छोटा": ("chhota", "chota"), "पानी": ("paani", "pani"),
    "धन्यवाद": ("dhanyavaad", "dhanyawad"), "ज़रूर": ("zaroor", "zarur"), "जरूर": ("zaroor", "jaroor"),
    "रहा": ("raha",), "रही": ("rahi",), "रहे": ("rahe",), "कहा": ("kaha",), "कह": ("keh", "kah"),
    "बहन": ("behen", "bahan"), "शहर": ("shehar", "shahar"), "लिए": ("liye",), "दिए": ("diye",),
    "किए": ("kiye",), "जाएगा": ("jayega", "jaega"), "जाएगी": ("jayegi", "jaegi"), "जाएंगे": ("jayenge", "jaenge"),
    "खाना": ("khana",), "जाना": ("jana", "jaana"), "आना": ("aana",), "करना": ("karna",),
    "ज़िंदगी": ("zindagi",), "सिर्फ़": ("sirf",), "सिर्फ": ("sirf",), "व": ("va",), "न": ("na",),
}


def _phones(word: str) -> list[list]:
    """Split a Devanagari word into ``[kind, text, is_schwa]`` phones."""
    out: list[list] = []
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        nxt = word[i + 1] if i + 1 < n else ""
        if ch == "ज" and word[i + 1:i + 3] == VIRAMA + "ञ":  # ज्ञ is said "gy"
            ch, i = "ञ", i + 2
            nxt = word[i + 1] if i + 1 < n else ""
            text = "gy"
        elif ch in _CONSONANTS:
            text = _CONSONANTS[ch]
        if ch in _CONSONANTS:
            if nxt == NUKTA:
                text = _NUKTA.get(ch, text)
                i += 1
                nxt = word[i + 1] if i + 1 < n else ""
            # Geminate written as plain + aspirated ("च्छ", "त्थ"): "cch", "tth".
            after = word[i + 2] if i + 2 < n else ""
            if nxt == VIRAMA and after in _CONSONANTS and _CONSONANTS[after] == text + "h":
                text = text[0]
            out.append(["C", text, False])
            if nxt in _MATRAS:
                out.append(["V", _MATRAS[nxt], False])
                i += 1
            elif nxt == VIRAMA:
                i += 1
            else:
                out.append(["V", "a", True])
        elif ch in _INDEPENDENT:
            out.append(["V", _INDEPENDENT[ch], False])
        elif ch in (ANUSVARA, CHANDRABINDU):
            out.append(["N", "m" if nxt in _LABIALS else "n", False])
        elif ch == VISARGA:
            out.append(["C", "h", False])
        # anything else (stray signs) is dropped
        i += 1
    return out


def _delete_schwas(phones: list[list]) -> list[list]:
    """Drop the inherent vowels Hindi does not pronounce."""
    n = len(phones)
    keep = [True] * n
    vowels = [i for i, p in enumerate(phones) if p[0] == "V"]
    # Word-final schwa is silent unless it is the only vowel or it follows a
    # cluster ending in a glide ("मित्र" -> mitra, "सत्य" -> satya).
    if n >= 2 and phones[-1][2] and len(vowels) > 1:
        cluster = n >= 3 and phones[-2][0] == "C" and phones[-3][0] == "C"
        if not (cluster and phones[-2][1] in _GLIDES):
            keep[-1] = False
    # Medial schwa is silent in the frame  vowel-consonant-_-consonant-vowel,
    # scanning right to left so that "समझना" gives "samajhna".
    for i in range(n - 2, 0, -1):
        if not phones[i][2] or not keep[i]:
            continue
        before = i >= 2 and phones[i - 1][0] == "C" and phones[i - 2][0] == "V" and keep[i - 2]
        after = i + 2 < n and phones[i + 1][0] == "C" and phones[i + 2][0] == "V" and keep[i + 2]
        if before and after:
            keep[i] = False
    return [p for p, k in zip(phones, keep) if k]


def _spell(phones: list[list], rng: random.Random | None) -> str:
    """Join phones, choosing among common spellings of long vowels."""
    n_vowels = sum(p[0] == "V" for p in phones)
    out = []
    for i, (kind, text, _) in enumerate(phones):
        first, last = i == 0, i == len(phones) - 1
        if kind == "V":
            if text == "aa":
                # "aap", "kaam" keep the double vowel; "ladka", "hamara" do not.
                short = last or (not first and n_vowels > 2)
                if rng and not last and rng.random() < 0.25:
                    short = not short
                text = "a" if short else "aa"
            elif text in ("ee", "oo"):
                short = last
                if rng and rng.random() < 0.25:
                    short = not short
                if short:
                    text = "i" if text == "ee" else "u"
        elif rng:
            if text == "v" and rng.random() < 0.3:
                text = "w"
            elif text == "chh" and rng.random() < 0.4:
                text = "ch"
            elif text == "ph" and rng.random() < 0.3:
                text = "f"
        out.append(text)
    return "".join(out)


def romanize_word(word: str, rng: random.Random | None = None) -> str:
    """Romanise one Devanagari word. Pass ``rng`` to sample spelling variants."""
    forms = _EXCEPTIONS.get(word)
    if forms:
        return rng.choice(forms) if rng else forms[0]
    return _spell(_delete_schwas(_phones(word)), rng)


_DEVA_WORD = re.compile(r"[ऀ-ॿ]+")


def romanize(text: str, rng: random.Random | None = None) -> str:
    """Romanise every Devanagari word in ``text``; other characters pass through."""
    return _DEVA_WORD.sub(lambda m: romanize_word(m.group(0), rng), text)
