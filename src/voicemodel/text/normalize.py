"""Text normalisation shared by training and inference.

Turns raw text ("Dr. Sharma ने ₹1,25,000 दिए, 5:30 PM तक") into the spoken
form the model is trained on: numbers, currency, symbols and abbreviations
are written out in the language of the surrounding sentence.
"""

from __future__ import annotations

import re
import unicodedata

from .numbers import int_to_words, number_to_words
from .script import EN, HI_ROM, is_devanagari, tag_words

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_PUNCT_MAP = str.maketrans({
    "।": ".", "॥": ".", "…": ".", "‘": "'", "’": "'", "`": "'", "“": " ", "”": " ", '"': " ",
    "–": ", ", "—": ", ", ";": ",", ":": ",", "(": ", ", ")": ", ", "[": ", ", "]": ", ",
    "/": " ", "\\": " ", "_": " ", "*": " ", "#": " ", "|": ", ", "~": " ",
    "‌": "", "‍": "", "﻿": "", " ": " ",
})

_LETTERS_EN = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "ay bee see dee ee eff jee aitch eye jay kay el em en oh pee cue ar ess tee you vee "
    "double-you ex why zed").split()))
_LETTERS_HI = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "ए बी सी डी ई एफ़ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड").split()))

# symbol -> (Hindi, English)
_SYMBOLS = {"%": ("प्रतिशत", "percent"), "&": ("और", "and"), "@": ("ऐट", "at"),
            "+": ("प्लस", "plus"), "=": ("बराबर", "equals"), "°": ("डिग्री", "degrees")}
_CURRENCY = {"₹": ("रुपये", "rupees"), "rs": ("रुपये", "rupees"), "rs.": ("रुपये", "rupees"),
             "inr": ("रुपये", "rupees"), "$": ("डॉलर", "dollars"), "€": ("यूरो", "euros"),
             "£": ("पाउंड", "pounds")}
_UNITS = {"km": ("किलोमीटर", "kilometres"), "kg": ("किलो", "kilograms"), "cm": ("सेंटीमीटर", "centimetres"),
          "gm": ("ग्राम", "grams"), "ml": ("मिलीलीटर", "millilitres"), "gb": ("जीबी", "gee bee"),
          "mb": ("एमबी", "em bee"), "am": ("ए एम", "ay em"), "pm": ("पी एम", "pee em"),
          "k": ("हज़ार", "thousand"), "cr": ("करोड़", "crore")}
_ABBREVIATIONS = {"dr.": "doctor", "mr.": "mister", "mrs.": "missus", "ms.": "miss", "prof.": "professor",
                  "st.": "saint", "etc.": "etcetera", "vs.": "versus", "no.": "number", "govt.": "government",
                  "डॉ.": "डॉक्टर", "श्री.": "श्री", "प्रो.": "प्रोफ़ेसर"}
_ORDINALS_EN = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth",
                20: "twentieth", 30: "thirtieth"}

_NUM = r"\d+(?:,\d+)*(?:\.\d+)?"
_RE_CURRENCY = re.compile(rf"(₹|\$|€|£|\b(?:rs\.?|inr)(?=\s|\d))\s*({_NUM})(?:\s*(k|cr|lakh|crore)\b)?", re.I)
_RE_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_RE_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.I)
_RE_NUM_UNIT = re.compile(rf"({_NUM})\s*(km|kg|cm|gm|ml|gb|mb|am|pm|k|cr)\b", re.I)
_RE_NUMBER = re.compile(_NUM)
_RE_ACRONYM = re.compile(r"\b[A-Z]{2,5}\b")
_RE_ABBREV = re.compile(r"(?<!\S)(" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")(?=\s|$)", re.I)


def _year_en(n: int) -> str | None:
    """English reads 1999 as "nineteen ninety nine"; Hindi reads it as a number."""
    if not (1100 <= n <= 1999 or 2010 <= n <= 2099) or n % 100 == 0:
        return None
    high, low = divmod(n, 100)
    return f"{int_to_words(high, 'en')} {'oh ' if low < 10 else ''}{int_to_words(low, 'en')}"


def _ordinal_en(n: int) -> str:
    if n in _ORDINALS_EN:
        return _ORDINALS_EN[n]
    if n > 20 and n % 10:
        return f"{int_to_words(n - n % 10, 'en')} {_ordinal_en(n % 10)}"
    return int_to_words(n, "en") + "th"


def _mostly_roman_hindi(text: str) -> bool:
    tags = tag_words(re.findall(r"[A-Za-z']+", text))
    return tags.count(HI_ROM) > tags.count(EN)


def normalize(text: str, number_lang: str | None = None) -> str:
    """Return the spoken form of ``text``.

    ``number_lang`` (``"hi"`` or ``"en"``) forces the language digits are read
    in. By default digits are read in Hindi when the text contains Devanagari
    or is mostly romanised Hindi ("kal 5 baje" -> "kal पाँच baje"; the
    tokenizer then spells the number in Roman too), and in English otherwise.
    """
    text = unicodedata.normalize("NFC", text).translate(_DEVA_DIGITS)
    lang = number_lang or ("hi" if any(is_devanagari(c) for c in text) or _mostly_roman_hindi(text) else "en")
    pick = 0 if lang == "hi" else 1

    text = _RE_ABBREV.sub(lambda m: _ABBREVIATIONS[m.group(1).lower()], text)

    def currency(m: re.Match) -> str:
        scale = m.group(3)
        scale_word = ""
        if scale:
            scale_word = " " + _UNITS.get(scale.lower(), (scale, scale))[pick] if scale.lower() in _UNITS else (
                " " + {"lakh": ("लाख", "lakh"), "crore": ("करोड़", "crore")}[scale.lower()][pick])
        return f" {number_to_words(m.group(2), lang)}{scale_word} {_CURRENCY[m.group(1).lower()][pick]} "

    text = _RE_CURRENCY.sub(currency, text)
    text = _RE_TIME.sub(
        lambda m: f"{int_to_words(int(m.group(1)), lang)} "
        + (int_to_words(int(m.group(2)), lang) if int(m.group(2)) else ("बजे" if lang == "hi" else "o'clock")),
        text)
    text = _RE_ORDINAL.sub(lambda m: _ordinal_en(int(m.group(1))), text)
    text = _RE_NUM_UNIT.sub(
        lambda m: f"{number_to_words(m.group(1), lang)} {_UNITS[m.group(2).lower()][pick]}", text)

    def number(m: re.Match) -> str:
        token = m.group(0)
        if lang == "en" and token.isdigit() and len(token) == 4:
            year = _year_en(int(token))
            if year:
                return year
        return number_to_words(token, lang)

    text = _RE_NUMBER.sub(number, text)
    for symbol, words in _SYMBOLS.items():
        text = text.replace(symbol, f" {words[pick]} ")
    for symbol in "₹$€£":
        text = text.replace(symbol, f" {_CURRENCY[symbol][pick]} ")

    letters = _LETTERS_HI if lang == "hi" else _LETTERS_EN
    text = _RE_ACRONYM.sub(lambda m: " ".join(letters[c] for c in m.group(0).lower()), text)

    text = text.translate(_PUNCT_MAP).lower()
    text = re.sub(r"\s+([.,?!])", r"\1", text)          # no space before punctuation
    text = re.sub(r"([.,?!])(?=[^\s.,?!])", r"\1 ", text)  # one space after it
    text = re.sub(r"[.,]*([?!])[.,?!]*", r"\1", text)   # "?!." -> "?"
    text = re.sub(r",+(?=\.)", "", text)
    text = re.sub(r"([.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip(" ,")
    return text
