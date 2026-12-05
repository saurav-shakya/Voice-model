"""Number-to-words for Hindi (Devanagari) and Indian English.

Both use the Indian grouping system (thousand, lakh, crore, arab).
"""

from __future__ import annotations

# Hindi has an irregular word for every number below 100.
HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस "
    "ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
    "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस "
    "इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस "
    "इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
    "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ "
    "इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर "
    "इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी "
    "इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे "
    "इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(HI_0_99) == 100

EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

# (value, Hindi word, English word), largest first.
_GROUPS = (
    (10**9, "अरब", "arab"),
    (10**7, "करोड़", "crore"),
    (10**5, "लाख", "lakh"),
    (10**3, "हज़ार", "thousand"),
    (10**2, "सौ", "hundred"),
)

HI_DIGITS = HI_0_99[:10]
EN_DIGITS = EN_ONES[:10]


def _en_below_100(n: int) -> str:
    if n < 20:
        return EN_ONES[n]
    tens, ones = divmod(n, 10)
    return EN_TENS[tens] + (" " + EN_ONES[ones] if ones else "")


def int_to_words(n: int, lang: str = "hi") -> str:
    """Spell a non-negative integer. ``lang`` is ``"hi"`` or ``"en"``."""
    if n < 0:
        return ("ऋण " if lang == "hi" else "minus ") + int_to_words(-n, lang)
    if n < 100:
        return HI_0_99[n] if lang == "hi" else _en_below_100(n)
    parts: list[str] = []
    for value, hi, en in _GROUPS:
        count, n = divmod(n, value)
        if count:
            parts.append(int_to_words(count, lang))
            parts.append(hi if lang == "hi" else en)
    if n:
        if lang == "en" and parts:
            parts.append("and")
        parts.append(int_to_words(n, lang))
    return " ".join(parts)


def digits_to_words(digits: str, lang: str = "hi") -> str:
    """Read a digit string one digit at a time (phone numbers, IDs, decimals)."""
    table = HI_DIGITS if lang == "hi" else EN_DIGITS
    return " ".join(table[int(d)] for d in digits)


def number_to_words(token: str, lang: str = "hi") -> str:
    """Spell a numeric token such as ``1,25,000``, ``3.14`` or ``007``."""
    grouped = "," in token
    token = token.replace(",", "")
    whole, _, frac = token.partition(".")
    if not whole.isdigit() or (frac and not frac.isdigit()):
        raise ValueError(f"not a number: {token!r}")
    # Phone numbers, PIN codes with leading zero and IDs are read digit by digit.
    if (len(whole) >= 9 and not grouped) or (len(whole) > 1 and whole[0] == "0"):
        words = digits_to_words(whole, lang)
    else:
        words = int_to_words(int(whole), lang)
    if frac:
        point = "दशमलव" if lang == "hi" else "point"
        words = f"{words} {point} {digits_to_words(frac, lang)}"
    return words
