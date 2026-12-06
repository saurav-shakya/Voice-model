import random

import pytest

from voicemodel.text import (DEVA, EN, HI_ROM, PUNCT, decode, encode, normalize, romanize, romanize_word,
                             sentence_language, split_words, tag_words)
from voicemodel.text.numbers import int_to_words, number_to_words


@pytest.mark.parametrize("n,hi,en", [
    (0, "शून्य", "zero"),
    (21, "इक्कीस", "twenty one"),
    (99, "निन्यानवे", "ninety nine"),
    (101, "एक सौ एक", "one hundred and one"),
    (125000, "एक लाख पच्चीस हज़ार", "one lakh twenty five thousand"),
    (10000000, "एक करोड़", "one crore"),
])
def test_int_to_words(n, hi, en):
    assert int_to_words(n, "hi") == hi
    assert int_to_words(n, "en") == en


def test_number_tokens():
    assert number_to_words("1,25,000", "en") == "one lakh twenty five thousand"
    assert number_to_words("3.14", "en") == "three point one four"
    assert number_to_words("007", "en") == "zero zero seven"
    # a phone number is read digit by digit, a grouped amount is not
    assert number_to_words("9876543210", "hi").split()[:2] == ["नौ", "आठ"]
    assert number_to_words("98,76,54,321", "en").startswith("ninety eight crore")


@pytest.mark.parametrize("word,roman", [
    ("करना", "karna"), ("समझना", "samajhna"), ("लड़का", "ladka"), ("कमल", "kamal"),
    ("नमकीन", "namkeen"), ("मित्र", "mitra"), ("धर्म", "dharm"), ("पत्थर", "patthar"),
    ("ज्ञान", "gyaan"), ("मीटिंग", "meeting"), ("नहीं", "nahi"), ("है", "hai"), ("में", "mein"),
    ("ज़रूरी", "zaroori"), ("किताब", "kitaab"), ("अच्छा", "accha"),
])
def test_romanize_word(word, roman):
    assert romanize_word(word) == roman


def test_romanize_sentence_keeps_other_text():
    assert romanize("मुझे नहीं पता, ok?") == "mujhe nahi pata, ok?"


def test_romanize_variants_are_sampled():
    rng = random.Random(0)
    forms = {romanize_word("बहुत", rng) for _ in range(50)}
    assert forms == {"bahut", "bohot", "bahot"}


def test_normalize_hindi_context():
    out = normalize("Dr. Sharma ने ₹1,25,000 दिए।")
    assert out == "doctor sharma ने एक लाख पच्चीस हज़ार रुपये दिए."


def test_normalize_english_context():
    out = normalize("Budget is Rs. 2.5 lakh & 10% extra on 21st March 2024!")
    assert out == "budget is two point five lakh rupees and ten percent extra on twenty first march twenty twenty four!"


def test_normalize_acronyms_and_punctuation():
    assert normalize("AI और ML (शायद)…") == "ए आई और एम एल, शायद."
    assert normalize("Call the USA — now") == "call the you ess ay, now"
    assert normalize("  hello   world  ") == "hello world"


def test_tagging_hinglish():
    words = split_words(normalize("kal meeting hai, aap aa rahe ho na?"))
    tags = tag_words(words)
    assert dict(zip(words, tags)) == {
        "kal": HI_ROM, "meeting": EN, "hai": HI_ROM, ",": PUNCT, "aap": HI_ROM, "aa": HI_ROM,
        "rahe": HI_ROM, "ho": HI_ROM, "na": HI_ROM, "?": PUNCT}
    assert sentence_language(tags) == "hinglish"


def test_tagging_english_stays_english():
    # "the", "main", "to" and "do" are also romanised Hindi words
    words = split_words(normalize("the main thing to do is wait"))
    assert set(tag_words(words)) == {EN}
    assert sentence_language(tag_words(words)) == "en"


def test_tagging_devanagari():
    words = split_words(normalize("आज मौसम अच्छा है"))
    assert set(tag_words(words)) == {DEVA}


def test_encode_spells_hindi_in_roman_inside_mixed_script_sentences():
    ids, tags = encode("कल meeting है")
    assert decode(ids) == "kal meeting hai"
    assert DEVA not in tags and HI_ROM in tags and EN in tags


def test_encode_keeps_single_script_sentences_and_training_tags():
    assert decode(encode("कल बैठक है")[0]) == "कल बैठक है"
    assert decode(encode("is this the right bus to pune?")[0]) == "is this the right bus to pune?"
    ids, tags = encode("कल meeting है", word_tags=[DEVA, EN, DEVA])  # training passes its own tags
    assert decode(ids) == "कल meeting है" and HI_ROM not in tags


def test_encode_round_trip_and_tags():
    ids, tags = encode("kal मीटिंग hai!", romanize_mixed=False)
    assert decode(ids) == "kal मीटिंग hai!"
    assert len(ids) == len(tags)
    assert tags[:3] == [HI_ROM] * 3 and tags[3] == PUNCT and tags[4] == DEVA and tags[-1] == PUNCT


def test_encode_drops_unknown_characters():
    ids, _ = encode("héllo 你好 wörld")
    assert decode(ids) == "hllo wrld"


def test_numbers_follow_the_language_of_a_roman_sentence():
    assert decode(encode("Kal subah 10 baje meeting hai, please time pe aa jaana.")[0]) == \
        "kal subah das baje meeting hai, please time pe aa jaana."
    assert normalize("Please send me 5 copies by Friday.") == "please send me five copies by friday."
