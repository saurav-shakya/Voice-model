"""Script detection and per-word language tagging.

Every word of the input gets one of three tags, which the model receives as an
extra embedding next to each character:

* ``DEVA``  - written in Devanagari (Hindi, or an English loanword spelled in
  Devanagari, as Hindi corpora do).
* ``EN``    - Latin script, English spelling ("meeting", "schedule").
* ``HI_ROM`` - Latin script, romanised Hindi ("kal", "nahi", "accha").

Telling ``EN`` from ``HI_ROM`` is what makes Roman-script Hinglish work: the
same letters are pronounced differently ("to", "main", "are"). Training data
carries the true tag; at inference :func:`tag_words` guesses it from a lexicon.
"""

from __future__ import annotations

import json
from pathlib import Path

PUNCT, DEVA, EN, HI_ROM = 0, 1, 2, 3
TAG_NAMES = ("punct", "deva", "en", "hi_rom")
NUM_TAGS = len(TAG_NAMES)


def is_devanagari(ch: str) -> bool:
    return "ऀ" <= ch <= "ॿ"


def is_latin(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def word_script(word: str) -> int:
    """``DEVA``, ``EN`` (meaning Latin) or ``PUNCT`` for a single word."""
    deva = sum(is_devanagari(c) for c in word)
    latin = sum(is_latin(c) for c in word)
    if deva == 0 and latin == 0:
        return PUNCT
    return DEVA if deva >= latin else EN


# Romanised Hindi words frequent enough to matter and that are either not
# English words or far more likely to be Hindi inside a Hinglish sentence.
# scripts/build_lexicon.py extends this seed list from corpus statistics into lexicon.json.
_SEED_HI_ROM = """
hai hain hoon hun hu ho tha thi the thay hoga hogi honge hota hoti hote hua hui hue
nahi nahin nhi mat na haan han ji jee kya kyu kyun kyon kyunki kaise kaisa kaisi kab
kahan kaha kidhar kaun kon kitna kitni kitne kis kiska kiski kiske kuch kuchh koi
main mai mein mujhe mujhko mera meri mere hum ham hamara hamari hamare humein hame
tum tu tera teri tere tumhara tumhari tumhare tumhe tujhe aap aapka aapki aapke aapko
yeh ye yah woh wo vo vah ve inka inki inke unka unki unke isko usko isse usse uska uski uske iska iski iske
ka ki ke ko se par pe tak bhi hi toh aur ya lekin magar par phir fir agar jab tab
abhi ab kal aaj parso subah shaam sham raat din dopahar baje saal mahina hafta der kaafi
bahut bahot bohot thoda thodi zyada jyada kam accha acha achha achchha theek thik sahi galat
kar karo kare karna karke karta karti karte kiya kiye karenge karunga karungi kijiye
raha rahi rahe rehna gaya gayi gaye jaa ja jao jana jaana jaata jaati aa aao aana aaya aayi aaye
de do dena diya diye di le lo lena liya liye li bol bolo bolna bola boli bata batao batana bataya
dekh dekho dekhna dekha sun suno sunna suna chal chalo chalna chala chalte ruk ruko
sakta sakti sakte chahiye chahta chahti chahte pata lagta lagti laga lagi mil milta milega milna
wala wali wale waala waali waale liye saath sath baad pehle pahle andar bahar upar neeche niche paas pass door
bhai behen didi yaar dost beta beti maa papa ghar kaam paisa paise rupaye rupay log baat cheez
ek teen char chaar paanch panch chhe saat aath nau das sau hazaar hazar
namaste shukriya dhanyavaad dhanyawad kripya zaroor zaruri jaldi dheere sab sabhi bas sirf
kyunki isliye isiliye waise vaise matlab shayad bilkul ekdum bada badi bade chhota chhoti chhote naya nayi naye purana
""".split()

# Latin words that are also valid English: without Hindi context they stay EN.
_AMBIGUOUS = {
    "main", "to", "do", "the", "par", "bus", "hum", "ham", "tab", "jab", "ab", "is", "us",
    "me", "a", "be", "so", "din", "pass", "door", "log", "son", "dost", "mat", "na", "ho",
    "hi", "tu", "the", "are", "aa", "de", "le", "lo", "bol", "sun", "chal", "mil", "kam",
    "pe", "ya", "ka", "ki", "ke", "ko", "se", "han", "sab", "bas", "wo", "vo", "ye", "ek",
    "das", "char", "teen", "sham", "di", "li", "ja", "ji", "fir", "saal", "bade", "bad",
}


class Lexicon:
    """Word lists used to tell romanised Hindi from English.

    * ``hi_rom``   - romanised Hindi word forms;
    * ``ambiguous`` - forms that are also English words ("main", "to", "do");
    * ``english``  - common English words, used to recognise that an unknown
      word is probably Hindi in an unseen spelling.
    """

    def __init__(self, hi_rom: set[str] | None = None, ambiguous: set[str] | None = None,
                 english: set[str] | None = None):
        self.hi_rom = set(_SEED_HI_ROM) if hi_rom is None else set(hi_rom)
        self.ambiguous = set(_AMBIGUOUS) if ambiguous is None else set(ambiguous)
        self.english = set() if english is None else set(english)

    @classmethod
    def load(cls, path: str | Path) -> "Lexicon":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        lex = cls()
        lex.hi_rom |= set(data.get("hi_rom", []))
        lex.ambiguous |= set(data.get("ambiguous", []))
        lex.english |= set(data.get("english", []))
        return lex

    def save(self, path: str | Path) -> None:
        data = {"hi_rom": sorted(self.hi_rom), "ambiguous": sorted(self.ambiguous),
                "english": sorted(self.english)}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")


_PACKAGED = Path(__file__).with_name("lexicon.json")
DEFAULT_LEXICON = Lexicon.load(_PACKAGED) if _PACKAGED.exists() else Lexicon()


def tag_words(words: list[str], lexicon: Lexicon | None = None) -> list[int]:
    """Tag each word as ``PUNCT``, ``DEVA``, ``EN`` or ``HI_ROM``.

    Words that can only be Hindi or only be English are tagged first. The
    rest - words that exist in both ("main", "to", "do") and words in neither
    list (Hindi in an unusual spelling, names) - follow the sentence: they are
    Hindi when the sentence is a Hindi one, English otherwise.
    """
    lex = lexicon or DEFAULT_LEXICON
    tags = [word_script(w) for w in words]
    undecided = []
    for i, (word, tag) in enumerate(zip(words, tags)):
        if tag != EN:
            continue
        word = word.lower().strip("'")
        if word in lex.hi_rom and word not in lex.ambiguous:
            tags[i] = HI_ROM
        elif word in lex.ambiguous or (lex.english and word not in lex.english):
            undecided.append(i)
    hindi = sum(t in (DEVA, HI_ROM) for t in tags)
    english = sum(t == EN for t in tags) - len(undecided)
    # A Hindi sentence often carries more English content words than Hindi
    # ones ("is app ko download karna easy hai"), so two clear Hindi words
    # are enough unless English outnumbers them more than two to one.
    if hindi >= 1 and (hindi >= english or (hindi >= 2 and 2 * hindi >= english)):
        for i in undecided:
            tags[i] = HI_ROM
    return tags


def sentence_language(tags: list[int]) -> str:
    """Bucket a tagged sentence as ``hi``, ``en`` or ``hinglish``."""
    kinds = {t for t in tags if t != PUNCT}
    if kinds <= {DEVA}:
        return "hi"
    if kinds <= {EN}:
        return "en"
    return "hinglish"
