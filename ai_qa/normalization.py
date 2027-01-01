import re
import unicodedata

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")

CYR_TO_LAT = {
    "а": "a", "А": "A",
    "в": "b", "В": "B",
    "с": "c", "С": "C",
    "е": "e", "Е": "E",
    "ё": "e", "Ё": "E",
    "н": "h", "Н": "H",
    "і": "i", "І": "I",
    "к": "k", "К": "K",
    "м": "m", "М": "M",
    "о": "o", "О": "O",
    "р": "p", "Р": "P",
    "т": "t", "Т": "T",
    "у": "y", "У": "Y",
    "х": "x", "Х": "X",
}

LAT_TO_CYR = {
    "a": "а", "A": "А",
    "b": "в", "B": "В",
    "c": "с", "C": "С",
    "e": "е", "E": "Е",
    "h": "н", "H": "Н",
    "k": "к", "K": "К",
    "m": "м", "M": "М",
    "o": "о", "O": "О",
    "p": "р", "P": "Р",
    "t": "т", "T": "Т",
    "y": "у", "Y": "У",
    "x": "х", "X": "Х",
}

LEET_LAT = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"}
LEET_CYR = {"0": "о", "3": "з", "4": "ч", "6": "б", "@": "а"}

_PUNCT_LETTERS_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁёІі])(?:[A-Za-zА-Яа-яЁёІі][._\-*]){2,}[A-Za-zА-Яа-яЁёІі](?![A-Za-zА-Яа-яЁёІі])"
)
_SPACED_LETTERS_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁёІі])(?:[A-Za-zА-Яа-яЁёІі] ){2,}[A-Za-zА-Яа-яЁёІі](?![A-Za-zА-Яа-яЁёІі])"
)

_CYR_RE = re.compile(r"[А-Яа-яЁё]")
_LAT_RE = re.compile(r"[A-Za-z]")

_TRANSLIT_CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

_TRANSLIT_LAT_TO_CYR_MULTI = [
    ("shch", "щ"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"),
    ("ch", "ч"), ("sh", "ш"), ("yu", "ю"), ("ya", "я"),
]
_TRANSLIT_LAT_TO_CYR_SINGLE = {
    "a": "а", "b": "б", "v": "в", "g": "г", "d": "д", "e": "е", "z": "з",
    "i": "и", "y": "й", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
    "p": "п", "r": "р", "s": "с", "t": "т", "u": "у", "f": "ф", "c": "к",
}


def strip_zero_width(text: str) -> str:
    return ZERO_WIDTH_RE.sub("", text)


def _detect_script(text: str) -> str:
    cyr = len(_CYR_RE.findall(text))
    lat = len(_LAT_RE.findall(text))
    return "cyr" if cyr > lat else "lat"


def normalize_homoglyphs(text: str, target_script: str = "auto") -> str:
    script = _detect_script(text) if target_script == "auto" else target_script
    table = LAT_TO_CYR if script == "cyr" else CYR_TO_LAT
    return "".join(table.get(ch, ch) for ch in text)


def collapse_spaced_obfuscation(text: str) -> str:
    out = _PUNCT_LETTERS_RE.sub(lambda m: re.sub(r"[._\-*]+", "", m.group(0)), text)
    return _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), out)


def normalize_leetspeak(text: str, target_script: str = "auto") -> str:
    script = _detect_script(text) if target_script == "auto" else target_script
    leet_map = LEET_CYR if script == "cyr" else LEET_LAT

    def _fix_token(token: str) -> str:
        has_alpha = any(ch.isalpha() for ch in token)
        if not has_alpha:
            return token
        return "".join(leet_map.get(ch, ch) for ch in token)

    return re.sub(r"\S+", lambda m: _fix_token(m.group(0)), text)


def transliterate_cyr_to_lat(text: str) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        if low in _TRANSLIT_CYR_TO_LAT:
            rep = _TRANSLIT_CYR_TO_LAT[low]
            out.append(rep.capitalize() if ch.isupper() and rep else rep)
        else:
            out.append(ch)
    return "".join(out)


def transliterate_lat_to_cyr(text: str) -> str:
    low = text.lower()
    for src, dst in _TRANSLIT_LAT_TO_CYR_MULTI:
        low = low.replace(src, dst)
    return "".join(_TRANSLIT_LAT_TO_CYR_SINGLE.get(ch, ch) for ch in low)


def normalize_adversarial_text(text: str, target_script: str = "auto") -> str:
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = strip_zero_width(cleaned)
    script = _detect_script(cleaned) if target_script == "auto" else target_script
    cleaned = normalize_homoglyphs(cleaned, target_script=script)
    cleaned = normalize_leetspeak(cleaned, target_script=script)
    cleaned = collapse_spaced_obfuscation(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()
