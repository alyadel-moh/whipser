"""Arabic text normalisation and a character tokenizer (CTC blank + attention SOS/EOS)."""
import json
import re
from collections import Counter

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_PUNCT = re.compile(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4\"'`.,;:!?()\[\]{}<>/\\|_*+=~^@#$%&\-\u2013\u2014\u00AB\u00BB\u2018\u2019\u201C\u201D\u2026]")
_SPACES = re.compile(r"\s+")
_ALEF = str.maketrans({"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627", "\u0671": "\u0627",
                       "\u0649": "\u064A"})  # alef variants -> bare alef, alef maqsura -> ya


def normalize(text):
    """Remove diacritics/tatweel/punctuation, unify Alef and Ya forms, lower-case Latin, collapse spaces."""
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = text.translate(_ALEF)
    text = _PUNCT.sub(" ", text).lower()
    return _SPACES.sub(" ", text).strip()


class CharTokenizer:
    BLANK, PAD, UNK, SOS_EOS = 0, 1, 2, 3
    SPECIALS = ["<blank>", "<pad>", "<unk>", "<sos/eos>"]

    def __init__(self, chars):
        self.chars = list(chars)
        self.c2i = {c: i + len(self.SPECIALS) for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.SPECIALS) + len(self.chars)

    @classmethod
    def build(cls, texts, min_count=1):
        counts = Counter()
        for t in texts:
            counts.update(t)
        return cls(sorted(c for c, n in counts.items() if n >= min_count))

    def encode(self, text):
        return [self.c2i.get(c, self.UNK) for c in text]

    def decode(self, ids):
        out = []
        for i in ids:
            j = int(i) - len(self.SPECIALS)
            if 0 <= j < len(self.chars):
                out.append(self.chars[j])
        return _SPACES.sub(" ", "".join(out)).strip()

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f)["chars"])
