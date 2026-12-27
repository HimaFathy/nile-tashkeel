"""A rule layer over the tagger's case endings.

The tagger sees five characters. A case ending is decided by the words around
the noun, so these three rules encode the part of Arabic grammar that is
knowable without parsing: definiteness, a governing preposition, and the first
term of a construct state. Each rule only ever touches the word-final mark, and
each one is counted so its effect can be measured instead of assumed.
"""
from __future__ import annotations

from collections import Counter

from .corpus import normalise_letters, word_spans
from .features import prepare

TANWIN = frozenset("\u064b\u064c\u064d")          # fathatan, dammatan, kasratan
SHADDA = "\u0651"
KASRA = "\u0650"
KASRATAN = "\u064d"

# Words that govern the genitive in the following noun. Deliberately short and
# unambiguous: every entry is a preposition, so the rule cannot fire on a verb.
PARTICLES = frozenset({
    "\u0641\u064a", "\u0645\u0646", "\u0639\u0644\u0649", "\u0639\u0646",
    "\u0627\u0644\u0649", "\u0628", "\u0644", "\u0643", "\u062d\u062a\u0649",
    "\u0645\u0646\u0630", "\u0639\u0646\u062f", "\u0628\u064a\u0646",
    "\u062e\u0644\u0627\u0644", "\u0628\u0639\u062f", "\u0642\u0628\u0644",
    "\u0645\u0639",
})
DEFINITE_PREFIX = "\u0627\u0644"                   # al-


def apply_rules(pred: list[str], letters: list[str]) -> tuple[list[str], Counter]:
    """Return predictions with the case-ending rules applied, plus firing counts."""
    folded, _, _ = prepare(letters)
    spans = word_spans(folded)
    words = ["".join(folded[a:b]) for a, b in spans]
    out = list(pred)
    fired: Counter = Counter()

    for index, (start, end) in enumerate(spans):
        last = end - 1
        word = words[index]
        previous = words[index - 1] if index > 0 else None
        following = words[index + 1] if index + 1 < len(words) else None
        label = out[last]
        definite = word.startswith(DEFINITE_PREFIX) and len(word) > len(DEFINITE_PREFIX)

        if definite and any(mark in label for mark in TANWIN):
            # A definite noun is never nunated.
            new = "".join(mark for mark in label if mark not in TANWIN)
            if new != label:
                out[last] = new
                fired["definite_drops_tanwin"] += 1
        elif previous in PARTICLES:
            # A preposition puts the following noun in the genitive.
            target = KASRA if definite else KASRATAN
            new = (SHADDA + target) if SHADDA in label else target
            if new != label:
                out[last] = new
                fired["preposition_governs_genitive"] += 1
        elif following and following.startswith(DEFINITE_PREFIX) and not definite:
            # First term of a construct state: no nunation.
            if any(mark in label for mark in TANWIN):
                new = "".join(mark for mark in label if mark not in TANWIN)
                if new != label:
                    out[last] = new
                    fired["construct_drops_tanwin"] += 1
    return out, fired
