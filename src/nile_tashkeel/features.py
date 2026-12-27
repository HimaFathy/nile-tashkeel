"""Features for the diacritization tagger.

Each Arabic letter gets a label: the mark string that follows it, or an empty
string when it carries no mark. Features are deliberately shallow and local,
because the model must run on a CPU in seconds and because a deeper model would
hide which signals are actually doing the work.
"""
from __future__ import annotations

from .corpus import normalise_letters, word_spans

BOUNDARY = "^"
NONE = ""


def letter_positions(letters: list[str]) -> list[tuple[int, int, int]]:
    """For each index: (word_index, position_in_word, word_length) or (-1, -1, 0)."""
    out = [(-1, -1, 0)] * len(letters)
    for w, (a, b) in enumerate(word_spans(letters)):
        length = b - a
        for i in range(a, b):
            out[i] = (w, i - a, length)
    return out


def position_class(pos: int, length: int) -> str:
    if pos == 0 and length == 1:
        return "only"
    if pos == 0:
        return "first"
    if pos == length - 1:
        return "last"
    return "mid"


def context_keys(letters: list[str], i: int, pos_info, words: list[str],
                 cross_word: bool = False) -> list[tuple]:
    """Feature keys from most specific to most general.

    Word-identity keys are kept only for short words. A full-form key for every
    word would memorise the training corpus instead of learning diacritics, and
    on classical Arabic it is also what blows the memory budget.
    """
    w, pos, length = pos_info[i]
    ch = letters[i]
    prev1 = letters[i - 1] if i > 0 else BOUNDARY
    prev2 = letters[i - 2] if i > 1 else BOUNDARY
    next1 = letters[i + 1] if i + 1 < len(letters) else BOUNDARY
    next2 = letters[i + 2] if i + 2 < len(letters) else BOUNDARY
    if w < 0:
        return [("punct", ch)]
    word = words[w]
    pclass = position_class(pos, length)
    keys = []
    if length <= 6:
        keys.append(("w", word, pos))
    keys.extend([
        ("ctx5", prev2, prev1, ch, next1, next2, pclass),
        ("ctx3", prev1, ch, next1, pclass),
    ])
    if cross_word:
        # A neighbouring word is weaker evidence than the letters immediately
        # around the mark, so these levels sit *below* the local windows: they
        # answer only where the local context was never seen. Putting them first
        # measured 26.26% DER against 14.51% - a confident weak feature beating
        # a strong one is how a backoff model gets worse.
        prev_word = words[w - 1] if w > 0 else BOUNDARY
        next_word = words[w + 1] if w + 1 < len(words) else BOUNDARY
        keys.extend([
            ("wprev", prev_word, pos, pclass),
            ("wnext", next_word, pos, pclass),
        ])
    keys.extend([
        ("ctx2", ch, next1, pclass),
        ("ctx1", prev1, ch, pclass),
        ("prefix", ch, word[:2], pclass),
        ("suffix", ch, word[-2:], pclass),
        ("letter", ch, pclass),
        ("punct", ch),
    ])
    return keys


def prepare(letters: list[str]) -> tuple[list[str], list[tuple[int, int, int]], list[str]]:
    """Normalise letters and return (folded letters, position info, words)."""
    folded = [normalise_letters(ch) for ch in letters]
    pos_info = letter_positions(folded)
    words = ["".join(folded[a:b]) for a, b in word_spans(folded)]
    return folded, pos_info, words
