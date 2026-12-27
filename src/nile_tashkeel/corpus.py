"""Read diacritized Arabic text and split it into letter/mark pairs.

Arabic diacritics are combining marks that follow a letter. Every character in
the corpus is either a letter, a mark, or something to leave alone (space,
punctuation, digits). A row of the corpus is a plain undiacritized string plus
its diacritized twin; this module aligns them into (letters, marks-per-letter).
"""
from __future__ import annotations

import unicodedata

# Short vowels, tanwin, shadda, sukun, superscript alef, and the tatweel that
# the corpus uses as a letter-like filler. Dagger alef is a mark too.
MARKS = frozenset("\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670")
TATWEEL = "\u0640"

# Letters that can carry a mark. Everything else (space, punctuation, digits,
# Latin) is passed through untouched and gets no label.
def is_arabic_letter(ch: str) -> bool:
    if ch in MARKS:
        return False
    return "\u0621" <= ch <= "\u064a" or ch in {TATWEEL}


def strip_marks(text: str) -> str:
    return "".join(ch for ch in text if ch not in MARKS)


def normalise_letters(text: str) -> str:
    """Fold the orthographic variants that carry no meaning for diacritics.

    Alef with hamza above/below and bare alef are the same carrier letter for
    this task, as are alef maqsura and yeh. Folding them shrinks the feature
    space without changing which mark a letter takes.
    """
    table = {"\u0623": "\u0627", "\u0625": "\u0627", "\u0622": "\u0627",
             "\u0649": "\u064a", "\u0629": "\u0647"}
    return "".join(table.get(ch, ch) for ch in text)


def align(diacritized: str):
    """Return (letters, labels) where labels[i] is the mark string after letters[i].

    The label is the full sequence of marks that follows the letter, so shadda
    plus a vowel is one label, not two. An empty label means "no mark".
    """
    letters: list[str] = []
    labels: list[str] = []
    for ch in diacritized:
        if ch in MARKS:
            if not labels:
                # A mark with no preceding letter: corpus noise, drop it.
                continue
            labels[-1] += ch
        else:
            letters.append(ch)
            labels.append("")
    return letters, labels


def load_rows(path: str, limit: int | None = None) -> list[dict]:
    """Read rows without materialising the whole file.

    The training shard is 224 MB; reading it whole and slicing afterwards is
    what made a 2k-row experiment use 1.7 GB. Read in batches and stop at the
    limit instead.
    """
    import pyarrow.parquet as pq

    out: list[dict] = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["diacratized", "text"]):
        out.extend(batch.to_pylist())
        if limit and len(out) >= limit:
            return out[:limit]
    return out


def word_spans(letters: list[str]) -> list[tuple[int, int]]:
    """Index ranges of words (runs of Arabic letters) in the letter list."""
    spans = []
    start = None
    for i, ch in enumerate(letters):
        if is_arabic_letter(ch):
            if start is None:
                start = i
        else:
            if start is not None:
                spans.append((start, i))
                start = None
    if start is not None:
        spans.append((start, len(letters)))
    return spans


def word_marks(letters: list[str], labels: list[str], spans):
    """Yield (word_letters, word_labels) for each word span."""
    for a, b in spans:
        yield "".join(letters[a:b]), labels[a:b]


def der(pred: list[str], gold: list[str], spans, drop_case_ending: bool = False) -> dict:
    """Diacritic error rate over marks, counting substitutions, deletions and insertions.

    Letters are never changed by this project, so a letter-level error rate
    would be 0 by construction and is not reported as a result.
    """
    sub = dele = ins = 0
    gold_marks = 0
    for a, b in spans:
        last = b - 1
        for i in range(a, b):
            g = gold[i]
            p = pred[i]
            if drop_case_ending and i == last:
                # Case endings need syntax the model cannot see. Excluding them
                # means ignoring the word-final mark on both sides, not deleting
                # it from the gold only.
                continue
            gold_marks += len(g)
            sub, dele, ins = _edit(g, p, sub, dele, ins)
    errors = sub + dele + ins
    return {
        "substitutions": sub,
        "deletions": dele,
        "insertions": ins,
        "gold_marks": gold_marks,
        "errors": errors,
        "der": errors / gold_marks if gold_marks else 0.0,
    }


def _edit(g: str, p: str, sub: int, dele: int, ins: int):
    """Edit distance between two short mark strings, accumulated into counters."""
    n, m = len(g), len(p)
    if n == 0 and m == 0:
        return sub, dele, ins
    if g == p:
        return sub, dele, ins
    # Both strings are at most 3 marks; a plain DP is exact and fast enough.
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if g[i - 1] == p[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    # Recover the operation mix by walking the matrix back.
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if g[i - 1] == p[j - 1] else 1):
            if g[i - 1] != p[j - 1]:
                sub += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return sub, dele, ins
