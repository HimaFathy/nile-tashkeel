"""A backoff memorisation tagger: counts contexts, then backs off to shorter ones.

Why not a neural tagger: the point of this project is a model that trains on a
CPU in under a minute and whose behaviour can be inspected. A backoff tagger
does that, and every prediction can be traced to the context level that produced
it, which is what makes the error analysis honest.

Training is one pass of counting. Prediction walks the context levels from most
specific to most general and takes the first one with enough evidence.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict

from .features import context_keys, prepare

MIN_COUNT = 3


class BackoffTagger:
    def __init__(self, min_count: int = MIN_COUNT, cross_word: bool = False):
        self.min_count = min_count
        self.cross_word = cross_word
        # level -> key -> {label: count}
        self.tables: list[dict] = []
        self.default = ""

    # ---------------------------------------------------------------- training
    def fit(self, examples, prune_every: int = 500) -> "BackoffTagger":
        """examples: iterable of (letters, labels).

        Counting is streamed and singletons are pruned as training goes, so the
        peak memory stays flat instead of growing with the corpus. Without that
        pruning a 20k-row training run is killed on a 2 GB machine.
        """
        n_levels = len(LEVEL_NAMES)
        tables = [defaultdict(lambda: defaultdict(int)) for _ in range(n_levels)]
        totals = defaultdict(int)
        for n, (letters, labels) in enumerate(examples, 1):
            folded, pos_info, words = prepare(letters)
            for i, label in enumerate(labels):
                totals[label] += 1
                for key in context_keys(folded, i, pos_info, words, self.cross_word):
                    table = tables[_level_of(key)]
                    if key not in table:
                        table[key] = defaultdict(int)
                    table[key][label] += 1
            if prune_every and n % prune_every == 0:
                tables = [_prune(table) for table in tables]
        self.tables = [_prune(table) for table in tables]
        self.default = max(totals, key=totals.get) if totals else ""
        return self

    # -------------------------------------------------------------- prediction
    def label_at(self, folded, i, pos_info, words) -> str:
        for key in context_keys(folded, i, pos_info, words, self.cross_word):
            bucket = self.tables[_level_of(key)]
            counts = bucket.get(key)
            if counts is None:
                continue
            best, best_n = max(counts.items(), key=lambda kv: kv[1])
            if best_n >= self.min_count:
                return best
        return self.default

    def predict(self, letters: list[str]) -> list[str]:
        folded, pos_info, words = prepare(letters)
        return [self.label_at(folded, i, pos_info, words) for i in range(len(folded))]

    def predict_with_source(self, letters: list[str]):
        """Same predictions, plus the context level that produced each one.

        Used for the attribution table: a backoff model's accuracy is really a
        statement about which levels answer how often.
        """
        folded, pos_info, words = prepare(letters)
        labels, sources = [], []
        for i in range(len(folded)):
            label, level = self.label_at_with_source(folded, i, pos_info, words)
            labels.append(label)
            sources.append(level)
        return labels, sources

    def label_at_with_source(self, folded, i, pos_info, words):
        for key in context_keys(folded, i, pos_info, words, self.cross_word):
            level = _level_of(key)
            counts = self.tables[level].get(key)
            if counts is None:
                continue
            best, best_n = max(counts.items(), key=lambda kv: kv[1])
            if best_n >= self.min_count:
                return best, LEVEL_NAMES[level]
        return self.default, "default"

    # ------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        payload = {
            "min_count": self.min_count,
            "cross_word": self.cross_word,
            "level_names": LEVEL_NAMES,
            "default": self.default,
            # Keys are written as lists, not as "|"-joined strings: a joined key
            # turns the integer position into a string on load, and every key
            # that carries a position then silently stops matching. That bug cost
            # the word-identity and cross-word levels entirely.
            "tables": [
                [[list(key), counts] for key, counts in table.items()]
                for table in self.tables
            ],
        }
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BackoffTagger":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        model = cls(payload["min_count"], payload.get("cross_word", False))
        model.default = payload["default"]
        # A model saved before the cross-word levels existed lists its tables in
        # the old order; map them by level name so old models keep loading.
        saved_names = payload.get("level_names", LEGACY_LEVEL_NAMES)
        tables: list[dict] = [{} for _ in LEVEL_NAMES]
        for name, table in zip(saved_names, payload["tables"]):
            tables[LEVEL_NAMES.index(name)] = {
                tuple(key) if isinstance(key, list) else tuple(key.split("|")): counts
                for key, counts in table
            }
        model.tables = tables
        return model


LEVEL_NAMES = ["w", "wprev", "wnext", "ctx5", "ctx3", "ctx2", "ctx1", "prefix", "suffix",
               "letter", "punct"]
LEGACY_LEVEL_NAMES = ["w", "ctx5", "ctx3", "ctx2", "ctx1", "prefix", "suffix", "letter", "punct"]


def _level_of(key: tuple) -> int:
    return LEVEL_NAMES.index(key[0])


def _prune(table):
    """Drop contexts whose best label has less than MIN_COUNT support."""
    kept = {}
    for key, counts in table.items():
        if sum(counts.values()) >= MIN_COUNT:
            kept[key] = defaultdict(int, counts)
    return kept


class UnigramBaseline:
    """Always emit the most frequent label seen after that letter."""

    def fit(self, examples) -> "UnigramBaseline":
        counts = defaultdict(lambda: defaultdict(int))
        for letters, labels in examples:
            for ch, label in zip(letters, labels):
                counts[ch][label] += 1
        self.best = {ch: max(c.items(), key=lambda kv: kv[1])[0] for ch, c in counts.items()}
        return self

    def predict(self, letters: list[str]) -> list[str]:
        return [self.best.get(ch, "") for ch in letters]


class IdentityBaseline:
    """Emit no marks at all: the text as it arrives."""

    def predict(self, letters: list[str]) -> list[str]:
        return ["" for _ in letters]
