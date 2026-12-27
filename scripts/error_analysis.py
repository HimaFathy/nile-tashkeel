"""Where the model is wrong, in words a reader can check.

For every word in the evaluation sample, compare predicted marks with gold
marks and classify each disagreement into one of a small number of causes. The
output is committed so the README can quote real examples instead of saying
"case endings are hard".
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nile_tashkeel.corpus import align, load_rows, word_spans  # noqa: E402
from nile_tashkeel.features import prepare  # noqa: E402
from nile_tashkeel.model import BackoffTagger  # noqa: E402

SHORT_VOWELS = set("\u064b\u064c\u064d\u064e\u064f\u0650")
SHADDA = "\u0651"


def classify(gold: str, pred: str) -> str:
    if gold == pred:
        return "correct"
    if not gold and pred:
        return "inserted_mark"
    if gold and not pred:
        return "missing_mark"
    if set(gold) == set(pred):
        return "mark_order"
    if SHADDA in gold and SHADDA in pred:
        return "shadda_with_wrong_vowel"
    if SHADDA in gold and SHADDA not in pred:
        return "missing_shadda"
    if SHADDA in pred and SHADDA not in gold:
        return "added_shadda"
    g, p = set(gold), set(pred)
    if g & SHORT_VOWELS and p & SHORT_VOWELS:
        return "wrong_vowel"
    if g & SHORT_VOWELS and not (p & SHORT_VOWELS):
        return "vowel_replaced_by_other_mark"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", default="models/backoff.json.gz")
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default="evidence/error-analysis.json")
    args = ap.parse_args()

    model = BackoffTagger.load(args.model)
    causes = Counter()
    wrong_words = Counter()
    examples: dict[str, list] = {}
    word_total = 0
    word_wrong = 0

    for row in load_rows(args.test, args.rows):
        letters, gold = align(row["diacratized"])
        pred = model.predict(letters)
        folded, pos_info, words = prepare(letters)
        spans = word_spans(letters)
        for w, (a, b) in enumerate(spans):
            word_total += 1
            bad = False
            word_causes = []
            for i in range(a, b):
                cause = classify(gold[i], pred[i])
                if i == b - 1 and cause != "correct":
                    cause = "case_ending:" + cause
                causes[cause] += 1
                if cause != "correct":
                    bad = True
                    word_causes.append((i - a, cause, gold[i], pred[i]))
                    examples.setdefault(cause, []).append({
                        "word": words[w],
                        "gold": "".join(letters[a:b]),
                        "position_in_word": i - a,
                        "word_length": b - a,
                    })
            if bad:
                word_wrong += 1
                wrong_words[words[w]] += 1

    report = {
        "sample_rows": args.rows,
        "words": word_total,
        "words_with_an_error": word_wrong,
        "word_error_rate_pct": round(word_wrong / word_total * 100, 2) if word_total else None,
        "mark_causes": dict(causes.most_common()),
        "top_wrong_words": [
            {"word": w, "errors": n} for w, n in wrong_words.most_common(args.top)
        ],
        "examples_by_cause": {k: v[:12] for k, v in examples.items()},
    }
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("words", "words_with_an_error",
                                            "word_error_rate_pct", "mark_causes")},
                     indent=2, ensure_ascii=False))
    print("top wrong words:", [w["word"] for w in report["top_wrong_words"][:12]])


if __name__ == "__main__":
    main()
