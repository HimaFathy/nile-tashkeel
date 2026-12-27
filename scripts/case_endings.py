"""Compare two routes for case endings: cross-word context vs a rule layer.

Both are measured against the same test rows and the same baselines, so the
comparison is the point, not a claim that either is best in general.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nile_tashkeel.corpus import align, der, load_rows, word_spans  # noqa: E402
from nile_tashkeel.model import BackoffTagger  # noqa: E402
from nile_tashkeel.rules import apply_rules  # noqa: E402


def score(model, test, rules: bool) -> dict:
    totals = {k: 0 for k in ("substitutions", "deletions", "insertions", "gold_marks", "errors")}
    no_case = dict(totals)
    fired: Counter = Counter()
    changed = 0
    for letters, gold in test:
        pred = model.predict(letters)
        if rules:
            adjusted, counts = apply_rules(pred, letters)
            changed += sum(1 for a, b in zip(pred, adjusted) if a != b)
            fired.update(counts)
            pred = adjusted
        spans = word_spans(letters)
        for drop, acc in ((False, totals), (True, no_case)):
            result = der(pred, gold, spans, drop_case_ending=drop)
            for key in acc:
                acc[key] += result[key]
    return {
        "der_all_marks_pct": round(totals["errors"] / totals["gold_marks"] * 100, 2),
        "der_no_case_endings_pct": round(no_case["errors"] / no_case["gold_marks"] * 100, 2),
        "errors": totals["errors"],
        "gold_marks": totals["gold_marks"],
        "rules_fired": dict(fired),
        "marks_changed_by_rules": changed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", required=True)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--models", nargs="+", default=[
        "models/backoff.json.gz",
        "models/backoff-20k.json.gz",
        "models/backoff-cross-20k.json.gz",
    ])
    args = ap.parse_args()

    test = [align(row["diacratized"]) for row in load_rows(args.test, args.rows)]
    report = {"test_rows": len(test), "systems": []}
    for path in args.models:
        started = time.time()
        model = BackoffTagger.load(path)
        for rules in (False, True):
            result = score(model, test, rules)
            report["systems"].append({
                "model": Path(path).name,
                "cross_word": model.cross_word,
                "rules": rules,
                **result,
                "seconds": round(time.time() - started, 1),
            })
            print(f"{Path(path).name:28s} rules={rules!s:5s} "
                  f"DER {result['der_all_marks_pct']:6.2f}%  "
                  f"no-case {result['der_no_case_endings_pct']:6.2f}%  "
                  f"changed={result['marks_changed_by_rules']}")
    Path("evidence/case-endings.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
