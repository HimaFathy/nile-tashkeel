"""Which context level answers how often, and how accurate each one is.

A backoff tagger's accuracy is a statement about its levels, so this is the
honest complement to the ablation: the ablation shows what happens when a level
is unavailable, this shows how much work each level actually does.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nile_tashkeel.corpus import align, load_rows, word_spans  # noqa: E402
from nile_tashkeel.model import BackoffTagger  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", default="models/backoff.json.gz")
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument("--out", default="evidence/attribution.json")
    args = ap.parse_args()

    model = BackoffTagger.load(args.model)
    used = Counter()
    right = Counter()
    marks = Counter()
    total_marks = 0
    for row in load_rows(args.test, args.rows):
        letters, gold = align(row["diacratized"])
        pred, sources = model.predict_with_source(letters)
        spans = word_spans(letters)
        in_word = [False] * len(letters)
        for a, b in spans:
            for i in range(a, b):
                in_word[i] = True
        for i, (g, p, src) in enumerate(zip(gold, pred, sources)):
            if not in_word[i]:
                continue
            total_marks += 1
            used[src] += 1
            marks[src] += len(g)
            if g == p:
                right[src] += 1
    rows = []
    for level, n in used.most_common():
        rows.append({
            "level": level,
            "positions": n,
            "share_pct": round(n / total_marks * 100, 2),
            "exact_match_pct": round(right[level] / n * 100, 2) if n else None,
            "mark_share_pct": round(marks[level] / total_marks * 100, 2),
        })
    report = {"sample_rows": args.rows, "letter_positions": total_marks, "levels": rows}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for r in rows:
        print(f"{r['level']:8s} {r['share_pct']:6.2f}% of positions   exact {r['exact_match_pct']:6.2f}%")


if __name__ == "__main__":
    main()
