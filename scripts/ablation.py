"""How much each context level contributes, measured by removing it at inference.

Retraining for every variant would take an hour; the levels are independent
lookups, so disabling one and re-scoring measures the same thing on the same
model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nile_tashkeel.corpus import align, der, load_rows, word_spans  # noqa: E402
from nile_tashkeel.model import LEVEL_NAMES, BackoffTagger  # noqa: E402


def score(model, test):
    totals = {k: 0 for k in ("errors", "gold_marks")}
    for letters, gold in test:
        pred = model.predict(letters)
        r = der(pred, gold, word_spans(letters))
        for k in totals:
            totals[k] += r[k]
    return round(totals["errors"] / totals["gold_marks"] * 100, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", default="models/backoff.json.gz")
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument("--out", default="evidence/ablation.json")
    args = ap.parse_args()

    model = BackoffTagger.load(args.model)
    test = [align(r["diacratized"]) for r in load_rows(args.test, args.rows)]
    full = score(model, test)
    rows = [{"variant": "full model", "der_pct": full, "delta_pp": 0.0}]
    for i, name in enumerate(LEVEL_NAMES):
        saved = model.tables[i]
        model.tables[i] = {}
        without = score(model, test)
        model.tables[i] = saved
        rows.append({"variant": f"without {name}", "der_pct": without,
                     "delta_pp": round(without - full, 2)})
    report = {"sample_rows": args.rows, "full_der_pct": full, "variants": rows}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for r in rows:
        print(f"{r['variant']:22s} DER {r['der_pct']:6.2f}%   {r['delta_pp']:+.2f} pp")


if __name__ == "__main__":
    main()
