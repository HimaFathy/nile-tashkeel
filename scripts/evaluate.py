"""Score a trained model and the two baselines on the Tashkeela test split.

Everything reported here is computed from the corpus at run time; nothing is
copied from a previous run. The sample size and the first-row index are written
into the evidence file so the number can be reproduced exactly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nile_tashkeel.corpus import align, der, load_rows, word_spans  # noqa: E402
from nile_tashkeel.model import BackoffTagger, IdentityBaseline, UnigramBaseline  # noqa: E402

LEVELS = ["w", "ctx5", "ctx3", "ctx2", "ctx1", "prefix", "suffix", "letter", "punct"]


def score(model, test):
    totals = {k: 0 for k in ("substitutions", "deletions", "insertions", "gold_marks", "errors")}
    totals_no_case = dict(totals)
    for letters, gold in test:
        pred = model.predict(letters)
        spans = word_spans(letters)
        for drop, acc in ((False, totals), (True, totals_no_case)):
            r = der(pred, gold, spans, drop_case_ending=drop)
            for key in acc:
                acc[key] += r[key]
    out = {}
    for name, acc in (("all_marks", totals), ("no_case_endings", totals_no_case)):
        out[name] = {
            "der_pct": round(acc["errors"] / acc["gold_marks"] * 100, 2) if acc["gold_marks"] else None,
            "gold_marks": acc["gold_marks"],
            "errors": acc["errors"],
            "substitutions": acc["substitutions"],
            "deletions": acc["deletions"],
            "insertions": acc["insertions"],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", required=True)
    ap.add_argument("--model", default="models/backoff.json.gz")
    ap.add_argument("--train", help="training shard, for the unigram baseline")
    ap.add_argument("--train-rows", type=int, default=5000)
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--out", default="evidence/eval.json")
    args = ap.parse_args()

    test_rows = load_rows(args.test, args.rows)
    test = [align(r["diacratized"]) for r in test_rows]
    chars = sum(len(letters) for letters, _ in test)

    results = {"sample": {"rows": len(test), "chars": chars, "first_row": 0,
                          "source": Path(args.test).name}}
    t = time.time()
    results["identity"] = score(IdentityBaseline(), test)
    results["identity"]["note"] = "emits no marks; 100% DER is the definition, kept as the floor"
    if args.train:
        train = [align(r["diacratized"]) for r in load_rows(args.train, args.train_rows)]
        results["unigram"] = score(UnigramBaseline().fit(train), test)
        results["unigram"]["trained_on_rows"] = len(train)
    model = BackoffTagger.load(args.model)
    results["backoff"] = score(model, test)
    results["backoff"]["model_bytes"] = Path(args.model).stat().st_size
    results["backoff"]["context_counts"] = dict(zip(LEVELS, [len(tb) for tb in model.tables]))
    results["seconds"] = round(time.time() - t, 1)

    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    for name in ("identity", "unigram", "backoff"):
        if name in results:
            a = results[name]["all_marks"]["der_pct"]
            b = results[name]["no_case_endings"]["der_pct"]
            print(f"{name:9s} DER {a:6.2f}%   without case endings {b:6.2f}%")


if __name__ == "__main__":
    main()
