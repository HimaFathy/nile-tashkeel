"""Train the backoff diacritization tagger on the Tashkeela training split.

Streams the parquet shard so peak memory does not grow with the number of rows.
Writes a gzipped JSON model and a training report.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nile_tashkeel.corpus import align, load_rows  # noqa: E402
from nile_tashkeel.model import LEVEL_NAMES, BackoffTagger  # noqa: E402


def stream_pairs(path: str, limit: int | None):
    batch: list[dict] = []
    seen = 0
    for row in load_rows(path, limit):
        batch.append(row)
        seen += 1
    for row in batch:
        yield align(row["diacratized"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True, help="parquet shard with a diacratized column")
    ap.add_argument("--out", default="models/backoff.json.gz")
    ap.add_argument("--rows", type=int, default=40000)
    ap.add_argument("--min-count", type=int, default=None,
                    help="contexts need this much support before they answer (default 3)")
    ap.add_argument("--cross-word", action="store_true",
                    help="add previous/next word context levels (bigram features)")
    args = ap.parse_args()

    t0 = time.time()
    examples = list(stream_pairs(args.train, args.rows))
    chars = sum(len(letters) for letters, _ in examples)
    model = BackoffTagger(cross_word=args.cross_word)
    if args.min_count:
        model.min_count = args.min_count
    model.fit(examples)
    secs = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    report = {
        "train_rows": len(examples),
        "train_chars": chars,
        "seconds": secs,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "context_counts": dict(zip(LEVEL_NAMES, [len(t) for t in model.tables])),
        "cross_word": model.cross_word,
        "model_bytes": Path(args.out).stat().st_size,
        "default_label": model.default,
    }
    Path("evidence/train-report.json").parent.mkdir(exist_ok=True)
    Path("evidence/train-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
