"""Download the Tashkeela splits used here and record their hashes.

The corpus is the diacritized Tashkeela collection (classical Arabic, ~1M
words) as packaged by the Arabic ML community on Hugging Face. Only the splits
this project uses are fetched: one training shard, dev and test.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/arbml/tashkeela/resolve/main/data"
FILES = {
    "train-00000-of-00003-60227e6156ee0dec.parquet": "train",
    "dev-00000-of-00001-17ed3ba16276561e.parquet": "dev",
    "test-00000-of-00001-56edf7a2e1f6defc.parquet": "test",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, split in FILES.items():
        dest = out / name
        if not dest.exists():
            print(f"downloading {name} ({split})")
            urllib.request.urlretrieve(f"{BASE}/{name}", dest)
        manifest[split] = {"file": name, "bytes": dest.stat().st_size, "sha256": sha256(dest)}
        print(f"{split:5s} {dest.stat().st_size:>12,} bytes  {manifest[split]['sha256'][:16]}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
