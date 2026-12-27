"""Command line: diacritize text with a trained model."""
from __future__ import annotations

import argparse
import sys

from .corpus import align, is_arabic_letter
from .model import BackoffTagger


def diacritize(model: BackoffTagger, text: str) -> str:
    """Insert predicted marks after each letter of undiacritized text."""
    letters, _ = align(text)          # strips any marks that were already there
    labels = model.predict(letters)
    out = []
    for ch, label in zip(letters, labels):
        out.append(ch)
        if is_arabic_letter(ch):
            out.append(label)
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Diacritize Arabic text with a trained model")
    ap.add_argument("--model", default="models/backoff.json.gz")
    ap.add_argument("text", nargs="*", help="text to diacritize; reads stdin when empty")
    args = ap.parse_args()
    text = " ".join(args.text) if args.text else sys.stdin.read()
    model = BackoffTagger.load(args.model)
    print(diacritize(model, text))


if __name__ == "__main__":
    main()
