# Architecture

```
corpus ──▶ align ──▶ (letters, marks per letter) ──▶ backoff tagger ──▶ marks
                                                        │
                                     word identity ──▶ 5-char ──▶ 3 ──▶ 2 ──▶ 1
```

## The pieces

| file | owns |
| --- | --- |
| `corpus.py` | reading Tashkeela, splitting text into letters and marks, the DER metric |
| `features.py` | the context keys, from most specific to most general |
| `model.py` | counting, backoff lookup, save/load |
| `rules.py` | the case-ending rule layer (measured, rejected, kept for comparison) |
| `cli.py` | diacritize a string with a trained model |

## Why a backoff tagger

The project's claim is that a CPU model with readable mistakes is more useful
than a black box with a better score it cannot explain. A backoff tagger trains in
one counting pass, every prediction can be traced to the context level that
produced it, and the ablation prices each level. A neural tagger would score
better and explain less, which is the trade this project deliberately did not
make.

## The bug that defined version 0.2

Keys were serialised as `"|"`-joined strings. On load, a key that carried an
integer position came back with a string, so it never matched again and the
word-identity level answered nothing. Every published number before the fix was
measured on that crippled model. Keys are now JSON lists, and
`tests/test_model.py` round-trips a model through a file to assert the level
still answers.

## Where the ceiling is

Case endings need syntax. The five-character window cannot see it, cross-word
context adds nothing (measured), and the rule layer over-fires (measured). A
morphological analyser or a neural model with a real sentence encoder is the next
step, and it is a different project, not a tweak to this one.
