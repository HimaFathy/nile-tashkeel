# Nile Tashkeel

Arabic diacritization from scratch: restore the short vowels and case endings that written
Arabic leaves out, on a CPU, with a model whose mistakes can be read one by one.

Arabic text usually arrives undiacritized. The same letters can be several different words, and
only the small marks above and below them say which. This project trains a model to put those
marks back, measures how often it is wrong with the standard metric (diacritic error rate), and
publishes the words it gets wrong with the reason for each.

## Results

Measured on 1,000 rows of the Tashkeela test split (295,674 characters, 187,079 marks), with a
model trained on 40,000 rows of the training split. Every number below comes from `make eval`,
which writes `evidence/eval.json`.

| system | DER, all marks | DER, case endings excluded | words with an error (WER) | what it is |
| --- | --- | --- | --- | --- |
| no marks at all | 100.00% | 100.00% | 100% | the text as it arrives; the floor, not a model |
| most frequent mark per letter | 56.51% | 53.05% | not measured | one count per letter, no context |
| **backoff tagger (this project)** | **14.51%** | **9.37%** | **32.44%** | word identity for short words, then a five-character window, then shorter ones |
| published state of the art | not reported as DER | not reported as DER | 3.12% (WikiNews-2014), 2.70% (WikiNews-2024) | BiLSTM, Mohamed & Mubarak, EMNLP 2025 |

The published row is in the same table because the gap is the point, and it is not a like-for-like
comparison: that work evaluates on WikiNews (modern standard Arabic news) and reports word error
rate, while this table's DER counts marks and the corpus here is classical Arabic. On the one
metric both report, this model is about ten times worse. A 40,000-row training budget, a
five-character context and a CPU budget of two minutes are the reason, not a different definition.

![A capture of make eval, make case-endings and make test running](docs/demo.gif)

*The GIF is a capture of the real commands above, not a mock: `make eval`,
`make case-endings`, `make test`. The Arabic output of the CLI is not shown
because terminal fonts do not shape Arabic joining correctly.*

Sources for the published row: [Advancing Arabic Diacritization: Improved Datasets, Benchmarking,
and State-of-the-Art Models](https://aclanthology.org/2025.emnlp-main.846.pdf), EMNLP 2025.

## What changed in the last pass, and why it matters

The first published version of this model reported **17.78%** DER. It reports **14.51%** now, and
the difference is a bug, not a better idea. Every key that carried a word position was written to
disk as a `"|"`-joined string, so on load the integer position came back as the string `"2"` and
no key ever matched again. The word-identity level was in the model and answered **nothing** after
a save and load, which is how every published number had been measured.

| | before | after |
| --- | --- | --- |
| DER, all marks | 17.78% | **14.51%** |
| DER, case endings excluded | 11.75% | **9.37%** |
| WER | 38.97% | **32.44%** |
| word-identity level answers | 0% of positions | 71.69% |

Keys are now serialised as JSON lists, and `tests/test_model.py` round-trips a model through a
file and asserts that the word-identity level still answers, so the failure cannot come back
silently.

## Routes tried for the case endings, and what they measured

Case endings are still the largest error class (13,771 of 27,144 wrong marks, 50.7%). Two routes
were built and measured against the same test rows (`make case-endings`,
`evidence/case-endings.json`); both are in the repo, neither is in the model:

| route | DER, all marks | verdict |
| --- | --- | --- |
| baseline (word identity + five-character window) | **14.51%** | kept |
| + cross-word context (previous/next word levels) | 14.55% | rejected: no gain, more keys, 2.3 MB model |
| + rule layer (definiteness, governing preposition, construct state) | 15.25% | rejected: over-fires, 2,923 marks changed for the worse |

A fourth knob, the minimum support a context needs before it answers (2 instead of 3), measured
14.51% as well: the threshold is not what constrains this model. Reproduce it with
`python scripts/train.py --rows 40000 --min-count 2 --out /tmp/mc2.json.gz` and the same eval.

The cross-word levels were first placed *above* the five-character window, which measured 26.26%:
a confident weak feature beating a strong one is exactly how a backoff model gets worse. Placed
below the local windows, where they can only answer what the local context cannot, they return to
14.55% and still add nothing. The rule layer fails for a related reason: definiteness and a
preceding preposition are real signals, but they are already implied by the neighbouring letters,
so the rules mostly re-decide marks the tagger had right.

## What the model actually does

A backoff tagger: for each letter it looks up the most specific context it has seen at least three
times during training, and takes the most frequent mark for that context. Contexts run from the
whole word (for words of six letters or fewer) through five, three, two and one character windows,
prefixes and suffixes, down to the letter alone.

Which level answers how often is measured, not asserted (`make attribution`,
`evidence/attribution.json`):

| context level | share of letter positions | exact match when it answers |
| --- | --- | --- |
| word identity (words of six letters or fewer) | 71.69% | 92.05% |
| 5-character window | 19.38% | 87.58% |
| 3-character window | 8.52% | 62.98% |
| 2-character window | 0.40% | 46.54% |
| 1-character window | 0.02% | 52.38% |

So this is a word memoriser with a five-character fallback, and it is worth being blunt about what
that means: for a word it has seen in training it is usually right, and for a word it has not seen
it drops to a five-character guess that is right 87.58% of the time. The ablation
(`make ablation`, `evidence/ablation.json`, 500 rows, full model 14.58% there) prices each level:
removing word identity costs 2.70 points, the 5-character window 2.60, the 3-character window 0.60,
and everything narrower costs nothing measurable because the next level down answers the same way.

## What it gets wrong

Every error in the 1,000-row sample is classified (`make errors`, `evidence/error-analysis.json`).
19,119 of 58,945 words contain at least one wrong mark (32.44%). Of 27,144 wrong marks:

| cause | on the case ending | inside the word | total |
| --- | --- | --- | --- |
| wrong vowel | 11,135 | 7,892 | 19,027 |
| mark replaced by a different kind | 836 | 1,714 | 2,550 |
| extra mark inserted | 438 | 1,375 | 1,813 |
| missing mark | 952 | 988 | 1,940 |
| shadda wrong or missing | 33 | 140 | 173 |
| other | 367 | 1,262 | 1,629 |
| **all causes** | **13,771** | **13,373** | **27,144** |

The largest single cause is the case ending, which needs syntax the model cannot see: whether a
noun is subject or object is decided by the rest of the sentence, not by five characters. That is
also why the rule layer above fails: the part of grammar that is decidable from adjacent words was
already captured, and the part that is not needs a parse.

The words it gets wrong most often are the ambiguous function words:

| word | errors in the sample | why |
| --- | --- | --- |
| ان | 585 | could be إنّ, أنْ, or أنَّ; each takes different marks |
| الله | 245 | the marks depend on the case and on what precedes it |
| من | 174 | preposition or relative pronoun |
| بن | 160 | could be ابن with the alef elided, or بن |
| ابن | 94 | as above |

## Limits, stated plainly

- **The corpus is classical Arabic** (fiqh and literature from the Tashkeela collection), fully
  diacritized. Results on modern standard Arabic news or on dialect will be worse, and this model
  has never been trained on dialect.
- **Case endings are the weak point**, and they are half of all remaining errors. The
  case-endings-excluded column exists because that is the honest way to separate "does not know
  grammar" from "does not know spelling". Two attempts to close the gap are measured and rejected
  above rather than left as future work.
- **Word memorisation is the mechanism, not a side effect.** 71.69% of positions are answered by
  word identity, so the score depends on how much of the vocabulary the training split covers.
  A domain shift costs more here than it would in a character-level neural model.
- **Letters are never changed.** The model only inserts marks, so it cannot fix orthography
  (أ vs ا, ة vs ه). Letter error rate would be 0 by construction, which is why it is not reported
  as a result.
- **One training shard.** 40,000 of the available 326,661 training rows, chosen to keep training
  near two minutes on one CPU. Training on the full shard has not been measured here.
- **Peak memory during training is 1.8 GB** for 40,000 rows, because examples are held in memory
  while counting. The cross-word variant needs more and was only trained where it fit.
- **The model is 1.2 MB** of gzipped counts, committed so the repo works without training.

## Reproduce it

```bash
make setup          # pip install -e '.[test]'
make data           # downloads the three Tashkeela splits (~300 MB) and records their SHA-256
make test           # 21 unit tests, no data needed
make train          # 40,000 rows -> models/backoff.json.gz, ~115 s on one CPU
make eval           # the results table above
make ablation       # what each context level is worth
make attribution    # which level answers how often
make errors         # the error table and the wrong-word list
make case-endings   # the rejected routes, measured against the baseline
```

Everything is computed at run time from the corpus. `evidence/` holds the output of the last run
of each script, including `train-report.json` with the training time, peak memory and model size.

Try it on a sentence:

```bash
PYTHONPATH=src python -m nile_tashkeel.cli --model models/backoff.json.gz "كتب الولد الدرس في البيت"
```

## Why this exists

It is the Arabic-first piece of a portfolio. The interesting part is not that a tagger can restore
some vowels; it is that the evaluation says exactly how far it is from the published state of the
art, that the error analysis says which mistakes make up the gap, and that the two obvious ways to
close it were built, measured and rejected in public rather than promised. A diacritizer that
reports 14.51% and hides its case-ending failures would be less useful than this one.

Built by [Ebrahim Fathy](https://github.com/HimaFathy). MIT licensed. The corpus is Tashkeela,
distributed by the Arabic ML community; see `scripts/fetch_data.py` for the exact files and hashes.

## Run it in one command

```bash
docker build -t nile-tashkeel .
docker run --rm nile-tashkeel                         # 21 tests, no data needed
docker run --rm nile-tashkeel make data train eval    # full reproduction, ~300 MB download
```

## More than the README

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) - the pieces, why a backoff
  tagger, the serialisation bug, and where the ceiling is.
- `evidence/case-endings.json` - the two rejected routes for case endings, with
  the numbers that rejected them.
- `evidence/coverage.json` - line coverage of `src/` (`make coverage`, 86.2%,
  measured with the standard library).
