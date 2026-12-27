# Nile Tashkeel

Arabic diacritization from scratch: restore the short vowels and case endings that written
Arabic leaves out, on a CPU, with a model whose mistakes can be read one by one.

Arabic text usually arrives undiacritized. The same letters can be several different words, and
only the small marks above and below them say which. This project trains a model to put those
marks back, measures how often it is wrong with the standard metric (diacritic error rate), and
publishes the words it gets wrong with the reason for each.

## Results

Measured on 1,000 rows of the Tashkeela test split (295,674 characters, 187,079 marks), with a
model trained on 40,000 rows of the training split. Every number below comes from
`make eval`, which writes `evidence/eval.json`.

| system | DER, all marks | DER, case endings excluded | words with an error (WER) | what it is |
| --- | --- | --- | --- | --- |
| no marks at all | 100.00% | 100.00% | 100% | the text as it arrives; the floor, not a model |
| most frequent mark per letter | 56.51% | 53.05% | not measured | one count per letter, no context |
| **backoff tagger (this project)** | **17.78%** | **11.75%** | **38.97%** | 5-character context, backed off to shorter ones |
| published state of the art | not reported as DER | not reported as DER | 3.12% (WikiNews-2014), 2.70% (WikiNews-2024) | BiLSTM, Mohamed & Mubarak, EMNLP 2025 |

The published row is in the same table because the gap is the point, and it is not a like-for-like
comparison: that work evaluates on WikiNews (modern standard Arabic news) and reports word error
rate, while this table's DER counts marks and the corpus here is classical Arabic. On the one
metric both report, this model is about twelve times worse. A 40,000-row training budget, a
five-character context and a CPU budget of under two minutes are the reason, not a different
definition.

Sources for the published row: [Advancing Arabic Diacritization: Improved Datasets, Benchmarking,
and State-of-the-Art Models](https://aclanthology.org/2025.emnlp-main.846.pdf), EMNLP 2025.

## What the model actually does

A backoff tagger: for each letter it looks up the most specific context it has seen at least three
times during training, and takes the most frequent mark for that context. Contexts run from the
whole word (for words of six letters or fewer) through five, three, two and one character windows,
prefixes and suffixes, down to the letter alone.

Which level answers how often is measured, not asserted (`make attribution`,
`evidence/attribution.json`):

| context level | share of letter positions | exact match when it answers |
| --- | --- | --- |
| 5-character window | 87.33% | 89.22% |
| 3-character window | 12.29% | 63.89% |
| 2-character window | 0.35% | 49.88% |
| 1-character window | 0.02% | 45.83% |

So this is, honestly, a five-character memoriser with a fallback chain. The ablation
(`make ablation`, `evidence/ablation.json`) shows what each level is worth: removing the
5-character window costs 9.85 points of DER, removing the 3-character window costs 0.94, and the
narrower levels cost nothing measurable because the next level down answers the same way.

## What it gets wrong

Every error in the 1,000-row sample is classified (`make errors`, `evidence/error-analysis.json`).
22,972 of 58,945 words contain at least one wrong mark.

| cause | on the case ending | inside the word | total |
| --- | --- | --- | --- |
| wrong vowel | 13,924 | 10,169 | 24,093 |
| mark replaced by a different kind | 499 | 1,817 | 2,316 |
| extra mark inserted | 362 | 1,871 | 2,233 |
| missing mark | 1,122 | 1,260 | 2,382 |
| shadda wrong or missing | 37 | 140 | 177 |
| other | 554 | 1,513 | 2,067 |
| **all causes** | **16,498** | **16,770** | **33,268** |

The largest single cause is the case ending, which needs syntax the model cannot see: whether a
noun is subject or object is decided by the rest of the sentence, not by five characters. The
second largest is the internal vowel pattern, where the same letters form different words.

The words it gets wrong most often are exactly the ambiguous function words:

| word | errors in the sample | why |
| --- | --- | --- |
| ان | 293 | could be إنّ, أنْ, or أنَّ; each takes different marks |
| من | 174 | preposition or relative pronoun |
| الله | 156 | the marks depend on the case and on what precedes it |
| بن | 156 | could be ابن with the alef elided, or بن |
| ابن | 91 | as above |

## Limits, stated plainly

- **The corpus is classical Arabic** (fiqh and literature from the Tashkeela collection), fully
  diacritized. Results on modern standard Arabic news or on dialect will be worse, and this model
  has never been trained on dialect.
- **Case endings are the weak point**, and they are the part a reader notices. The
  case-endings-excluded column exists because that is the honest way to separate "does not know
  grammar" from "does not know spelling".
- **Letters are never changed.** The model only inserts marks, so it cannot fix orthography
  (أ vs ا, ة vs ه). Letter error rate would be 0 by construction, which is why it is not reported
  as a result.
- **One training shard.** 40,000 of the available 326,661 training rows, chosen to keep training
  under two minutes on one CPU. Training on the full shard would take about eleven minutes and
  has not been measured here.
- **Peak memory during training is 1.8 GB** for 40,000 rows, because examples are held in memory
  while counting. It is the first thing to fix if the training set grows.
- **The model is 1.7 MB** of gzipped counts, committed so the repo works without training.

## Reproduce it

```bash
make setup      # pip install -e '.[test]'
make data       # downloads the three Tashkeela splits (~300 MB) and records their SHA-256
make test       # 14 unit tests, no data needed
make train      # 40,000 rows -> models/backoff.json.gz, ~85 s on one CPU
make eval       # the results table above
make ablation   # what each context level is worth
make attribution# which level answers how often
make errors     # the error table and the wrong-word list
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
art, and the error analysis says which mistakes make up the gap. A diacritizer that reports 17.78%
and hides its case-ending failures would be less useful than this one.

Built by [Ebrahim Fathy](https://github.com/HimaFathy). MIT licensed. The corpus is Tashkeela,
distributed by the Arabic ML community; see `scripts/fetch_data.py` for the exact files and hashes.
