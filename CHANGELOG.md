# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-27

### Fixed
- **Model serialisation.** Keys were written as `"|"`-joined strings, so an
  integer position became a string on load and every key carrying one stopped
  matching. The word-identity level, the strongest feature in the model,
  answered nothing after a save and load. DER 17.78% -> **14.51%**, WER 38.97% ->
  **32.44%**, share of positions answered by word identity 0% -> 71.69%.
  A round-trip regression test now guards it.

### Added
- Cross-word context levels (`wprev`, `wnext`), measured at 14.55% and rejected:
  they add keys and model size for no gain.
- A case-ending rule layer (`rules.py`: definiteness, governing preposition,
  construct state), measured at 15.25% and rejected: it over-fires.
- `make case-endings` and `evidence/case-endings.json`, which keep both rejected
  routes reproducible instead of deleting them.
- `--min-count` on the training script; 2 instead of 3 changes nothing, which is
  recorded in the README.
- `Dockerfile`, `docs/ARCHITECTURE.md`, `make coverage`, issue and pull request
  templates, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`.

## [0.1.0] - 2026-12-27

### Added
- First release: backoff tagger trained on 40,000 Tashkeela rows, DER against
  identity and unigram baselines, a published-SOTA row in the same table, an
  ablation, a context attribution and a full error analysis.
