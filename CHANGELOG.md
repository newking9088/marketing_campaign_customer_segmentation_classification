# Changelog

## Unreleased

## [0.1.0] - 2026-12-31

### Changed

- The evaluation uses only what is known before the call, chooses the model and threshold on validation rows, and compares the model with a simple rule. Recall is 0.59, not 0.77
- The original analysis and its files moved to `original/` and are labeled as superseded

### Added

- `app.py`, a page that shows how many subscribers a number of calls reaches, with the model and with a simple rule
- Diagrams, architecture, decision records, and the release process
- A second test on the latest calls, where the model does about as well as chance
- Tests, CI, issue forms, a contributing guide, and a security policy

### Removed

- The committed virtual environment
- The cloud app and the saved models. They needed call length, which is known only after a call
- A copy of a research paper. The [data page](https://archive.ics.uci.edu/dataset/222/bank+marketing) links to it
