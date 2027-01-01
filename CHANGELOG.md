# Changelog

## Unreleased

### Changed

- The evaluation uses only what is known before the call, chooses the model and threshold on validation rows, and compares the model with a simple rule. Recall is 0.59, not 0.77
- The original analysis moved to `docs/original-analysis.md` and is labeled as superseded

### Added

- A second test on the latest calls, where the model does about as well as chance
- Tests, CI, issue forms, a contributing guide, and a security policy

### Removed

- The committed virtual environment
