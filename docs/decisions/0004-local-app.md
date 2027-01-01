# Run the app locally, from the measured code

Status: accepted, December 31, 2026

## Context

The first app ran in the cloud with a saved copy of the original model. It asked for call length, and kept giving answers after the analysis was corrected.

## Options

| Option | Result |
|---|---|
| Replace the saved model | The app works again, until the code and the saved file differ |
| Remove the app | Nothing to maintain, and nothing to show |
| **Fit the model when the page opens, with the code that is tested** | Chosen |

## Decision

`app.py` calls the functions in `evaluate.py`. No fitted model is stored in the repository. The page runs on your computer.

## Consequences

- Opening the page takes about ten seconds.
- The page always matches the published evaluation, including the test that the model loses.
- Saved models, which run code when they are opened, are gone from the current files.
