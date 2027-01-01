# Architecture

One script prepares the data, fits the models, and measures them. The app uses the same functions, so it can't show a different model from the one that was measured.

![Rows are split into training, validation, and test, and each part has one use](diagrams/evaluation.svg)

## From data to result

1. `load` reads the raw file and drops call length.
2. `split` returns row numbers for training, validation, and test, either at random or in calling order.
3. `fit` fits logistic regression and XGBoost, then picks the one with the better average precision on validation rows. It sets the threshold on the same rows.
4. `run` scores the test rows once, next to the rule.
5. `--check` compares the scores with `results.json`. CI runs it on every change.

## Files

| Path | Job |
|---|---|
| `evaluate.py` | Everything above |
| `app.py` | A page that turns the scores into a list of people to call |
| `results.json` | The published scores |
| `tests/` | No leak of test rows or call length, the page opens, and the README matches the scores |
| `original/` | The first analysis, superseded |

## What a real campaign would add

| Need | Why |
|---|---|
| A model that holds up over time | On the latest calls this one does not beat the rule. See [issue #3](https://github.com/newking9088/marketing_campaign_customer_segmentation_classification/issues/3) |
| A random group that is called without ranking | It is the only way to know how many would have subscribed anyway |
| A check each month of the subscription rate | It rose from 5% to 31% in this data, and the model did not survive it |
| A review of who is left out | A ranking by age and job can exclude groups of people unfairly |
