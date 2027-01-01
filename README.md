# Who to call first: ranking bank customers before a campaign

A bank sells term deposits by phone and can't call everyone. This project ranks customers by how likely they are to subscribe, using only what is known before the call. It is also a corrected evaluation: the first version of this analysis reported results that could not hold up in use.

**Result:** When tested on a random sample of calls, the model finds 44% of subscribers in the first 10% of calls. A simple rule, calling past subscribers first, finds 25%. When tested on the most recent calls, the model does about as well as chance and the simple rule wins. I would not deploy this model.

## What was wrong

The [original analysis](docs/original-analysis.md) reported a recall of 77% and an F1 score of 0.66. Two mistakes made those numbers too good:

| Mistake | Why it matters |
|---|---|
| Call length was the strongest feature | It is known only after the call ends, so it can't help decide whom to call |
| The decision threshold was chosen on the test rows | The test no longer measures how the model does on customers it has not seen |

## Results without them

Share of all subscribers reached, with a 95% interval for the model:

| Test rows | Calls made | Model | Past subscribers first |
|---|---|---|---|
| Random sample | First 10% | 44.0% (41.6% to 46.7%) | 25.5% |
| Random sample | First 20% | 64.8% (61.9% to 67.4%) | 34.0% |
| Latest calls | First 10% | 11.7% (10.6% to 12.7%) | 22.4% |
| Latest calls | First 20% | 19.6% (18.3% to 20.9%) | 37.1% |

Ability to rank a subscriber above a non-subscriber (ROC-AUC, where 0.5 is chance):

| Test rows | Model | Past subscribers first |
|---|---|---|
| Random sample | 0.80 | 0.59 |
| Latest calls | 0.48 | 0.63 |

On the random sample, recall falls from 0.77 to 0.59, precision from 0.55 to 0.44, and F1 from 0.66 to 0.50.

The two tests disagree because conditions changed. The share of customers who subscribed was 5% in the earliest 60% of calls and 31% in the latest 20%. A random split mixes those periods, so the model sees examples from the period it is tested on. A real campaign never has that.

## How it is evaluated

These rules were fixed before any test score was computed:

- Call length is never used.
- Rows are split 60% for training, 20% for validation, and 20% for testing.
- Preprocessing is fitted on training rows only.
- The model (XGBoost or logistic regression) and the threshold are chosen on validation rows. Test rows are scored once.
- Every result is compared with a rule that needs no model.

[Tests](tests/test_evaluate.py) fail if call length returns, if test rows affect the model or the threshold, or if this page and [results.json](results.json) disagree. CI reruns the whole evaluation on every change.

## Run it

You need [uv](https://docs.astral.sh/uv/). The evaluation takes about a minute and prints its results as JSON.

```bash
uv sync --locked
uv run python evaluate.py
```

## Limits

- The data covers one bank in Portugal from 2008 to 2010, and its customers may not resemble others.
- The data has no dates. The latest-calls test relies on the publisher's statement that rows are in date order.
- Several features describe the economy, not the customer. They are the likely reason the model does not carry over to a later period, but I have not tested that.
- The model depends on a random seed, and XGBoost samples rows differently on Windows and Linux. Over eight seeds, the random-sample results moved by about one point. On the latest calls, ROC-AUC ranged from 0.46 to 0.53 and the first 20% of calls reached 19% to 23% of subscribers. The intervals above do not include this.
- The app in `deploy_model_on_cloud` still uses the original model. See the [open issues](../../issues).

## Files

| Path | What it is |
|---|---|
| `evaluate.py` | The corrected evaluation |
| `results.json` | Its output |
| `tests/` | The checks described above |
| `docs/original-analysis.md`, `term_deposit_classification.ipynb` | The original analysis, superseded |
| `data/raw_data/bank_data.csv` | The data |

## Data and license

The data is the [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) by S. Moro, P. Rita, and P. Cortez, from the UCI Machine Learning Repository, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code is under the [MIT license](LICENSE).

To propose a change, see [CONTRIBUTING.md](CONTRIBUTING.md).
