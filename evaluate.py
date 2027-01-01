"""Rank customers by how likely they are to subscribe, using only what is known before the call.

Rules fixed before any test score was computed:

- `duration` is never used. It is known only after the call ends.
- Preprocessing is fitted on training rows only.
- The model and the threshold are chosen on validation rows. Test rows are scored once.
- Two splits: a random one, and one that trains on earlier calls and tests on the latest ones.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA = Path(__file__).parent / "data" / "raw_data" / "bank_data.csv"
SEED = 7
KNOWN_ONLY_AFTER_THE_CALL = ["duration"]
SHARES = (0.10, 0.20)


def load(path=DATA):
    """Customers in calling order, and whether each customer subscribed."""
    frame = pd.read_csv(path, sep=";")
    subscribed = (frame.pop("y") == "yes").astype(int)
    return frame.drop(columns=KNOWN_ONLY_AFTER_THE_CALL), subscribed


def split(features, subscribed, kind):
    """Row numbers for training (60%), validation (20%), and test (20%)."""
    rows = np.arange(len(features))
    if kind == "latest":
        first, second = int(len(rows) * 0.6), int(len(rows) * 0.8)
        return rows[:first], rows[first:second], rows[second:]
    train, rest = train_test_split(rows, test_size=0.4, stratify=subscribed, random_state=SEED)
    validation, test = train_test_split(
        rest, test_size=0.5, stratify=subscribed.iloc[rest], random_state=SEED
    )
    return train, validation, test


def candidates(features):
    text = features.select_dtypes(exclude="number").columns.tolist()
    numbers = features.select_dtypes("number").columns.tolist()

    def prepare():
        return ColumnTransformer(
            [
                ("text", OneHotEncoder(handle_unknown="ignore", sparse_output=False), text),
                ("numbers", StandardScaler(), numbers),
            ]
        )

    return {
        "logistic regression": make_pipeline(prepare(), LogisticRegression(max_iter=2000)),
        "XGBoost": make_pipeline(
            prepare(),
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED,
                n_jobs=4,
            ),
        ),
    }


def past_subscribers_first(features):
    """The rule a sales team could use with no model: call past subscribers, then the rest."""
    return (features["poutcome"] == "success").astype(float).to_numpy()


def best_f1_threshold(truth, scores):
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def reached(truth, scores, share, rng):
    """Share of all subscribers among the customers called first. Ties are in random order."""
    truth = np.asarray(truth)
    order = np.lexsort((rng.random(len(truth)), -np.asarray(scores)))
    return float(truth[order][: int(len(truth) * share)].sum() / truth.sum())


def measure(truth, scores, threshold=None, repeats=500):
    truth, scores = np.asarray(truth), np.asarray(scores)
    rng = np.random.default_rng(SEED)
    result = {
        "roc_auc": float(roc_auc_score(truth, scores)),
        "average_precision": float(average_precision_score(truth, scores)),
    }
    for share in SHARES:
        # Repeated, because a rule with many ties depends on the order of the ties.
        name = f"reached_at_{share:.0%}"
        result[name] = float(np.mean([reached(truth, scores, share, rng) for _ in range(20)]))
        samples = []
        for _ in range(repeats):
            rows = rng.integers(0, len(truth), len(truth))
            samples.append(reached(truth[rows], scores[rows], share, rng))
        result[f"{name}_95"] = [float(x) for x in np.percentile(samples, [2.5, 97.5])]
    if threshold is not None:
        chosen = scores >= threshold
        hits = int(truth[chosen].sum())
        precision, recall = hits / max(chosen.sum(), 1), hits / truth.sum()
        result |= {
            "threshold": threshold,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(2 * precision * recall / max(precision + recall, 1e-12)),
        }
    return result


def fit(kind):
    """Fit the models on training rows, and choose one and its threshold on validation rows."""
    features, subscribed = load()
    train, validation, test = split(features, subscribed, kind)
    models, on_validation = candidates(features), {}
    for name, model in models.items():
        model.fit(features.iloc[train], subscribed.iloc[train])
        scores = model.predict_proba(features.iloc[validation])[:, 1]
        on_validation[name] = float(average_precision_score(subscribed.iloc[validation], scores))
    chosen = max(on_validation, key=on_validation.get)
    threshold = best_f1_threshold(
        subscribed.iloc[validation], models[chosen].predict_proba(features.iloc[validation])[:, 1]
    )
    return {
        "features": features,
        "subscribed": subscribed,
        "rows": {"train": train, "validation": validation, "test": test},
        "validation_average_precision": on_validation,
        "chosen": chosen,
        "threshold": threshold,
        "model": models[chosen],
    }


def run(kind):
    fitted = fit(kind)
    rows, chosen, subscribed = fitted["rows"], fitted["chosen"], fitted["subscribed"]
    features, truth = fitted["features"].iloc[rows["test"]], subscribed.iloc[rows["test"]]
    scores = fitted["model"].predict_proba(features)[:, 1]
    return {
        "rows": {part: len(numbers) for part, numbers in rows.items()},
        "subscribed": {
            part: float(subscribed.iloc[numbers].mean()) for part, numbers in rows.items()
        },
        "validation_average_precision": fitted["validation_average_precision"],
        "chosen": chosen,
        "test": {
            chosen: measure(truth, scores, fitted["threshold"]),
            "past subscribers first": measure(truth, past_subscribers_first(features)),
        },
    }


def differences(expected, actual, allowed=0.06, name=""):
    """Names of results that differ.

    XGBoost samples rows differently on Windows and Linux. That moves the latest-calls scores
    by up to 0.05, and the random-sample scores by about 0.01.
    """
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            return [name or "keys"]
        return [
            found
            for key in expected
            for found in differences(expected[key], actual[key], allowed, f"{name}/{key}")
        ]
    if isinstance(expected, list):
        pairs = zip(expected, actual, strict=True)
        return [x for a, b in pairs for x in differences(a, b, allowed, name)]
    if isinstance(expected, float):
        return [] if abs(expected - actual) <= allowed else [name]
    return [] if expected == actual else [name]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="also write the results to this JSON file")
    parser.add_argument("--check", type=Path, help="fail if the results differ from this file")
    arguments = parser.parse_args()
    results = {kind: run(kind) for kind in ("random", "latest")}
    text = json.dumps(results, indent=2)
    print(text)
    if arguments.output:
        arguments.output.write_text(text + "\n", encoding="utf-8", newline="\n")
    if arguments.check:
        changed = differences(json.loads(arguments.check.read_text(encoding="utf-8")), results)
        if changed:
            raise SystemExit("Results differ: " + ", ".join(changed))


if __name__ == "__main__":
    main()
