import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import evaluate


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        features, subscribed = evaluate.load()
        rows = np.arange(0, len(features), 12)
        self.features = features.iloc[rows].reset_index(drop=True)
        self.subscribed = subscribed.iloc[rows].reset_index(drop=True)

    def run_on(self, features, subscribed, kind):
        with mock.patch.object(evaluate, "load", return_value=(features, subscribed)):
            return evaluate.run(kind)

    def test_call_length_is_not_a_feature(self):
        self.assertNotIn("duration", self.features.columns)
        self.assertNotIn("y", self.features.columns)

    def test_splits_do_not_overlap(self):
        for kind in ("random", "latest"):
            parts = evaluate.split(self.features, self.subscribed, kind)
            rows = np.concatenate(parts)
            self.assertEqual(len(rows), len(set(rows)))
            self.assertEqual(len(rows), len(self.features))

    def test_latest_split_trains_on_earlier_calls(self):
        train, validation, test = evaluate.split(self.features, self.subscribed, "latest")
        self.assertLess(train.max(), validation.min())
        self.assertLess(validation.max(), test.min())

    def test_test_rows_do_not_affect_the_model_or_the_threshold(self):
        for kind in ("random", "latest"):
            test = evaluate.split(self.features, self.subscribed, kind)[2]
            subscribed, features = self.subscribed.copy(), self.features.copy()
            subscribed.iloc[test] = 1 - subscribed.iloc[test]
            features.loc[test, "age"] = 1000
            splits = evaluate.split(self.features, self.subscribed, kind)
            before = self.run_on(self.features, self.subscribed, kind)
            # The random split balances on the outcome, so keep the same rows.
            with mock.patch.object(evaluate, "split", return_value=splits):
                after = self.run_on(features, subscribed, kind)
            chosen = before["chosen"]
            self.assertEqual(chosen, after["chosen"])
            self.assertEqual(
                before["validation_average_precision"], after["validation_average_precision"]
            )
            self.assertEqual(
                before["test"][chosen]["threshold"], after["test"][chosen]["threshold"]
            )
            self.assertNotEqual(before["test"][chosen]["f1"], after["test"][chosen]["f1"])

    def test_reached_counts_subscribers_called_first(self):
        rng = np.random.default_rng(0)
        truth, scores = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0], np.arange(10, 0, -1)
        self.assertEqual(evaluate.reached(truth, scores, 0.1, rng), 0.5)
        self.assertEqual(evaluate.reached(truth, scores, 0.3, rng), 1.0)

    def test_check_finds_a_changed_result(self):
        expected = {"a": {"b": 0.50, "c": "x"}}
        self.assertEqual(evaluate.differences(expected, {"a": {"b": 0.51, "c": "x"}}), [])
        self.assertEqual(evaluate.differences(expected, {"a": {"b": 0.60, "c": "x"}}), ["/a/b"])
        self.assertEqual(evaluate.differences(expected, {"a": {"b": 0.50, "c": "y"}}), ["/a/c"])


class ReadmeTest(unittest.TestCase):
    def test_readme_numbers_match_the_results(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        results = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
        for kind in ("random", "latest"):
            scores = results[kind]["test"]
            model, rule = scores[results[kind]["chosen"]], scores["past subscribers first"]
            for name in ("reached_at_10%", "reached_at_20%"):
                low, high = model[f"{name}_95"]
                row = f"| {model[name]:.1%} ({low:.1%} to {high:.1%}) | {rule[name]:.1%} |"
                self.assertIn(row, readme)
            self.assertIn(f"| {model['roc_auc']:.2f} | {rule['roc_auc']:.2f} |", readme)
        final = results["random"]["test"]["XGBoost"]
        for name in ("recall", "precision", "f1"):
            self.assertIn(f"{final[name]:.2f}", readme)


if __name__ == "__main__":
    unittest.main()
