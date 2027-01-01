import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from streamlit.testing.v1 import AppTest

import evaluate

APP = Path(__file__).parent.parent / "app.py"


class AppPageTest(unittest.TestCase):
    """Opens the page on one row in six, which is enough to fit a model quickly."""

    def setUp(self):
        features, subscribed = evaluate.load()
        rows = np.arange(0, len(features), 6)
        small = (
            features.iloc[rows].reset_index(drop=True),
            subscribed.iloc[rows].reset_index(drop=True),
        )
        patch = mock.patch.object(evaluate, "load", return_value=small)
        patch.start()
        self.addCleanup(patch.stop)
        self.page = AppTest.from_file(str(APP), default_timeout=60).run()

    def value(self, number):
        return int(self.page.metric[number].value.replace(",", ""))

    def test_calling_everyone_reaches_every_subscriber(self):
        self.assertFalse(self.page.exception)
        few = self.value(1)
        self.page.slider[0].set_value(100).run()
        self.assertFalse(self.page.exception)
        self.assertEqual(self.value(1), self.value(2))
        self.assertGreater(self.value(1), few)

    def test_both_test_sets_open(self):
        self.page.radio[0].set_value("The latest calls, as in a real campaign").run()
        self.assertFalse(self.page.exception)
        self.assertEqual(len(self.page.metric), 3)
