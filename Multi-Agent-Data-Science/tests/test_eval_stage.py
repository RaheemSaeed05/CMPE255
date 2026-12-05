"""Run with python -m unittest discover -s tests from the repository root."""
import json
import unittest

import numpy as np
import pandas as pd

from eval_stage import evaluate


class FrozenEstimator:
    # Reversed class order catches accidental assumptions about column 1.
    classes_ = np.array([1, 0])

    def __init__(self, scores):
        self.scores = np.array(scores)
        self.calls = 0

    def predict_proba(self, features):
        self.calls += 1
        if self.calls > 1:
            raise AssertionError("Holdout was scored again")
        return np.column_stack([self.scores, 1 - self.scores])


class TestHoldout(unittest.TestCase):
    def test_frozen_estimators_and_identical_rows(self):
        winner = FrozenEstimator([0.1, 0.9, 0.8, 0.2])
        baseline = FrozenEstimator([0.25] * 4)
        result = evaluate(winner, baseline, np.zeros((4, 1)), [0, 1, 1, 0])
        self.assertEqual((winner.calls, baseline.calls), (1, 1))
        self.assertEqual(result["winner"]["average_precision"], 1.0)
        self.assertEqual(result["winner"]["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(result["baseline"]["average_precision"], 0.5)
        self.assertEqual(result["baseline"]["confusion_matrix"], [[2, 0], [2, 0]])
        json.dumps(result, allow_nan=False)

    def test_misalignment_fails_before_either_model_sees_rows(self):
        model = FrozenEstimator([0.1, 0.9])
        with self.assertRaisesRegex(ValueError, "indices differ"):
            evaluate(model, model, pd.DataFrame({"x": [4, 5]}), pd.Series([0, 1], index=[1, 0]))
        self.assertEqual(model.calls, 0)
