import unittest

import numpy as np
import pandas as pd

from data_stage import independent_groups
from model_stage import select


class SplitAndSelectionTests(unittest.TestCase):
    def test_ticket_and_matching_features_link_transitively(self):
        features = pd.DataFrame({"fare": [10, 20, 20, 30]})
        tickets = pd.Series(["A", "A", "B", "C"])
        groups = independent_groups(features, tickets)
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])

    def test_model_selection_requires_matching_group_metadata(self):
        X = pd.DataFrame({"x": range(20)})
        y = pd.Series(np.tile([0, 1], 10))
        with self.assertRaisesRegex(ValueError, "group"):
            select(X, y)

    def test_identical_predictors_group_despite_missing_values(self):
        X = pd.DataFrame({"v": [np.nan, np.nan, 1.0], "category": ["a", "a", "a"]})
        groups = independent_groups(X, None)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
