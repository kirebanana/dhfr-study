import math
import unittest

import numpy as np
import pandas as pd

from experiment.evaluate import homolog_errors, inner_splits, paired_intervals, spearman
from experiment.mlp import predict_mlp
from experiment.prepare import assign_folds


class ProtocolTests(unittest.TestCase):
    def test_parent_aliases_stay_in_one_fold(self):
        data = pd.DataFrame({
            "sequence": list("abcdefghijkl"),
            "group": list("AABBCCDDEEFF"),
            "parent": ["alias", "other_alias", *list("BBCCDDEEFF")],
        })
        assign_folds(data)
        self.assertEqual(data.groupby("group").group_fold.nunique().max(), 1)
        self.assertEqual(data.group_fold.nunique(), 5)

    def test_each_parent_has_equal_weight(self):
        errors = homolog_errors([0, 0, 0, 4], ["A", "A", "A", "B"])
        self.assertEqual(errors.mean(), 2)

    def test_constant_predictions_have_undefined_rank(self):
        self.assertTrue(math.isnan(spearman([1, 2, 3], [2, 2, 2])))
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1)

    def test_inner_validation_only_sees_outer_training_parents(self):
        groups = np.repeat(np.arange(5), 2)
        outer_train = np.arange(8)
        covered = []
        for train, validation in inner_splits(outer_train, groups):
            self.assertTrue(set(groups[outer_train[train]]).isdisjoint(groups[outer_train[validation]]))
            covered.extend(outer_train[validation])
        self.assertCountEqual(covered, outer_train)

    def test_mlp_predictions_do_not_use_test_targets(self):
        features = np.arange(600).reshape(300, 2)
        target = np.sin(np.arange(300))
        train, test = np.arange(270), np.arange(270, 300)
        predicted = predict_mlp(features, target, train, test, .1, 2)
        target[test] = np.nan
        np.testing.assert_array_equal(predicted, predict_mlp(features, target, train, test, .1, 2))

    def test_paired_comparison_aligns_parents_and_excludes_undefined_ranks(self):
        scores = {"mlp": pd.Series({"A": .2, "B": .3, "C": .9}),
                  "ridge": pd.Series({"B": .1, "A": 0.0, "C": np.nan})}
        result, = paired_intervals(scores, [("mlp", "ridge")])
        self.assertEqual(result["paired_parents"], 2)
        self.assertAlmostEqual(result["delta"], .2)
        self.assertAlmostEqual(result["conditional_interval_low"], .2)
        self.assertAlmostEqual(result["conditional_interval_high"], .2)
