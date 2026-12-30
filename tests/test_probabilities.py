import random
import unittest

import numpy as np
from MCEClassifier import DT_new, MCEClassifier


class ProbabilityTests(unittest.TestCase):
    def test_all_negative_all_positive_and_mixed_labels(self):
        X = np.arange(8).reshape(4, 2)
        y = np.array([[0, 1, 0], [0, 1, 1]] * 2)
        for target in (y, y[:, :1], y[:, 1:2], y[:, 2:]):
            model = DT_new()
            model.fit(X, target)
            np.testing.assert_array_equal(model.predict_proba(X), target)

    def test_bootstrap_and_out_of_bag_rows(self):
        random.seed(7)
        model = MCEClassifier()
        model.n_instances = 100
        train, oob = model.resampling()
        self.assertEqual(len(train), 80)
        self.assertLess(len(set(train)), len(train))
        self.assertEqual(set(oob), set(range(100)) - set(train))

    def test_unobserved_rows_do_not_set_thresholds(self):
        model = MCEClassifier()
        model.n_labels = 1
        model.oob_count_X = np.array([0, 1, 1])
        model.distribution_alignment(np.array([[1], [0], [0]]), np.array([[.5], [.1], [.1]]))
        np.testing.assert_array_equal(model.threshold_target, [.5])

    def test_refit_does_not_average_stale_trees(self):
        X = np.arange(40).reshape(20, 2)
        y = np.tile([0, 1], (20, 1))
        model = MCEClassifier(n_estimators=3, re_balancing=False)
        model.fit(X, y)
        model.n_estimators = 1
        model.fit(X, y)
        np.testing.assert_array_equal(model.predict_proba(X), y)
