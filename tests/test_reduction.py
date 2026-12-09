"""Tests du prototype 2 : réduction de dimension."""
import unittest

import numpy as np
from sklearn.decomposition import PCA

from src.models import build_pipeline
from src.reduction import REDUCTION_METHODS, make_reducer, n_components_for_variance, selected_features


def toy_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    X = rng.normal(size=(n, 10))
    X[:, 0] += 2.5 * y          # la feature 0 est informative
    X[:, 1] = X[:, 0] + 0.01 * rng.normal(size=n)   # la feature 1 la recopie
    return X, y


class TestReduction(unittest.TestCase):
    def test_none(self):
        self.assertIsNone(make_reducer("none", 5))

    def test_output_dimension(self):
        X, y = toy_data()
        for method in REDUCTION_METHODS:
            red = make_reducer(method, 4)
            Z = red.fit(X, y).transform(X)
            self.assertEqual(Z.shape, (len(X), 4), method)

    def test_selection_keeps_informative_feature(self):
        X, y = toy_data()
        names = [f"f{i}" for i in range(10)]
        for method in ["anova", "mi", "rf"]:
            pipe = build_pipeline("logreg", reducer=make_reducer(method, 2), y_train=y).fit(X, y)
            kept = selected_features(pipe, names)
            self.assertEqual(len(kept), 2, method)
            self.assertIn("f0", kept, method)

    def test_pca_variance(self):
        X, _ = toy_data()
        pca = PCA().fit(X)
        k = n_components_for_variance(pca, 0.95)
        self.assertTrue(1 <= k <= 10)
        self.assertGreaterEqual(np.cumsum(pca.explained_variance_ratio_)[k - 1], 0.95)

    def test_main_option(self):
        from main import build_parser
        args = build_parser().parse_args(["--dim-red", "pca", "--k", "8"])
        self.assertEqual((args.dim_red, args.k), ("pca", 8.0))
        self.assertEqual(build_parser().parse_args([]).dim_red, "none")

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            make_reducer("magie", 3)


if __name__ == "__main__":
    unittest.main()
