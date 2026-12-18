"""Day3 K-Means 超参数搜索回归测试: python -m unittest discover -s tests -v。"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import cluster as C  # noqa: E402
import exp_kmeans_search as E  # noqa: E402


def blob_data(seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 0.3, (15, 2)) + [0, 0],
                   rng.normal(0, 0.3, (15, 2)) + [3, 0],
                   rng.normal(0, 0.3, (15, 2)) + [0, 3]]).astype(np.float64)
    return X


class TestKMeansHistory(unittest.TestCase):
    def test_history_recorded_monotone_and_consistent_with_kmeans(self):
        X = blob_data()
        labels, cen, inertia, hist, conv = C.kmeans_history(X, 3, seed=1, iters=50)
        self.assertTrue(conv)
        self.assertGreater(len(hist), 0)
        self.assertLessEqual(len(hist), 50)
        self.assertAlmostEqual(hist[-1], inertia, places=6)
        for a, b in zip(hist, hist[1:]):
            self.assertGreaterEqual(a + 1e-9, b)
        lab2, _, inertia2 = C.kmeans(X, 3, seed=1, iters=50)
        self.assertTrue(np.array_equal(labels, lab2))
        self.assertAlmostEqual(inertia, inertia2, places=9)

    def test_choose_k_matches_single_calls(self):
        X = blob_data()
        res = C.choose_k(X, ks=(2, 3), seed=1)
        self.assertEqual(len(res), 2)
        for k, sil, inertia in res:
            labels, _, in2 = C.kmeans(X, k, seed=1)
            self.assertAlmostEqual(sil, C.silhouette(X, labels), places=9)
            self.assertAlmostEqual(inertia, in2, places=9)


class TestKMeansSearch(unittest.TestCase):
    def test_make_random_deterministic_unique_in_range(self):
        a = E.make_random(15, seed=E.RANDOM_SEED)
        b = E.make_random(15, seed=E.RANDOM_SEED)
        self.assertEqual(a, b)
        self.assertEqual(len({(c["feature"], c["k"], c["iters"]) for c in a}), 15)
        for c in a:
            self.assertIn(c["feature"], ("raw", "l2"))
            self.assertGreaterEqual(c["k"], 2)
            self.assertLessEqual(c["k"], E.RANDOM_K_MAX)
            self.assertIn(c["iters"], E.RANDOM_ITERS)

    def test_evaluate_config_shape(self):
        rng = np.random.default_rng(0)
        X = rng.integers(0, 2, size=(16, 5)).astype(np.float64)
        features = {"raw": X}
        activity = X.sum(axis=1)
        rec = E.evaluate_config(features, activity, "raw", 2, 15, [0, 1], "T-raw-k02", "grid")
        self.assertEqual(len(rec["runs"]), 2)
        self.assertEqual(rec["summary"]["n_seeds"], 2)
        for run in rec["runs"]:
            self.assertGreater(len(run["inertia_history"]), 0)
            self.assertLessEqual(len(run["inertia_history"]), 15)
            self.assertEqual(sum(c["size"] for c in run["clusters"]), 16)
            self.assertIn("silhouette", run)
        self.assertEqual(rec["params"], {"k": 2, "iters": 15})

    def test_select_chooses_l2_not_global_best(self):
        def rec(cid, feat, k, sil, std):
            return {"id": cid, "source": "grid", "feature": feat,
                    "params": {"k": k, "iters": 100},
                    "summary": {"silhouette_mean": sil, "silhouette_std": std,
                                "inertia_mean": 205.1, "best_inertia_seed": 42}}

        records = [
            rec("G-raw-k02", "raw", 2, 0.2627, 0.0007),
            rec("G-raw-k03", "raw", 3, 0.1709, 0.0388),
            rec("G-l2-k02", "l2", 2, 0.1433, 0.0001),
            rec("G-l2-k03", "l2", 3, 0.1093, 0.0074),
        ]
        sel = E.select_config(records)
        self.assertEqual(sel["global_best_id"], "G-raw-k02")
        self.assertEqual(sel["chosen_id"], "G-l2-k02")  # l2 口径内最高, 但不是全局最高
        self.assertEqual(sel["chosen_k"], 2)
        self.assertLess(sel["chosen_silhouette_mean"], sel["global_best_silhouette_mean"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
