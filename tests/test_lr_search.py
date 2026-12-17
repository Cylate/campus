"""Day2 超参数搜索回归测试: python -m unittest discover -s tests -v。"""
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import supervised as SV  # noqa: E402
import exp_lr_search as E  # noqa: E402


class TestLossCurve(unittest.TestCase):
    def test_loss_curve_recorded_and_decreases(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(120, 6))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)
        m = SV.LogisticRegression(lr=0.05, epochs=60, l2=0.001).fit(X, y)
        self.assertEqual(len(m.loss_curve_), 60)
        self.assertFalse(m.diverged_)
        self.assertTrue(np.isfinite(m.loss_curve_).all())
        self.assertLess(m.loss_curve_[-1], m.loss_curve_[0])

    def test_diverged_flag_on_nonfinite_loss(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(80, 4)) * 1e150
        y = (X[:, 0] > 0).astype(int)
        m = SV.LogisticRegression(lr=1e150, epochs=20, l2=0.0).fit(X, y)
        self.assertTrue(m.diverged_)
        self.assertLessEqual(len(m.loss_curve_), 20)
        self.assertFalse(np.isfinite(m.loss_curve_[-1]))


class TestSearchUtils(unittest.TestCase):
    def test_stratified_folds_partition_and_balance(self):
        y = np.repeat([0, 1, 2], [17, 23, 40])
        folds = E.stratified_folds(y, 5, seed=1)
        self.assertEqual(sorted(np.concatenate(folds).tolist()), list(range(len(y))))
        for c in (0, 1, 2):
            cnt = [int((y[f] == c).sum()) for f in folds]
            self.assertLessEqual(max(cnt) - min(cnt), 1)

    def test_random_search_deterministic_unique_in_range(self):
        a = E.make_random(20, seed=E.RANDOM_SEED, epochs=400)
        b = E.make_random(20, seed=E.RANDOM_SEED, epochs=400)
        self.assertEqual(a, b)
        self.assertEqual(len({(p["lr"], p["l2"], p["epochs"]) for p in a}), 20)
        for p in a:
            self.assertGreaterEqual(p["lr"], 0.0001)
            self.assertLessEqual(p["lr"], 1.0)
            self.assertGreaterEqual(p["l2"], 0.0)
            self.assertLessEqual(p["l2"], 0.5)
            self.assertIn(p["epochs"], (200, 400, 800))

    def test_one_se_prefers_stable_cheap_not_argmax(self):
        def rec(cid, lr, l2, mean, std, tail, epochs=400, sec=1.0, diverged=False):
            return {"id": cid, "diverged": diverged, "sec": sec,
                    "params": {"lr": lr, "l2": l2, "epochs": epochs},
                    "cv": {"k": 5, "macro_f1_mean": mean, "macro_f1_std": std,
                           "tail_loss_std_mean": tail}}

        records = [
            rec("best", 0.002, 0.0, 0.9000, 0.0200, 0.001, epochs=400, sec=0.8),
            rec("faster", 0.002, 0.001, 0.8960, 0.0120, 0.0005, epochs=200, sec=0.4),
            rec("unstable_cheap", 0.2, 0.0, 0.8980, 0.0150, 0.5000, epochs=100, sec=0.2),
            rec("too_low", 0.5, 0.2, 0.8000, 0.0500, 0.0001, epochs=100, sec=0.2),
            rec("diverged", 0.002, 0.3, 0.9999, 0.0, None, diverged=True),
        ]
        sel = E.select_one_se(records)
        self.assertEqual(sel["best_id"], "best")
        self.assertAlmostEqual(sel["se"], 0.02 / math.sqrt(5), places=4)
        # 1-SE 候选内剔除振荡的 unstable_cheap，再取训练轮数最少的 faster，而非 argmax
        self.assertEqual(sel["n_candidates"], 3)
        self.assertEqual(sel["n_stable_candidates"], 2)
        self.assertEqual(sel["chosen_id"], "faster")
        self.assertNotIn("diverged", sel["candidate_ids"])
        self.assertNotIn("too_low", sel["candidate_ids"])

    def test_evaluate_config_output_shape(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(90, 5))
        y = np.repeat([0, 1, 2], 30)
        folds = E.stratified_folds(y, 3, seed=2)
        r = E.evaluate_config(X, y, folds, {"lr": 0.01, "l2": 0.01, "epochs": 12},
                              "T01", "grid")
        self.assertEqual(len(r["folds"]), 3)
        self.assertEqual(len(r["loss_curve_mean"]), 12)
        self.assertFalse(r["diverged"])
        self.assertTrue(0.0 <= r["cv"]["macro_f1_mean"] <= 1.0)
        self.assertIn("macro_f1_std", r["cv"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
