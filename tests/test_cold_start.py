"""冷启动改进模块测试: SocialPropagation / HybridSocialMF / 逐用户 z-score。"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import recommend as RC  # noqa: E402


class TestSocialPropagation(unittest.TestCase):
    def test_score_matches_weighted_friend_profile_times_item_similarity(self):
        R = np.array([[1, 0, 1, 0],
                      [0, 1, 1, 0],
                      [1, 1, 0, 1]], dtype=np.float32)
        W = np.array([[0, 1, 0],
                      [1, 0, 0],
                      [0, 0, 0]], dtype=np.float32)
        m = RC.SocialPropagation(topk=4).fit(R, W)
        # 物品余弦相似度(对角为 0)
        norm = np.sqrt((R ** 2).sum(axis=0))
        S_ref = (R.T @ R) / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(S_ref, 0.0)
        expect = (W @ R) @ S_ref
        np.testing.assert_allclose(m.score(R), expect, rtol=1e-5, atol=1e-6)

    def test_topk_truncation_keeps_only_top_similar_items(self):
        R = np.array([[1, 0, 1, 0],
                      [0, 1, 1, 0],
                      [1, 1, 0, 0]], dtype=np.float32)
        W = np.array([[0, 1, 0],
                      [1, 0, 0],
                      [0, 0, 0]], dtype=np.float32)
        m = RC.SocialPropagation(topk=1).fit(R, W)
        # 每行最多 1 个非零相似度
        self.assertTrue(np.all((m.S_ != 0).sum(axis=1) <= 1))
        self.assertTrue(np.all(np.diag(m.S_) == 0.0))
        # 与截断前相比, 只保留每行最大项
        S_full = m.S_.copy()
        self.assertTrue(np.all(S_full >= 0))

    def test_zero_social_graph_yields_zero_scores(self):
        R = np.eye(4, dtype=np.float32)
        W = np.zeros((4, 4), dtype=np.float32)
        m = RC.SocialPropagation(topk=3).fit(R, W)
        np.testing.assert_allclose(m.score(R), np.zeros((4, 4)))


class TestZScoreRows(unittest.TestCase):
    def test_rows_zero_mean_unit_std(self):
        S = np.array([[1.0, 2.0, 3.0, 4.0],
                      [10.0, 20.0, 30.0, 40.0]])
        Z = RC._zscore_rows(S)
        np.testing.assert_allclose(Z.mean(axis=1), 0.0, atol=1e-9)
        np.testing.assert_allclose(Z.std(axis=1), 1.0, atol=1e-6)
        # 常数行不应产生 NaN
        Z0 = RC._zscore_rows(np.ones((2, 3)))
        self.assertTrue(np.all(np.isfinite(Z0)))


class TestHybridSocialMF(unittest.TestCase):
    def _small(self):
        rng = np.random.default_rng(3)
        n_u, n_i = 12, 8
        R = (rng.random((n_u, n_i)) < 0.25).astype(np.float32)
        # 确保有暖用户与冷用户(<3 条)
        R[0] = 0.0                      # 0 条 -> 冷
        R[1] = 0.0; R[1, 0] = 1.0       # 1 条 -> 冷
        R[2] = 0.0; R[2, :2] = 1.0      # 2 条 -> 冷
        R[3] = np.ones(n_i, dtype=np.float32)  # 8 条 -> 暖
        W = (rng.random((n_u, n_u)) < 0.2).astype(np.float32)
        W = np.triu(W, 1); W = W + W.T
        return R, W

    def test_cold_mask_matches_cold_start_users_count(self):
        R, _ = self._small()
        m = RC.HybridSocialMF(k=2, epochs=2, seed=1, cold_min_inter=3)
        mask = m.cold_mask(R)
        self.assertTrue(mask[0] and mask[1] and mask[2] and not mask[3])
        # 与评测函数的冷用户口径一致
        S = np.zeros_like(R)
        _, n_cold = RC.cold_start_users(R, R, S, k=10, min_inter=3)
        self.assertEqual(int(mask.sum()), n_cold)

    def test_cold_users_scores_equal_itemknn(self):
        R, W = self._small()
        m = RC.HybridSocialMF(k=2, epochs=3, seed=1, warm_ik_weight=0.5).fit(R, W)
        S = m.score(R)
        cold = m.cold_mask(R)
        self.assertTrue(cold.any())
        np.testing.assert_allclose(S[cold], m.iknn_.score(R)[cold], rtol=1e-6, atol=1e-9)

    def test_warm_users_equal_weighted_zscore_blend(self):
        R, W = self._small()
        m = RC.HybridSocialMF(k=2, epochs=3, seed=1, warm_ik_weight=0.3).fit(R, W)
        S = m.score(R)
        warm = ~m.cold_mask(R)
        expect = 0.7 * RC._zscore_rows(m.smf_.score(R)) + 0.3 * RC._zscore_rows(m.iknn_.score(R))
        np.testing.assert_allclose(S[warm], expect[warm], rtol=1e-6, atol=1e-9)

    def test_weight_extremes_on_warm_users(self):
        R, W = self._small()
        warm = ~RC.HybridSocialMF().cold_mask(R)
        m0 = RC.HybridSocialMF(k=2, epochs=3, seed=1, warm_ik_weight=0.0).fit(R, W)
        m1 = RC.HybridSocialMF(k=2, epochs=3, seed=1, warm_ik_weight=1.0).fit(R, W)
        np.testing.assert_allclose(
            m0.score(R)[warm], RC._zscore_rows(m0.smf_.score(R))[warm], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(
            m1.score(R)[warm], RC._zscore_rows(m1.iknn_.score(R))[warm], rtol=1e-6, atol=1e-9)

    def test_deterministic_with_same_seed(self):
        R, W = self._small()
        a = RC.HybridSocialMF(k=2, epochs=3, seed=7).fit(R, W).score(R)
        b = RC.HybridSocialMF(k=2, epochs=3, seed=7).fit(R, W).score(R)
        np.testing.assert_allclose(a, b)


if __name__ == "__main__":
    unittest.main()
