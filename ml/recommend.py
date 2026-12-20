"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交正则: 让关系紧密的用户向量彼此靠近
                # 目标项 alpha * sum_j W_ij ||P_i - P_j||^2 对 P_i 的梯度为 +2*alpha*diff,
                # 梯度下降须为 -=; 原实现写成 += 会把好友向量推远, 与注释相反。
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] -= self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def _zscore_rows(S):
    """逐用户 z-score 标准化, 消除不同模型分数量纲差异(不影响单个用户内的排序)。"""
    S = np.asarray(S, dtype=np.float64)
    return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)


class SocialPropagation:
    """社交邻居兴趣传播: 用好友的训练交互画像经物品相似度平滑, 作为冷启动评分。

    score_i = (sum_k W_ik * R_k) @ S_item, 其中 S_item 为物品余弦相似度(截断 topk)。
    只依赖好友交互与物品共现, 对无交互或仅 1~2 条交互的冷用户不需求解隐因子。
    """

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R, W):
        R = np.asarray(R, dtype=np.float32)
        self.W_ = np.asarray(W, dtype=np.float32)
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        S = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(S, 0.0)
        if self.topk < S.shape[0]:
            keep = np.argsort(S, axis=1)[:, ::-1][:, :self.topk]
            mask = np.zeros_like(S, dtype=bool)
            np.put_along_axis(mask, keep, True, axis=1)
            S = np.where(mask, S, 0.0)
        self.S_ = S
        return self

    def score(self, R):
        R = np.asarray(R, dtype=np.float32)
        return (self.W_ @ R) @ self.S_


class HybridSocialMF:
    """冷启动感知的混合 SocialMF。

    - 热用户(训练交互数 >= cold_min_inter): SocialMF 与 ItemKNN 得分逐用户 z-score 融合,
      权重 warm_ik_weight 控制 ItemKNN 占比(0=纯 SocialMF, 1=纯 ItemKNN);
    - 冷用户(训练交互数 < cold_min_inter): 直接使用 ItemKNN 得分(冷启动路由),
      避免隐因子在 1~2 条交互上过拟合, 同时保留 SocialMF 对热用户的社交正则收益。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 topk=30, warm_ik_weight=0.5, cold_min_inter=3):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.topk = topk
        self.warm_ik_weight = warm_ik_weight
        self.cold_min_inter = cold_min_inter

    def fit(self, R, W):
        self.smf_ = SocialMF(k=self.k, epochs=self.epochs, lr=self.lr,
                             lam=self.lam, alpha=self.alpha, seed=self.seed).fit(R, W)
        self.iknn_ = ItemKNN(topk=self.topk).fit(R)
        return self

    def cold_mask(self, R):
        """训练交互数 < cold_min_inter 的冷用户布尔掩码(与 cold_start_users 口径一致)。"""
        return (np.asarray(R) > 0).sum(axis=1) < self.cold_min_inter

    def score(self, R):
        s_smf = self.smf_.score(R)
        s_ik = self.iknn_.score(R)
        w = float(self.warm_ik_weight)
        out = (1.0 - w) * _zscore_rows(s_smf) + w * _zscore_rows(s_ik)
        cold = self.cold_mask(R)
        if cold.any():
            out[cold] = s_ik[cold]
        return out


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))