"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _kmeans_run(X, k, seed=42, iters=100):
    """K-Means 核心迭代: 随机选点初始化 + 最近质心分配 + 质心更新。

    返回 (labels, C, inertia, history, converged):
      history  : 每轮分配步的惯性(各点到其最近质心的平方距离之和)，
                 质心为均值更新，故该序列随迭代单调不增；
      converged: 是否在 iters 轮内出现分配不再变化。
    随机数与计算过程与原实现一致，history 只做只读记录，不改变聚类结果。
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.zeros(len(X), dtype=int)
    idx = np.arange(len(X))
    history, converged = [], False
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        history.append(float(d[idx, new].sum()))
        if np.array_equal(new, labels):
            converged = True
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia, history, converged


def kmeans(X, k, seed=42, iters=100):
    """标准 K-Means: 随机选点初始化 + 最近质心分配 + 质心更新。"""
    labels, C, inertia, _, _ = _kmeans_run(X, k, seed, iters)
    return labels, C, inertia


def kmeans_history(X, k, seed=42, iters=100):
    """同 kmeans, 额外返回 (逐轮惯性列表, 是否收敛)，供收敛曲线实验使用。"""
    return _kmeans_run(X, k, seed, iters)


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。

    原实现每个 k 调用两次 kmeans(同一 seed，结果等价但重复计算)，改为一次调用复用标签。
    """
    out = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed)
        out.append((k, silhouette(X, labels), inertia))
    return out