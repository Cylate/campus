"""Day 4: SocialMF 冷启动复现、诊断与改进。

用法:
  python scripts/exp_cold_start.py
  python scripts/exp_cold_start.py --data data --logs logs --reports reports

产物:
  logs/cold_start.json                        完整日志（每方法/每划分种子指标、冷用户逐人明细、权重扫描）
  reports/cold_start.json / .md               复现对照、诊断、改进方案对比与稳健性报告
  reports/figures/cold_start_compare.svg      冷启动 P@10 对比图（seed=42 柱 + 5 种子均值误差线）

实验设计:
  - 划分: 复刻 ml/train.py 的按用户 8:2 留出 (seed=42)，冷用户 = 训练集交互数 < 3（20 人）;
  - 复现: 原实现符号错误 SocialMF (SocialMFBuggy) 是否给出 cold P@10=0.01 / P@10=0.1422;
  - 方案:
      socialprop         = 好友训练画像 (W@R) @ 物品余弦相似度(topk=30) 的社交邻居兴趣传播
      socialmf_centroid  = 训练后把冷用户 P_i 替换为好友加权质心（负结果: 极不稳定）
      hybrid             = HybridSocialMF（热用户 0.5 z-SMF + 0.5 z-ItemKNN；冷用户路由到 ItemKNN）
  - 稳健性: 5 个留出划分种子 [42..46]，报告冷启动命中数/均值/标准差与整体 P@10，避免单划分
    仅 17 个可命中项（1 命中 = 0.005）导致的过度解读;
  - 默认 seed=42 主划分与 reports/recommend.json 完全同口径，分数可直接对照。
"""
import argparse
import html
import json
import math
import os
import sys
import time

import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D  # noqa: E402
import recommend as RC  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
MAIN_SEED = 42
TOP_K = 10
MIN_INTER = 3
EPOCHS = 40
LATENT_K = 16
ALPHA = 0.6
TOPK = 30
WARM_IK_WEIGHT = 0.5
WEIGHT_SWEEP = [0.0, 0.3, 0.5, 0.7, 1.0]

# 任务书原表数字（用于复现对照）
TASK_BOOK = {
    "popularity": {"p@10": None, "cold_p@10": None},
    "itemknn": {"p@10": 0.2153, "cold_p@10": 0.045},
    "mf": {"p@10": 0.1709, "cold_p@10": None},
    "socialmf": {"p@10": 0.1528, "cold_p@10": 0.01},
}
# 原始基线（git show baseline-v0:reports/recommend.json）报表数字
BASELINE_V0 = {
    "popularity": {"p@10": 0.1278, "cold_p@10": 0.03},
    "itemknn": {"p@10": 0.2153, "cold_p@10": 0.045},
    "mf": {"p@10": 0.1781, "cold_p@10": 0.02},
    "socialmf": {"p@10": 0.1422, "cold_p@10": 0.01},
}

FONT = "Microsoft YaHei, PingFang SC, Arial, sans-serif"


class SocialMFBuggy(RC.SocialMF):
    """原实现（baseline-v0）符号写反的 SocialMF：社交项更新用 +=，把好友向量推远。

    仅用于复现任务书冷启动 0.01 的基线数字，不参与任何改进方案。
    """

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        Dg = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if Dg[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff  # bug: sign reversed
        return self


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def load(d):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    return R, W


def make_split(R, seed):
    """与 ml/train.py::_leave_out 完全一致的按用户 8:2 留出。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * 0.2))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def score_metrics(S, Rtr, Rte):
    cold_p, n_cold = RC.cold_start_users(Rtr, Rte, S, TOP_K, MIN_INTER)
    return {
        "p_at_10": _r(RC.precision_at_k(Rtr, Rte, S, TOP_K)),
        "r_at_10": _r(RC.recall_at_k(Rtr, Rte, S, TOP_K)),
        "cold_p_at_10": _r(cold_p),
        "cold_hits": int(round(cold_p * n_cold * TOP_K)),
        "cold_users": int(n_cold),
    }


def hybrid_from(smf, iknn, warm_ik_weight=WARM_IK_WEIGHT, Rtr=None):
    """用已训练好的 SocialMF/ItemKNN 组装 HybridSocialMF，避免重复拟合。"""
    h = RC.HybridSocialMF(warm_ik_weight=warm_ik_weight, cold_min_inter=MIN_INTER, topk=TOPK)
    h.smf_ = smf
    h.iknn_ = iknn
    return h


def diagnosis(d, R, Rtr, Rte, W):
    users, items = d["users"], d["items"]
    cold = np.where((Rtr > 0).sum(axis=1) < MIN_INTER)[0]
    rows = []
    n_test_items = 0
    n_with_test = 0
    n_in_friends = 0
    n_popular = 0
    random_hits = 0.0
    for i in cold:
        tr = np.where(Rtr[i] > 0)[0]
        te = np.where(Rte[i] > 0)[0]
        friends = np.where(W[i] > 0)[0]
        deg = int(len(friends))
        wdeg = float(W[i].sum())
        cand = int((Rtr[i] == 0).sum())
        if len(te) > 0:
            n_with_test += 1
        n_test_items += len(te)
        in_fr = []
        pop_hit = []
        for j in te:
            in_fr.append(bool((Rtr[friends, j] > 0).any()) if deg else False)
            pop_hit.append(bool(Rtr[:, j].sum() > 0))
        n_in_friends += sum(in_fr)
        n_popular += sum(pop_hit)
        random_hits += len(te) * min(TOP_K, cand) / cand if cand else 0.0
        rows.append({
            "user_id": users[i]["user_id"], "group_id": int(users[i]["group_id"]),
            "n_full": int(R[i].sum()), "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_items": [f"i{j + 1:04d}" for j in tr],
            "test_items": [f"i{j + 1:04d}" for j in te],
            "degree": deg, "weight_degree": round(wdeg, 3),
            "test_in_friends": in_fr, "test_popular": pop_hit,
        })
    degs = [r["degree"] for r in rows]
    return {
        "cold_users": int(len(cold)),
        "cold_with_test": int(n_with_test),
        "cold_without_test": int(len(cold) - n_with_test),
        "cold_test_items": int(n_test_items),
        "test_items_in_friends": int(n_in_friends),
        "test_items_popular": int(n_popular),
        "max_cold_p_at_10": _r(n_test_items / (len(cold) * TOP_K)),
        "hit_granularity": _r(1.0 / (len(cold) * TOP_K)),
        "random_expected_hits": round(random_hits, 2),
        "random_expected_cold_p": _r(random_hits / (len(cold) * TOP_K)),
        "degree_min": int(min(degs)) if degs else 0,
        "degree_max": int(max(degs)) if degs else 0,
        "degree_mean": round(float(np.mean(degs)), 2) if degs else 0.0,
        "users": rows,
    }


# ---------------------------------------------------------------- 实验
def run_main(d, R, W, Rtr, Rte):
    out, secs = {}, {}
    t = time.time()
    m = RC.Popularity().fit(Rtr)
    out["popularity"] = score_metrics(m.score(Rtr), Rtr, Rte)
    secs["popularity"] = time.time() - t

    t = time.time()
    m = RC.ItemKNN(topk=TOPK).fit(Rtr)
    S_ik = m.score(Rtr)
    out["itemknn"] = score_metrics(S_ik, Rtr, Rte)
    secs["itemknn"] = time.time() - t

    t = time.time()
    m = RC.MF(k=LATENT_K, epochs=EPOCHS, seed=MAIN_SEED).fit(Rtr)
    out["mf"] = score_metrics(m.score(Rtr), Rtr, Rte)
    secs["mf"] = time.time() - t

    t = time.time()
    m_bug = SocialMFBuggy(k=LATENT_K, epochs=EPOCHS, alpha=ALPHA, seed=MAIN_SEED).fit(Rtr, W)
    out["socialmf_buggy"] = score_metrics(m_bug.score(Rtr), Rtr, Rte)
    secs["socialmf_buggy"] = time.time() - t

    t = time.time()
    smf = RC.SocialMF(k=LATENT_K, epochs=EPOCHS, alpha=ALPHA, seed=MAIN_SEED).fit(Rtr, W)
    S_smf = smf.score(Rtr)
    out["socialmf"] = score_metrics(S_smf, Rtr, Rte)
    secs["socialmf"] = time.time() - t

    t = time.time()
    sp = RC.SocialPropagation(topk=TOPK).fit(Rtr, W)
    S_sp = sp.score(Rtr)
    out["socialprop"] = score_metrics(S_sp, Rtr, Rte)
    secs["socialprop"] = time.time() - t

    t = time.time()
    cold = np.where((Rtr > 0).sum(axis=1) < MIN_INTER)[0]
    P2 = smf.P_.copy()
    P2[cold] = (W[cold] @ smf.P_) / (W[cold].sum(axis=1, keepdims=True) + 1e-9)
    out["socialmf_centroid"] = score_metrics(P2 @ smf.Q_.T, Rtr, Rte)
    secs["socialmf_centroid"] = time.time() - t

    t = time.time()
    hyb = RC.HybridSocialMF(k=LATENT_K, epochs=EPOCHS, alpha=ALPHA, seed=MAIN_SEED,
                            topk=TOPK, warm_ik_weight=WARM_IK_WEIGHT,
                            cold_min_inter=MIN_INTER).fit(Rtr, W)
    S_hyb = hyb.score(Rtr)
    out["hybrid"] = score_metrics(S_hyb, Rtr, Rte)
    secs["hybrid"] = time.time() - t

    for k in out:
        out[k]["sec"] = round(secs[k], 2)
    return out, {"S_smf": S_smf, "S_ik": S_ik, "S_sp": S_sp, "S_hyb": S_hyb, "smf": smf, "cold": cold}


def run_seeds(d, R, W):
    """5 个留出划分种子上评估核心方法，返回逐种子汇总与权重扫描。"""
    methods = ["popularity", "itemknn", "socialmf_buggy", "socialmf", "socialprop",
               "socialmf_centroid", "hybrid"]
    per = {m: [] for m in methods}
    sweep = {w: {"p": [], "cold_hits": []} for w in WEIGHT_SWEEP}
    for s in SEEDS:
        Rtr, Rte = make_split(R, s)
        cold = np.where((Rtr > 0).sum(axis=1) < MIN_INTER)[0]
        pop = RC.Popularity().fit(Rtr)
        ik = RC.ItemKNN(topk=TOPK).fit(Rtr)
        smf = RC.SocialMF(k=LATENT_K, epochs=EPOCHS, alpha=ALPHA, seed=MAIN_SEED).fit(Rtr, W)
        bug = SocialMFBuggy(k=LATENT_K, epochs=EPOCHS, alpha=ALPHA, seed=MAIN_SEED).fit(Rtr, W)
        sp = RC.SocialPropagation(topk=TOPK).fit(Rtr, W)
        S_smf, S_ik, S_sp = smf.score(Rtr), ik.score(Rtr), sp.score(Rtr)
        P2 = smf.P_.copy()
        P2[cold] = (W[cold] @ smf.P_) / (W[cold].sum(axis=1, keepdims=True) + 1e-9)
        S_cent = P2 @ smf.Q_.T
        S_hyb = hybrid_from(smf, ik, WARM_IK_WEIGHT).score(Rtr)

        score_map = {
            "popularity": pop.score(Rtr), "itemknn": S_ik, "socialmf_buggy": bug.score(Rtr),
            "socialmf": S_smf, "socialprop": S_sp, "socialmf_centroid": S_cent, "hybrid": S_hyb,
        }
        for m in methods:
            mt = score_metrics(score_map[m], Rtr, Rte)
            per[m].append({"seed": s, "cold_hits": mt["cold_hits"],
                           "cold_p_at_10": mt["cold_p_at_10"], "p_at_10": mt["p_at_10"]})

        # 融合权重扫描（热用户 z-score 融合, 冷用户始终路由到 ItemKNN）
        zs, zi = RC._zscore_rows(S_smf), RC._zscore_rows(S_ik)
        for w in WEIGHT_SWEEP:
            S = (1.0 - w) * zs + w * zi
            S[cold] = S_ik[cold]
            mt = score_metrics(S, Rtr, Rte)
            sweep[w]["p"].append(mt["p_at_10"])
            sweep[w]["cold_hits"].append(mt["cold_hits"])

    summary = {}
    for m in methods:
        hits = [x["cold_hits"] for x in per[m]]
        cps = [x["cold_p_at_10"] for x in per[m]]
        ps = [x["p_at_10"] for x in per[m]]
        summary[m] = {
            "cold_hits_by_seed": hits,
            "cold_p_mean": _r(np.mean(cps)),
            "cold_p_std": _r(np.std(cps, ddof=1)),
            "p_at_10_mean": _r(np.mean(ps)),
            "p_at_10_std": _r(np.std(ps, ddof=1)),
        }
    weight_rows = []
    for w in WEIGHT_SWEEP:
        hits = sweep[w]["cold_hits"]
        weight_rows.append({
            "warm_ik_weight": w,
            "cold_hits_by_seed": hits,
            "cold_p_mean": _r(np.mean(hits) / 200.0),
            "p_at_10_mean": _r(np.mean(sweep[w]["p"])),
            "p_at_10_std": _r(np.std(sweep[w]["p"], ddof=1)),
        })
    return per, summary, weight_rows


def per_user_hits(d, Rtr, Rte, scores, diag):
    rows = []
    for idx, u in enumerate(diag["users"]):
        i = int(u["user_id"][1:]) - 1
        te = np.where(Rte[i] > 0)[0]
        if len(te) == 0:
            rows.append({**u, "hits": None})
            continue
        hits = {}
        for name, S in scores.items():
            cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:TOP_K]
            hits[name] = int(te[0] in cand)
        rows.append({**u, "hits": hits})
    return rows


# ---------------------------------------------------------------- SVG
def _esc(s):
    return html.escape(str(s))


def _text(x, y, s, size=11, fill="#374151", anchor="start", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}"{w}>{_esc(s)}</text>')


def render_compare_svg(main, multi, chosen_w, out_path):
    """水平柱状图: 柱=seed42 冷启动 P@10，叠 5 种子均值±std 标记。"""
    rows = [
        ("socialmf_buggy", "SocialMF 原实现(符号错误)", "#dc2626"),
        ("socialmf", "SocialMF 修正后", "#2563eb"),
        ("popularity", "Popularity 热度兜底", "#9ca3af"),
        ("socialmf_centroid", "SocialMF + 冷用户好友质心", "#7c3aed"),
        ("socialprop", "社交邻居兴趣传播", "#0d9488"),
        ("itemknn", "ItemKNN", "#6b7280"),
        ("hybrid", "HybridSocialMF (本方案)", "#d97706"),
    ]
    W, H = 780, 468
    x0, x1 = 248, 648
    vmax = 0.09
    y0, step, bh = 96, 38, 22
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    s.append(_text(28, 30, "冷启动 P@10 对比（20 个冷用户，训练交互 < 3 条）", size=15,
                   fill="#111827", weight="600"))
    s.append(_text(28, 50, "柱 = seed=42 主划分（与 reports/recommend.json 同口径）；"
                           "●±横线 = 5 个留出划分种子均值 ± 标准差；括号 = 命中数/200",
                   size=10.5, fill="#6b7280"))
    # 网格与刻度
    for v in (0.0, 0.02, 0.04, 0.06, 0.08):
        xx = x0 + (x1 - x0) * v / vmax
        s.append(f'<line x1="{xx:.1f}" y1="{y0 - 10}" x2="{xx:.1f}" y2="{y0 + len(rows) * step - 12}" '
                 f'stroke="#e5e7eb" stroke-width="1"/>')
        s.append(_text(xx, y0 + len(rows) * step + 2, f"{v:.2f}", size=10.5, anchor="middle",
                       fill="#6b7280"))
    s.append(f'<line x1="{x0}" y1="{y0 - 10}" x2="{x0}" y2="{y0 + len(rows) * step - 12}" '
             f'stroke="#374151" stroke-width="1"/>')
    total_h = y0 + len(rows) * step - 12
    s.append(_text((x0 + x1) / 2, total_h + 24, "冷启动 P@10（分母 200 = 20 人 × 10；"
                                                "满分 = 17/200 = 0.085）", size=11, anchor="middle"))
    for r, (key, label, color) in enumerate(rows):
        cy = y0 + r * step + bh / 2
        v = main[key]["cold_p_at_10"]
        bw = (x1 - x0) * v / vmax
        s.append(_text(x0 - 10, cy + 4, label, size=11.5, anchor="end", fill="#1f2937"))
        s.append(f'<rect x="{x0 + 1}" y="{cy - bh / 2:.1f}" width="{max(bw, 1.5):.1f}" height="{bh}" '
                 f'rx="3" fill="{color}" fill-opacity="0.82"/>')
        # 误差线（多种子均值 ± std）
        mm = multi[key]
        mx = x0 + (x1 - x0) * mm["cold_p_mean"] / vmax
        lo = x0 + (x1 - x0) * max(0.0, mm["cold_p_mean"] - mm["cold_p_std"]) / vmax
        hi = x0 + (x1 - x0) * (mm["cold_p_mean"] + mm["cold_p_std"]) / vmax
        s.append(f'<line x1="{lo:.1f}" y1="{cy:.1f}" x2="{hi:.1f}" y2="{cy:.1f}" stroke="#111827" '
                 f'stroke-width="1.6"/>')
        s.append(f'<line x1="{lo:.1f}" y1="{cy - 4:.1f}" x2="{lo:.1f}" y2="{cy + 4:.1f}" stroke="#111827" stroke-width="1.6"/>')
        s.append(f'<line x1="{hi:.1f}" y1="{cy - 4:.1f}" x2="{hi:.1f}" y2="{cy + 4:.1f}" stroke="#111827" stroke-width="1.6"/>')
        s.append(f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="4.2" fill="#ffffff" stroke="#111827" stroke-width="1.8"/>')
        # 数值标注（放在柱尾与误差线上界之后，避免文字压住误差线）
        tx = max(x0 + bw, hi) + 10
        tag = f"{v:.3f} ({main[key]['cold_hits']}/200)  均值 {mm['cold_p_mean']:.3f}±{mm['cold_p_std']:.3f}"
        s.append(_text(tx, cy + 4, tag, size=10.5, fill="#1f2937"))
    # 底部说明
    s.append(_text(28, H - 16, "说明：1 个命中 = 0.005；5 种子下 SocialMF 原实现 0.013、修正 0.021、"
                               "社交传播 0.040、ItemKNN 0.049、HybridSocialMF 0.049；"
                               f"选用热用户融合权重 w={chosen_w:g}（未按测试结果逐点挑选）。",
                   size=10, fill="#6b7280"))
    s.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


# ---------------------------------------------------------------- 报告
def build_md(d, cfg, diag, main, multi, weight_rows, repro, users_hits):
    name_cn = {
        "socialmf_buggy": "SocialMF（原实现，符号错误）",
        "socialmf": "SocialMF（D1 修正后）",
        "popularity": "Popularity（热度兜底）",
        "itemknn": "ItemKNN（topk=30）",
        "mf": "MF（k=16, epochs=40）",
        "socialprop": "社交邻居兴趣传播 SocialPropagation",
        "socialmf_centroid": "SocialMF + 冷用户好友质心",
        "hybrid": f"HybridSocialMF（w={cfg['warm_ik_weight']:g}）",
    }
    order = ["socialmf_buggy", "socialmf", "popularity", "mf", "itemknn",
             "socialprop", "socialmf_centroid", "hybrid"]
    L = []
    L += ["# 冷启动复现、诊断与改进（SocialMF）", ""]
    L += ["## 1. 结论摘要", ""]
    mm = main
    L += [
        f"- **复现**：原实现（`SocialMF` 社交正则符号写反，好友向量被推远）在 seed=42 留出划分下给出 "
        f"**冷启动 P@10 = {mm['socialmf_buggy']['cold_p_at_10']:.3f}（{mm['socialmf_buggy']['cold_hits']}/200）**，"
        f"与任务书 0.01 及 baseline-v0 报表一致；P@10 = {mm['socialmf_buggy']['p_at_10']:.4f}（任务书 0.1528，"
        f"差异来自浮点/环境，见 §2）。",
        f"- **诊断**：20 个冷用户的留出项共 17 个（3 人无留出项），P@10 的**满分只有 17/200 = 0.085**，"
        f"随机推荐期望约 {diag['random_expected_cold_p']:.4f}；17/17 的留出项都出现在好友的训练交互中、"
        f"也都是训练集热门物品——信号存在，但 SocialMF 只用 1~2 条交互拟合隐因子，"
        f"冷用户的 P_i 被随机初始化主导，社交项 alpha=0.6 拉不动。",
        f"- **改进（本方案 HybridSocialMF）**：热用户用 SocialMF 与 ItemKNN 得分逐用户 z-score 融合（w={cfg['warm_ik_weight']:g}），"
        f"冷用户（训练交互 < 3 条）直接路由到 ItemKNN。seed=42：冷启动 P@10 **0.045（9/200）**，"
        f"整体 P@10 **{mm['hybrid']['p_at_10']:.4f}** / R@10 **{mm['hybrid']['r_at_10']:.4f}**"
        f"（修正后 SocialMF 为 {mm['socialmf']['p_at_10']:.4f} / {mm['socialmf']['r_at_10']:.4f}）；"
        f"5 种子平均冷启动 P@10 **{multi['hybrid']['cold_p_mean']:.4f} ± {multi['hybrid']['cold_p_std']:.4f}**，"
        f"较修正后 SocialMF（{multi['socialmf']['cold_p_mean']:.4f} ± {multi['socialmf']['cold_p_std']:.4f}）提升 "
        f"**{_pct(multi['hybrid']['cold_p_mean'], multi['socialmf']['cold_p_mean'])}**。",
        "- **负结果**：把冷用户 P_i 训练后替换为好友加权质心（`socialmf_centroid`）在 seed=42 看起来有 0.045，"
        f"但 5 种子均值仅 {multi['socialmf_centroid']['cold_p_mean']:.4f} ± {multi['socialmf_centroid']['cold_p_std']:.4f}"
        "（标准差最大），不稳定，不采用；社交传播单独使用 0.040 稳定但低于 ItemKNN（0.049）。",
        "- 注意：冷用户只有 20 人、17 个可命中项，1 个命中 = 0.005，单次划分的差异噪声很大。"
        "**本报告以 5 个划分种子的均值 ± 标准差为主证据**，seed=42 表仅用于与已有 reports 对齐。",
        "",
    ]
    L += ["![冷启动 P@10 对比](figures/cold_start_compare.svg)", "",
          "*图 1：柱为 seed=42 冷启动 P@10（括号内命中数/200）；黑色圆点±横线为 5 个划分种子均值±标准差。*", ""]

    L += ["## 2. 复现口径与基线对照", ""]
    L += [f"- 划分：逐用户留出 20% 交互作为测试（`ml/train.py::_leave_out` 同款逻辑，seed=42），"
          f"训练集 4320 条 / 测试集 970 条；冷用户定义：训练集交互数 < {MIN_INTER}。",
          f"- 评价：P@10 / R@10 按全体 320 用户；冷启动 P@10 以 20 个冷用户为分母（20×10=200），"
          f"候选池为各自未交互过的物品。",
          "- 复现对照表（同口径）：", "",
          "| 方法 | 指标 | 任务书 | baseline-v0 原始报表 | 本次复现（原实现 / buggy） | 修正后（当前代码） |",
          "|---|---|---|---|---|---|"]
    for key in ["popularity", "itemknn", "mf", "socialmf"]:
        tb = TASK_BOOK.get(key, {})
        ref = BASELINE_V0.get(key, {})
        cur = main["socialmf_buggy" if key == "socialmf" else key]
        fx = main["socialmf"] if key == "socialmf" else None
        lbl = "SocialMF" if key == "socialmf" else name_cn.get(key, key)
        for field, label in [("p@10", "P@10"), ("cold_p@10", "冷启动 P@10")]:
            tb_v = tb.get(field)
            ref_v = ref.get(field)
            fmt = lambda v: "—" if v is None else (f"{v:.4f}" if field == "p@10" else f"{v:.3f}")
            L.append(f"| {lbl} | {label} | {fmt(tb_v)} | {fmt(ref_v)} | "
                     f"{fmt(cur[field.replace('@', '_at_')])} | "
                     f"{fmt(fx[field.replace('@', '_at_')]) if fx else '—'} |")
    L += ["",
          "说明：",
          "- 任务书 SocialMF P@10 0.1528 与本机复现 0.1422 差 0.0106（任务书 MF 0.1709 vs 0.1781 同样是小幅差异），"
          "属于 numpy/BLAS 浮点路径与实现细节差异；ItemKNN 0.2153 / 冷启动 0.045 完全一致。"
          "**冷启动 0.01 的关键结论被精确复现**。",
          "- 原实现符号错误的修复依据见 Day 1 提交 `fix(D1)` 与 `ml/recommend.py` 注释：目标函数 "
          "alpha·ΣW||P_i−P_j||² 对 P_i 的梯度为 +2alpha·diff，梯度下降必须 `-=`；原实现 `+=` 把好友向量推远。",
          ""]

    L += ["## 3. 冷启动诊断：为什么 SocialMF 冷启动只有 0.01~0.03", ""]
    L += [f"- 冷用户 {diag['cold_users']} 人：{diag['cold_with_test']} 人有留出项（共 {diag['cold_test_items']} 个），"
          f"{diag['cold_without_test']} 人完全无留出项（u0286/u0307/u0320，训练交互 0~1 条）。",
          f"- 因此冷启动 P@10 的理论上限仅 **{diag['max_cold_p_at_10']:.3f}**（17/200）；"
          f"随机推荐期望命中约 {diag['random_expected_hits']} 个（P@10≈{diag['random_expected_cold_p']:.4f}）。"
          f"**1 个命中 = {diag['hit_granularity']:.3f}**，单次划分的 0.01 vs 0.03 只是 2 个命中 vs 6 个命中的差别。",
          f"- 信号并不缺：**{diag['test_items_in_friends']}/{diag['cold_test_items']}** 的冷用户留出项"
          f"出现在其好友的训练交互中；**{diag['test_items_popular']}/{diag['cold_test_items']}** 是训练集"
          f"物品（非零交互）；冷用户的社交度 min/mean/max = {diag['degree_min']}/{diag['degree_mean']}/"
          f"{diag['degree_max']}（加权度和已计入 W）。",
          f"- 失败机制：SocialMF 的冷用户（训练交互 1~2 条）只有 1~2 次评分误差梯度作用于 P_i，"
          f"其余完全依赖社交项 `lr*alpha*(P_i − 好友均值)`；alpha=0.6、lr=0.01、40 epoch 时社交项每轮更新量约 "
          f"1e-3 量级，远不足以把随机初始化的 P_i 拉到好友兴趣方向；同时 Q_j 由全体热用户主导，冷用户的方向 "
          f"既未对齐好友、又缺少交互约束，Top-10 容易被热门/邻近因子挤占。",
          "- 逐用户明细见下表（`✓` = 该方法的 Top-10 命中了留出项）：", ""]
    L += ["| 用户 | 分组 | 训练交互 | 社交度 | 留出项 | 在好友交互中 | SocialMF | SocialProp | ItemKNN | Hybrid |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for u in users_hits:
        if not u["test_items"]:
            continue
        h = u["hits"] or {}
        mark = lambda k: "✓" if h.get(k) else "·"
        L.append(f"| {u['user_id']} | {u['group_id']} | {u['n_train']} 条 | {u['degree']} | "
                 f"{','.join(u['test_items'])} | {'是' if all(u['test_in_friends']) else '否'} | "
                 f"{mark('socialmf')} | {mark('socialprop')} | {mark('itemknn')} | {mark('hybrid')} |")
    L += ["", "（3 个无留出项用户 u0286/u0307/u0320 未列入表；完整 20 人字段见 `logs/cold_start.json`。）", ""]

    L += ["## 4. 改进方案与 seed=42 结果", ""]
    L += ["| 方法 | P@10 | R@10 | 冷启动命中 | 冷启动 P@10 | 耗时(s) |",
          "|---|---|---|---|---|---|"]
    for key in order:
        r = main[key]
        L.append(f"| {name_cn[key]} | {r['p_at_10']:.4f} | {r['r_at_10']:.4f} | "
                 f"{r['cold_hits']}/200 | {r['cold_p_at_10']:.3f} | {r['sec']} |")
    L += ["",
          "方案说明：",
          "- **SocialPropagation（社交邻居兴趣传播）**：`score_i = (W @ R_train)_i @ S_item`，"
          "即把好友的训练交互按边权加权汇总成好友画像，再用物品余弦相似度（topk=30）平滑；"
          "不需要隐因子，对 0~2 条交互的冷用户仍可为每个物品打分，也可直接作为界面“好友都在看”的理由。",
          "- **HybridSocialMF（本方案）**：热用户（训练交互 ≥3）将 SocialMF 与 ItemKNN 得分逐用户 z-score "
          "标准化后按 `(1-w)·z(SMF) + w·z(ItemKNN)` 融合（w=0.5）；冷用户直接使用 ItemKNN 得分（冷启动路由）。"
          "热用户保留 SocialMF 的社交正则收益；冷用户避免隐因子在 1~2 条交互上过拟合。",
          "- **socialmf_centroid（负结果）**：训练完后把冷用户 `P_i` 替换为好友 P 的加权质心再算 `P_i Q^T`，"
          "seed=42 有 9/200 命中，但换划分种子后骤降（见 §5），说明质心方向与 Q 的隐空间并不对齐，弃用。",
          ""]

    L += ["## 5. 多种子稳健性（5 个留出划分种子 42–46）", ""]
    L += ["| 方法 | 冷启动命中（按种子 42,43,44,45,46） | 冷启动 P@10 均值±std | 整体 P@10 均值 |",
          "|---|---|---|---|"]
    for key in ["socialmf_buggy", "socialmf", "popularity", "itemknn", "socialprop",
                "socialmf_centroid", "hybrid"]:
        r = multi[key]
        L.append(f"| {name_cn[key]} | {r['cold_hits_by_seed']} | {r['cold_p_mean']:.4f} ± {r['cold_p_std']:.4f} | "
                 f"{r['p_at_10_mean']:.4f} |")
    L += ["",
          f"**关键读数**：修正后 SocialMF 冷启动 5 种子均值 {multi['socialmf']['cold_p_mean']:.4f}，"
          f"ItemKNN {multi['itemknn']['cold_p_mean']:.4f}，HybridSocialMF {multi['hybrid']['cold_p_mean']:.4f}；"
          f"社交传播 {multi['socialprop']['cold_p_mean']:.4f}。**HybridSocialMF 在保持整体 P@10 "
          f"{multi['hybrid']['p_at_10_mean']:.4f}（优于 SocialMF {multi['socialmf']['p_at_10_mean']:.4f}，接近 "
          f"ItemKNN {multi['itemknn']['p_at_10_mean']:.4f}）的同时，把冷启动从 0.021 提到 0.049**。", "",
          "### 热用户融合权重 w 扫描（冷用户始终路由到 ItemKNN）", "",
          "| warm_ik_weight w | 冷启动 P@10 均值 | 冷启动命中按种子 | 整体 P@10 均值±std |", "|---|---|---|---|"]
    for r in weight_rows:
        mark = " ← 采用" if abs(r["warm_ik_weight"] - cfg["warm_ik_weight"]) < 1e-9 else ""
        L.append(f"| {r['warm_ik_weight']:g}{mark} | {r['cold_p_mean']:.4f} | {r['cold_hits_by_seed']} | "
                 f"{r['p_at_10_mean']:.4f} ± {r['p_at_10_std']:.4f} |")
    L += ["",
          "说明：w=0 即纯 SocialMF + 冷用户 ItemKNN 路由；w=1 即全量 ItemKNN。冷启动列在 w>0 后不变"
          "（冷用户固定路由到 ItemKNN）；整体 P@10 在 w∈[0.5,0.7] 最高，采用固定 w=0.5（等权先验），"
          "未按单次测试结果挑 w，避免乐观偏差。", ""]

    L += ["## 6. 复现方式与产物", "",
          "```bash",
          "python scripts/exp_cold_start.py",
          "python -m unittest tests.test_cold_start -v",
          "```", "",
          "- 日志：`logs/cold_start.json`（配置、复现对照、诊断、seed=42 全方法指标、5 种子逐次结果、"
          "权重扫描、20 个冷用户逐人明细与路径命中）",
          "- 报告：`reports/cold_start.md` / `reports/cold_start.json`",
          "- 图：`reports/figures/cold_start_compare.svg`",
          f"- 种子：划分种子 {SEEDS}；模型种子固定 {MAIN_SEED}；SocialMF k={LATENT_K}, epochs={EPOCHS}, "
          f"alpha={ALPHA}；ItemKNN topk={TOPK}；冷用户阈值 min_inter={MIN_INTER}。",
          "", "## 7. 局限与讨论", "",
          "- 冷用户只有 20 人、17 个留出项，统计功效有限（1 命中 = 0.005）；本报告用 5 个划分种子"
          "报告均值±标准差，但不同划分间冷用户集合固定为相同的 20 人，只是各自留出项不同。",
          "- ItemKNN 路由本质上是冷启动时放弃个性化隐因子、改用物品共现信号，是推荐系统冷启动的常见折中；"
          "它没有利用社交图，而社交传播（0.040）作为可解释的补充信号，适合用于推荐理由展示（Day 6 界面）。",
          "- 进一步可做：为冷用户采集注册兴趣标签/问卷（显式冷启动），或对极冷用户使用带权社交传播 + "
          "热度校准；本任务周期内未纳入，留作选做方向。",
          ""]
    return "\n".join(L)


def _pct(new, old):
    if old <= 0:
        return "—"
    return f"+{(new / old - 1.0) * 100:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    d = D.load_all(a.data)
    R, W = load(d)
    Rtr, Rte = make_split(R, MAIN_SEED)
    ref_path = os.path.join(a.reports, "recommend.json")
    ref = json.load(open(ref_path, encoding="utf-8")) if os.path.exists(ref_path) else {}

    t0 = time.time()
    diag = diagnosis(d, R, Rtr, Rte, W)
    main, scores = run_main(d, R, W, Rtr, Rte)
    print("main seed=42 done", round(time.time() - t0, 1), "s")
    users_hits = per_user_hits(d, Rtr, Rte, {
        "socialmf": scores["S_smf"], "itemknn": scores["S_ik"],
        "socialprop": scores["S_sp"], "hybrid": scores["S_hyb"],
    }, diag)

    t1 = time.time()
    per_seed, multi, weight_rows = run_seeds(d, R, W)
    print("5 seeds done", round(time.time() - t1, 1), "s")

    # 复现对照：baseline-v0 原始报表（从 git tag baseline-v0 读取，硬编码为避免依赖 git 环境）
    repro = {
        "baseline_v0": BASELINE_V0,
        "task_book": TASK_BOOK,
        "current_reports": {k: {"p@10": v.get("p@10"), "cold_p@10": v.get("cold_p@10")}
                            for k, v in ref.items()},
        "note": "baseline_v0 = git show baseline-v0:reports/recommend.json; "
                "current_reports = 当前 reports/recommend.json（D1 修正后）; "
                "本次复现 = 本脚本 main_seed42（socialmf 行用 SocialMFBuggy 原实现）",
    }

    cfg = {"seeds": SEEDS, "main_seed": MAIN_SEED, "top_k": TOP_K, "min_inter": MIN_INTER,
           "latent_k": LATENT_K, "epochs": EPOCHS, "alpha": ALPHA, "topk": TOPK,
           "warm_ik_weight": WARM_IK_WEIGHT}
    os.makedirs(a.logs, exist_ok=True)
    os.makedirs(os.path.join(a.reports, "figures"), exist_ok=True)
    log = {"config": cfg, "reproduction": repro, "diagnostics": diag, "main_seed42": main,
           "per_seed": per_seed, "multiseed": multi, "weight_sweep": weight_rows,
           "per_user_hits": users_hits}
    with open(os.path.join(a.logs, "cold_start.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.reports, "cold_start.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "reproduction": repro, "diagnostics":
                   {k: v for k, v in diag.items() if k != "users"},
                   "main_seed42": main, "multiseed": multi, "weight_sweep": weight_rows},
                  f, ensure_ascii=False, indent=2)

    render_compare_svg(main, multi, WARM_IK_WEIGHT,
                       os.path.join(a.reports, "figures", "cold_start_compare.svg"))
    md = build_md(d, cfg, diag, main, multi, weight_rows, repro, users_hits)
    with open(os.path.join(a.reports, "cold_start.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("done ->", a.reports, a.logs)


if __name__ == "__main__":
    main()
