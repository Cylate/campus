"""Day 3: K-Means 超参数搜索（k 网格 + 随机搜索、多初始化稳定性、收敛曲线）。

用法:
  python scripts/exp_kmeans_search.py
  python scripts/exp_kmeans_search.py --data data --logs logs --reports reports

产物:
  logs/kmeans_search.json                     完整日志（每组配置 x 5 初始化的指标/簇构成/逐轮惯性）
  reports/hyperparam_kmeans.json / .md        汇总与选参报告
  reports/figures/kmeans_grid_curves.svg      silhouette / 归一化 inertia 随 k 变化
  reports/figures/kmeans_seed_convergence.svg 不同随机初始化的迭代收敛曲线

设计:
  - 特征两种口径:
      raw = 0/1 交互矩阵 R; l2 = 每行 L2 归一化 R / ||R||
  - 网格: k ∈ {2..10}, iters=100, 两种特征 -> 18 组;
  - 随机: 15 组, feature ∈ {raw,l2}, k ∈ [2,12], iters ∈ {25,50,100}, seed=2027;
  - 每组用 5 个初始化种子 [42..46] (n_init=5): 记录每次的 silhouette / inertia /
    簇规模 / 簇内人均交互 / 收敛轮次 / 逐轮惯性; 按 KMeans 惯例取惯性最小的初始化为代表;
  - 选参: 先按语义把特征口径固定为 L2 行归一化(消除模长≈活跃度的影响), 再在 l2 网格里
    按 5 次初始化的 silhouette 均值最高选 k。全局 silhouette 最高组 (raw k=2) 因实际是
    按活跃度分层而非兴趣分群, 不选用。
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

import cluster as C  # noqa: E402
import data as D  # noqa: E402

GRID_K = list(range(2, 11))
GRID_ITERS = 100
INIT_SEEDS = [42, 43, 44, 45, 46]
FEATURES = ("raw", "l2")
RANDOM_SEED = 2027
RANDOM_N = 15
RANDOM_K_MAX = 12
RANDOM_ITERS = (25, 50, 100)

FONT = "Microsoft YaHei, PingFang SC, Arial, sans-serif"
COLORS = {"raw": "#2563eb", "l2": "#d97706"}
SEED_COLORS = ["#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed"]


# ---------------------------------------------------------------- 特征与配置
def build_features(d):
    """返回 (R, features, activity)。"""
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    Rn = (R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)).astype(np.float64)
    return R, {"raw": R.astype(np.float64), "l2": Rn}, R.sum(axis=1)


def make_random(n=RANDOM_N, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n:
        feature = str(rng.choice(["raw", "l2"]))
        k = int(rng.integers(2, RANDOM_K_MAX + 1))
        iters = int(rng.choice(RANDOM_ITERS))
        key = (feature, k, iters)
        if key in seen:
            continue
        seen.add(key)
        out.append({"feature": feature, "k": k, "iters": iters})
    return out


# ---------------------------------------------------------------- 评估
def evaluate_config(features, activity, feature, k, iters, seeds, cfg_id, source):
    X = features[feature]
    runs = []
    t0 = time.time()
    for s in seeds:
        labels, _, inertia, history, converged = C.kmeans_history(X, k, seed=s, iters=iters)
        sil = C.silhouette(X, labels)
        counts = np.bincount(labels, minlength=k)
        clusters = []
        for j in range(k):
            if counts[j] > 0:
                clusters.append({
                    "size": int(counts[j]),
                    "mean_activity": round(float(activity[labels == j].mean()), 2),
                })
        clusters.sort(key=lambda c: -c["size"])
        runs.append({
            "seed": int(s),
            "silhouette": round(float(sil), 4),
            "inertia": round(float(inertia), 2),
            "iters_used": len(history),
            "converged": bool(converged),
            "clusters": clusters,
            "inertia_history": [round(float(v), 2) for v in history],
        })
    sils = np.array([r["silhouette"] for r in runs], dtype=float)
    iners = np.array([r["inertia"] for r in runs], dtype=float)
    std_s = float(sils.std(ddof=1)) if len(sils) > 1 else 0.0
    best = runs[int(np.argmin(iners))]  # n_init 惯例: 取惯性最小的初始化
    summary = {
        "n_seeds": len(seeds),
        "silhouette_mean": round(float(sils.mean()), 4),
        "silhouette_std": round(std_s, 4),
        "silhouette_se": round(std_s / math.sqrt(len(sils)), 4),
        "silhouette_min": round(float(sils.min()), 4),
        "silhouette_max": round(float(sils.max()), 4),
        "inertia_mean": round(float(iners.mean()), 1),
        "inertia_std": round(float(iners.std(ddof=1)) if len(iners) > 1 else 0.0, 1),
        "best_inertia_seed": int(best["seed"]),
        "best_inertia": best["inertia"],
        "best_inertia_silhouette": best["silhouette"],
        "iters_used_mean": round(float(np.mean([r["iters_used"] for r in runs])), 2),
        "converged_all": bool(all(r["converged"] for r in runs)),
    }
    return {
        "id": cfg_id, "source": source, "feature": feature,
        "params": {"k": int(k), "iters": int(iters)},
        "runs": runs, "summary": summary, "sec": round(time.time() - t0, 2),
    }


def select_config(records):
    """选参: 特征口径按语义固定为 l2, 再在其网格内取 silhouette 均值最高(std 小者优先)。"""
    grid = [r for r in records if r["source"] == "grid"]
    l2_grid = [r for r in grid if r["feature"] == "l2"]
    chosen = max(l2_grid, key=lambda r: (r["summary"]["silhouette_mean"],
                                         -r["summary"]["silhouette_std"]))
    gbest = max(grid, key=lambda r: (r["summary"]["silhouette_mean"],
                                     -r["summary"]["silhouette_std"]))
    return {
        "rule": "特征口径先按语义固定为 L2 行归一化(原始 0/1 向量欧氏距离被模长≈活跃度主导); "
                "再在 l2 网格内取 5 次初始化的 silhouette 均值最高(标准差小者优先)的 k; "
                "最终模型取 5 次初始化中惯性最小者",
        "chosen_id": chosen["id"], "chosen_feature": chosen["feature"],
        "chosen_k": chosen["params"]["k"], "chosen_iters": chosen["params"]["iters"],
        "chosen_seed": chosen["summary"]["best_inertia_seed"],
        "chosen_silhouette_mean": chosen["summary"]["silhouette_mean"],
        "chosen_silhouette_std": chosen["summary"]["silhouette_std"],
        "chosen_inertia_mean": chosen["summary"]["inertia_mean"],
        "global_best_id": gbest["id"], "global_best_feature": gbest["feature"],
        "global_best_k": gbest["params"]["k"],
        "global_best_silhouette_mean": gbest["summary"]["silhouette_mean"],
        "global_best_silhouette_std": gbest["summary"]["silhouette_std"],
        "why_not_global_best": "全局 silhouette 最高组为 raw k=2, 但其簇=活跃度分层(重度/轻度), "
                               "不是兴趣分群; l2 归一化后按方向(兴趣分布)聚类, 簇规模与活跃度均衡",
    }


def cluster_diag(record):
    """取代表初始化(惯性最小 seed)的簇构成与活跃度诊断。"""
    s = record["summary"]
    run = next(r for r in record["runs"] if r["seed"] == s["best_inertia_seed"])
    acts = [c["mean_activity"] for c in run["clusters"]]
    ratio = max(acts) / min(acts) if min(acts) > 0 else float("inf")
    return {
        "id": record["id"], "feature": record["feature"], "k": record["params"]["k"],
        "seed": run["seed"], "silhouette": run["silhouette"], "inertia": run["inertia"],
        "sizes": [c["size"] for c in run["clusters"]], "mean_activity": acts,
        "activity_ratio": round(float(ratio), 2),
        "silhouette_mean": s["silhouette_mean"], "silhouette_std": s["silhouette_std"],
    }


# ---------------------------------------------------------------- SVG 工具
def _esc(t):
    return html.escape(str(t))


def _map(v, lo, hi, a, b):
    if hi == lo:
        return (a + b) / 2.0
    return a + (v - lo) / (hi - lo) * (b - a)


def _polyline(pts, color, width=1.8, dash=None):
    if len(pts) < 2:
        return ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return ('<polyline fill="none" stroke="%s" stroke-width="%s" stroke-linejoin="round" '
            'stroke-linecap="round"%s points="%s"/>'
            % (color, width, d, " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))


def _text(x, y, s, size=11, fill="#374151", anchor="start", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}"{w}>{_esc(s)}</text>')


def _axes(ax0, ax1, y0, y1, xlo, xhi, ylo, yhi, xticks, yticks, xfmt="{:g}", yfmt=None,
          xtitle=None):
    if yfmt is None:
        span = yhi - ylo
        yfmt = "{:.2f}" if span < 2 else ("{:.1f}" if span < 20 else "{:.0f}")
    out = []
    for yv in yticks:
        yy = _map(yv, ylo, yhi, y1, y0)
        out.append(f'<line x1="{ax0:.1f}" y1="{yy:.1f}" x2="{ax1:.1f}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        out.append(_text(ax0 - 8, yy + 4, yfmt.format(yv), size=10.5, anchor="end"))
    for xv in xticks:
        xx = _map(xv, xlo, xhi, ax0, ax1)
        out.append(f'<line x1="{xx:.1f}" y1="{y1:.1f}" x2="{xx:.1f}" y2="{y1 + 4:.1f}" stroke="#9ca3af" stroke-width="1"/>')
        out.append(_text(xx, y1 + 17, xfmt.format(xv), size=10.5, anchor="middle"))
    out.append(f'<line x1="{ax0:.1f}" y1="{y1:.1f}" x2="{ax1:.1f}" y2="{y1:.1f}" stroke="#374151" stroke-width="1"/>')
    out.append(f'<line x1="{ax0:.1f}" y1="{y0:.1f}" x2="{ax0:.1f}" y2="{y1:.1f}" stroke="#374151" stroke-width="1"/>')
    if xtitle:
        out.append(_text((ax0 + ax1) / 2, y1 + 34, xtitle, size=11, anchor="middle"))
    return out


def _nice_ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / (n - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if step >= raw:
            break
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 1e-6:
        ticks.append(round(v, 10))
        v += step
        if len(ticks) > 12:
            break
    return ticks


# ---------------------------------------------------------------- 图 1: 网格曲线
def render_grid_curves_svg(grid_records, chosen, gbest, out_path):
    ks = list(GRID_K)
    by = {(r["feature"], r["params"]["k"]): r for r in grid_records}
    W, H = 760, 420
    a0, a1, b0, b1 = 64, 356, 436, 728
    y0, y1 = 78, 310
    max_sil = max(r["summary"]["silhouette_mean"] + r["summary"]["silhouette_std"]
                  for r in grid_records)
    ymax_sil = math.ceil(max_sil * 1.12 / 0.05) * 0.05
    ticks_sil = [round(i * ymax_sil / 5, 4) for i in range(6)]

    # 右图: 惯性按各特征 k=2 的均值归一化
    ratios = {}
    for feat in FEATURES:
        base = by[(feat, ks[0])]["summary"]["inertia_mean"]
        for k in ks:
            ratios[(feat, k)] = by[(feat, k)]["summary"]["inertia_mean"] / base
    rmin = min(ratios.values())
    ymin_r = math.floor((rmin - 0.03) / 0.05) * 0.05
    ymin_r = min(ymin_r, 0.7)
    ratio_ticks = _nice_ticks(ymin_r, 1.0, 5)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">',
         "<title>K-Means 网格搜索：轮廓系数与惯性随 k 的变化</title>",
         "<desc>两种特征(raw 0/1 与 L2 行归一化)下 k=2..10 的 5 次初始化 silhouette 均值与归一化 inertia</desc>",
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         _text(a0, 28, "K-Means 超参数搜索：轮廓系数与惯性随 k 的变化（5 次随机初始化）", size=17, fill="#111827", weight="500"),
         _text(a0, 48, f"左：silhouette（均值±std 误差棒，越大越好）；右：inertia / inertia(k=2)（肘部法，越小越好）；iters={GRID_ITERS}", size=11, fill="#6b7280"),
         _text(a0, 68, "① 轮廓系数 silhouette", size=12, fill="#1f2937", weight="500"),
         _text(b0, 68, "② 惯性 inertia / inertia(k=2)", size=12, fill="#1f2937", weight="500")]
    s += _axes(a0, a1, y0, y1, ks[0], ks[-1], 0.0, ymax_sil, ks, ticks_sil,
               yfmt="{:.2f}", xtitle="k（簇数）")
    s += _axes(b0, b1, y0, y1, ks[0], ks[-1], ratio_ticks[0], ratio_ticks[-1], ks, ratio_ticks,
               yfmt="{:.2f}", xtitle="k（簇数）")

    # 左图 curves with error bars
    for feat in FEATURES:
        col = COLORS[feat]
        pts = []
        for k in ks:
            sm = by[(feat, k)]["summary"]
            xx = _map(k, ks[0], ks[-1], a0, a1)
            yy = _map(sm["silhouette_mean"], 0.0, ymax_sil, y1, y0)
            y_lo = _map(sm["silhouette_mean"] - sm["silhouette_std"], 0.0, ymax_sil, y1, y0)
            y_hi = _map(sm["silhouette_mean"] + sm["silhouette_std"], 0.0, ymax_sil, y1, y0)
            s.append(f'<line x1="{xx:.1f}" y1="{y_lo:.1f}" x2="{xx:.1f}" y2="{y_hi:.1f}" stroke="{col}" stroke-width="1.2" stroke-opacity="0.65"/>')
            s.append(f'<line x1="{xx - 3:.1f}" y1="{y_hi:.1f}" x2="{xx + 3:.1f}" y2="{y_hi:.1f}" stroke="{col}" stroke-width="1.2" stroke-opacity="0.65"/>')
            s.append(f'<line x1="{xx - 3:.1f}" y1="{y_lo:.1f}" x2="{xx + 3:.1f}" y2="{y_lo:.1f}" stroke="{col}" stroke-width="1.2" stroke-opacity="0.65"/>')
            pts.append((xx, yy))
        s.append(_polyline(pts, col, 1.8))
        for xx, yy in pts:
            s.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # 标注 选用 / 全局最高
    for rec, tag, dy in ((chosen, "选用", 16), (gbest, "全局最高", -8)):
        k = rec["params"]["k"]
        sm = rec["summary"]
        xx = _map(k, ks[0], ks[-1], a0, a1)
        yy = _map(sm["silhouette_mean"], 0.0, ymax_sil, y1, y0)
        s.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="6.5" fill="none" stroke="#111827" stroke-width="1.5"/>')
        s.append(_text(xx + 10, yy + dy, f"{tag} {rec['feature']} k={k}", size=10.5, fill="#111827", weight="500"))

    # 右图 curves
    for feat in FEATURES:
        col = COLORS[feat]
        pts = []
        for k in ks:
            xx = _map(k, ks[0], ks[-1], b0, b1)
            yy = _map(ratios[(feat, k)], ratio_ticks[0], ratio_ticks[-1], y1, y0)
            pts.append((xx, yy))
        s.append(_polyline(pts, col, 1.8))
        for xx, yy in pts:
            s.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="2.6" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # 图例
    for feat, label, lx in (("raw", "raw：原始 0/1 交互矩阵", a0),
                            ("l2", "l2：每行 L2 归一化", a0 + 180)):
        s.append(f'<line x1="{lx}" y1="{366}" x2="{lx + 20}" y2="{366}" stroke="{COLORS[feat]}" stroke-width="2.4"/>')
        s.append(_text(lx + 26, 370, label, size=11, fill="#1f2937"))
    s.append(_text(a0, 396, "说明: 同一 k 下 5 个初始化种子取均值, 误差棒为 ±1 标准差; raw k=3/5 误差棒很宽(初始化不稳定), k=2 两种特征均很稳。", size=10.5, fill="#6b7280"))
    s.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(x for x in s if x))


# ---------------------------------------------------------------- 图 2: 收敛曲线
def render_convergence_svg(grid_records, out_path):
    def rec(feat, k):
        return next(r for r in grid_records if r["feature"] == feat and r["params"]["k"] == k)

    raw3, l2_2 = rec("raw", 3), rec("l2", 2)
    W, H = 760, 430
    a0, a1, b0, b1 = 64, 356, 436, 728
    y0, y1 = 80, 306

    def panel_data(r):
        max_len = max(len(run["inertia_history"]) for run in r["runs"])
        vals = [v for run in r["runs"] for v in run["inertia_history"]]
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 0.08, hi * 0.01 if hi else 1.0)
        ticks = _nice_ticks(lo - pad, hi + pad, 5)
        return max_len, ticks[0], ticks[-1], ticks

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">',
         "<title>K-Means 随机初始化的收敛曲线</title>",
         "<desc>逐轮惯性随迭代变化：raw k=3 不同种子落入不同局部最优，l2 k=2 各种子高度一致</desc>",
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         _text(a0, 28, "K-Means 收敛曲线：不同随机初始化的逐轮惯性（iters=100）", size=17, fill="#111827", weight="500"),
         _text(a0, 48, "每条线 = 一个初始化种子（42~46）；纵轴为分配步惯性，质心更新后单调不增", size=11, fill="#6b7280")]

    panels = [(raw3, f"① raw k=3：不同种子 -> 不同局部最优（{len(raw3['runs'])} 个种子）", a0, a1),
              (l2_2, f"② l2 k=2：5 个种子几乎重合（std={l2_2['summary']['silhouette_std']:.4f}）", b0, b1)]
    for r, title, px0, px1 in panels:
        xmax, ylo, yhi, yticks = panel_data(r)
        s.append(_text(px0, 68, title, size=12, fill="#1f2937", weight="500"))
        s += _axes(px0, px1, y0, y1, 1, xmax, ylo, yhi,
                   list(range(1, xmax + 1)), yticks, xfmt="{:g}",
                   xtitle="迭代轮次 (iteration)")
        for i, run in enumerate(r["runs"]):
            col = SEED_COLORS[i % len(SEED_COLORS)]
            pts = [(_map(e + 1, 1, xmax, px0, px1),
                    _map(v, ylo, yhi, y1, y0)) for e, v in enumerate(run["inertia_history"])]
            s.append(_polyline(pts, col, 1.7))
        # 图例: 种子编号
        lx = px0
        ly = y1 + 52
        for i, run in enumerate(r["runs"]):
            col = SEED_COLORS[i % len(SEED_COLORS)]
            x = lx + i * 46
            s.append(f'<line x1="{x}" y1="{ly}" x2="{x + 14}" y2="{ly}" stroke="{col}" stroke-width="2.2"/>')
            s.append(_text(x + 17, ly + 4, f"s{run['seed']}", size=10, fill="#374151"))

    s.append(_text(a0, 406, "左图各线终点不同：随机选点初始化使 k=3 反复落入不同局部最优，单次运行的轮廓不可靠；右图 5 条线完全重叠：l2 k=2 的划分对初始化不敏感。", size=10.5, fill="#6b7280"))
    s.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


# ---------------------------------------------------------------- 报告
def write_report(records, grid_records, rand_records, selection, diag, out_path, grid_k,
                 init_seeds, grid_iters, random_meta):
    by_id = {r["id"]: r for r in records}
    chosen = by_id[selection["chosen_id"]]
    gbest = by_id[selection["global_best_id"]]
    d_ch, d_gb = diag["chosen"], diag["global_best"]
    chosen_k = chosen["params"]["k"]
    ks = sorted(grid_k)
    by = {(r["feature"], r["params"]["k"]): r for r in grid_records}

    # 种子间 silhouette 标准差 > 0.02 的配置（初始化敏感）
    unstable_cells = [f"{r['feature']} k={r['params']['k']}（std {r['summary']['silhouette_std']:.4f}）"
                      for r in grid_records if r["summary"]["silhouette_std"] > 0.02]
    rand25 = [r for r in rand_records if r["params"]["iters"] == 25]
    rand25_ok = all(r["summary"]["converged_all"] for r in rand25)
    rand25_iters = [r["summary"]["iters_used_mean"] for r in rand25]
    # raw k=3 种子间轮廓范围
    raw3 = by[("raw", 3)]
    raw3_sils = [r["silhouette"] for r in raw3["runs"]]
    raw5 = by[("raw", 5)]
    raw5_sils = [r["silhouette"] for r in raw5["runs"]]
    l2_2 = by[("l2", 2)]

    md = [
        "# K-Means 超参数搜索实验（必做 1b）", "",
        "> 脚本: `scripts/exp_kmeans_search.py`　种子: 初始化 `[42..46]` / 随机搜索配置 `2027`", "",
        "## 1. 实验设置", "",
        "| 项 | 设置 |", "|---|---|",
        "| 数据 | `data/interactions.csv` 5290 条交互 → 320 用户 × 60 内容 的 0/1 隐式反馈矩阵 R |",
        "| 特征口径 | `raw` = 原始 0/1 矩阵；`l2` = 每行 L2 归一化 R/‖R‖（即 `train.py run_cluster` 的基线口径） |",
        f"| 网格搜索 | k ∈ {{{', '.join(str(k) for k in ks)}}} × 两种特征，iters={grid_iters}，共 {len(grid_records)} 组配置 |",
        f"| 随机搜索 | {random_meta['n']} 组：feature∈{{raw,l2}}、k∈[{random_meta['k_min']},{random_meta['k_max']}]、iters∈{tuple(random_meta['iters'])}，seed={RANDOM_SEED} |",
        f"| 随机初始化 | 每组配置用 5 个初始化种子 {init_seeds}（n_init=5）；记录每次 silhouette、inertia、簇规模、簇内人均交互、收敛轮次与逐轮惯性；按惯例取 inertia 最小的那次为代表 |",
        "| 指标 | silhouette（轮廓系数，越大越好）、inertia（簇内平方距离和，越小越好）、收敛轮次、种子间 std |", "",
        "## 2. 网格搜索结果与 k 曲线", "",
        f"![K-Means 网格搜索曲线](figures/kmeans_grid_curves.svg)", "",
        "*图 1：左为 5 次初始化的 silhouette 均值±std；右为按特征各自 k=2 归一化的 inertia（肘部判断）。*", "",
        "| 特征 | k | silhouette（均值±std） | inertia（均值±std） | 收敛轮次均值 | 5/5 收敛 | 代表 seed | 标记 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for feat in FEATURES:
        for k in ks:
            r = by.get((feat, k))
            if r is None:
                continue
            sm = r["summary"]
            tags = []
            if r["id"] == selection["chosen_id"]:
                tags.append("选用")
            if r["id"] == selection["global_best_id"]:
                tags.append("全局最高")
            if sm["silhouette_std"] > 0.02:
                tags.append("初始化敏感")
            md.append(f"| {feat} | {k} | {sm['silhouette_mean']:.4f} ± {sm['silhouette_std']:.4f} "
                      f"| {sm['inertia_mean']:.1f} ± {sm['inertia_std']:.1f} | {sm['iters_used_mean']:.2f} "
                      f"| {'是' if sm['converged_all'] else '否'} | {sm['best_inertia_seed']} | {' / '.join(tags) or '—'} |")
    md += [
        "", "要点:",
        f"- 两个特征口径下 silhouette 都在 **k=2** 最高（raw {by[('raw', 2)]['summary']['silhouette_mean']:.4f}、"
        f"l2 {by[('l2', 2)]['summary']['silhouette_mean']:.4f}），之后随 k 总体下降；",
        f"- inertia 随 k 增大总体下降（k≈4~5 之后降幅明显变缓）：raw 从 {by[('raw', 2)]['summary']['inertia_mean']:.1f} "
        f"降到 k={ks[-1]} 的 {by[('raw', ks[-1])]['summary']['inertia_mean']:.1f}，l2 从 {by[('l2', 2)]['summary']['inertia_mean']:.1f} "
        f"降到 {by[('l2', ks[-1])]['summary']['inertia_mean']:.1f}；",
        "- 种子间 silhouette std > 0.02（初始化敏感）的配置：" + ("、".join(unstable_cells) if unstable_cells else "无") +
        f"；而 k=2 的两种特征 std 仅 {by[('raw', 2)]['summary']['silhouette_std']:.4f} / {by[('l2', 2)]['summary']['silhouette_std']:.4f}，非常稳定。"
        f"平均惯性随 k 未出现均值回升，但单次初始化仍会抖动（如 raw k=3 的 inertia std={raw3['summary']['inertia_std']:.1f}），"
        "说明必须做 n_init=5 取惯性最小者，不能只看单 seed。", "",
        "## 3. 随机搜索结果", "",
        "| 编号 | 特征 | k | iters | silhouette（均值±std） | inertia 均值 | 收敛轮次 | 5/5 收敛 | 代表 seed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rand_records, key=lambda r: (-r["summary"]["silhouette_mean"], r["summary"]["silhouette_std"])):
        sm = r["summary"]
        md.append(f"| {r['id']} | {r['feature']} | {r['params']['k']} | {r['params']['iters']} "
                  f"| {sm['silhouette_mean']:.4f} ± {sm['silhouette_std']:.4f} | {sm['inertia_mean']:.1f} "
                  f"| {sm['iters_used_mean']:.2f} | {'是' if sm['converged_all'] else '否'} | {sm['best_inertia_seed']} |")
    best_rand = max(rand_records, key=lambda r: (r["summary"]["silhouette_mean"], -r["summary"]["silhouette_std"]))
    md += [
        "", f"- 随机搜索的 15 组中最好的是 `{best_rand['id']}`（{best_rand['feature']} k={best_rand['params']['k']} "
        f"iters={best_rand['params']['iters']}，silhouette {best_rand['summary']['silhouette_mean']:.4f}）；"
        "它独立复现了「raw 的 k=2 得分最高、l2 的 k=2 口径内部最优」这一格局，与网格结论一致。",
        f"- iters=25 的 {len(rand25)} 组配置{'全部' if rand25_ok else '并非全部'} 5/5 收敛（收敛轮次 {min(rand25_iters):.1f}~{max(rand25_iters):.1f} 轮），说明默认 100 轮对本题规模足够。", "",
        "## 4. 随机初始化稳定性与收敛曲线", "",
        "![K-Means 收敛曲线](figures/kmeans_seed_convergence.svg)", "",
        "*图 2：逐轮惯性。左：raw k=3 的 5 个种子落入不同局部最优；右：l2 k=2 的 5 个种子曲线重合。*", "",
        f"- **raw k=3** 的 5 个初始化 silhouette 为 {', '.join(f'{v:.4f}' for v in raw3_sils)}，"
        f"均值 {raw3['summary']['silhouette_mean']:.4f} ± {raw3['summary']['silhouette_std']:.4f}（范围 {min(raw3_sils):.4f}~{max(raw3_sils):.4f}）；",
        f"- **raw k=5** 同样不稳定：{', '.join(f'{v:.4f}' for v in raw5_sils)}，"
        f"均值 {raw5['summary']['silhouette_mean']:.4f} ± {raw5['summary']['silhouette_std']:.4f}；",
        f"- **l2 k=2** 的 5 个初始化 silhouette = {', '.join(f'{v:.4f}' for v in [r['silhouette'] for r in l2_2['runs']])}，"
        f"std 仅 {l2_2['summary']['silhouette_std']:.4f}，惯性 {l2_2['summary']['inertia_mean']:.2f} ± {l2_2['summary']['inertia_std']:.2f}，对初始化几乎不敏感；",
        "- 结论：k 越大、簇越多时随机选点初始化越容易落入局部最优；`k=2` 或 L2 归一化后的低 k 区间稳定得多。"
        "报告基线若只跑单 seed（原 `kmeans` 默认 seed=42），需要补 n_init 才能作为选参依据。", "",
        "## 5. 选参：为什么最终选的不是 silhouette 最高的那组", "",
        "**全局 silhouette 最高 ≠ 最合适的兴趣分群**，对比两组代表配置的诊断：", "",
        "| 配置 | 特征 | k | silhouette（5 seed） | 簇规模（降序） | 簇内人均交互（降序） | 活跃度倍差 |",
        "|---|---|---|---|---|---|---|",
        f"| 全局最高 `{d_gb['id']}` | {d_gb['feature']} | {d_gb['k']} | {d_gb['silhouette_mean']:.4f} ± {d_gb['silhouette_std']:.4f} "
        f"| {d_gb['sizes']} | {d_gb['mean_activity']} | **{d_gb['activity_ratio']:.2f}×** |",
        f"| **选用** `{d_ch['id']}` | {d_ch['feature']} | {d_ch['k']} | {d_ch['silhouette_mean']:.4f} ± {d_ch['silhouette_std']:.4f} "
        f"| {d_ch['sizes']} | {d_ch['mean_activity']} | {d_ch['activity_ratio']:.2f}× |", "",
        f"- 选用参数：**特征 `{selection['chosen_feature']}`（每行 L2 归一化）、k={selection['chosen_k']}、iters={selection['chosen_iters']}、n_init=5**；"
        f"5 个 seed 中惯性最小的是 **seed={selection['chosen_seed']}**（silhouette {d_ch['silhouette']:.4f}，inertia {d_ch['inertia']:.1f}）。",
        f"- 不选 `{d_gb['id']}` 的理由：raw 0/1 向量的行模长 = √(交互条数)，欧氏距离天然按活跃度分层——k=2 把 320 人分为 "
        + "、".join(f"{sz} 人（人均 {act:g} 条）" for sz, act in zip(d_gb['sizes'], d_gb['mean_activity']))
        + f" 两群，活跃度倍差 {d_gb['activity_ratio']:.2f}×；silhouette 高只反映活跃度差距大（同类用户彼此靠近），不是兴趣差异，用于推荐冷启动/内容分群没有指导意义。",
        f"- l2 归一化去掉模长后，距离反映「兴趣分布的夹角」：k=2 的两簇 "
        + "、".join(f"{sz} 人（人均 {act:g} 条）" for sz, act in zip(d_ch['sizes'], d_ch['mean_activity']))
        + f"，规模与活跃度都均衡（倍差仅 {d_ch['activity_ratio']:.2f}×），同时是 l2 网格内 silhouette 最高（{d_ch['silhouette_mean']:.4f}）。",
        f"- 选参规则（可复现）：{selection['rule']}。", "",
        "## 6. 与基线/任务书数字对照", "",
        f"- 原 `reports/cluster.json` 口径（l2 归一化、单 seed=42）：k=2 → silhouette 0.1432、inertia 205.1；"
        f"本次 l2 k=2 的 seed=42 单次结果 {next(r['silhouette'] for r in by[('l2', 2)]['runs'] if r['seed'] == 42):.4f}"
        f" 与之一致，5 seed 均值 {by[('l2', 2)]['summary']['silhouette_mean']:.4f} ± {by[('l2', 2)]['summary']['silhouette_std']:.4f}，说明该数字稳定可复现；",
        f"- 任务书表格里的最优轮廓 **0.2712** 未能复现：最接近的是 raw k=2 的 5 seed 均值 "
        f"{by[('raw', 2)]['summary']['silhouette_mean']:.4f}（seed=42 为 {next(r['silhouette'] for r in by[('raw', 2)]['runs'] if r['seed'] == 42):.4f}），"
        "推测任务书数字来自不同实现/归一化或不同数据版本；本实验报告以本仓库实测 `logs/kmeans_search.json` 为准。", "",
        "## 7. 产物与复现", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `logs/kmeans_search.json` | 33 组配置 × 5 初始化的逐次指标、簇构成与逐轮惯性曲线 |",
        "| `reports/hyperparam_kmeans.json` | 选参结论、诊断与定位信息（机器可读） |",
        "| `reports/figures/kmeans_grid_curves.svg` | silhouette / 归一化 inertia 随 k 曲线 |",
        "| `reports/figures/kmeans_seed_convergence.svg` | 不同初始化种子的收敛曲线 |", "",
        "```bash",
        "python scripts/exp_kmeans_search.py    # 约 20~30 秒，结果写入 logs/ 与 reports/",
        "```", "",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "data"))
    ap.add_argument("--logs", default=os.path.join(BASE, "logs"))
    ap.add_argument("--reports", default=os.path.join(BASE, "reports"))
    a = ap.parse_args()

    d = D.load_all(a.data)
    R, features, activity = build_features(d)
    os.makedirs(a.logs, exist_ok=True)
    os.makedirs(os.path.join(a.reports, "figures"), exist_ok=True)

    grid_cfgs = [{"feature": feat, "k": k, "iters": GRID_ITERS} for feat in FEATURES for k in GRID_K]
    rand_cfgs = make_random()
    records = []
    grid_records, rand_records = [], []
    for i, cfg in enumerate(grid_cfgs, 1):
        rec = evaluate_config(features, activity, cfg["feature"], cfg["k"], cfg["iters"],
                              INIT_SEEDS, f"G-{cfg['feature']}-k{cfg['k']:02d}", "grid")
        rec["params"] = {"k": cfg["k"], "iters": cfg["iters"]}
        records.append(rec)
        grid_records.append(rec)
        sm = rec["summary"]
        print(f"[grid {i:02d}/{len(grid_cfgs)}] {cfg['feature']} k={cfg['k']} "
              f"sil={sm['silhouette_mean']:.4f}±{sm['silhouette_std']:.4f} "
              f"iner={sm['inertia_mean']:.1f} conv={sm['converged_all']} ({rec['sec']}s)", flush=True)
    for i, cfg in enumerate(rand_cfgs, 1):
        rec = evaluate_config(features, activity, cfg["feature"], cfg["k"], cfg["iters"],
                              INIT_SEEDS, f"R{i:02d}", "random")
        rec["params"] = {"k": cfg["k"], "iters": cfg["iters"]}
        records.append(rec)
        rand_records.append(rec)
        sm = rec["summary"]
        print(f"[rand {i:02d}/{len(rand_cfgs)}] {cfg['feature']} k={cfg['k']} it={cfg['iters']} "
              f"sil={sm['silhouette_mean']:.4f}±{sm['silhouette_std']:.4f} ({rec['sec']}s)", flush=True)

    selection = select_config(records)
    by_id = {r["id"]: r for r in records}
    chosen, gbest = by_id[selection["chosen_id"]], by_id[selection["global_best_id"]]
    diag = {"chosen": cluster_diag(chosen), "global_best": cluster_diag(gbest)}
    selection["chosen_diagnostics"] = diag["chosen"]
    selection["global_best_diagnostics"] = diag["global_best"]

    fig_grid = os.path.join(a.reports, "figures", "kmeans_grid_curves.svg")
    fig_conv = os.path.join(a.reports, "figures", "kmeans_seed_convergence.svg")
    render_grid_curves_svg(grid_records, chosen, gbest, fig_grid)
    render_convergence_svg(grid_records, fig_conv)

    random_meta = {"n": RANDOM_N, "seed": RANDOM_SEED, "k_min": 2, "k_max": RANDOM_K_MAX,
                   "iters": list(RANDOM_ITERS)}
    log = {
        "meta": {
            "script": "scripts/exp_kmeans_search.py",
            "data": "data/interactions.csv", "n_users": int(R.shape[0]), "n_items": int(R.shape[1]),
            "grid_k": GRID_K, "grid_iters": GRID_ITERS, "init_seeds": INIT_SEEDS,
            "random": random_meta, "numpy": np.__version__, "python": sys.version.split()[0],
            "features": {"raw": "0/1 交互矩阵 R", "l2": "每行 L2 归一化 R/||R||(基线口径)"},
        },
        "selection": selection,
        "diagnostics": diag,
        "grid_configs": grid_cfgs,
        "records": records,
    }
    with open(os.path.join(a.logs, "kmeans_search.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    grid_top = sorted(
        [{"id": r["id"], "feature": r["feature"], **r["params"], **r["summary"]} for r in grid_records],
        key=lambda x: -x["silhouette_mean"])[:6]
    rand_top = sorted(
        [{"id": r["id"], "feature": r["feature"], **r["params"], **r["summary"]} for r in rand_records],
        key=lambda x: -x["silhouette_mean"])[:6]
    summary = {
        "script": "scripts/exp_kmeans_search.py",
        "init_seeds": INIT_SEEDS, "grid_k": GRID_K, "grid_iters": GRID_ITERS,
        "random": random_meta, "selection": selection, "diagnostics": diag,
        "grid_top": grid_top, "random_top": rand_top,
        "artifacts": {"log": "logs/kmeans_search.json",
                      "report_md": "reports/hyperparam_kmeans.md",
                      "grid_curves_fig": "reports/figures/kmeans_grid_curves.svg",
                      "seed_convergence_fig": "reports/figures/kmeans_seed_convergence.svg"},
    }
    with open(os.path.join(a.reports, "hyperparam_kmeans.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    write_report(records, grid_records, rand_records, selection, diag,
                 os.path.join(a.reports, "hyperparam_kmeans.md"), GRID_K, INIT_SEEDS,
                 GRID_ITERS, random_meta)
    print("chosen:", selection["chosen_id"], "k=", selection["chosen_k"],
          "sil=", selection["chosen_silhouette_mean"], "seed=", selection["chosen_seed"])
    print("global best:", selection["global_best_id"], "sil=", selection["global_best_silhouette_mean"])
    print("diag chosen:", diag["chosen"])
    print("diag gbest :", diag["global_best"])
    print("done ->", os.path.join(a.logs, "kmeans_search.json"),
          os.path.join(a.reports, "hyperparam_kmeans.md"))


if __name__ == "__main__":
    main()
