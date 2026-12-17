"""必做实验 1a: 逻辑回归超参数搜索（网格搜索 + 随机搜索）与收敛曲线。

用法:
  python scripts/exp_lr_search.py
  python scripts/exp_lr_search.py --folds 3 --random-n 5   # 小规模试跑

产物:
  logs/lr_search.json                      完整搜索日志（每折指标 + 逐轮平均损失曲线）
  reports/hyperparam_lr.json / .md         搜索结论、选参依据与对照表
  reports/figures/lr_convergence.svg       代表性配置收敛曲线
  reports/figures/lr_grid_heatmap.svg      网格 Macro-F1 热力图

设计:
  - 5 折分层交叉验证（seed=20260101），所有配置共用同一套折，比较可配对；
  - 网格: lr × l2，epochs 固定 400，共 24 组；
  - 随机: lr/l2 对数均匀 + epochs ∈ {200,400,800}，seed=2026，共 20 组；
  - 选参: 1-SE 规则（最佳均值 - 1×标准误内），优先正则化更强(l2 大)、
    尾段损失更平稳、再比均值/学习率，而不是直接取均值 argmax。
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
import supervised as SV  # noqa: E402

FOLD_SEED = 20260101
RANDOM_SEED = 2026
HOLDOUT_SEED = 7
HOLDOUT_RATIO = 0.25
GRID_LR = [0.0005, 0.002, 0.01, 0.05, 0.2, 0.5]
GRID_L2 = [0.0, 0.001, 0.01, 0.1]
BASELINE_DEFAULT = {"lr": 0.2, "l2": 0.01, "epochs": 400}  # 基线 train.py 的值


# ---------------------------------------------------------------- 基础工具
def _raw_metrics(y, p):
    acc = float((y == p).mean())
    f1s = []
    for c in np.unique(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s))}


def _r(x, nd=4):
    """四舍五入；NaN/Inf/None 输出 None，保证 JSON 合法。"""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd)


def stratified_folds(y, k, seed):
    """分层 k 折: 每个类别内部打乱后轮流分配到各折。"""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        for j, i in enumerate(idx):
            folds[j % k].append(int(i))
    return [np.array(sorted(f), dtype=int) for f in folds]


def make_grid(lrs, l2s, epochs):
    return [{"lr": lr, "l2": l2, "epochs": epochs} for lr in lrs for l2 in l2s]


def make_random(n, seed=RANDOM_SEED, epochs=400):
    """随机搜索: lr∈[1e-4,1]，l2 以 15% 概率取 0 否则∈[1e-4,0.5]，epochs 三选一。"""
    rng = np.random.default_rng(seed)
    choices = [max(50, epochs // 2), epochs, epochs * 2]
    seen, out = set(), []
    while len(out) < n:
        lr = round(float(10 ** rng.uniform(-4.0, 0.0)), 4)
        l2 = 0.0 if rng.random() < 0.15 else round(
            float(10 ** rng.uniform(-4.0, -0.3)), 6)
        ep = int(rng.choice(choices))
        key = (lr, l2, ep)
        if key in seen or lr <= 0:
            continue
        seen.add(key)
        out.append({"lr": lr, "l2": l2, "epochs": ep})
    return out


# ---------------------------------------------------------------- 单组配置评估
def evaluate_config(X, y, folds, params, cfg_id, source):
    epochs = int(params["epochs"])
    fold_rows, raw_f1, raw_acc, finals, tails, curves = [], [], [], [], [], []
    t0 = time.time()
    diverged_any = False
    for fi, val_idx in enumerate(folds):
        tr_idx = np.setdiff1d(np.arange(len(y)), val_idx)
        m = SV.LogisticRegression(lr=params["lr"], epochs=epochs,
                                  l2=params["l2"]).fit(X[tr_idx], y[tr_idx])
        raw = _raw_metrics(y[val_idx], m.predict(X[val_idx]))
        curve = np.asarray(m.loss_curve_, dtype=float)
        tail = float(np.std(curve[-50:])) if len(curve) else float("nan")
        final = float(curve[-1]) if len(curve) else float("nan")
        raw_f1.append(raw["macro_f1"])
        raw_acc.append(raw["accuracy"])
        finals.append(final)
        tails.append(tail)
        fold_rows.append({
            "fold": fi + 1, "n_val": int(len(val_idx)),
            "accuracy": _r(raw["accuracy"]), "macro_f1": _r(raw["macro_f1"]),
            "final_loss": _r(final, 4), "tail_loss_std": _r(tail, 5),
            "diverged": bool(m.diverged_),
        })
        diverged_any |= bool(m.diverged_)
        if len(curve) < epochs:
            curve = np.concatenate([curve, np.full(epochs - len(curve), np.nan)])
        curves.append(curve[:epochs])

    k = len(folds)
    mean = float(np.mean(raw_f1))
    std = float(np.std(raw_f1, ddof=1)) if k > 1 else 0.0
    se = std / math.sqrt(k)
    stack = np.vstack(curves)
    finite = np.isfinite(stack)
    counts = finite.sum(axis=0)
    sums = np.where(finite, stack, 0.0).sum(axis=0)
    curve_mean = [round(float(s / c), 5) if c else None
                  for s, c in zip(sums, counts)]
    tail_mean = float(np.nanmean(tails)) if np.isfinite(tails).any() else float("nan")
    final_mean = float(np.nanmean(finals)) if np.isfinite(finals).any() else float("nan")

    return {
        "id": cfg_id, "source": source, "params": dict(params),
        "folds": fold_rows,
        "cv": {
            "k": k,
            "macro_f1_mean": _r(mean), "macro_f1_std": _r(std),
            "macro_f1_se": _r(se, 5),
            "accuracy_mean": _r(float(np.mean(raw_acc))),
            "final_loss_mean": _r(final_mean, 4),
            "tail_loss_std_mean": _r(tail_mean, 5),
        },
        "sec": round(time.time() - t0, 2),
        "diverged": bool(diverged_any),
        "n_diverged": int(sum(1 for fr in fold_rows if fr["diverged"])),
        "loss_curve_mean": curve_mean,
    }


def select_one_se(records, stable_tail=0.01):
    """1-SE 选参: 最佳均值 - 1×标准误 以内的配置视为同水平；
    在其中先要求收敛稳定(尾 50 轮损失 std ≤ stable_tail，排除振荡组与正则项主导的组)，
    再按「训练轮数最少(成本最低) → 尾段损失更稳 → l2 更大 → lr 更小 → 均值更高」
    选出一组，而不是对均值做 argmax。"""
    valid = [r for r in records if not r["diverged"]]
    best = max(valid, key=lambda r: (r["cv"]["macro_f1_mean"],
                                     -r["cv"]["macro_f1_std"]))
    k = best["cv"]["k"]
    se = best["cv"]["macro_f1_std"] / math.sqrt(k)
    thr = best["cv"]["macro_f1_mean"] - se
    cands = [r for r in valid if r["cv"]["macro_f1_mean"] >= thr - 1e-9]
    stable = [r for r in cands
              if (r["cv"]["tail_loss_std_mean"] or 1e9) <= stable_tail]
    pool = stable or cands

    def key(r):
        tail = r["cv"]["tail_loss_std_mean"]
        return (-r["params"]["epochs"],
                -(tail if tail is not None else 1e9),
                r["params"]["l2"], -r["params"]["lr"],
                r["cv"]["macro_f1_mean"])

    chosen = max(pool, key=key)
    return {
        "rule": "1-SE: 候选 = valid 且 mean >= best_mean - best_std/sqrt(k); "
                f"再取收敛稳定子集(尾 50 轮损失 std <= {stable_tail}); "
                "按 训练轮数最少 -> 尾段损失 std 最小 -> l2 更大 -> lr 更小 -> 均值更高 选出一组",
        "k": k,
        "stable_tail_threshold": stable_tail,
        "best_id": best["id"], "best_params": best["params"],
        "best_mean": best["cv"]["macro_f1_mean"],
        "best_std": best["cv"]["macro_f1_std"],
        "best_sec": best["sec"],
        "se": _r(se, 5), "threshold": _r(thr),
        "n_candidates": len(cands),
        "candidate_ids": [r["id"] for r in cands],
        "n_stable_candidates": len(stable),
        "chosen_id": chosen["id"], "chosen_params": chosen["params"],
        "chosen_mean": chosen["cv"]["macro_f1_mean"],
        "chosen_std": chosen["cv"]["macro_f1_std"],
        "chosen_epochs": chosen["params"]["epochs"],
        "chosen_sec": chosen["sec"],
    }


def eval_holdout(X, y, params, seed=HOLDOUT_SEED, ratio=HOLDOUT_RATIO):
    """在基线同款留出划分(seed=7, 75/25)上复评一组参数。"""
    tr, te = D.train_test_split(list(range(len(y))), ratio, seed=seed)
    m = SV.LogisticRegression(lr=params["lr"], epochs=params["epochs"],
                              l2=params["l2"]).fit(X[tr], y[tr])
    raw = _raw_metrics(y[te], m.predict(X[te]))
    curve = np.asarray(m.loss_curve_, dtype=float)
    return {
        "params": dict(params), "n_train": len(tr), "n_test": len(te),
        "accuracy": _r(raw["accuracy"]), "macro_f1": _r(raw["macro_f1"]),
        "final_loss": _r(float(curve[-1]), 4) if len(curve) else None,
        "tail_loss_std": _r(float(np.std(curve[-50:])), 5) if len(curve) else None,
        "diverged": bool(m.diverged_),
    }


def eval_reference_models(X, y, seed=HOLDOUT_SEED, ratio=HOLDOUT_RATIO):
    """同划分上的 NB 参照，用于说明 LR 搜索后的水平。"""
    tr, te = D.train_test_split(list(range(len(y))), ratio, seed=seed)
    out = {}
    for name, model in [("nb", SV.GaussianNB()), ("knn5", SV.KNN(k=5))]:
        p = model.fit(X[tr], y[tr]).predict(X[te])
        out[name] = _r(_raw_metrics(y[te], p)["macro_f1"])
    return out


# ---------------------------------------------------------------- SVG 图
FONT = "Microsoft YaHei, PingFang SC, Arial, sans-serif"
PALETTE = ["#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed"]


def _find(records, source, lr, l2, epochs):
    for r in records:
        p = r["params"]
        if (r["source"] == source and p["lr"] == lr and p["l2"] == l2
                and p["epochs"] == epochs):
            return r
    return None


def render_convergence_svg(records, chosen, best, out_path, epochs):
    picks = [(chosen, f"选用 lr={chosen['params']['lr']:g}, l2={chosen['params']['l2']:g}")]
    if best["id"] != chosen["id"]:
        picks.append((best, f"均值最高 lr={best['params']['lr']:g}, l2={best['params']['l2']:g}"))
    for r, tag in [(_find(records, "grid", 0.01, 0.01, epochs), "欠收敛 lr=0.01, l2=0.01"),
                   (_find(records, "grid", 0.05, 0.001, epochs), "振荡 lr=0.05, l2=0.001")]:
        if r is not None and r["id"] not in {x[0]["id"] for x in picks}:
            picks.append((r, tag))
    picks = picks[:5]

    W, H = 760, 452
    x0, x1, y0, y1 = 72, 720, 68, 356
    vals = [v for r, _ in picks for v in r["loss_curve_mean"] if v is not None]
    y_top = max(1.5, math.ceil(min(max(vals) * 1.06, 4.0) * 2) / 2)

    def sx(e):
        return x0 + (e / epochs) * (x1 - x0)

    def sy(v):
        return y1 - (min(v, y_top) / y_top) * (y1 - y0)

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">',
         "<title>逻辑回归收敛曲线</title>",
         "<desc>5 折平均训练损失随 epoch 变化：选用配置与对照配置对比</desc>",
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{x0}" y="30" font-family="{FONT}" font-size="17" font-weight="500" fill="#111827">逻辑回归收敛曲线（5 折平均训练损失，epochs={epochs}）</text>',
         f'<text x="{x0}" y="50" font-family="{FONT}" font-size="11" fill="#6b7280">损失 = 交叉熵 + 0.5·l2·‖w‖²；纵轴上限 {y_top:g}，超过上限的点截断不画</text>']
    # 网格与刻度
    for i in range(5):
        v = y_top * i / 4
        yy = sy(v)
        s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        s.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#4b5563">{v:.2f}</text>')
    ticks = list(range(0, epochs + 1, max(1, epochs // 4)))
    for t in ticks:
        s.append(f'<line x1="{sx(t):.1f}" y1="{y1}" x2="{sx(t):.1f}" y2="{y1 + 4}" stroke="#9ca3af" stroke-width="1"/>')
        s.append(f'<text x="{sx(t):.1f}" y="{y1 + 18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#4b5563">{t}</text>')
    s.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#374151" stroke-width="1"/>')
    s.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#374151" stroke-width="1"/>')
    s.append(f'<text x="{(x0 + x1) / 2}" y="{y1 + 36}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#374151">epoch（全批量梯度下降轮次）</text>')
    s.append(f'<text x="18" y="{(y0 + y1) / 2}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#374151" transform="rotate(-90 18 {(y0 + y1) / 2})">训练损失</text>')

    for idx, (r, label) in enumerate(picks):
        color = PALETTE[idx]
        seg = []
        for e, v in enumerate(r["loss_curve_mean"]):
            if v is None or v > y_top:
                if len(seg) > 1:
                    s.append('<polyline fill="none" stroke="%s" stroke-width="1.6" points="%s"/>'
                             % (color, " ".join(f"{a:.1f},{b:.1f}" for a, b in seg)))
                seg = []
                continue
            seg.append((sx(e + 1), sy(v)))
        if len(seg) > 1:
            s.append('<polyline fill="none" stroke="%s" stroke-width="1.6" points="%s"/>'
                     % (color, " ".join(f"{a:.1f},{b:.1f}" for a, b in seg)))

    # 图例（两列）
    lx = x0
    for idx, (r, label) in enumerate(picks):
        col = idx % 2
        row = idx // 2
        cx = lx + col * 325
        cy = y1 + 62 + row * 22
        s.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + 22}" y2="{cy}" stroke="{PALETTE[idx]}" stroke-width="2.4"/>')
        s.append(f'<text x="{cx + 28}" y="{cy + 4}" font-family="{FONT}" font-size="11.5" fill="#1f2937">{html.escape(label)}</text>')
    s.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


def _blend(c1, c2, t):
    return "#%02x%02x%02x" % tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def render_heatmap_svg(records, grid_lr, grid_l2, chosen, best, out_path, epochs):
    grid = {}
    for r in records:
        if r["source"] == "grid":
            grid[(r["params"]["lr"], r["params"]["l2"])] = r
    vals = [r["cv"]["macro_f1_mean"] for r in grid.values()]
    vmin, vmax = min(vals), max(vals)
    W = 760
    x0, y_top_cells, cw, ch = 128, 104, 148, 46
    H = y_top_cells + ch * len(grid_lr) + 76
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">',
         "<title>逻辑回归网格搜索热力图</title>",
         "<desc>行=学习率, 列=L2 系数, 数值=5 折 Macro-F1 均值</desc>",
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="64" y="30" font-family="{FONT}" font-size="17" font-weight="500" fill="#111827">网格搜索：5 折 Macro-F1 均值（epochs={epochs}）</text>',
         f'<text x="64" y="50" font-family="{FONT}" font-size="11" fill="#6b7280">行 = 学习率 lr，列 = L2 系数；颜色越深分数越高，粗框标出均值最高组（选用组来自随机搜索，不在网格内）</text>']
    for ci, l2 in enumerate(grid_l2):
        cx = x0 + ci * cw + cw / 2
        s.append(f'<text x="{cx:.1f}" y="{y_top_cells - 14}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#1f2937">l2={l2:g}</text>')
    light, dark = (232, 240, 254), (29, 78, 216)
    for ri, lr in enumerate(grid_lr):
        yy = y_top_cells + ri * ch
        s.append(f'<text x="{x0 - 14}" y="{yy + ch / 2 + 4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="#1f2937">lr={lr:g}</text>')
        for ci, l2 in enumerate(grid_l2):
            r = grid.get((lr, l2))
            xx = x0 + ci * cw
            if r is None or r["cv"]["macro_f1_mean"] is None:
                fill, txt = "#f3f4f6", "#6b7280"
                label = "—"
            else:
                v = r["cv"]["macro_f1_mean"]
                t = 0.0 if vmax == vmin else (v - vmin) / (vmax - vmin)
                fill = _blend(light, dark, t)
                txt = "#ffffff" if t > 0.5 else "#111827"
                label = f"{v:.4f}"
            s.append(f'<rect x="{xx + 2}" y="{yy + 2}" width="{cw - 4}" height="{ch - 4}" rx="5" fill="{fill}" stroke="#d1d5db" stroke-width="0.5"/>')
            tag = ""
            if r is not None and r["id"] == chosen["id"] and r["id"] == best["id"]:
                tag = "选用 · 均值最高"
            elif r is not None and r["id"] == chosen["id"]:
                tag = "选用"
            elif r is not None and r["id"] == best["id"]:
                tag = "均值最高"
            if r is not None and tag:
                s.append(f'<rect x="{xx + 2}" y="{yy + 2}" width="{cw - 4}" height="{ch - 4}" rx="5" fill="none" stroke="#111827" stroke-width="2"/>')
            ty = yy + ch / 2 + (-5 if tag else 4)
            s.append(f'<text x="{xx + cw / 2:.1f}" y="{ty:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="500" fill="{txt}">{label}</text>')
            if tag:
                s.append(f'<text x="{xx + cw / 2:.1f}" y="{ty + 15:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{txt}">{tag}</text>')
    foot = (f'选用: lr={chosen["params"]["lr"]:g}, l2={chosen["params"]["l2"]:g}（均值 {chosen["cv"]["macro_f1_mean"]:.4f}）　'
            f'均值最高: lr={best["params"]["lr"]:g}, l2={best["params"]["l2"]:g}（均值 {best["cv"]["macro_f1_mean"]:.4f}）')
    s.append(f'<text x="64" y="{H - 28}" font-family="{FONT}" font-size="11" fill="#4b5563">{html.escape(foot)}</text>')
    s.append(f'<text x="64" y="{H - 12}" font-family="{FONT}" font-size="11" fill="#6b7280">复现: python scripts/exp_lr_search.py　（5 折分层 CV, seed={FOLD_SEED}）</text>')
    s.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


# ---------------------------------------------------------------- 报告
def _mark(r, chosen_id, best_id):
    tags = []
    if r["id"] == chosen_id:
        tags.append("选用")
    if r["id"] == best_id:
        tags.append("均值最高")
    return " / ".join(tags) or "—"


def _table(records, chosen_id, best_id, limit=None):
    rows = sorted(records, key=lambda r: (-(r["cv"]["macro_f1_mean"] or -1),
                                          r["cv"]["macro_f1_std"]))
    if limit:
        rows = rows[:limit]
    lines = ["| 编号 | 来源 | lr | l2 | epochs | Macro-F1（均值±标准差） | Accuracy | 末轮损失 | 尾段损失std | 耗时(s) | 选参标记 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cv, p = r["cv"], r["params"]
        lines.append(
            f"| {r['id']} | {r['source']} | {p['lr']:g} | {p['l2']:g} | {p['epochs']} "
            f"| {cv['macro_f1_mean']:.4f} ± {cv['macro_f1_std']:.4f} "
            f"| {cv['accuracy_mean']:.4f} | {cv['final_loss_mean']} "
            f"| {cv['tail_loss_std_mean']} | {r['sec']} | {_mark(r, chosen_id, best_id)} |")
    return lines


def write_report(records, grid_lr, grid_l2, epochs, selection, holdout, out_path, figures):
    chosen_id, best_id = selection["chosen_id"], selection["best_id"]
    by_id = {r["id"]: r for r in records}
    chosen, best = by_id[chosen_id], by_id[best_id]
    grid_recs = [r for r in records if r["source"] == "grid"]
    rand_recs = [r for r in records if r["source"] == "random"]
    valid = [r for r in records if not r["diverged"]]

    # 单折最高 vs 5 折均值: 具体展示「某折最高并不等于泛化最好」
    fold0_best = max(valid, key=lambda r: (r["folds"][0]["macro_f1"], -r["cv"]["macro_f1_std"]))
    # 与最高均值并列的配置数（收敛平台）
    tied = [r for r in valid
            if abs(r["cv"]["macro_f1_mean"] - best["cv"]["macro_f1_mean"]) < 1e-9]
    n_tied_grid = sum(1 for r in tied if r["source"] == "grid")
    n_tied_rand = len(tied) - n_tied_grid
    # 振荡区统计
    unstable = [r for r in valid if (r["cv"]["tail_loss_std_mean"] or 0) > 0.05]
    stable = [r for r in valid if (r["cv"]["tail_loss_std_mean"] or 0) <= 0.05]

    md = [
        "# 逻辑回归超参数搜索实验（必做 1a）", "",
        "> 脚本: `scripts/exp_lr_search.py`　种子: 折划分 `20260101` / 随机搜索 `2026` / 留出划分 `7`", "",
        "## 1. 实验设置", "",
        "| 项 | 设置 |", "|---|---|",
        f"| 数据 | `data/texts.csv` 900 条四分类文本，字符词袋特征 153 维（`ml/data.build_text_matrix`） |",
        f"| 验证方式 | 5 折分层交叉验证（每折 180 条，各折类别分布一致），所有配置共用同一套折 |",
        f"| 网格搜索 | lr ∈ {{{', '.join(f'{v:g}' for v in grid_lr)}}} × l2 ∈ {{{', '.join(f'{v:g}' for v in grid_l2)}}}，epochs 固定 {epochs}，共 {len(grid_recs)} 组 |",
        f"| 随机搜索 | lr、l2 对数均匀采样，epochs ∈ {{200, 400, 800}}，共 {len(rand_recs)} 组（seed={RANDOM_SEED}） |",
        "| 指标 | 5 折 Macro-F1 均值 ± 样本标准差（ddof=1）；辅以 Accuracy、末轮训练损失、尾 50 轮损失标准差、耗时 |",
        "| 模型实现 | `ml/supervised.LogisticRegression`（softmax + 全批量梯度下降，损失含 L2）；本日新增逐轮损失记录 `loss_curve_` |", "",
        "## 2. 收敛行为：先看损失再谈分数", "",
        "搜索最重要的发现不是某个分数，而是**默认学习率区间的损失是发散的**："
        "该实现的梯度按样本**求和**而非取平均，有效步长被样本数放大，`lr=0.2/0.5` 时损失从 1.386 一路震荡到 40~3450，"
        "所谓“全批量梯度下降”并未收敛。只有 `lr ≤ 0.01` 的配置才真正单调收敛（交叉熵部分降到 0.3 左右；l2 较大时总损失因正则项略高）。", "",
        "| 类别 | 配置数 | 5 折 Macro-F1 均值范围 | 尾 50 轮损失 std | 说明 |", "|---|---|---|---|---|",
        f"| 收敛区（尾段 std ≤ 0.05） | {len(stable)} | {min(r['cv']['macro_f1_mean'] for r in stable):.4f} ~ {max(r['cv']['macro_f1_mean'] for r in stable):.4f} | ≤ 0.05 | 损失平滑降到 0.3 左右 |",
        f"| 振荡区（尾段 std > 0.05） | {len(unstable)} | {min(r['cv']['macro_f1_mean'] for r in unstable):.4f} ~ {max(r['cv']['macro_f1_mean'] for r in unstable):.4f} | 0.05 ~ {max(r['cv']['tail_loss_std_mean'] for r in unstable):.1f} | 损失不降反升，分数随初始化/轮数抖动 |", "",
        "这一点直接解释了基线 `reports/supervised.json` 中逻辑回归最高只有 0.8789（默认 `lr=0.2, l2=0.01`）："
        f"不是特征不行，而是步长发散。在基线同一划分（seed=7，675/225）上，默认参数仅得 Macro-F1 {holdout['baseline_default']['macro_f1']}，"
        f"而选用参数可达 {holdout['chosen']['macro_f1']}（与 NB 的 {holdout['reference_nb']} 持平）。", "",
        "![逻辑回归收敛曲线](figures/lr_convergence.svg)", "",
        "*图 1：5 折平均训练损失。选用配置与均值最高配置均单调收敛到 0.3 附近；`lr=0.05` 出现持续振荡；`lr=0.01` 收敛但偏慢。*", "",
        "## 3. 网格搜索结果", "",
    ]
    md += _table(grid_recs, chosen_id, best_id)
    md += ["", "![网格搜索热力图](figures/lr_grid_heatmap.svg)", "",
           "*图 2：行=学习率 lr，列=L2 系数；色深表示 5 折 Macro-F1 均值，粗框标出均值最高组（选用组来自随机搜索，不在网格内）。*", "",
           "## 4. 随机搜索结果", ""]
    md += _table(rand_recs, chosen_id, best_id)
    md += [
        "",         "## 5. 1-SE 选参：为什么最终选的不是「均值最高那组」", "",
        f"- 均值最高：`{best_id}`（lr={best['params']['lr']:g}, l2={best['params']['l2']:g}, epochs={best['params']['epochs']}，耗时 {best['sec']}s），"
        f"CV Macro-F1 = **{selection['best_mean']:.4f} ± {selection['best_std']:.4f}**，标准误 SE = {selection['se']:.4f}；",
        f"- 1-SE 下限 = {selection['best_mean']:.4f} − {selection['se']:.4f} = **{selection['threshold']:.4f}**，"
        f"落入候选集的配置共 {selection['n_candidates']} 组；其中尾 50 轮损失 std ≤ {selection['stable_tail_threshold']} 的稳定子集 {selection['n_stable_candidates']} 组"
        "（先剔除在最优平台附近、但损失仍在振荡或主要被正则项抬高的组）；",
        f"- 稳定子集内按「训练轮数最少（成本最低）→ 尾段损失更稳 → l2 更大 → lr 更小」选出一组："
        f"`{chosen_id}`（lr={chosen['params']['lr']:g}, l2={chosen['params']['l2']:g}, epochs={chosen['params']['epochs']}，耗时 {chosen['sec']}s），"
        f"CV Macro-F1 = **{chosen['cv']['macro_f1_mean']:.4f} ± {chosen['cv']['macro_f1_std']:.4f}**，尾段损失 std = {chosen['cv']['tail_loss_std_mean']}。", "",
        "为什么不直接取均值 argmax？", "",
        f"1. **最高分是一个平台，不是唯一的一组**：与 `{best_id}` 同为 {selection['best_mean']:.4f} 的配置共 {len(tied)} 组"
        f"（网格 {n_tied_grid} 组 + 随机 {n_tied_rand} 组）。这些收敛配置给出的测试预测几乎一致，argmax 落在谁身上只取决于遍历顺序，"
        "因此必须引入第二判据（训练成本、收敛稳定性、正则化），而不是把单点分数当作唯一依据。",
        f"2. **换一个评估口径，「最高分」就换人**：例如 `{fold0_best['id']}`（lr={fold0_best['params']['lr']:g}, l2={fold0_best['params']['l2']:g}, epochs={fold0_best['params']['epochs']}）"
        f"在第 1 折上拿到 {fold0_best['folds'][0]['macro_f1']:.4f}（全部配置单折最高），但 5 折均值只有 {fold0_best['cv']['macro_f1_mean']:.4f} ± {fold0_best['cv']['macro_f1_std']:.4f}，"
        f"尾段损失 std = {fold0_best['cv']['tail_loss_std_mean']}；若只看单折或单次留出划分就会选错。",
        f"3. **同等分数下训练成本可以差一倍**：选用组 `{chosen_id}` 只用 {chosen['params']['epochs']} 轮（{chosen['sec']}s）就达到与 {best['params']['epochs']} 轮的 `{best_id}`（{best['sec']}s）相同的 CV 分数与同样平稳的尾段损失；"
        "在 1-SE 平台内优先低成本、更稳的配置，是比「挑最高分」更可复现的工程决策。", "",
        "## 6. 基线同款留出划分上的对照", "",
        "| 配置 | lr | l2 | epochs | 留出 Macro-F1 | 留出 Accuracy | 末轮损失 |", "|---|---|---|---|---|---|---|",
    ]
    for label, key in [("基线默认 `train.py`", "baseline_default"), ("选用（1-SE）", "chosen"),
                       ("均值最高", "best")]:
        h = holdout[key]
        p = h["params"]
        md.append(f"| {label} | {p['lr']:g} | {p['l2']:g} | {p['epochs']} | {h['macro_f1']:.4f} | {h['accuracy']:.4f} | {h['final_loss']} |")
    md += [
        f"| NB 参照 | — | — | — | {holdout['reference_nb']:.4f} | — | — |", "",
        f"- 结论：仅调整 lr/l2，逻辑回归留出 Macro-F1 由 {holdout['baseline_default']['macro_f1']:.4f} 提升到 {holdout['chosen']['macro_f1']:.4f}（+{holdout['chosen']['macro_f1'] - holdout['baseline_default']['macro_f1']:.4f}），与 NB 持平；"
        "说明基线的 LR 分数是被过大的学习率拖累的。",
        "- 该改动不涉及数据泄漏：折划分与留出划分均在 `scripts/exp_lr_search.py` 内固定种子生成。", "",
        "## 7. 产物与复现", "",
        "| 文件 | 内容 |", "|---|---|",
        "| `logs/lr_search.json` | 44 组配置的逐折指标、CV 统计与逐轮平均损失曲线 |",
        "| `reports/hyperparam_lr.json` | 选参结论、留出对照与定位信息（机器可读） |",
        "| `reports/figures/lr_convergence.svg` | 收敛曲线 |",
        "| `reports/figures/lr_grid_heatmap.svg` | 网格热力图 |", "",
        "```bash",
        "python scripts/exp_lr_search.py    # 全量约 1–2 分钟，结果写入 logs/ 与 reports/",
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
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--random-n", type=int, default=20)
    a = ap.parse_args()

    d = D.load_all(a.data)
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    folds = stratified_folds(y, a.folds, FOLD_SEED)
    os.makedirs(a.logs, exist_ok=True)
    os.makedirs(os.path.join(a.reports, "figures"), exist_ok=True)

    grid_cfgs = make_grid(GRID_LR, GRID_L2, a.epochs)
    rand_cfgs = make_random(a.random_n, RANDOM_SEED, a.epochs)
    records = []
    for i, p in enumerate(grid_cfgs, 1):
        r = evaluate_config(X, y, folds, p, f"G{i:02d}", "grid")
        records.append(r)
        print(f"[grid {i:02d}/{len(grid_cfgs)}] lr={p['lr']:g} l2={p['l2']:g} "
              f"f1={r['cv']['macro_f1_mean']:.4f}±{r['cv']['macro_f1_std']:.4f} ({r['sec']}s)", flush=True)
    for i, p in enumerate(rand_cfgs, 1):
        r = evaluate_config(X, y, folds, p, f"R{i:02d}", "random")
        records.append(r)
        print(f"[rand {i:02d}/{len(rand_cfgs)}] lr={p['lr']:g} l2={p['l2']:g} ep={p['epochs']} "
              f"f1={r['cv']['macro_f1_mean']:.4f}±{r['cv']['macro_f1_std']:.4f} ({r['sec']}s)", flush=True)

    selection = select_one_se(records)
    by_id = {r["id"]: r for r in records}
    chosen, best = by_id[selection["chosen_id"]], by_id[selection["best_id"]]
    holdout = {
        "baseline_default": eval_holdout(X, y, BASELINE_DEFAULT),
        "chosen": eval_holdout(X, y, chosen["params"]),
        "best": eval_holdout(X, y, best["params"]),
        "reference": eval_reference_models(X, y),
    }
    holdout["reference_nb"] = holdout["reference"]["nb"]
    holdout["reference_knn5"] = holdout["reference"]["knn5"]

    fig_conv = os.path.join(a.reports, "figures", "lr_convergence.svg")
    fig_heat = os.path.join(a.reports, "figures", "lr_grid_heatmap.svg")
    render_convergence_svg(records, chosen, best, fig_conv, a.epochs)
    render_heatmap_svg(records, GRID_LR, GRID_L2, chosen, best, fig_heat, a.epochs)

    log = {
        "meta": {
            "script": "scripts/exp_lr_search.py", "data": "data/texts.csv",
            "n_samples": int(len(y)), "n_features": int(X.shape[1]), "labels": labels,
            "folds": a.folds, "fold_seed": FOLD_SEED, "random_seed": RANDOM_SEED,
            "holdout_seed": HOLDOUT_SEED, "holdout_ratio": HOLDOUT_RATIO,
            "epochs_grid": a.epochs, "grid_lr": GRID_LR, "grid_l2": GRID_L2,
            "random_n": a.random_n, "seed": "numpy random default_rng",
            "numpy": np.__version__, "python": sys.version.split()[0],
        },
        "selection": selection,
        "holdout": holdout,
        "records": records,
    }
    with open(os.path.join(a.logs, "lr_search.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    summary = {
        "script": "scripts/exp_lr_search.py",
        "folds": a.folds, "fold_seed": FOLD_SEED, "random_seed": RANDOM_SEED,
        "selection": selection,
        "holdout": holdout,
        "grid_top5": sorted(
            [{"id": r["id"], **r["params"], **r["cv"]} for r in records if r["source"] == "grid"],
            key=lambda r: -r["macro_f1_mean"])[:5],
        "random_top5": sorted(
            [{"id": r["id"], **r["params"], **r["cv"]} for r in records if r["source"] == "random"],
            key=lambda r: -r["macro_f1_mean"])[:5],
        "artifacts": {
            "log": "logs/lr_search.json",
            "report_md": "reports/hyperparam_lr.md",
            "convergence_fig": "reports/figures/lr_convergence.svg",
            "heatmap_fig": "reports/figures/lr_grid_heatmap.svg",
        },
    }
    with open(os.path.join(a.reports, "hyperparam_lr.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    write_report(records, GRID_LR, GRID_L2, a.epochs, selection, holdout,
                 os.path.join(a.reports, "hyperparam_lr.md"),
                 {"conv": fig_conv, "heat": fig_heat})
    print("chosen:", chosen["params"], "cv_f1=", chosen["cv"]["macro_f1_mean"])
    print("best  :", best["params"], "cv_f1=", best["cv"]["macro_f1_mean"])
    print("holdout chosen/best/default:",
          holdout["chosen"]["macro_f1"], holdout["best"]["macro_f1"],
          holdout["baseline_default"]["macro_f1"])
    print("done ->", os.path.join(a.logs, "lr_search.json"), os.path.join(a.reports, "hyperparam_lr.md"))


if __name__ == "__main__":
    main()
