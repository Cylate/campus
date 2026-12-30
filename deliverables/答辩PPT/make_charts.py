"""为答辩 PPT 生成两张实验图表（PNG），数据来自仓库日志，保证图与报告同源。

用法: python make_charts.py
输出: assets/chart_lr.png  (LR 收敛/发散曲线, logs/lr_search.json)
      assets/chart_cold.png (冷启动 5 种子对比, reports/cold_start.json)
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, "..", ".."))
ASSETS = os.path.join(BASE, "assets")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

INK = "#1A2230"
SUB = "#4A5568"
MUTED = "#8B97A8"
GRID = "#E5EAF1"
LINE = "#D6DCE5"
PRIMARY = "#1E4FA8"
DEEP = "#0E3F8C"
MID = "#3D7BD9"
WARN = "#D9534F"
SLATE = "#7C8CA1"
PALE = "#E8EFF8"
FONT = "Microsoft YaHei, Arial, sans-serif"


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _render(svg, out_png, w, h):
    tmp_svg = os.path.join(tempfile.gettempdir(), os.path.basename(out_png) + ".svg")
    with open(tmp_svg, "w", encoding="utf-8") as f:
        f.write(svg)
    ud = os.path.join(tempfile.gettempdir(), "edge_ppt_chart")
    cmd = [EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars",
           f"--user-data-dir={ud}", "--force-device-scale-factor=2",
           f"--window-size={w},{h}", f"--screenshot={out_png}", "file:///" + tmp_svg.replace("\\", "/")]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    print("written", out_png, os.path.getsize(out_png), "bytes")


# ---------------------------------------------------------------- LR 收敛曲线
def chart_lr():
    W, H = 640, 340
    L, R, T, B = 54, 478, 26, 298
    ymin, ymax = 0.2, 100.0
    xmax = 400

    def X(ep):
        return L + (R - L) * ep / xmax

    def Y(v):
        v = max(ymin, min(ymax, v))
        return B - (B - T) * (math.log10(v) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin))

    recs = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "logs", "lr_search.json"), encoding="utf-8"))["records"]}
    series = [
        ("G19", "G19 · 发散", "lr=0.2, l2=0.01", WARN, 1.7),
        ("G14", "G14 · 持续振荡", "lr=0.05, l2=0.001", SLATE, 1.7),
        ("G11", "G11 · 慢收敛", "lr=0.01, l2=0.01", MID, 2.0),
        ("R20", "R20 · 选用", "lr=0.0027, 200 轮", PRIMARY, 2.8),
    ]
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    # y 网格与刻度
    for v in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100):
        y = Y(v)
        s.append(f'<line x1="{L}" y1="{y:.1f}" x2="{R}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        lab = ("%g" % v)
        s.append(f'<text x="{L - 8}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{lab}</text>')
    # x 刻度
    for ep in (0, 100, 200, 300, 400):
        x = X(ep)
        s.append(f'<line x1="{x:.1f}" y1="{B}" x2="{x:.1f}" y2="{B + 4}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{B + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{ep}</text>')
    s.append(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="{LINE}" stroke-width="1.2"/>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{B}" stroke="{LINE}" stroke-width="1.2"/>')
    s.append(f'<text x="{L}" y="{B + 34}" font-size="11.5" fill="{SUB}">训练轮次 epoch</text>')
    s.append(f'<text x="{R}" y="{B + 34}" font-size="11" fill="{MUTED}" text-anchor="end">纵轴：5 折平均训练损失（对数刻度）</text>')

    # 曲线
    for rid, _, _, color, width in series:
        curve = np.array(recs[rid]["loss_curve_mean"], dtype=float)
        pts = " ".join(f"{X(i):.1f},{Y(float(v)):.1f}" for i, v in enumerate(curve))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    # 右侧图例
    lx = 494
    for i, (rid, title, sub, color, width) in enumerate(series):
        ly = 58 + i * 52
        s.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{color}" stroke-width="{width + 0.6}" stroke-linecap="round"/>')
        s.append(f'<text x="{lx + 30}" y="{ly + 4}" font-size="12.5" font-weight="bold" fill="{INK}">{_esc(title)}</text>')
        s.append(f'<text x="{lx + 30}" y="{ly + 20}" font-size="10.5" fill="{MUTED}">{_esc(sub)}</text>')
    # 说明
    s.append(f'<text x="{lx}" y="282" font-size="10.5" fill="{MUTED}">5 折平均曲线；末轮损失</text>')
    s.append(f'<text x="{lx}" y="297" font-size="10.5" fill="{MUTED}">R20 0.329 / G19 63.79</text>')
    s.append("</svg>")
    _render("".join(s), os.path.join(ASSETS, "chart_lr.png"), W, H)


# ---------------------------------------------------------------- 冷启动对比
def chart_cold():
    W, H = 640, 336
    L, R, T, B = 190, 566, 24, 292
    vmax = 0.092

    def X(v):
        return L + (R - L) * v / vmax

    d = json.load(open(os.path.join(ROOT, "reports", "cold_start.json"), encoding="utf-8"))["multiseed"]
    rows = [
        ("SocialMF 原实现", d["socialmf_buggy"], "#B9C4D2"),
        ("SocialMF（D1 修正）", d["socialmf"], "#8FA9CF"),
        ("Popularity 热度兜底", d["popularity"], "#8FA9CF"),
        ("SocialPropagation", d["socialprop"], "#5C86C8"),
        ("ItemKNN", d["itemknn"], MID),
        ("HybridSocialMF（选用）", d["hybrid"], PRIMARY),
    ]
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    # 竖向网格与刻度
    for v in (0.0, 0.02, 0.04, 0.06, 0.08):
        x = X(v)
        s.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{B}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{B + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{"%.2f" % v}</text>')
    s.append(f'<line x1="{L}" y1="{B}" x2="{R}" y2="{B}" stroke="{LINE}" stroke-width="1.2"/>')

    n = len(rows)
    row_h = (B - T) / n
    bar_h = 20
    for i, (name, m, color) in enumerate(rows):
        cy = T + row_h * (i + 0.5)
        y = cy - bar_h / 2
        val, std = m["cold_p_mean"], m["cold_p_std"]
        x1 = X(val)
        s.append(f'<rect x="{L}" y="{y:.1f}" width="{x1 - L:.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        # 误差棒
        xa, xb = X(max(0.0, val - std)), X(val + std)
        s.append(f'<line x1="{xa:.1f}" y1="{cy:.1f}" x2="{xb:.1f}" y2="{cy:.1f}" stroke="{INK}" stroke-width="1.1"/>')
        for xx in (xa, xb):
            s.append(f'<line x1="{xx:.1f}" y1="{cy - 4:.1f}" x2="{xx:.1f}" y2="{cy + 4:.1f}" stroke="{INK}" stroke-width="1.1"/>')
        s.append(f'<text x="{L - 12}" y="{cy + 4:.1f}" font-size="12.5" fill="{INK}" text-anchor="end">{_esc(name)}</text>')
        s.append(f'<text x="{xb + 8:.1f}" y="{cy + 4:.1f}" font-size="11.5" fill="{SUB}">{val:.3f} ± {std:.3f}</text>')
    # 理论满分参考线
    xt = X(0.085)
    s.append(f'<line x1="{xt:.1f}" y1="{T - 2}" x2="{xt:.1f}" y2="{B}" stroke="{WARN}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{xt - 4:.1f}" y="{T + 10}" font-size="10.5" fill="{WARN}" text-anchor="end">理论上限 0.085（17 个留出项全中）</text>')
    s.append(f'<text x="60" y="{B + 34}" font-size="11" fill="{MUTED}">冷启动 P@10：5 个划分种子均值 ± 标准差（每种子 20 个冷用户 × k=10）</text>')
    s.append("</svg>")
    _render("".join(s), os.path.join(ASSETS, "chart_cold.png"), W, H)


if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    chart_lr()
    chart_cold()
