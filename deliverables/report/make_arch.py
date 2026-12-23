"""生成实验报告的“系统总体架构图”SVG（可复现的图表源）。

布局：四层横向分层 + 左侧色块标签 + 层间箭头与说明；配色与报告/PPT 一致（学术蓝）。
用法：python make_arch.py  ->  assets/architecture.svg
"""
import os

W, H = 1160, 566
PRIMARY = "#1E4FA8"
DEEP = "#0E3F8C"
PALE = "#F0F5FC"
PALE2 = "#F7F9FC"
BORDER = "#C9D8EE"
INK = "#1A2230"
SUB = "#4A5568"
MUTED = "#64748B"
FONT = "Microsoft YaHei, Arial, sans-serif"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(x, y, w, h, title, lines, fill=PALE, border=BORDER, title_fill=DEEP):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{border}" stroke-width="1"/>']
    out.append(f'<text x="{x + 14}" y="{y + 25}" font-size="15.5" font-weight="700" fill="{title_fill}">{esc(title)}</text>')
    for i, line in enumerate(lines):
        out.append(f'<text x="{x + 14}" y="{y + 48 + i * 19}" font-size="12.5" fill="{SUB}">{esc(line)}</text>')
    return "".join(out)


def layer_label(x, y, w, h, cn, en, fill=PRIMARY):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}"/>'
            f'<text x="{x + w / 2}" y="{y + h / 2 - 4}" font-size="17" font-weight="700" fill="#FFFFFF" text-anchor="middle">{esc(cn)}</text>'
            f'<text x="{x + w / 2}" y="{y + h / 2 + 15}" font-size="11.5" fill="#DCE7F7" text-anchor="middle">{esc(en)}</text>')


def arrow(cx, y0, y1):
    return (f'<line x1="{cx}" y1="{y0}" x2="{cx}" y2="{y1 - 7}" stroke="{PRIMARY}" stroke-width="1.8" marker-end="url(#arr)"/>')


def build():
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">',
         f'<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">'
         f'<path d="M0,0 L6,3 L0,6 z" fill="{PRIMARY}"/></marker></defs>',
         f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']

    # ---------------- 第一层：交互层 ----------------
    y1, h1 = 6, 98
    s.append(layer_label(0, y1, 100, h1, "交互层", "app/static"))
    xs = 112
    cw = (W - xs - 3 * 10) / 4
    cards1 = [
        ("登录与会话", ["快捷填入演示账号；token 存 localStorage", "/api/me 自动恢复；无效 token 返回 401"]),
        ("发布与审核", ["先审核后发布；拦截与通过结果落库", "原文按 evidence_span 高亮并校验一致"]),
        ("推荐流", ["Top-K 卡片：标题 / 类别 / 分数 / 理由", "「已读完 · 热门兜底」fallback 徽标"]),
        ("审核记录", ["SQLite 倒序 + 标签筛选（全部/四类）", "来源、已发布/已拦截、降级徽标"]),
    ]
    for i, (t, ls) in enumerate(cards1):
        x = xs + i * (cw + 10)
        s.append(box(x, y1 + 9, cw, h1 - 18, t, ls, fill="#FFFFFF"))

    # 层间箭头 1
    y = y1 + h1
    s.append(f'<text x="112" y="{y + 20}" font-size="12" fill="{MUTED}">HTTP / JSON（同源 fetch · X-Session-Token 会话头）</text>')
    for cx in (620, 800, 980):
        s.append(arrow(cx, y + 2, y + 34))

    # ---------------- 第二层：服务层 ----------------
    y2, h2 = y + 38, 112
    s.append(layer_label(0, y2, 100, h2, "服务层", "app/main.py"))
    cards2 = [
        ("路由与请求校验", ["11 个 /api/* 端点；JSON 请求体", "400 参数 · 401 未登录 · 404 用户 · 500 兜底"]),
        ("启动预热与四级缓存", ["一次性计算 S / ranking / pop_order", "cand · reason · payload · bytes 缓存"]),
        ("批处理与可观测", ["POST /api/recommend_batch（≤100 用户/批）", "GET /api/perf 分阶段计时 · cache/clear"]),
    ]
    cw2 = (W - xs - 2 * 12) / 3
    for i, (t, ls) in enumerate(cards2):
        x = xs + i * (cw2 + 12)
        s.append(box(x, y2 + 10, cw2, h2 - 20, t, ls, fill=PALE))

    # 层间箭头 2
    y = y2 + h2
    s.append(f'<text x="112" y="{y + 20}" font-size="12" fill="{MUTED}">模型调用 / 缓存读取 / SQLite 事务（app/store.py）</text>')
    for cx in (620, 800, 980):
        s.append(arrow(cx, y + 2, y + 34))

    # ---------------- 第三层：算法与模型层 ----------------
    y3, h3 = y + 38, 132
    s.append(layer_label(0, y3, 100, h3, "模型层", "ml/"))
    cards3 = [
        ("有监督分类", ["LR / KNN / NB / CART", "5 折 CV 网格 + 随机搜索", "1-SE 规则选参；发散检测"]),
        ("聚类 K-Means", ["k=2..10 × raw / l2 特征", "5 个初始化种子取稳定代表", "silhouette / inertia 记录"]),
        ("推荐算法", ["Popularity · ItemKNN · MF", "SocialMF（D1 社交正则修正）", "SocialPropagation · HybridSocialMF"]),
        ("大模型审核与解释", ["mock 规则替身 / OpenAI 兼容切换", "JSON 校验 · 重试 ≤2 · 离线降级", "证据最短分句 + span + keyword"]),
    ]
    cw3 = (W - xs - 3 * 10) / 4
    for i, (t, ls) in enumerate(cards3):
        x = xs + i * (cw3 + 10)
        s.append(box(x, y3 + 10, cw3, h3 - 20, t, ls, fill="#FFFFFF"))
        s.append(f'<text x="{x + 14}" y="{y3 + h3 - 16}" font-size="11.5" fill="{PRIMARY}">{["指标：Macro-F1 0.8999", "选用：l2 k=2 · 0.1433", "冷启动：Hybrid 0.049", "证据回溯：200 / 200"][i]}</text>')

    # 层间箭头 3
    y = y3 + h3
    s.append(f'<text x="112" y="{y + 20}" font-size="12" fill="{MUTED}">读取 data/*.csv；写入 reports/、logs/、figures/ 与 SQLite 三表</text>')
    for cx in (620, 800, 980):
        s.append(arrow(cx, y + 2, y + 34))

    # ---------------- 第四层：数据与产物层 ----------------
    y4, h4 = y + 38, 78
    s.append(layer_label(0, y4, 100, h4, "数据层", "data/ · tests/", fill=DEEP))
    s.append(box(xs, y4 + 9, 566, h4 - 18, "合成数据（scripts/gen_data.py --seed 20260101）",
                 ["D1 交互 5290 · D2 文本 900 · D3 社交 971 边 · D4 情境 5290 行"], fill=PALE2))
    s.append(box(xs + 578, y4 + 9, W - xs - 578, h4 - 18, "持久化与验证产物",
                 ["SQLite：sessions / audit_records / posts · reports · logs · 63 项单元测试"], fill=PALE2))

    s.append("</svg>")
    return "".join(s)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "architecture.svg")
    svg = build()
    with open(out, "w", encoding="utf-8") as f:
        f.write(svg)
    print("written", out, len(svg), "chars")
