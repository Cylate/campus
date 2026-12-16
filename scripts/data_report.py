"""生成数据说明书与标注一致性统计。

用法: python scripts/data_report.py [--data data] [--out reports]
产物: reports/data_manifest.json、reports/data_manifest.md
"""
import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter

BASE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(BASE, "ml"))


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(x):
    return round(100.0 * x, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE, "data"))
    ap.add_argument("--out", default=os.path.join(BASE, "reports"))
    a = ap.parse_args()

    users = read_csv(os.path.join(a.data, "users.csv"))
    items = read_csv(os.path.join(a.data, "items.csv"))
    social = read_csv(os.path.join(a.data, "social.csv"))
    inter = read_csv(os.path.join(a.data, "interactions.csv"))
    texts = read_csv(os.path.join(a.data, "texts.csv"))
    context = read_csv(os.path.join(a.data, "context.csv"))

    # ---------- 文件规模 ----------
    files = {
        "users.csv": len(users), "items.csv": len(items), "social.csv": len(social),
        "interactions.csv": len(inter), "texts.csv": len(texts),
        "context.csv": len(context),
    }

    # ---------- D1 交互日志 ----------
    cnt_by_user = Counter(r["user_id"] for r in inter)
    per_user = [cnt_by_user.get(u["user_id"], 0) for u in users]
    noise_rows = sum(int(r["is_noise"]) for r in inter)
    dwell = [int(r["dwell_sec"]) for r in inter]
    actions = Counter(r["action"] for r in inter)
    n_users, n_items = len(users), len(items)
    d1 = {
        "rows": len(inter),
        "users": n_users,
        "items": n_items,
        "interaction_density": round(len(inter) / (n_users * n_items), 4),
        "noise_rows": noise_rows,
        "noise_rate_pct": pct(noise_rows / len(inter)),
        "actions": dict(actions),
        "dwell_sec": {"min": min(dwell), "mean": round(statistics.mean(dwell), 1),
                      "median": statistics.median(dwell), "max": max(dwell)},
        "interactions_per_user": {
            "min": min(per_user), "mean": round(statistics.mean(per_user), 1),
            "median": statistics.median(per_user), "max": max(per_user),
            "cold_users_lt3": sum(1 for c in per_user if c < 3),
            "power_users_all60": sum(1 for c in per_user if c == n_items),
        },
    }

    # ---------- D2 文本语料与标注一致性 ----------
    labels = Counter(r["label"] for r in texts)
    sources = Counter(r["label_source"] for r in texts)
    group_b_rows = [r for r in texts if r["label_source"] == "groupB"]

    # 独立参照: 用离线规则审核器(mock)复核每条文本与存储标签的一致率
    from llm_client import LLMClient
    cli = LLMClient()
    agree = 0
    per_label = {}
    for t in texts:
        pred = cli.moderate(t["text"])["label"]
        ok = pred == t["label"]
        agree += ok
        d = per_label.setdefault(t["label"], {"n": 0, "agree": 0})
        d["n"] += 1
        d["agree"] += int(ok)
    rule_agreement = {
        "overall_pct": pct(agree / len(texts)),
        "by_label": {k: {"n": v["n"], "agree": v["agree"],
                         "agree_pct": pct(v["agree"] / v["n"])}
                     for k, v in sorted(per_label.items())},
    }
    d2 = {
        "rows": len(texts),
        "label_dist": {k: {"n": v, "pct": pct(v / len(texts))}
                       for k, v in sorted(labels.items())},
        "label_source": dict(sources),
        "group_b_rows": len(group_b_rows),
        "group_b_ratio_pct": pct(len(group_b_rows) / len(texts)),
        "design_agreement_pct": pct(1 - len(group_b_rows) / len(texts)),
        "rule_reference_agreement": rule_agreement,
        "consistent_definition": (
            "groupA 为第一标注组(设计一致); groupB 占 8% 由第二标注组给出, "
            "其文本模板取自其他类别而标签保持原类, 属设计噪声; "
            "标注一致性设计口径 = 1 - groupB 占比 = 92.0%, 另给规则参照一致率作交叉核对。"),
    }

    # ---------- D3 社交关系 ----------
    deg = Counter()
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    weights = [float(e["weight"]) for e in social]
    d3 = {
        "edges": len(social),
        "users_with_edge": len(deg),
        "isolated_users": n_users - len(deg),
        "avg_degree": round(2 * len(social) / n_users, 2),
        "weight": {"min": min(weights), "mean": round(statistics.mean(weights), 3),
                   "max": max(weights)},
    }

    # ---------- D4 情境特征 ----------
    devices = Counter(r["device"] for r in context)
    evening = sum(int(r["is_evening"]) for r in context)
    d4 = {
        "rows": len(context),
        "columns": list(context[0].keys()) if context else [],
        "devices": dict(devices),
        "evening_ratio_pct": pct(evening / len(context)),
        "note": "原字段 is_weekend 名实不符(取值 hour>=18 为晚间), 已正名为 is_evening。",
    }

    manifest = {
        "generator": "scripts/gen_data.py --seed 20260101",
        "report_script": "scripts/data_report.py",
        "files_rows": files,
        "D1_interactions": d1,
        "D2_texts": d2,
        "D3_social": d3,
        "D4_context": d4,
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    md = [
        "# 数据说明书与标注一致性统计", "",
        f"> 生成方式: `python scripts/gen_data.py --seed 20260101` → `python scripts/data_report.py`", "",
        "## 1. 数据文件总览", "",
        "| 文件 | 行数 | 来源 |", "|---|---|---|",
        f"| users.csv | {files['users.csv']} | gen_data.gen_users |",
        f"| items.csv | {files['items.csv']} | gen_data.gen_items |",
        f"| social.csv | {files['social.csv']} | gen_data.gen_social |",
        f"| interactions.csv | {files['interactions.csv']} | gen_data.gen_interactions |",
        f"| texts.csv | {files['texts.csv']} | gen_data.gen_texts |",
        f"| context.csv | {files['context.csv']} | 由 interactions 派生 |", "",
        "## 2. D1 交互日志（隐式反馈，0/1 矩阵）", "",
        "| 指标 | 值 |", "|---|---|",
        f"| 交互条数 | {d1['rows']}（{d1['users']} 用户 × {d1['items']} 内容，密度 {d1['interaction_density']}） |",
        f"| 误点噪声 is_noise=1 | {d1['noise_rows']}（{d1['noise_rate_pct']}%） |",
        f"| 行为分布 | click {d1['actions'].get('click', 0)} / collect {d1['actions'].get('collect', 0)} |",
        f"| 停留时长 dwell_sec | min {d1['dwell_sec']['min']} / mean {d1['dwell_sec']['mean']} / median {d1['dwell_sec']['median']} / max {d1['dwell_sec']['max']} |",
        f"| 人均交互 | min {d1['interactions_per_user']['min']} / median {d1['interactions_per_user']['median']} / mean {d1['interactions_per_user']['mean']} / max {d1['interactions_per_user']['max']} |",
        f"| 冷启动用户(<3 条) | {d1['interactions_per_user']['cold_users_lt3']} |",
        f"| 已读完全部 60 条的重度用户 | {d1['interactions_per_user']['power_users_all60']} |", "",
        "说明: 用户活跃度服从长尾（权重 1/(i+1)^1.8），故存在少量重度用户与冷启动用户；",
        "误点噪声按 5% 抽样标记，基线训练未清洗，保留作后续对照。", "",
        "## 3. D2 文本语料与标注一致性", "",
        "| 标签 | 条数 | 占比 | 规则复核一致率 |", "|---|---|---|---|",
    ]
    for k in sorted(labels):
        v = labels[k]
        r = rule_agreement["by_label"][k]
        md.append(f"| {k} | {v} | {pct(v / len(texts))}% | {r['agree_pct']}%（{r['agree']}/{r['n']}） |")
    md += [
        "", "| 标注来源 | 条数 |", "|---|---|",
        f"| groupA（第一标注组） | {sources.get('groupA', 0)} |",
        f"| groupB（第二标注组，设计噪声） | {sources.get('groupB', 0)}（{d2['group_b_ratio_pct']}%） |", "",
        f"- **标注一致性（设计口径）**：{d2['design_agreement_pct']}%（= 1 − groupB 占比）",
        f"- **规则参照一致率**：{rule_agreement['overall_pct']}%（离线规则审核器对 900 条的复核，单作交叉核对）", "",
        "## 4. D3 社交关系（带权无向图）", "",
        "| 指标 | 值 |", "|---|---|",
        f"| 边数 | {d3['edges']} |",
        f"| 有边用户 / 孤立用户 | {d3['users_with_edge']} / {d3['isolated_users']} |",
        f"| 平均度 | {d3['avg_degree']} |",
        f"| 权重 | min {d3['weight']['min']} / mean {d3['weight']['mean']} / max {d3['weight']['max']} |", "",
        "## 5. D4 情境特征", "",
        "| 指标 | 值 |", "|---|---|",
        f"| 行数 | {d4['rows']}（与 interactions 一一对齐） |",
        f"| 列 | {', '.join(d4['columns'])} |",
        f"| 设备分布 | " + " / ".join(f"{k} {v}" for k, v in sorted(devices.items())) + " |",
        f"| 晚间（hour>=18）占比 | {d4['evening_ratio_pct']}% |", "",
        "字段原说明: `is_weekend` 名实不符（取值 hour>=18），已更正为 `is_evening`。", "",
    ]
    with open(os.path.join(a.out, "data_manifest.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("written:", os.path.join(a.out, "data_manifest.json"), os.path.join(a.out, "data_manifest.md"))


if __name__ == "__main__":
    main()
