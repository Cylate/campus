"""生成校园社群演示数据集 D1/D2/D3。

用法: python scripts/gen_data.py [--out data] [--seed 20260101]

产物:
  users.csv         用户属性(含院系/社团归属、设备)
  items.csv         内容属性
  interactions.csv  交互日志 D1(含 5% 误点噪声 is_noise)
  social.csv        社交关系 D3
  texts.csv         群消息语料 D2(4 类标签, 含 8% 标注噪声)
  context.csv       情境特征 D4(时段/设备/是否晚间, 与 interactions 对齐)

设计要点: 文本用「共享话题 + 类别意图」拼接, 制造类间词汇重叠,
避免简单词袋模型直接拿到满分; 交互量服从长尾分布, 从而存在冷启动用户。
"""
import argparse
import csv
import os
import random
from datetime import datetime, timedelta

CATEGORIES = ["课程资料", "社团活动", "二手交易", "失物招领", "讲座信息"]
DEVICES = ["android", "ios", "web"]
DEPTS = ["计算机学院", "外国语学院", "经管学院", "艺术学院"]
ACTIONS = ["click", "collect"]
TOPICS = ["图书馆三楼自习", "食堂二楼新窗口", "操场东侧社团招新", "第三章课后题",
          "四六级模考", "公选课选课", "宿舍楼热水", "校车时刻"]


def gen_users(rng, n_users):
    return [{"user_id": f"u{i + 1:04d}", "age": rng.randint(17, 26),
             "dept": rng.choice(DEPTS), "device": rng.choice(DEVICES),
             "group_id": i % 4, "signup_day": rng.randint(1, 120)}
            for i in range(n_users)]


def gen_items(rng, users, n_items):
    return [{"item_id": f"i{j + 1:04d}", "title": f"内容{j + 1}",
             "category": CATEGORIES[j % len(CATEGORIES)],
             "owner_id": rng.choice(users)["user_id"],
             "created_ts": rng.randint(0, 60 * 24 * 14)} for j in range(n_items)]


def gen_social(rng, users):
    edges = {}
    for i, u in enumerate(users):
        for v in users[i + 1:]:
            p = 0.06 if u["group_id"] == v["group_id"] else 0.006
            if rng.random() < p:
                edges[(u["user_id"], v["user_id"])] = round(rng.uniform(0.3, 1.0), 3)
    return [{"src": a, "dst": b, "weight": w} for (a, b), w in edges.items()]


def gen_interactions(rng, users, items, social, n_pos=6400):
    """按 群偏好 + 社交影响 生成交互, 用户活跃度服从长尾, 并注入 5% 误点噪声。"""
    pref = {0: ["课程资料", "讲座信息"], 1: ["社团活动", "讲座信息"],
            2: ["二手交易", "失物招领"], 3: ["失物招领", "二手交易"]}
    friends = {}
    for e in social:
        friends.setdefault(e["src"], set()).add(e["dst"])
        friends.setdefault(e["dst"], set()).add(e["src"])
    # 活跃度权重: 长尾分布, 末尾约 8% 用户交互数 < 3, 用于冷启动评测
    weight = [1.0 / (i + 1) ** 1.8 for i in range(len(users))]
    rows, seen = [], set()
    base = datetime(2026, 3, 1)
    guard = 0
    while len(rows) < n_pos and guard < n_pos * 40:
        guard += 1
        u = rng.choices(users, weight)[0]
        r = rng.random()
        if r < 0.8:
            pool = [it for it in items if it["category"] in pref[u["group_id"]]]
        elif r < 0.95:
            pool = [it for it in items if it["owner_id"] in friends.get(u["user_id"], set())] or items
        else:
            pool = items
        it = rng.choice(pool)
        key = (u["user_id"], it["item_id"])
        if key in seen:
            continue
        seen.add(key)
        ts = base + timedelta(hours=rng.randint(0, 60 * 24 * 14))
        rows.append({"user_id": u["user_id"], "item_id": it["item_id"],
                     "ts": ts.strftime("%Y-%m-%d %H:%M:%S"), "hour": ts.hour,
                     "device": u["device"], "action": rng.choices(ACTIONS, [0.75, 0.25])[0],
                     "dwell_sec": rng.randint(5, 300), "is_noise": 0})
    for r in rng.sample(rows, int(len(rows) * 0.05)):
        r["is_noise"] = 1
    rows.sort(key=lambda r: r["ts"])
    return rows


def gen_texts(rng, n=900):
    """4 类群消息: normal / ad / abuse / privacy。

    每条 = 共享话题 + 类别意图, 类间存在词汇重叠;
    其中 8% 由第二标注组给出, 含标注噪声, 用于讨论标注一致性。
    """
    tpl = {
        "normal": ["{t}，有人一起吗", "求问{t}怎么安排", "{t}体验不错，分享给大家",
                   "{t}有没有人踩过坑"],
        "ad": ["{t}资料免费领，加微信", "专业代写，{t}包过", "刷单返利日结，学生优先",
               "低价出售{t}答案，需要的私聊"],
        "abuse": ["{t}都不会，你脑子有问题吧", "就这也配问{t}，笑死",
                  "{t}都搞不明白，滚出去", "楼上是不是没上过学，{t}都不懂"],
        "privacy": ["我把同学手机号放这了，{t}的 138xxxx1234",
                    "{t}群里有人的身份证号，大家评评理",
                    "宿舍 3 栋 402 钥匙我配了一把，{t}随便进",
                    "她的家庭住址我发群里了，{t}的"],
    }
    rows, idx = [], 0
    plan = [("normal", 400), ("ad", 190), ("abuse", 170), ("privacy", 140)]
    for label, cnt in plan:
        for _ in range(cnt):
            idx += 1
            text = rng.choice(tpl[label]).format(t=rng.choice(TOPICS))
            src = "groupA"
            if rng.random() < 0.08:  # 第二标注组, 8% 与 A 组不一致
                other = rng.choice([x for x in tpl if x != label])
                text = rng.choice(tpl[other]).format(t=rng.choice(TOPICS))
                src = "groupB"
            rows.append({"text_id": f"t{idx:04d}", "text": text,
                         "label": label, "label_source": src})
    rng.shuffle(rows)
    return rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=20260101)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    users = gen_users(rng, 320)
    items = gen_items(rng, users, 60)
    social = gen_social(rng, users)
    inter = gen_interactions(rng, users, items, social)
    texts = gen_texts(rng)
    # D4 情境特征: hour 为时段, is_evening 表示是否晚间(hour>=18)。
    # 原字段名为 is_weekend 但取值是 hour>=18, 名实不符, 现更正为 is_evening。
    ctx = [{"user_id": r["user_id"], "item_id": r["item_id"], "hour": r["hour"],
            "device": r["device"], "is_evening": int(r["hour"] >= 18)} for r in inter]
    write_csv(f"{a.out}/users.csv", users)
    write_csv(f"{a.out}/items.csv", items)
    write_csv(f"{a.out}/social.csv", social)
    write_csv(f"{a.out}/interactions.csv", inter)
    write_csv(f"{a.out}/texts.csv", texts)
    write_csv(f"{a.out}/context.csv", ctx)
    print(f"users={len(users)} items={len(items)} social={len(social)} "
          f"interactions={len(inter)} texts={len(texts)}")


if __name__ == "__main__":
    main()