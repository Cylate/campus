# 数据说明书与标注一致性统计

> 生成方式: `python scripts/gen_data.py --seed 20260101` → `python scripts/data_report.py`

## 1. 数据文件总览

| 文件 | 行数 | 来源 |
|---|---|---|
| users.csv | 320 | gen_data.gen_users |
| items.csv | 60 | gen_data.gen_items |
| social.csv | 971 | gen_data.gen_social |
| interactions.csv | 5290 | gen_data.gen_interactions |
| texts.csv | 900 | gen_data.gen_texts |
| context.csv | 5290 | 由 interactions 派生 |

## 2. D1 交互日志（隐式反馈，0/1 矩阵）

| 指标 | 值 |
|---|---|
| 交互条数 | 5290（320 用户 × 60 内容，密度 0.2755） |
| 误点噪声 is_noise=1 | 264（4.99%） |
| 行为分布 | click 3987 / collect 1303 |
| 停留时长 dwell_sec | min 5 / mean 153.4 / median 154.0 / max 300 |
| 人均交互 | min 0 / median 11.0 / mean 16.5 / max 60 |
| 冷启动用户(<3 条) | 10 |
| 已读完全部 60 条的重度用户 | 10 |

说明: 用户活跃度服从长尾（权重 1/(i+1)^1.8），故存在少量重度用户与冷启动用户；
误点噪声按 5% 抽样标记，基线训练未清洗，保留作后续对照。

## 3. D2 文本语料与标注一致性

| 标签 | 条数 | 占比 | 规则复核一致率 |
|---|---|---|---|
| abuse | 170 | 18.89% | 90.0%（153/170） |
| ad | 190 | 21.11% | 91.05%（173/190） |
| normal | 400 | 44.44% | 92.25%（369/400） |
| privacy | 140 | 15.56% | 92.14%（129/140） |

| 标注来源 | 条数 |
|---|---|
| groupA（第一标注组） | 824 |
| groupB（第二标注组，设计噪声） | 76（8.44%） |

- **标注一致性（设计口径）**：91.56%（= 1 − groupB 占比）
- **规则参照一致率**：91.56%（离线规则审核器对 900 条的复核，单作交叉核对）

## 4. D3 社交关系（带权无向图）

| 指标 | 值 |
|---|---|
| 边数 | 971 |
| 有边用户 / 孤立用户 | 320 / 0 |
| 平均度 | 6.07 |
| 权重 | min 0.3 / mean 0.646 / max 0.999 |

## 5. D4 情境特征

| 指标 | 值 |
|---|---|
| 行数 | 5290（与 interactions 一一对齐） |
| 列 | user_id, item_id, hour, device, is_evening |
| 设备分布 | android 1445 / ios 1799 / web 2046 |
| 晚间（hour>=18）占比 | 25.2% |

字段原说明: `is_weekend` 名实不符（取值 hour>=18），已更正为 `is_evening`。
