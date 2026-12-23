# 校园社群大模型推荐与内容审核平台（课程综合项目）

本仓库基于《人工智能》课程综合项目的**起点工程**完成：在保留原始基线的基础上，个人独立完成了 5 项必做内容
（超参搜索与收敛曲线、SocialMF 冷启动复现与改进、大模型审核模块改造、推荐接口缓存/批处理与 P95 分解、
四页面可解释界面与 SQLite 持久化）以及健壮性收尾。缺陷定位、修正依据与全部实验数字见
[`docs/实验记录.md`](docs/实验记录.md)，简表见 §5。

**最终交付物**（§7）：实验报告 PDF `deliverables/实验报告_黄锴昊_2025404030210.pdf`（34 页，含分工表与复现索引）、
答辩 PPT `deliverables/答辩PPT_黄锴昊_2025404030210.pptx`（16 页，源文件在 `deliverables/答辩PPT/`）、
演示视频脚本 `docs/演示视频脚本.md`、答辩提纲与预设问答 `docs/答辩提纲.md`。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py --seed 20260101  # 生成 D1–D4 数据集到 data/
python ml/train.py --all                    # 跑全部基线, 结果写入 reports/
python scripts/data_report.py               # 数据说明书与标注一致性, 写入 reports/data_manifest.*
python scripts/exp_lr_search.py            # 逻辑回归网格+随机超参搜索, 写入 logs/lr_search.json 与 reports/hyperparam_lr.*
python scripts/exp_kmeans_search.py        # K-Means 网格+随机超参搜索, 写入 logs/kmeans_search.json 与 reports/hyperparam_kmeans.*
python scripts/exp_cold_start.py           # SocialMF 冷启动复现/诊断/改进对比, 写入 logs/cold_start.json 与 reports/cold_start.*
python scripts/bench_api.py                # 推荐接口缓存/批处理压测与 P95 分解, 写入 logs/perf_p95.json 与 reports/perf_p95.*
python -m unittest discover -s tests       # 63 项单元测试
python app/main.py                         # 打开 http://127.0.0.1:8000
```

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF / SocialPropagation / HybridSocialMF 与 P@K、R@K、冷启动指标
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py         基线实验入口
app/main.py         FastAPI 后端（登录会话 / 发布 / 推荐流 / 审核记录 / 已发布内容；预热打分矩阵 + 四级缓存 + /api/recommend_batch + /api/perf）
app/store.py        SQLite 持久化层（sessions / audit_records 含 evidence_span / posts）
app/static/         前端页面 index.html（四页面标签：登录 / 发布 / 推荐流 / 审核记录）
tests/              单元测试（63 项：数据/审核/推荐/超参/冷启动/性能/持久化/页面/健壮性）
scripts/gen_data.py 数据生成
scripts/exp_lr_search.py  逻辑回归网格/随机超参搜索 + 1-SE 选参（5 折 CV, 收敛曲线）
scripts/exp_kmeans_search.py K-Means 网格/随机超参搜索 + 5 次初始化稳定性（raw/l2 特征对比, 惯性曲线）
scripts/exp_cold_start.py  SocialMF 冷启动复现（符号错误 0.01）+ 20 冷用户诊断 + 社交传播/混合路由改进 + 5 种子稳健性
scripts/bench_api.py       推荐接口压测（legacy vs optimized 双服务）+ P95 分阶段分解 + 批处理对比
logs/               搜索与压测日志（lr_search.json、kmeans_search.json、cold_start.json、perf_p95.json）
reports/            实验结果（JSON + Markdown）
reports/figures/    报告插图（SVG：收敛曲线、网格热力图、冷启动对比、P95 耗时分解）
docs/实验任务书.md   任务书源文件
docs/界面与持久化说明.md  四页面/接口映射、SQLite 表结构、证据高亮实现与端到端验收记录
docs/实验记录.md     缺陷 D1–D8 逐条修正依据、全部实验数字、任务书差异对照、分工表与局限
docs/演示视频脚本.md 3–5 分钟演示视频的分镜、逐字旁白、录制清单与故障备用方案
docs/答辩提纲.md     8 分钟讲述节奏、核心数字速查、12 道预设问答与现场复现命令
docs/images/        四页面截图（ui_login / ui_feed / ui_publish_highlight / ui_audit）
deliverables/       最终交付：实验报告 PDF、答辩 PPT（含 16 页源文件、图表生成脚本、截图素材）与报告源文件
```

## 4. Web 四页面演示（Day 6）

```bash
python app/main.py                 # 打开 http://127.0.0.1:8000
CAMPUS_DB=data/demo.db python app/main.py   # 可选：使用独立 SQLite 文件，默认 data/app.db（已 gitignore）
python -m unittest discover -s tests         # 63 项测试
```

页面闭环：**① 登录**（u0050 / u0001 / u0320 快捷填入，会话 token 存 localStorage）→ **② 发布**（审核结果 + 按 `evidence_span` 在原文中 `<mark>` 高亮证据 + 展示来源/降级/尝试次数；仅 normal 写入「我的发布」）→ **③ 推荐流**（每条带推荐理由与分数，重度用户标注「已读完 · 热门兜底」）→ **④ 审核记录**（SQLite 读取，支持标签筛选，展示原文高亮证据、标签、置信度、来源与已发布/已拦截/降级徽标）。

接口：`POST /api/login`、`GET /api/me`、`POST /api/logout`、`POST /api/publish`、`GET /api/recommend`、`POST /api/recommend_batch`、`GET /api/audit`、`GET /api/posts`、`GET /api/stats`、`GET /api/perf`、`POST /api/cache/clear`。

健壮性（Day 7）：`lifespan` 生命周期（启动预热、关停释放 SQLite）取代废弃 `on_event`；请求体字段类型/长度校验（`text` 4–500 字、`user_id` 字符串、`label` 枚举）与未知用户 404；未预期异常统一 500 JSON 不泄露堆栈；SQLite `busy_timeout=5000` 支持并发写。

## 5. 缺陷修正清单（D1–D8）

| 编号 | 位置 | 问题 → 修正 | 验证 |
|---|---|---|---|
| D1 | `ml/recommend.py` SocialMF | 社交正则符号 `+=` 写反 → `-=` | P@10 0.1422→0.1950，冷启动 0.01→0.03 |
| D2 | `app/main.py` recommend | 候选过滤 `R[i,j]>0` 与注释相反 → `==0`；另加已读完用户热度兜底 | 推荐与已交互重叠 0；u0001 返回 `fallback=true` |
| D3 | `ml/llm_client.py` extract_evidence | 只取 `text[:12]`、normal 空串 → 命中触发词的最短分句 + `evidence_span`/`evidence_keyword` | 证据回溯 96/200→200/200 |
| D4 | `ml/llm_client.py` moderate/chat | 解析失败静默 normal → 校验 + 重试（attempts≤3）+ 离线降级标记 `degraded/source/degrade_reason` | 脏输出→重试成功；耗尽→规则兜底不放行 |
| D5 | `ml/llm_client.py` PROFILES | mock 回落 local 模型名 → 独立 `mock → rule-based-v1` | 默认 `mock/rule-based-v1` |
| D6 | `scripts/gen_data.py` context | `is_weekend` 实为 `hour>=18` → 改名 `is_evening` | 表头与统计校验 |
| D7 | `ml/data.py` build_text_matrix | 注释称“词袋+二元特征”而实现仅 unigram → 注释对齐实现（附 bigram 探索） | KNN k=3 0.8711→0.8826，最佳仍 0.8999 |
| D8 | `ml/llm_client.py` `_mock` | 单字“配”误伤 privacy 模板 → 去“配”、隐私判定提前 | 审核 Acc 0.825→0.920，Macro-F1 0.8091→0.9147 |

逐条提交记录、前后指标与任务书数字差异对照详见 `docs/实验记录.md`。

## 6. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。
- 原始基线保留在标签 `baseline-v0`，可用 `git diff baseline-v0 main` 查看全部修改。

## 7. 最终交付物与版本（Day 8 · v1.0）

| 交付物 | 路径 | 说明 |
|---|---|---|
| 实验报告 PDF | `deliverables/实验报告_黄锴昊_2025404030210.pdf` | 34 页；封面、摘要、目录、9 章正文、参考文献、附录 A–C；含分工表、全部图表与可复现索引 |
| 答辩 PPT | `deliverables/答辩PPT_黄锴昊_2025404030210.pptx` | 16 页学术风；源 `.slide`、`DESIGN.md`、截图与图表生成脚本 `make_charts.py` 在 `deliverables/答辩PPT/` |
| 演示视频脚本 | `docs/演示视频脚本.md` | 4 分 20 秒分镜、逐字旁白、录制清单、故障备用方案（视频由本人按脚本录屏提交） |
| 答辩提纲 | `docs/答辩提纲.md` | 8 分钟节奏、核心数字速查、12 道预设问答、现场抽查复现命令 |
| 报告源文件 | `deliverables/report/` | `report.html` + `build_report.py`（Edge 打印、目录页码回填、页脚页码与元数据）+ `make_arch.py`（架构图） |
| 版本控制 | Git 仓库 | 共 59 次提交、7 个 `feature/*` 特性分支合并回 `main`、9 个标签（`baseline-v0`、`day1`–`day7`、`v1.0`）；每个缺陷独立 commit，提交信息含原实现/依据/验证数字 |

重新生成交付物（可选）：

```bash
cd deliverables/report && python make_arch.py && python build_report.py          # 生成报告 PDF（34 页）
cd deliverables/答辩PPT && python make_charts.py                                  # 生成 PPT 图表素材
# PPT 各页 .slide 通过 slidep 逐页写入 答辩PPT.pptx；完成后复制为带姓名的交付文件名
```