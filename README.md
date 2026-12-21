# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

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
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all                   # 跑全部基线, 结果写入 reports/
python scripts/exp_lr_search.py            # 逻辑回归网格+随机超参搜索, 写入 logs/lr_search.json 与 reports/hyperparam_lr.*
python scripts/exp_kmeans_search.py        # K-Means 网格+随机超参搜索, 写入 logs/kmeans_search.json 与 reports/hyperparam_kmeans.*
python scripts/exp_cold_start.py           # SocialMF 冷启动复现/诊断/改进对比, 写入 logs/cold_start.json 与 reports/cold_start.*
python scripts/bench_api.py                # 推荐接口缓存/批处理压测与 P95 分解, 写入 logs/perf_p95.json 与 reports/perf_p95.*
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
tests/              单元测试（54 项：数据/审核/推荐/超参/冷启动/性能/持久化/页面）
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
docs/images/        四页面截图（ui_login / ui_feed / ui_publish_highlight / ui_audit）
```

## 4. Web 四页面演示（Day 6）

```bash
python app/main.py                 # 打开 http://127.0.0.1:8000
CAMPUS_DB=data/demo.db python app/main.py   # 可选：使用独立 SQLite 文件，默认 data/app.db（已 gitignore）
python -m unittest discover -s tests         # 54 项测试
```

页面闭环：**① 登录**（u0050 / u0001 / u0320 快捷填入，会话 token 存 localStorage）→ **② 发布**（审核结果 + 按 `evidence_span` 在原文中 `<mark>` 高亮证据 + 展示来源/降级/尝试次数；仅 normal 写入「我的发布」）→ **③ 推荐流**（每条带推荐理由与分数，重度用户标注「已读完 · 热门兜底」）→ **④ 审核记录**（SQLite 读取，支持标签筛选，展示原文高亮证据、标签、置信度、来源与已发布/已拦截/降级徽标）。

接口：`POST /api/login`、`GET /api/me`、`POST /api/logout`、`POST /api/publish`、`GET /api/recommend`、`POST /api/recommend_batch`、`GET /api/audit`、`GET /api/posts`、`GET /api/stats`、`GET /api/perf`、`POST /api/cache/clear`。

## 5. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。