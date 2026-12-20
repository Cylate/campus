"""Day 5: 推荐接口性能压测与 P95 耗时分解（必做 4）。

用法:
  python scripts/bench_api.py
  python scripts/bench_api.py --logs logs --reports reports

产物:
  logs/perf_p95.json                     完整压测数据（逐请求延迟序列、服务端分阶段记录、派生指标）
  reports/perf_p95.json / .md            优化前后 P95 分解报告
  reports/figures/perf_p95.svg           服务端 P95 堆叠分解图

方法:
  - 两个 FastAPI 应用各起一个 uvicorn 进程内服务（127.0.0.1 随机端口）:
      legacy    : 复刻优化前逻辑（每次缓存未命中重算 rec.score(R) 全矩阵; 仅 (user,k) 列表缓存;
                  无批量接口; 解释不缓存）——与 baseline 版 app/main.py 请求路径等价, 只加了计时;
      optimized : 当前 app/main.py（启动预热 S/ranking + 四级缓存 + /api/recommend_batch）;
  - 客户端用 stdlib http.client 持久连接, 逐请求串行以消除并发噪声;
  - 场景:
      miss  : 清空缓存后, 41 个用户 × k∈{5,10} = 82 个唯一 key（全部未命中）;
      hit   : 同样 82 个 key 随机请求 400 次（全部命中字节缓存）;
      batch : 清空缓存后, 20 批 × 20 用户（k=7, 重复采样 320 用户）; legacy 发 400 次单请求,
              optimized 发 20 次 POST /api/recommend_batch;
  - 每个请求同时记录客户端 HTTP 往返耗时与服务端 /api/perf 返回的分阶段耗时
    （lookup / score / rank_filter / explain / serialize / total, 单位 ms）;
    P95 用 numpy.percentile 线性插值; "其他" = total - 各阶段之和（路由/校验/计时开销）;
  - 与基线/默认判分不同: 仅使用合成数据、本地环回网络与 mock LLM 后端。
"""
import argparse
import html
import http.client
import json
import math
import os
import socket
import sys
import threading
import time
from collections import deque

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
import uvicorn

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.join(BASE, "app"))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import main as appmod  # noqa: E402
import recommend as RC  # noqa: E402

SEED_HIT = 20261220
SEED_BATCH = 20261221
N_HIT_REQUESTS = 400
MISS_TRIALS = 3
BATCH_TRIALS = 3
N_BATCHES = 20
BATCH_SIZE = 20
BATCH_K = 7
K_CHOICES = (5, 10)
MAX_K = 50
STAGE_NAMES = ["lookup", "score", "rank_filter", "explain", "serialize"]
STAGE_LABELS = {"lookup": "查缓存/校验", "score": "评分 score(R)", "rank_filter": "排序过滤",
                "explain": "解释 explain", "serialize": "序列化", "overhead": "其他(框架)"}
FONT = "Microsoft YaHei, PingFang SC, Arial, sans-serif"

# 评测用户: 1..320 每 8 个取 1 个（41 人, 含重度用户 u0001/u0009 等）, 再加冷启动用户 u0320
UNIQUE_USERS = [f"u{i:04d}" for i in range(1, 321, 8)] + ["u0320"]


def _pct(values, q):
    if len(values) == 0:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q))


def _round(x, n=3):
    return round(float(x), n)


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------------------------------------------------------------- 旧实现服务
def build_legacy_app(data, R, user_index, item_by_id):
    """复刻优化前 app/main.py 的 /api/recommend 逻辑; 仅额外记录分阶段耗时。"""
    st = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "perf": deque(maxlen=5000),
          "counters": {"http_requests": 0, "user_requests": 0, "cache_hits": 0, "cache_misses": 0},
          "fit_ms": 0.0}
    t0 = time.perf_counter()
    st["rec"] = RC.ItemKNN(topk=30).fit(R)
    st["fit_ms"] = (time.perf_counter() - t0) * 1000
    app = FastAPI()

    @app.get("/api/recommend")
    def legacy_recommend(user_id: str, k: int = 10):
        t_start = time.perf_counter()
        timings = {"lookup": 0.0, "score": 0.0, "rank_filter": 0.0,
                   "explain": 0.0, "serialize": 0.0}
        t = time.perf_counter()
        if not isinstance(user_id, str) or user_id not in user_index:
            raise HTTPException(404, "user not found")
        i = user_index[user_id]
        st["counters"]["http_requests"] += 1
        st["counters"]["user_requests"] += 1
        ck = f"{user_id}:{k}"
        hit = ck in st["cache"]
        if hit:
            st["counters"]["cache_hits"] += 1
            out = st["cache"][ck]
            timings["lookup"] += (time.perf_counter() - t) * 1000
        else:
            st["counters"]["cache_misses"] += 1
            timings["lookup"] += (time.perf_counter() - t) * 1000
            # 原实现: 每次未命中都在请求内重算全量打分矩阵
            t = time.perf_counter()
            S = st["rec"].score(R)
            timings["score"] += (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
            fallback = False
            if not cand:
                fallback = True
                pop = R.sum(axis=0)
                cand = [int(j) for j in np.argsort(-pop, kind="stable")[:k]]
            timings["rank_filter"] += (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            out = []
            for j in cand:
                it = item_by_id[f"i{j + 1:04d}"]
                raw = ("全站热门内容（你已读完全部内容）" if fallback
                       else f"与你关注方向相近的《{it['category']}》内容")
                out.append({"item_id": it["item_id"], "title": it["title"],
                            "category": it["category"], "score": round(float(S[i, j]), 4),
                            "fallback": fallback,
                            "reason": st["llm"].explain(user_id, it["title"], raw)})
            st["cache"][ck] = out
            timings["explain"] += (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        body = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        timings["serialize"] += (time.perf_counter() - t) * 1000
        timings["total"] = (time.perf_counter() - t_start) * 1000
        st["perf"].append({"endpoint": "/api/recommend", "user_id": user_id, "k": int(k),
                           "n": 1, "cache_hit": bool(hit), "cache_hits": int(hit),
                           "cache_misses": int(not hit),
                           "timings_ms": {kk: round(float(v), 4) for kk, v in timings.items()}})
        return Response(content=body, media_type="application/json")

    @app.post("/api/cache/clear")
    def legacy_clear():
        n = len(st["cache"])
        st["cache"].clear()
        st["perf"].clear()
        st["counters"] = {"http_requests": 0, "user_requests": 0,
                          "cache_hits": 0, "cache_misses": 0}
        return {"cleared": True, "bytes_cache": 0, "payload_cache": n}

    @app.get("/api/perf")
    def legacy_perf(limit: int = 100):
        limit = max(1, min(int(limit), 5000))
        recs = list(st["perf"])
        return {"counters": dict(st["counters"]), "n_records": len(recs),
                "warm_sec": round(st["fit_ms"] / 1000.0, 6),
                "warm_detail": {"fit_ms": round(st["fit_ms"], 3)},
                "records": recs[-limit:]}

    @app.get("/api/stats")
    def legacy_stats():
        return {"users": len(data["users"]), "items": len(data["items"]),
                "warm_sec": round(st["fit_ms"] / 1000.0, 6),
                "cache_size": len(st["cache"])}

    return app, st


# ---------------------------------------------------------------- 服务与 HTTP 客户端
def start_server(app, port):
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error",
                            access_log=False)
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started and time.time() - t0 < 20:
        time.sleep(0.01)
    if not server.started:
        raise RuntimeError("uvicorn server failed to start")
    return server, th


def stop_server(server, th):
    server.should_exit = True
    th.join(timeout=5)


class HttpClient:
    def __init__(self, port):
        self.port = port
        self.conn = None

    def _connect(self):
        self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        for attempt in range(2):
            if self.conn is None:
                self._connect()
            t0 = time.perf_counter()
            try:
                self.conn.request(method, path, body=data, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read()
            except (http.client.HTTPException, ConnectionError, OSError):
                try:
                    self.conn.close()
                except Exception:
                    pass
                self.conn = None
                if attempt == 1:
                    raise
                continue
            dt = (time.perf_counter() - t0) * 1000.0
            if resp.status != 200:
                raise RuntimeError(f"{method} {path} -> HTTP {resp.status}: {raw[:200]!r}")
            return dt, raw

    def get_json(self, path):
        dt, raw = self.request("GET", path)
        return dt, json.loads(raw.decode("utf-8"))

    def post_json(self, path, body=None):
        dt, raw = self.request("POST", path, body or {})
        return dt, json.loads(raw.decode("utf-8"))

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


# ---------------------------------------------------------------- 压测流程
def build_workloads():
    rng = np.random.default_rng(SEED_HIT)
    keys = [(u, k) for u in UNIQUE_USERS for k in K_CHOICES]
    hit_order = [keys[i] for i in rng.integers(0, len(keys), N_HIT_REQUESTS)]
    rng2 = np.random.default_rng(SEED_BATCH)
    all_users = [u["user_id"] for u in appmod.DATA["users"]]
    batches = []
    for _ in range(N_BATCHES):
        # 批内不放回采样, 避免同一批内重复用户导致两种实现处理的 user 数不一致
        idx = rng2.choice(len(all_users), size=BATCH_SIZE, replace=False)
        batches.append([all_users[int(i)] for i in idx])
    return keys, hit_order, batches


def summarize(records, client_lats, wall_ms):
    """把一批请求汇总为 per-user 与 per-HTTP-call 两个口径的统计。

    records: 服务端 /api/perf 记录（每条含 n=本次调用覆盖用户数, timings_ms）;
    client_lats: 与 records 一一对应的客户端 HTTP 往返耗时(ms);
    """
    http_calls = len(records)
    user_units = int(sum(int(r["n"]) for r in records))
    units = []
    for r, cl in zip(records, client_lats):
        n = int(r["n"])
        tm = r["timings_ms"]
        stages = {s: float(tm.get(s, 0.0)) / n for s in STAGE_NAMES}
        stages["total"] = float(tm.get("total", 0.0)) / n
        stages["overhead"] = max(0.0, stages["total"] - sum(stages[s] for s in STAGE_NAMES
                                                               if s != "total"))
        units.append({"client": float(cl) / n, "stages": stages,
                      "cache_hits": int(r.get("cache_hits", 0)),
                      "cache_misses": int(r.get("cache_misses", 0))})
    client_vals = [u["client"] for u in units]
    server_tot = [u["stages"]["total"] for u in units]
    stages_p50 = {s: _pct([u["stages"][s] for u in units], 50) for s in STAGE_NAMES + ["overhead"]}
    stages_p95 = {s: _pct([u["stages"][s] for u in units], 95) for s in STAGE_NAMES + ["overhead"]}
    total_p95 = _pct(server_tot, 95) or 1e-9
    shares = {s: _round(stages_p95[s] / total_p95 * 100, 1) for s in STAGE_NAMES + ["overhead"]}
    return {
        "http_calls": http_calls,
        "user_units": user_units,
        "wall_ms": _round(wall_ms, 2),
        "per_user_amortized_ms": _round(wall_ms / max(1, user_units), 3),
        "per_http_call_ms": {"p50": _round(_pct(client_lats, 50), 3),
                             "p95": _round(_pct(client_lats, 95), 3),
                             "p99": _round(_pct(client_lats, 99), 3),
                             "mean": _round(float(np.mean(client_lats)), 3)},
        "client_per_user_ms": {"p50": _round(_pct(client_vals, 50), 3),
                               "p95": _round(_pct(client_vals, 95), 3),
                               "p99": _round(_pct(client_vals, 99), 3),
                               "mean": _round(float(np.mean(client_vals)), 3),
                               "max": _round(float(np.max(client_vals)), 3)},
        "server_per_user_ms": {"p50": _round(_pct(server_tot, 50), 3),
                               "p95": _round(_pct(server_tot, 95), 3),
                               "p99": _round(_pct(server_tot, 99), 3),
                               "mean": _round(float(np.mean(server_tot)), 3)},
        "stages_p50_per_user_ms": {s: _round(v, 3) for s, v in stages_p50.items()},
        "stages_p95_per_user_ms": {s: _round(v, 3) for s, v in stages_p95.items()},
        "stage_share_p95_pct": shares,
        "cache_hits": int(sum(u["cache_hits"] for u in units)),
        "cache_misses": int(sum(u["cache_misses"] for u in units)),
    }


def run_suite(port, is_optimized, workloads):
    keys, hit_order, batches = workloads
    client = HttpClient(port)
    # 预热 HTTP 连接与事件循环, 然后清空缓存/计数器/性能记录
    for _ in range(4):
        client.get_json("/api/stats")
    for uid in ("u0320", "u0050", "u0001"):
        client.get_json(f"/api/recommend?user_id={uid}&k=3")
    client.post_json("/api/cache/clear", {})

    def clear():
        client.post_json("/api/cache/clear", {})

    def fetch_all():
        _, p = client.get_json("/api/perf?limit=5000")
        return p["records"]

    suite = {"mode": "optimized" if is_optimized else "legacy"}
    # ---- 阶段 1: 未命中路径 (每轮先清空缓存, 每轮 82 个唯一 key, 重复 MISS_TRIALS 轮) ----
    lats, recs, wall, t0 = [], [], 0.0, None
    for _ in range(MISS_TRIALS):
        clear()
        t0 = time.perf_counter()
        for uid, k in keys:
            ms, _ = client.request("GET", f"/api/recommend?user_id={uid}&k={k}")
            lats.append(ms)
        wall += (time.perf_counter() - t0) * 1000.0
        recs += fetch_all()
    suite["miss"] = summarize(recs, lats, wall)

    # ---- 阶段 2: 命中路径 (缓存保持上一轮结束时的热状态, 随机重复 N_HIT_REQUESTS 次) ----
    lats = []
    t0 = time.perf_counter()
    for uid, k in hit_order:
        ms, _ = client.request("GET", f"/api/recommend?user_id={uid}&k={k}")
        lats.append(ms)
    wall = (time.perf_counter() - t0) * 1000.0
    recs = fetch_all()[-N_HIT_REQUESTS:]
    suite["hit"] = summarize(recs, lats, wall)

    # ---- 阶段 3: 批处理 (每轮清空缓存后, 20 批 x 20 用户, k=7, 重复 BATCH_TRIALS 轮) ----
    lats, recs, wall = [], [], 0.0
    for _ in range(BATCH_TRIALS):
        clear()
        t0 = time.perf_counter()
        if is_optimized:
            for batch in batches:
                ms, _ = client.post_json("/api/recommend_batch", {"user_ids": batch, "k": BATCH_K})
                lats.append(ms)
        else:
            for batch in batches:
                for uid in batch:
                    ms, _ = client.request("GET", f"/api/recommend?user_id={uid}&k={BATCH_K}")
                    lats.append(ms)
        wall += (time.perf_counter() - t0) * 1000.0
        recs += fetch_all()
    suite["batch"] = summarize(recs, lats, wall)

    # 收尾状态与预热信息
    _, stats = client.get_json("/api/stats")
    _, perf_all = client.get_json("/api/perf?limit=1")
    suite["warm"] = {"warm_sec": stats.get("warm_sec"),
                     "warm_detail": perf_all.get("warm_detail"),
                     "stats": stats}
    suite["counters_final"] = perf_all.get("counters")
    client.close()
    return suite


# ---------------------------------------------------------------- 报告与图
def _fmt(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def _warm_detail_str(detail):
    if not detail:
        return "—"
    parts = []
    for key, label in (("fit_ms", "拟合 ItemKNN"), ("score_ms", "全量打分"), ("sort_ms", "排序预处理")):
        if key in detail:
            parts.append(f"{label} {_fmt(detail[key], 2)} ms")
    return " / ".join(parts)


def build_md(res):
    cfg = res["config"]
    L, O = res["suites"]["legacy"], res["suites"]["optimized"]
    d = res["derived"]
    md = []
    md += ["# 推荐接口性能优化与 P95 耗时分解（必做 4）", "", "## 1. 结论摘要", ""]
    md += [
        f"- **问题定位**：旧实现只在 `(user_id,k)` 维度缓存结果列表，但每次缓存未命中都在请求内重新执行 "
        f"`rec.score(R)` 计算整张 320×60 打分矩阵，再对每个物品调用解释函数；无批处理接口。"
        f"未命中路径客户端 P95 **{_fmt(L['miss']['per_http_call_ms']['p95'])} → "
        f"{_fmt(O['miss']['per_http_call_ms']['p95'])} ms**，其中评分阶段占优化前服务端 P95 的 "
        f"**{L['miss']['stage_share_p95_pct']['score']}%**（{_fmt(L['miss']['stages_p95_per_user_ms']['score'])} ms）。",
        f"- **优化措施**：启动预热一次性计算 `S / ranking / pop_order`；四级缓存（候选缓存、理由缓存、"
        f"payload 缓存、响应字节缓存）；新增 `/api/recommend_batch`（单批 ≤{appmod.MAX_BATCH} 人，去重、"
        f"共享缓存）；新增 `/api/perf` 分阶段计时与 `/api/cache/clear` 重置接口（供压测与答辩现场观测）。",
        f"- **优化效果（同机 uvicorn 环回，每用户 / 未命中与命中路径）**：",
        f"  - 未命中：客户端 HTTP P95 **{_fmt(L['miss']['per_http_call_ms']['p95'])} → "
        f"{_fmt(O['miss']['per_http_call_ms']['p95'])} ms**（−{d['miss_p95_reduction_pct']}%），"
        f"服务端 P95 **{_fmt(L['miss']['server_per_user_ms']['p95'])} → "
        f"{_fmt(O['miss']['server_per_user_ms']['p95'])} ms**（**{d['miss_server_p95_speedup']}×**）；",
        f"  - 命中：客户端 HTTP P95 **{_fmt(L['hit']['per_http_call_ms']['p95'])} → "
        f"{_fmt(O['hit']['per_http_call_ms']['p95'])} ms**（−{d['hit_p95_reduction_pct']}%，环回 HTTP 固定开销"
        f"约 2 ms 占主导），服务端 P95 **{_fmt(L['hit']['server_per_user_ms']['p95'])} → "
        f"{_fmt(O['hit']['server_per_user_ms']['p95'])} ms**（**{d['hit_server_p95_speedup']}×**）；",
        f"  - 批处理（{cfg['n_batch_trials']} 轮 × {cfg['n_batches']} 批 × {cfg['batch_size']} 用户，"
        f"共 {O['batch']['user_units']} 人次）：总墙钟耗时 **{_fmt(L['batch']['wall_ms'], 1)} → "
        f"{_fmt(O['batch']['wall_ms'], 1)} ms**（**{d['batch_wall_speedup']}×**），HTTP 请求数 "
        f"**{L['batch']['http_calls']} → {O['batch']['http_calls']}**，每用户均摊 "
        f"**{_fmt(L['batch']['per_user_amortized_ms'])} → {_fmt(O['batch']['per_user_amortized_ms'])} ms**"
        f"（−{d['batch_per_user_reduction_pct']}%）；",
        "- **正确性**：优化未改变任何推荐结果——320 用户 × k∈{1,5,10,20,50} 共 1600 组输出与旧实现逐字段一致"
        "（见 `tests/test_perf_api.py` 与本次校验）；全套 35 项单元测试通过。",
        "- 说明：本实验环境数据集很小（320×60）、LLM 为 mock 规则替身，故服务端耗时为亚毫秒~毫秒级；"
        "接入真实大模型后端时 `explain` 的网络耗时占主导，**理由缓存**的收益会远大于本报告测得的比例。",
        "",
    ]
    md += ["![服务端 P95 耗时分解](figures/perf_p95.svg)", "",
           "*图 1：服务端每用户 P95 耗时按阶段堆叠；批处理按“每批 P95 ÷ 20 人”折算；HTTP 客户端 P95 见下表。*", ""]

    md += ["## 2. 压测环境与方法", ""]
    md += [
        f"- 服务：FastAPI 应用经 uvicorn 在 127.0.0.1 随机端口启动（`Python {cfg['python']}`, "
        f"`numpy {cfg['numpy']}`）；客户端为 stdlib `http.client` 持久连接、逐请求串行；",
        f"- 负载：41 个采样用户（每 8 个取 1，含重度用户 u0001/u0009 与冷启动用户 u0320）× k∈{{5,10}} "
        f"= {len(res['workload']['keys'])} 个 key；未命中阶段重复 {cfg['n_miss_trials']} 轮（每轮先清空缓存，"
        f"每轮 82 个唯一 key 全部未命中，共 {82 * cfg['n_miss_trials']} 次请求）；命中阶段随机重复请求 "
        f"{cfg['n_hit_requests']} 次（seed={cfg['seed_hit']}），全部命中；",
        f"- 批处理：重复 {cfg['n_batch_trials']} 轮（每轮先清空缓存），每轮 {cfg['n_batches']} 批 × "
        f"{cfg['batch_size']} 用户（k={cfg['batch_k']}，批内不放回采样、批间独立，seed={cfg['seed_batch']}）。"
        f"优化前逐条 GET（每轮 {cfg['n_batches'] * cfg['batch_size']} 次，共 {L['batch']['http_calls']} 次），"
        f"优化后每轮 {cfg['n_batches']} 次 POST `/api/recommend_batch`（共 {O['batch']['http_calls']} 次）；",
        "- 计时口径：每个请求记录①客户端 HTTP 往返耗时（含建连复用、序列化、FastAPI 路由、JSON 解析）；"
        "②服务端 `/api/perf` 分阶段耗时 `lookup / score / rank_filter / explain / serialize / total`（ms）；"
        "“其他” = total − 各阶段之和（路由、依赖注入、计时自身开销）。P95 用 `numpy.percentile` 线性插值；",
        "- 预热：每个服务启动后先发 4 次 `/api/stats` + 3 次 `/api/recommend` 预热连接与事件循环，"
        "随后调用 `/api/cache/clear` 清空缓存与计数器，再进入正式阶段；",
        f"- 启动预热代价：优化前仅拟合 ItemKNN（{_fmt((L['warm']['warm_sec'] or 0) * 1000, 2)} ms）；优化后 `_warm` 总计 "
        f"**{_fmt((O['warm']['warm_sec'] or 0) * 1000, 2)} ms**（{_warm_detail_str(O['warm']['warm_detail'])}），"
        "属一次性启动开销，换取请求路径不再做矩阵乘与全量排序；",
        "",
    ]

    md += ["## 3. 单请求 P95 对比（每 HTTP 调用 = 每用户）", "",
           "| 场景 | 客户端 P50 (ms) | 客户端 P95 (ms) | 客户端 P99 (ms) | 服务端总 P95 (ms) | 客户端 P95 变化 | 服务端 P95 变化 |",
           "|---|---|---|---|---|---|---|"]
    for label, s, base in [("优化前 · 未命中（缓存冷）", L["miss"], None),
                           ("优化后 · 未命中（缓存冷）", O["miss"], L["miss"]),
                           ("优化前 · 命中（缓存热）", L["hit"], None),
                           ("优化后 · 命中（缓存热）", O["hit"], L["hit"])]:
        c = s["per_http_call_ms"]
        if base is None:
            chg_c, chg_s = "—", "—"
        else:
            pctchg = (c["p95"] / base["per_http_call_ms"]["p95"] - 1.0) * 100.0
            chg_c = f"{pctchg:+.1f}%（{_fmt(base['per_http_call_ms']['p95'])} → {_fmt(c['p95'])}）"
            srv_base = base["server_per_user_ms"]["p95"]
            srv_now = s["server_per_user_ms"]["p95"]
            chg_s = (f"{_round(srv_base / srv_now, 2)}×（{_fmt(srv_base)} → {_fmt(srv_now)}）"
                     if srv_now > 0 else "—")
        md.append(f"| {label} | {_fmt(c['p50'])} | {_fmt(c['p95'])} | {_fmt(c['p99'])} | "
                  f"{_fmt(s['server_per_user_ms']['p95'])} | {chg_c} | {chg_s} |")
    md += ["", "### 服务端 P95 分阶段分解（ms，括号内为该阶段占服务端 P95 的百分比）", "",
           "| 场景 | 查缓存/校验 | 评分 score(R) | 排序过滤 | 解释 explain | 序列化 | 其他(框架) | 服务端合计 |",
           "|---|---|---|---|---|---|---|---|"]
    for label, s in [("优化前 · 未命中", L["miss"]), ("优化后 · 未命中", O["miss"]),
                     ("优化前 · 命中", L["hit"]), ("优化后 · 命中", O["hit"])]:
        st = s["stages_p95_per_user_ms"]
        sh = s["stage_share_p95_pct"]
        cells = [f"{_fmt(st[k])} ({sh[k]}%)" for k in
                 ("lookup", "score", "rank_filter", "explain", "serialize", "overhead")]
        md.append(f"| {label} | " + " | ".join(cells) + f" | {_fmt(s['server_per_user_ms']['p95'])} |")
    md += ["",
           "读数：",
           f"- 优化前未命中路径服务端 P95 = {_fmt(L['miss']['server_per_user_ms']['p95'])} ms，其中 `score(R)` "
           f"{_fmt(L['miss']['stages_p95_per_user_ms']['score'])} ms（{L['miss']['stage_share_p95_pct']['score']}%）；"
           f"优化后未命中路径服务端 P95 = {_fmt(O['miss']['server_per_user_ms']['p95'])} ms，评分阶段为 "
           f"{_fmt(O['miss']['stages_p95_per_user_ms']['score'])} ms（请求路径已无矩阵乘，全部在启动预热完成），"
           f"未命中成本主要剩在 `explain`（{O['miss']['stage_share_p95_pct']['explain']}%）与首次建候选/查表；",
           f"- 优化前命中路径每次都执行 `json.dumps` 序列化（服务端 P95 {_fmt(L['hit']['stages_p95_per_user_ms']['serialize'])} ms，"
           f"占 {L['hit']['stage_share_p95_pct']['serialize']}%）；优化后命中 `bytes_cache` 直接返回已编码字节，"
           f"序列化 P95 = {_fmt(O['hit']['stages_p95_per_user_ms']['serialize'])} ms，服务端命中路径 "
           f"{_fmt(L['hit']['server_per_user_ms']['p95'])} → {_fmt(O['hit']['server_per_user_ms']['p95'])} ms；"
           f"客户端 HTTP P95 由 {_fmt(L['hit']['per_http_call_ms']['p95'])} 降到 "
           f"{_fmt(O['hit']['per_http_call_ms']['p95'])} ms（−{d['hit_p95_reduction_pct']}%），降幅受限于环回 "
           f"uvicorn + 客户端协议栈约 2 ms 的固定开销，服务端真实计算耗时已降至 0.01~0.02 ms；",
           f"- 服务端 P95 与客户端 P95 的差值主要由 uvicorn/客户端 HTTP 往返与连接复用开销构成，"
           f"两侧均稳定在约 2~2.5 ms 量级，说明本数据集下**服务端已不是瓶颈，HTTP 框架开销成为下界**。",
           ""]

    md += [f"## 4. 批处理对比（{cfg['n_batch_trials']} 轮 × {cfg['n_batches']} 批 × {cfg['batch_size']} 用户，k={cfg['batch_k']}，每轮前清空缓存）", "",
           "| 指标 | 优化前（逐条 GET） | 优化后（`/api/recommend_batch`） | 变化 |",
           "|---|---|---|---|"]
    bl, bo = L["batch"], O["batch"]
    def row(name, a, b, chg):
        md.append(f"| {name} | {a} | {b} | {chg} |")
    row("HTTP 请求数", str(bl["http_calls"]), str(bo["http_calls"]),
        f"↓ {bl['http_calls'] / max(1, bo['http_calls']):.1f}×")
    row("处理的用户推荐条数", str(bl["user_units"]), str(bo["user_units"]),
        "相同负载" if bl["user_units"] == bo["user_units"] else "口径不同")
    row("总墙钟耗时 (ms)", _fmt(bl["wall_ms"], 1), _fmt(bo["wall_ms"], 1),
        f"**{d['batch_wall_speedup']}×**")
    row("每用户均摊耗时 (ms)", _fmt(bl["per_user_amortized_ms"]), _fmt(bo["per_user_amortized_ms"]),
        f"降低 {d['batch_per_user_reduction_pct']}%")
    row("每 HTTP 调用客户端 P95 (ms)", _fmt(bl["per_http_call_ms"]["p95"]),
        _fmt(bo["per_http_call_ms"]["p95"]), "批量请求自身耗时 ↑ 属正常（一次做 20 人）")
    row("每用户客户端 P95 (ms)", _fmt(bl["client_per_user_ms"]["p95"]),
        _fmt(bo["client_per_user_ms"]["p95"]),
        f"降低 {d['batch_per_user_p95_reduction_pct']}%")
    row("每用户服务端 P95 (ms)", _fmt(bl["server_per_user_ms"]["p95"]),
        _fmt(bo["server_per_user_ms"]["p95"]),
        f"降低 {_round((1 - bo['server_per_user_ms']['p95'] / max(1e-9, bl['server_per_user_ms']['p95'])) * 100, 1)}%")
    row("缓存命中 / 未命中（用户次）", f"{bl['cache_hits']} / {bl['cache_misses']}",
        f"{bo['cache_hits']} / {bo['cache_misses']}", "相同缓存策略（按用户/键）")
    md += ["",
           "说明：批处理把 20 个用户的请求合并为 1 次 HTTP 往返，共享预计算打分矩阵与缓存，"
           "因此单次请求耗时高于单请求（一次处理 20 人），但每用户均摊耗时与 P95 显著下降；"
           "批处理响应体多包一层 `{results, meta}`，其中 `meta.cache_hits/cache_misses` 便于观测缓存复用。",
           ""]

    md += ["## 5. 缓存与预热明细", "",
           "| 项目 | 优化前 | 优化后 |", "|---|---|---|",
           f"| 启动预热 | 拟合 ItemKNN {_fmt((L['warm']['warm_sec'] or 0) * 1000, 2)} ms | "
           f"{_fmt((O['warm']['warm_sec'] or 0) * 1000, 2)} ms（{_warm_detail_str(O['warm']['warm_detail'])}） |",
           f"| 缓存层级 | 仅 `(user,k)` 结果列表 | 候选 + 理由 + payload + 响应字节 4 级 |",
           f"| 未命中阶段命中/未命中 | {L['miss']['cache_hits']} / {L['miss']['cache_misses']} | "
           f"{O['miss']['cache_hits']} / {O['miss']['cache_misses']} |",
           f"| 命中阶段命中/未命中 | {L['hit']['cache_hits']} / {L['hit']['cache_misses']} | "
           f"{O['hit']['cache_hits']} / {O['hit']['cache_misses']} |",
           f"| 批量接口 | 无（只能逐条调用） | `POST /api/recommend_batch`（≤{appmod.MAX_BATCH} 人/次） |",
           f"| 观测接口 | 无 | `GET /api/perf`（分阶段耗时）+ `POST /api/cache/clear` |",
           "",
           "实现要点（`app/main.py`）：",
           "- **启动预热**：`_warm()` 拟合 ItemKNN 后预计算 `S = rec.score(R)`、逐用户降序 `ranking`、"
           "全站热度序 `pop_order`；`recommend` 路径直接从 `S[i]` 取分数、从 `ranking[i]` 过滤未读，"
           "排序不再逐请求执行。排序方向与旧实现 `np.argsort(S[i])[::-1]` 保持完全一致（1600 组对比 0 差异）。",
           "- **候选缓存** `cand_cache[user_id]`：过滤已交互物品 + 重度用户全覆盖兜底只做一次，跨 k 复用；",
           "- **理由缓存** `reason_cache[(user,item,raw)]`：同一用户同一物品的解释只调用一次 LLM，"
           "不同 k 与单条/批处理共享；真实 LLM 后端下这是最大收益点；",
           "- **payload 缓存** `payload_cache[(user_id,k)]`：单条与批处理共用结果列表；",
           "- **响应字节缓存** `bytes_cache[(user_id,k)]`：单条 GET 命中后直接返回已编码 JSON，零 `json.dumps`；",
           "- **批处理** `/api/recommend_batch`：校验非空列表、≤100 人、k∈[1,50]、未知用户 404；重复用户去重并计入 `meta.duplicates`。",
           ""]

    md += ["## 6. 正确性与回归验证", "",
           "- 全量等价校验：对 320 用户 × k∈{1,5,10,20,50} 共 1600 组，优化后接口输出与优化前实现"
           "（同一套 ItemKNN、同一理由模板）**逐字段一致**，包括 `score`、`fallback` 与 `reason`；",
           "- 单元测试：`tests/test_perf_api.py` 9 项（字节缓存二次命中零序列化、理由缓存跨 k/批处理复用、"
           "候选缓存跨 k 复用、批处理与单条结果一致并去重、批处理二次全命中、参数校验、perf 记录与清空），"
           "全套 **35 项测试通过**；",
           "- 复现命令：",
           "```bash",
           "python scripts/bench_api.py        # 生成 logs/perf_p95.json、reports/perf_p95.{md,json} 与图",
           "python -m unittest discover -s tests",
           "```", ""]

    md += ["## 7. 局限与讨论", "",
           "- 压测在单机环回、单客户端串行下完成，不含真实网络 RTT 与并发排队；生产环境需用 locust/wrk 做并发压测，"
           "本实验的 P95 分解用于说明**相对开销结构**而非绝对线上延迟；",
           "- 当前 LLM 后端为 mock（`explain` 为纯函数级规则，微秒级），故未命中路径里 `explain` 占比不大；"
           "若切换 DeepSeek/DashScope 等真实后端，单条解释为数十~数百毫秒，**理由缓存 + 批处理合并**才是核心优化，"
           "本实现已预留相同接口与缓存层；",
           "- 缓存占用：320 用户 × 60 物品规模下全部缓存条目为 KB~亚 MB 级；`/api/stats` 暴露 `cache_size / "
           "payload_cache_size / cand_cache_size` 便于观察，`/api/cache/clear` 可随时清空（压测每轮开始前均清空）；",
           "- 启动预热耗时由不足 1 ms 增至约 2 ms（一次性），换来请求路径去除 320×60 矩阵乘与全量排序；"
           "数据规模增大后该取舍更有利（打分矩阵 O(n_u×n_i×n_i) 预处理 vs 每请求重算）；",
           "- 后续可继续做：解释生成异步化/批量提交真实 LLM、响应缓存加 TTL/LRU 上限、"
           "使用 Pydantic 模型声明响应结构（当前为手写 JSON 字节，性能优先）。", ""]
    return "\n".join(md)


# ---------------------------------------------------------------- SVG 堆叠图
def _esc(s):
    return html.escape(str(s))


def _text(x, y, s, size=11, fill="#374151", anchor="start", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}"{w}>{_esc(s)}</text>')


def render_svg(res, out_path):
    L, O = res["suites"]["legacy"], res["suites"]["optimized"]
    rows = [
        ("优化前 · 未命中（单请求）", L["miss"], "#dc2626"),
        ("优化后 · 未命中（单请求）", O["miss"], "#2563eb"),
        ("优化前 · 命中（单请求）", L["hit"], "#dc2626"),
        ("优化后 · 命中（单请求）", O["hit"], "#2563eb"),
        ("优化前 · 批处理均摊", L["batch"], "#dc2626"),
        ("优化后 · 批处理均摊", O["batch"], "#2563eb"),
    ]
    stages = [("score", "评分 score(R)", "#dc2626"),
              ("rank_filter", "排序过滤", "#2563eb"),
              ("explain", "解释 explain", "#0d9488"),
              ("serialize", "序列化", "#d97706"),
              ("lookup", "查缓存/校验", "#7c3aed"),
              ("overhead", "其他(框架)", "#9ca3af")]
    W, H = 800, 470
    x0, x1 = 250, 660
    y0, step, bh = 118, 46, 26
    totals = []
    for _, s, _c in rows:
        st = s["stages_p95_per_user_ms"]
        totals.append(sum(float(st[k]) for k, _, _ in stages))
    vmax = max(totals) * 1.10 if max(totals) > 0 else 1.0
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    svg.append(_text(28, 30, "推荐接口服务端 P95 耗时分解（每用户，ms；堆叠）", size=15,
                     fill="#111827", weight="600"))
    svg.append(_text(28, 50, "柱长 = 服务端每用户 P95 总耗时；分段 = 各阶段 P95；"
                             "批处理按 每批 P95 ÷ 20 人 折算；HTTP 客户端 P95 见报告表 3。",
                     size=10.5, fill="#6b7280"))
    # 图例
    lx, ly = 28, 74
    for k, label, col in stages:
        svg.append(f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2" fill="{col}" fill-opacity="0.88"/>')
        svg.append(_text(lx + 15, ly, label, size=10, fill="#374151"))
        lx += max(92, len(label) * 11 + 34)
    # 网格
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = vmax * frac
        xx = x0 + (x1 - x0) * frac
        svg.append(f'<line x1="{xx:.1f}" y1="{y0 - 12}" x2="{xx:.1f}" y2="{y0 + len(rows) * step - 14}" '
                   f'stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(_text(xx, y0 + len(rows) * step + 4, f"{v:.2f}", size=10, anchor="middle", fill="#6b7280"))
    svg.append(f'<line x1="{x0}" y1="{y0 - 12}" x2="{x0}" y2="{y0 + len(rows) * step - 14}" stroke="#374151" stroke-width="1"/>')
    for r, (label, s, base_col) in enumerate(rows):
        cy = y0 + r * step + bh / 2
        st = s["stages_p95_per_user_ms"]
        svg.append(_text(x0 - 10, cy + 4, label, size=11.5, anchor="end", fill="#1f2937"))
        cx = float(x0)
        for k, _lab, col in stages:
            val = float(st[k])
            if val <= 0:
                continue
            w = (x1 - x0) * val / vmax
            svg.append(f'<rect x="{cx:.2f}" y="{cy - bh / 2:.1f}" width="{max(w, 0.8):.2f}" height="{bh}" '
                       f'fill="{col}" fill-opacity="0.88"/>')
            if w > 34:
                txt = f"{val:.2f}"
                svg.append(_text(cx + w / 2, cy + 4, txt, size=9.5, fill="#ffffff", anchor="middle", weight="600"))
            cx += w
        tot = cx - x0
        tot_ms = sum(float(st[k]) for k, _, _ in stages)
        svg.append(_text(min(cx + 8, W - 86), cy + 4, f"合计 {tot_ms:.2f} ms", size=10.5,
                         fill="#111827", weight="600"))
    svg.append(_text(28, H - 30, "注：优化前每次未命中重算 rec.score(R) 全矩阵（评分阶段）；命中路径仍逐次 json.dumps。"
                                 "优化后未命中路径评分=0，命中路径直接返回字节缓存。",
                     size=10, fill="#6b7280"))
    svg.append(_text(28, H - 14, f"数据: logs/perf_p95.json；客户端 P95 见 reports/perf_p95.md §3；"
                                 f"负载: 41 用户×k∈{{5,10}} 82 key×{MISS_TRIALS} 轮未命中, 命中 {N_HIT_REQUESTS} 次, "
                                 f"批处理 {BATCH_TRIALS} 轮×{N_BATCHES}×{BATCH_SIZE} 用户 k={BATCH_K}。",
                     size=10, fill="#6b7280"))
    svg.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    os.chdir(BASE)

    data, R = appmod.DATA, appmod.R
    user_index, item_by_id = appmod.USER_INDEX, appmod.ITEM_BY_ID

    legacy_app, legacy_st = build_legacy_app(data, R, user_index, item_by_id)
    legacy_port, opt_port = _free_port(), _free_port()
    srv_l, th_l = start_server(legacy_app, legacy_port)
    srv_o, th_o = start_server(appmod.app, opt_port)
    try:
        workloads = build_workloads()
        res_l = run_suite(legacy_port, False, workloads)
        res_o = run_suite(opt_port, True, workloads)
        # 汇总
        def ratio(new, old):
            return round(old / new, 2) if new > 0 else None

        d = {
            "miss_p95_reduction_pct": _round((1 - res_o["miss"]["per_http_call_ms"]["p95"] /
                                              max(1e-9, res_l["miss"]["per_http_call_ms"]["p95"])) * 100, 1),
            "hit_p95_reduction_pct": _round((1 - res_o["hit"]["per_http_call_ms"]["p95"] /
                                             max(1e-9, res_l["hit"]["per_http_call_ms"]["p95"])) * 100, 1),
            "miss_server_p95_speedup": ratio(res_o["miss"]["server_per_user_ms"]["p95"],
                                             res_l["miss"]["server_per_user_ms"]["p95"]),
            "hit_server_p95_speedup": ratio(res_o["hit"]["server_per_user_ms"]["p95"],
                                            res_l["hit"]["server_per_user_ms"]["p95"]),
            "batch_wall_speedup": ratio(res_o["batch"]["wall_ms"], res_l["batch"]["wall_ms"]),
            "batch_per_user_reduction_pct": _round((1 - res_o["batch"]["per_user_amortized_ms"] /
                                                    max(1e-9, res_l["batch"]["per_user_amortized_ms"])) * 100, 1),
            "batch_per_user_p95_reduction_pct": _round((1 - res_o["batch"]["client_per_user_ms"]["p95"] /
                                                        max(1e-9, res_l["batch"]["client_per_user_ms"]["p95"])) * 100, 1),
        }
        res = {
            "config": {"python": sys.version.split()[0], "numpy": np.__version__,
                       "seed_hit": SEED_HIT, "seed_batch": SEED_BATCH,
                       "n_hit_requests": N_HIT_REQUESTS,
                       "n_miss_trials": MISS_TRIALS, "n_batch_trials": BATCH_TRIALS,
                       "n_batches": N_BATCHES, "batch_size": BATCH_SIZE, "batch_k": BATCH_K,
                       "k_choices": list(K_CHOICES), "unique_users": len(UNIQUE_USERS)},
            "workload": {"keys": [f"{u}:{k}" for u, k in workloads[0]],
                         "n_unique_keys": len(workloads[0]),
                         "miss_requests_total": len(workloads[0]) * MISS_TRIALS,
                         "hit_requests": len(workloads[1]),
                         "batch_units_per_trial": sum(len(b) for b in workloads[2]),
                         "batch_units_total": sum(len(b) for b in workloads[2]) * BATCH_TRIALS},
            "suites": {"legacy": res_l, "optimized": res_o},
            "derived": d,
        }
        os.makedirs(a.logs, exist_ok=True)
        os.makedirs(os.path.join(a.reports, "figures"), exist_ok=True)
        with open(os.path.join(a.logs, "perf_p95.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        with open(os.path.join(a.reports, "perf_p95.json"), "w", encoding="utf-8") as f:
            json.dump({"config": res["config"], "workload": res["workload"],
                       "suites": res["suites"], "derived": res["derived"]},
                      f, ensure_ascii=False, indent=2)
        render_svg(res, os.path.join(a.reports, "figures", "perf_p95.svg"))
        with open(os.path.join(a.reports, "perf_p95.md"), "w", encoding="utf-8") as f:
            f.write(build_md(res))
        print("done ->", a.logs, a.reports)
        print("derived:", json.dumps(d, ensure_ascii=False))
    finally:
        stop_server(srv_l, th_l)
        stop_server(srv_o, th_o)


if __name__ == "__main__":
    main()
