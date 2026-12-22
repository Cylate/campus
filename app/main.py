"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈

性能设计（Day 5）:
- 启动预热: 除拟合 ItemKNN 外, 预计算全量打分矩阵 S、每用户降序排序 ranking、全站热度序
  pop_order, 请求路径不再重复做 320x60 矩阵乘与全量排序;
- 四级缓存:
    cand_cache[user_id]          -> 未读候选(最多 MAX_K 个) + fallback 标记
    reason_cache[(user,item,raw)]-> 推荐理由(真实 LLM 后端下解释调用最贵)
    payload_cache[(user_id, k)]  -> 推荐结果列表(单请求与批处理共用)
    bytes_cache[(user_id, k)]    -> 单请求响应字节(命中时零序列化)
- 批处理: POST /api/recommend_batch 一次处理 <=MAX_BATCH 个用户, 复用 payload_cache;
- 可观测: GET /api/perf 返回每个请求的分阶段耗时(评分/排序过滤/解释/序列化/其他)与计数器;
          POST /api/cache/clear 清空缓存与性能记录(压测前后重置用)。

持久化与四页面闭环（Day 6，app/store.py）:
- SQLite 落库: 登录会话 sessions、审核记录 audit_records、已发布内容 posts;
  审核记录保留 evidence/evidence_span/evidence_keyword/source/degraded, 界面按 span 高亮原文;
- 接口: POST /api/login → token; GET /api/me; POST /api/logout;
  POST /api/publish 审核后落库(违规拦截、正常入库 posts);
  GET /api/audit 读库(倒序, 可按 label 筛选); GET /api/posts 已发布内容(可按 user 筛选)。
"""
import json
import logging
import os
import sys
import time
from collections import deque
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402
import store  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

USER_INDEX = {u["user_id"]: i for i, u in enumerate(DATA["users"])}
ITEM_BY_ID = {it["item_id"]: it for it in DATA["items"]}

# SQLite 持久化（默认 data/app.db, 可用环境变量 CAMPUS_DB 指定）
STORE = store.Store(os.getenv("CAMPUS_DB") or os.path.join(BASE, "data", "app.db"))

MAX_K = 50          # 单次返回上限(候选缓存按此截断)
MAX_BATCH = 100     # 单次批处理用户上限
MAX_TEXT = 500      # 发布正文长度上限(与前端 textarea maxlength 一致)
PERF_MAX = 5000     # 性能记录环形缓冲长度

ENGINE = {
    "rec": None, "llm": llm_client.LLMClient(),
    "S": None, "ranking": None, "pop_order": None,
    "cand_cache": {}, "reason_cache": {}, "payload_cache": {}, "bytes_cache": {},
    "perf": deque(maxlen=PERF_MAX),
    "counters": {},
    "warm_sec": None, "warm_detail": None,
}


def _zero_counters():
    return {"http_requests": 0, "user_requests": 0, "cache_hits": 0, "cache_misses": 0,
            "batch_requests": 0}


ENGINE["counters"] = _zero_counters()


def _ms(t0):
    return (time.perf_counter() - t0) * 1000.0


def _json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _warm():
    """启动预热: 拟合推荐模型 + 预计算打分矩阵/排序(只做一次, 不进入请求路径)。"""
    t0 = time.perf_counter()
    rec = RC.ItemKNN(topk=30).fit(R)
    t1 = time.perf_counter()
    S = rec.score(R)
    t2 = time.perf_counter()
    # 与旧实现 np.argsort(S[i])[::-1] 完全一致的排序(先升序再反转)
    ranking = np.argsort(S, axis=1)[:, ::-1]
    pop_order = np.argsort(-R.sum(axis=0), kind="stable")
    t3 = time.perf_counter()
    ENGINE["rec"] = rec
    ENGINE["S"] = S
    ENGINE["ranking"] = ranking
    ENGINE["pop_order"] = pop_order
    ENGINE["warm_sec"] = round(t3 - t0, 4)
    ENGINE["warm_detail"] = {"fit_ms": round((t1 - t0) * 1000, 3),
                             "score_ms": round((t2 - t1) * 1000, 3),
                             "sort_ms": round((t3 - t2) * 1000, 3)}


def _ensure_warm():
    if ENGINE["rec"] is None or ENGINE["S"] is None:
        _warm()


@asynccontextmanager
async def lifespan(app_instance):
    """应用生命周期（替代已废弃的 on_event 钩子）:
    - 启动: 预热打分矩阵与排序, 使首个请求不承担全量计算;
    - 关闭: 释放 SQLite 连接, 避免文件句柄泄漏。
    """
    _warm()
    try:
        yield
    finally:
        try:
            STORE.close()
        except Exception:  # pragma: no cover - 关闭失败不影响退出
            pass


app = FastAPI(title="Campus Rec & Moderation", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    """未预期异常统一返回 500 JSON，不向客户端泄露堆栈；错误摘要写入服务端日志。"""
    logging.getLogger("campus.app").error("unhandled error: %r", exc)
    return JSONResponse(status_code=500,
                        content={"detail": "internal server error",
                                 "error_type": type(exc).__name__})


def _user_index(user_id):
    if not isinstance(user_id, str) or user_id not in USER_INDEX:
        raise HTTPException(404, "user not found")
    return USER_INDEX[user_id]


def _validate_k(k):
    if isinstance(k, bool):
        raise HTTPException(400, "k must be an integer")
    try:
        kk = int(k)
    except (TypeError, ValueError):
        raise HTTPException(400, "k must be an integer")
    if isinstance(k, float) and kk != k:
        raise HTTPException(400, "k must be an integer")
    if kk < 1 or kk > MAX_K:
        raise HTTPException(400, f"k must be in [1, {MAX_K}]")
    return kk


def _record_perf(endpoint, timings, *, user_id=None, k=None, n=1, cache_hit=False,
                 cache_hits=0, cache_misses=0):
    total = timings.get("total", 0.0)
    stages = {name: timings.get(name, 0.0) for name in ("lookup", "score", "rank_filter",
                                                         "explain", "serialize")}
    rec = {"endpoint": endpoint, "user_id": user_id, "k": k, "n": n,
           "cache_hit": bool(cache_hit), "cache_hits": int(cache_hits),
           "cache_misses": int(cache_misses),
           "timings_ms": {**{kk: round(float(v), 4) for kk, v in stages.items()},
                          "total": round(float(total), 4)}}
    ENGINE["perf"].append(rec)


def _get_candidates(user_id, i, timings):
    """返回该用户的未读候选(最多 MAX_K 个)与 fallback 标记; 候选按用户缓存。"""
    entry = ENGINE["cand_cache"].get(user_id)
    if entry is not None:
        return entry
    t = time.perf_counter()
    row = R[i]
    cand = [int(j) for j in ENGINE["ranking"][i] if row[j] == 0][:MAX_K]
    fallback = False
    if not cand:
        # 兜底: 重度用户已与全部内容交互, 无未读候选时按全站交互热度补足,
        # 响应中显式标记 fallback, 避免静默返回空列表。
        fallback = True
        cand = [int(j) for j in ENGINE["pop_order"][:MAX_K]]
    entry = {"cand": cand, "fallback": fallback}
    ENGINE["cand_cache"][user_id] = entry
    timings["rank_filter"] = timings.get("rank_filter", 0.0) + _ms(t)
    return entry


def _get_payload(user_id, i, k, timings):
    """取 (user_id, k) 的推荐列表, 命中 payload_cache 则直接返回。返回 (payload, hit)。"""
    t = time.perf_counter()
    key = (user_id, k)
    cached = ENGINE["payload_cache"].get(key)
    if cached is not None:
        timings["lookup"] = timings.get("lookup", 0.0) + _ms(t)
        ENGINE["counters"]["cache_hits"] += 1
        return cached, True
    timings["lookup"] = timings.get("lookup", 0.0) + _ms(t)
    ENGINE["counters"]["cache_misses"] += 1

    entry = _get_candidates(user_id, i, timings)
    cand = entry["cand"][:k]
    fallback = entry["fallback"]
    Srow = ENGINE["S"][i]

    t = time.perf_counter()
    out = []
    for j in cand:
        it = ITEM_BY_ID[f"i{j + 1:04d}"]
        reason_raw = ("全站热门内容（你已读完全部内容）" if fallback
                      else f"与你关注方向相近的《{it['category']}》内容")
        rkey = (user_id, it["item_id"], reason_raw)
        reason = ENGINE["reason_cache"].get(rkey)
        if reason is None:
            reason = ENGINE["llm"].explain(user_id, it["title"], reason_raw)
            ENGINE["reason_cache"][rkey] = reason
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(Srow[j]), 4),
                    "fallback": fallback, "reason": reason})
    timings["explain"] = timings.get("explain", 0.0) + _ms(t)
    ENGINE["payload_cache"][key] = out
    return out, False


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    """登录: 校验用户后创建会话 token（SQLite sessions 表）。"""
    if not isinstance(body, dict):
        raise HTTPException(400, "body must be a JSON object")
    uid = body.get("user_id")
    if not isinstance(uid, str) or not uid.strip():
        raise HTTPException(400, "user_id is required")
    uid = uid.strip()
    if uid not in USER_INDEX:
        raise HTTPException(404, "user not found")
    token = STORE.create_session(uid)
    return {"user_id": uid, "name": f"用户{uid[1:]}", "token": token}


@app.get("/api/me")
def me(x_session_token: str = Header(default="")):
    """按请求头 X-Session-Token 返回当前登录用户；无效/过期返回 401。"""
    if not isinstance(x_session_token, str):
        x_session_token = ""
    uid = STORE.get_session(x_session_token)
    if not uid:
        raise HTTPException(401, "not logged in")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/logout")
def logout(body: dict | None = None, x_session_token: str = Header(default="")):
    """退出登录: 删除会话 token（请求头或 body.token 均可）。"""
    token = x_session_token if isinstance(x_session_token, str) else ""
    if not token and isinstance(body, dict) and isinstance(body.get("token"), str):
        token = body["token"]
    return {"logged_out": STORE.delete_session(token)}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 审核结果落库; 仅 normal 写入 posts 进入推荐池。"""
    if not isinstance(body, dict):
        raise HTTPException(400, "body must be a JSON object")
    raw = body.get("text")
    if not isinstance(raw, str):
        raise HTTPException(400, "text must be a string")
    text = raw.strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    if len(text) > MAX_TEXT:
        raise HTTPException(400, f"text too long (max {MAX_TEXT})")
    uid = body.get("user_id")
    if uid is None:
        uid = ""
    if not isinstance(uid, str):
        raise HTTPException(400, "user_id must be a string")
    uid = uid.strip()
    if uid and uid not in USER_INDEX:
        raise HTTPException(404, "user not found")
    res = ENGINE["llm"].moderate(text)
    published = res["label"] == "normal"
    rec, post = STORE.record_publish(uid or None, text, res, published)
    return {"audit": res, "published": published, "record_id": rec["record_id"],
            "post_id": post["post_id"] if post else None}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。

    路径: 校验 -> bytes_cache(命中零序列化) -> payload_cache -> 候选/理由 -> 序列化并缓存字节。
    """
    t_start = time.perf_counter()
    _ensure_warm()
    timings = {"lookup": 0.0, "score": 0.0, "rank_filter": 0.0,
               "explain": 0.0, "serialize": 0.0}
    t = time.perf_counter()
    k = _validate_k(k)
    i = _user_index(user_id)
    ENGINE["counters"]["http_requests"] += 1
    ENGINE["counters"]["user_requests"] += 1
    key = (user_id, k)
    body = ENGINE["bytes_cache"].get(key)
    hit = body is not None
    if hit:
        ENGINE["counters"]["cache_hits"] += 1
    timings["lookup"] += _ms(t)

    if not hit:
        payload, _payload_hit = _get_payload(user_id, i, k, timings)
        t = time.perf_counter()
        body = _json_bytes(payload)
        ENGINE["bytes_cache"][key] = body
        timings["serialize"] += _ms(t)

    timings["total"] = _ms(t_start)
    _record_perf("/api/recommend", timings, user_id=user_id, k=k, n=1,
                 cache_hit=hit, cache_hits=int(hit), cache_misses=int(not hit))
    return Response(content=body, media_type="application/json")


@app.post("/api/recommend_batch")
def recommend_batch(body: dict):
    """批处理推荐: 一次请求返回多个用户的 Top-K, 复用同一套缓存与打分矩阵。"""
    t_start = time.perf_counter()
    _ensure_warm()
    if not isinstance(body, dict):
        raise HTTPException(400, "body must be a JSON object")
    user_ids = body.get("user_ids")
    k = body.get("k", 10)
    if not isinstance(user_ids, list) or len(user_ids) == 0:
        raise HTTPException(400, "user_ids must be a non-empty list")
    if len(user_ids) > MAX_BATCH:
        raise HTTPException(400, f"at most {MAX_BATCH} users per batch")
    k = _validate_k(k)

    timings = {"lookup": 0.0, "score": 0.0, "rank_filter": 0.0,
               "explain": 0.0, "serialize": 0.0}
    t = time.perf_counter()
    seen, idx_map, duplicates = [], {}, 0
    for uid in user_ids:
        if not isinstance(uid, str) or uid not in USER_INDEX:
            raise HTTPException(404, f"user not found: {uid}")
        if uid in idx_map:
            duplicates += 1
            continue
        idx_map[uid] = USER_INDEX[uid]
        seen.append(uid)
    ENGINE["counters"]["http_requests"] += 1
    ENGINE["counters"]["batch_requests"] += 1
    ENGINE["counters"]["user_requests"] += len(seen)
    timings["lookup"] += _ms(t)

    results, hits, misses = {}, 0, 0
    for uid in seen:
        payload, hit = _get_payload(uid, idx_map[uid], k, timings)
        results[uid] = payload
        hits += int(hit)
        misses += int(not hit)

    t = time.perf_counter()
    out = {"results": results,
           "meta": {"k": k, "users": len(seen), "duplicates": duplicates,
                    "cache_hits": hits, "cache_misses": misses}}
    resp_body = _json_bytes(out)
    timings["serialize"] += _ms(t)
    timings["total"] = _ms(t_start)
    _record_perf("/api/recommend_batch", timings, k=k, n=len(seen),
                 cache_hit=(misses == 0), cache_hits=hits, cache_misses=misses)
    return Response(content=resp_body, media_type="application/json")


@app.post("/api/cache/clear")
def clear_cache():
    """清空全部推荐缓存与性能记录(压测各阶段之间重置)。"""
    n_bytes, n_payload = len(ENGINE["bytes_cache"]), len(ENGINE["payload_cache"])
    ENGINE["cand_cache"].clear()
    ENGINE["reason_cache"].clear()
    ENGINE["payload_cache"].clear()
    ENGINE["bytes_cache"].clear()
    ENGINE["perf"].clear()
    ENGINE["counters"] = _zero_counters()
    return {"cleared": True, "bytes_cache": n_bytes, "payload_cache": n_payload}


@app.get("/api/perf")
def perf(limit: int = 100):
    """返回计数器与最近 limit 条分阶段耗时记录(ms), 供压测/答辩现场查看。"""
    limit = max(1, min(int(limit), PERF_MAX))
    recs = list(ENGINE["perf"])
    return {"counters": dict(ENGINE["counters"]), "n_records": len(recs),
            "warm_sec": ENGINE["warm_sec"], "warm_detail": ENGINE["warm_detail"],
            "records": recs[-limit:]}


@app.get("/api/audit")
def audit(limit: int = 20, label: str = ""):
    """审核记录（从 SQLite 读取，最新在前）；label 可筛选 normal/ad/abuse/privacy。"""
    limit = max(1, min(int(limit), 200))
    if not isinstance(label, str):
        raise HTTPException(400, "invalid label filter")
    label = label.strip().lower()
    if label and label not in ("normal", "ad", "abuse", "privacy"):
        raise HTTPException(400, "invalid label filter")
    return STORE.list_audits(limit=limit, label=label or None)


@app.get("/api/posts")
def posts(limit: int = 20, user_id: str = ""):
    """已发布内容（正常审核通过并进入推荐池的内容），最新在前。"""
    limit = max(1, min(int(limit), 100))
    return STORE.list_posts(limit=limit, user_id=user_id or None)


@app.get("/api/stats")
def stats():
    db = STORE.stats()
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"),
            "cache_size": len(ENGINE["bytes_cache"]),
            "payload_cache_size": len(ENGINE["payload_cache"]),
            "cand_cache_size": len(ENGINE["cand_cache"]),
            "score_matrix_ready": ENGINE["S"] is not None,
            "cache_hits": ENGINE["counters"]["cache_hits"],
            "cache_misses": ENGINE["counters"]["cache_misses"],
            "audit_total": db["audit_total"], "posts_total": db["posts_total"],
            "blocked_total": db["blocked_total"], "degraded_total": db["degraded_total"],
            "sessions": db["sessions"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
