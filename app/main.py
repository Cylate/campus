"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return JSONResponse(ENGINE["cache"][ck])
    i = int(user_id[1:]) - 1
    S = ENGINE["rec"].score(R)
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    # 原实现写成 R[i, j] > 0, 保留的恰好是已交互内容, 与注释相反。
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    fallback = False
    if not cand:
        # 兜底: 重度用户已与全部内容交互, 无未读候选时按全站交互热度补足,
        # 响应中显式标记 fallback, 避免静默返回空列表。
        fallback = True
        pop = R.sum(axis=0)
        cand = [int(j) for j in np.argsort(-pop, kind="stable")[:k]]
    items = {it["item_id"]: it for it in DATA["items"]}
    out = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        reason = ("全站热门内容（你已读完全部内容）" if fallback
                  else f"与你关注方向相近的《{it['category']}》内容")
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "fallback": fallback,
                    "reason": ENGINE["llm"].explain(user_id, it["title"], reason)})
    ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)