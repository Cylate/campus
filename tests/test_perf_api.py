"""性能优化接口测试: 缓存/批量/可观测/异常校验（直接调用路由函数, 不依赖 httpx）。"""
import json
import os
import sys
import unittest

from fastapi import HTTPException

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(ROOT)

import main as appmod  # noqa: E402


def _json(resp):
    return json.loads(resp.body)


class CountingLLM:
    """包一层原 LLM, 统计 explain 调用次数以验证理由缓存。"""

    def __init__(self, inner):
        self.inner = inner
        self.backend = inner.backend
        self.model = inner.model
        self.explain_calls = 0

    def explain(self, user_id, item_title, reason):
        self.explain_calls += 1
        return self.inner.explain(user_id, item_title, reason)

    def moderate(self, text, **kw):
        return self.inner.moderate(text, **kw)


class TestPerfAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        appmod._warm()
        cls.orig_llm = appmod.ENGINE["llm"]

    @classmethod
    def tearDownClass(cls):
        appmod.ENGINE["llm"] = cls.orig_llm
        appmod.clear_cache()

    def setUp(self):
        appmod.ENGINE["llm"] = self.orig_llm
        appmod.clear_cache()

    # ---------- 缓存 ----------
    def test_second_request_hits_bytes_cache_without_serialize(self):
        r1 = appmod.recommend("u0050", 10)
        self.assertEqual(appmod.ENGINE["counters"]["cache_misses"], 1)
        self.assertEqual(appmod.ENGINE["counters"]["cache_hits"], 0)
        r2 = appmod.recommend("u0050", 10)
        self.assertEqual(appmod.ENGINE["counters"]["cache_hits"], 1)
        self.assertEqual(appmod.ENGINE["counters"]["cache_misses"], 1)
        self.assertEqual(r1.body, r2.body)
        self.assertEqual(len(_json(r2)), 10)
        recs = appmod.perf(limit=10)["records"]
        self.assertEqual(len(recs), 2)
        self.assertFalse(recs[0]["cache_hit"])
        self.assertTrue(recs[1]["cache_hit"])
        tm = recs[1]["timings_ms"]
        self.assertEqual(tm["score"], 0.0)
        self.assertEqual(tm["rank_filter"], 0.0)
        self.assertEqual(tm["explain"], 0.0)
        self.assertEqual(tm["serialize"], 0.0)

    def test_reason_cache_reused_across_k_and_batch(self):
        stub = CountingLLM(self.orig_llm)
        appmod.ENGINE["llm"] = stub
        appmod.recommend("u0050", 5)
        self.assertEqual(stub.explain_calls, 5)
        # k=10 的前 5 条命中理由缓存, 只需再解释 5 条
        appmod.recommend("u0050", 10)
        self.assertEqual(stub.explain_calls, 10)
        # 批处理 k=10 命中 payload 缓存, 不再调用解释
        appmod.recommend_batch({"user_ids": ["u0050"], "k": 10})
        self.assertEqual(stub.explain_calls, 10)

    def test_cand_cache_shared_across_k(self):
        appmod.recommend("u0050", 5)
        self.assertEqual(appmod.ENGINE["counters"]["cache_misses"], 1)
        r = appmod.recommend("u0050", 20)
        self.assertEqual(len(_json(r)), 20)
        # 候选只按用户构建一次
        self.assertEqual(len(appmod.ENGINE["cand_cache"]), 1)
        self.assertEqual(appmod.ENGINE["counters"]["cache_misses"], 2)

    # ---------- 批处理 ----------
    def test_batch_matches_individual_and_dedupes(self):
        users = ["u0050", "u0001", "u0320", "u0123", "u0050"]
        got = _json(appmod.recommend_batch({"user_ids": users, "k": 10}))
        self.assertEqual(got["meta"]["users"], 4)
        self.assertEqual(got["meta"]["duplicates"], 1)
        self.assertEqual(got["meta"]["k"], 10)
        self.assertEqual(set(got["results"]), {"u0050", "u0001", "u0320", "u0123"})
        for uid in got["results"]:
            single = _json(appmod.recommend(uid, 10))
            self.assertEqual(got["results"][uid], single)
        self.assertTrue(all(x["fallback"] for x in got["results"]["u0001"]))
        self.assertFalse(any(x["fallback"] for x in got["results"]["u0320"]))

    def test_batch_shares_payload_cache_with_single(self):
        appmod.recommend("u0050", 10)
        got = _json(appmod.recommend_batch({"user_ids": ["u0050", "u0051"], "k": 10}))
        self.assertEqual(got["meta"]["cache_hits"], 1)
        self.assertEqual(got["meta"]["cache_misses"], 1)

    def test_batch_second_call_hits_all_cache(self):
        users = [f"u{i:04d}" for i in range(10, 20)]
        first = _json(appmod.recommend_batch({"user_ids": users, "k": 5}))
        self.assertEqual(first["meta"]["cache_misses"], 10)
        second = _json(appmod.recommend_batch({"user_ids": users, "k": 5}))
        self.assertEqual(second["meta"]["cache_hits"], 10)
        self.assertEqual(second["meta"]["cache_misses"], 0)
        self.assertEqual(first["results"], second["results"])

    # ---------- 参数校验 ----------
    def test_recommend_validation(self):
        with self.assertRaises(HTTPException) as cm:
            appmod.recommend("u9999", 10)
        self.assertEqual(cm.exception.status_code, 404)
        for bad_k in (0, -1, appmod.MAX_K + 1, 10.5):
            with self.assertRaises(HTTPException) as cm:
                appmod.recommend("u0050", bad_k)
            self.assertEqual(cm.exception.status_code, 400, bad_k)

    def test_batch_validation(self):
        cases = [
            ({"user_ids": []}, 400),
            ({"user_ids": [f"u{i:04d}" for i in range(1, appmod.MAX_BATCH + 2)]}, 400),
            ({"user_ids": ["u0050"], "k": 0}, 400),
            ({"user_ids": ["u0050"], "k": appmod.MAX_K + 1}, 400),
            ({"user_ids": ["u0050", "u9999"]}, 404),
            ({"user_ids": "u0050"}, 400),
            ({"user_ids": [123]}, 404),
        ]
        for body, code in cases:
            with self.assertRaises(HTTPException) as cm:
                appmod.recommend_batch(body)
            self.assertEqual(cm.exception.status_code, code, body)

    # ---------- 可观测与重置 ----------
    def test_perf_and_clear_cache(self):
        appmod.recommend("u0050", 10)
        appmod.recommend_batch({"user_ids": ["u0050", "u0051"], "k": 10})
        p = appmod.perf(limit=10)
        self.assertEqual(p["n_records"], 2)
        self.assertEqual(p["counters"]["http_requests"], 2)
        self.assertEqual(p["counters"]["batch_requests"], 1)
        self.assertEqual(p["counters"]["user_requests"], 3)
        for rec in p["records"]:
            for key in ("lookup", "score", "rank_filter", "explain", "serialize", "total"):
                self.assertIn(key, rec["timings_ms"])
            self.assertGreaterEqual(rec["timings_ms"]["total"], 0.0)
        stats = appmod.stats()
        self.assertTrue(stats["score_matrix_ready"])
        self.assertGreaterEqual(stats["cache_size"], 1)
        cleared = appmod.clear_cache()
        self.assertTrue(cleared["cleared"])
        self.assertEqual(len(appmod.ENGINE["bytes_cache"]), 0)
        self.assertEqual(len(appmod.ENGINE["payload_cache"]), 0)
        self.assertEqual(appmod.perf(limit=10)["n_records"], 0)
        self.assertEqual(appmod.ENGINE["counters"]["http_requests"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
