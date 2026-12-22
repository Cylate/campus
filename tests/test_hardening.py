"""Day 7 健壮性测试: lifespan 生命周期 / 请求字段校验 / 未预期异常兜底 /
模型不可达离线降级 / SQLite 并发写与连接参数。"""
import asyncio
import json
import os
import sys
import threading
import unittest
from unittest import mock

from fastapi import HTTPException

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(ROOT)

import llm_client  # noqa: E402
import main as appmod  # noqa: E402
import store  # noqa: E402


def _audit(label="normal"):
    return {"label": label, "confidence": 0.9, "evidence": "今晚七点图书馆",
            "evidence_span": [0, 7], "evidence_keyword": None,
            "source": "rule-mock", "degraded": False, "attempts": 1}


class TestLifespan(unittest.TestCase):
    def test_startup_warms_and_shutdown_closes_store(self):
        orig = appmod.STORE
        tmp = store.Store(":memory:")
        appmod.STORE = tmp
        try:
            async def run():
                async with appmod.lifespan(appmod.app):
                    self.assertIsNotNone(appmod.ENGINE["S"])
                    self.assertIsNotNone(appmod.ENGINE["ranking"])
                    self.assertIsNotNone(tmp.conn)
                return tmp.conn

            with mock.patch.object(appmod, "_warm", wraps=appmod._warm) as warm:
                left = asyncio.run(run())
                self.assertEqual(warm.call_count, 1)
            self.assertIsNone(left)  # 退出后已释放连接
        finally:
            tmp.close()
            appmod.STORE = orig

    def test_no_deprecated_on_event(self):
        with open(os.path.join(ROOT, "app", "main.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("@app.on_event", src)
        self.assertIn("lifespan=lifespan", src)


class TestRequestBodyValidation(unittest.TestCase):
    def setUp(self):
        self._orig_store = appmod.STORE
        appmod.STORE = store.Store(":memory:")
        appmod.ENGINE["llm"] = llm_client.LLMClient()

    def tearDown(self):
        appmod.STORE.close()
        appmod.STORE = self._orig_store

    def test_login_body_validation(self):
        for bad in ({}, {"user_id": None}, {"user_id": 123}, {"user_id": ["u0050"]},
                    {"user_id": "   "}, ["u0050"], "u0050"):
            with self.assertRaises(HTTPException) as cm:
                appmod.login(bad)
            self.assertEqual(cm.exception.status_code, 400, bad)
        with self.assertRaises(HTTPException) as cm:
            appmod.login({"user_id": "u9999"})
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(appmod.login({"user_id": " u0050 "})["user_id"], "u0050")

    def test_publish_body_validation(self):
        cases = [
            ({"text": 123}, 400),
            ({"text": None}, 400),
            ({}, 400),
            (["text"], 400),
            ({"text": "   a   "}, 400),          # strip 后不足 4 字
            ({"text": "a" * (appmod.MAX_TEXT + 1)}, 400),
            ({"text": "足够长的正常内容", "user_id": 123}, 400),
            ({"text": "足够长的正常内容", "user_id": ["u0050"]}, 400),
            ({"text": "足够长的正常内容", "user_id": "u9999"}, 404),
        ]
        for body, code in cases:
            with self.assertRaises(HTTPException) as cm:
                appmod.publish(body)
            self.assertEqual(cm.exception.status_code, code, body)
        # 边界: 恰好 500 字允许通过并落库
        ok = appmod.publish({"text": "学" * appmod.MAX_TEXT})
        self.assertTrue(ok["published"])
        self.assertEqual(appmod.audit(limit=1)[0]["text"], "学" * appmod.MAX_TEXT)

    def test_logout_and_audit_validation(self):
        self.assertFalse(appmod.logout({"token": 123}, x_session_token="")["logged_out"])
        self.assertFalse(appmod.logout(None)["logged_out"])
        appmod.publish({"text": "专业代写，加微信", "user_id": "u0050"})
        self.assertEqual(len(appmod.audit(limit=5, label=" AD ")), 1)
        with self.assertRaises(HTTPException) as cm:
            appmod.audit(limit=5, label=123)
        self.assertEqual(cm.exception.status_code, 400)

    def test_recommend_batch_non_dict_body(self):
        for bad in (["u0050"], "u0050", None):
            with self.assertRaises(HTTPException) as cm:
                appmod.recommend_batch(bad)
            self.assertIn(cm.exception.status_code, (400, 422))

    def test_unhandled_exception_handler(self):
        resp = asyncio.run(appmod.unhandled_exception_handler(None, KeyError("boom")))
        self.assertEqual(resp.status_code, 500)
        body = json.loads(resp.body)
        self.assertEqual(body, {"detail": "internal server error", "error_type": "KeyError"})


class TestDegradeAndConcurrency(unittest.TestCase):
    def test_model_unreachable_falls_back_with_marker(self):
        cli = llm_client.LLMClient(backend="local", base_url="http://127.0.0.1:9/v1")
        text = "今晚七点图书馆三楼自习，有人一起吗"
        r = cli.moderate(text)
        self.assertTrue(r["degraded"])
        self.assertEqual(r["source"], "rule-fallback")
        self.assertIn("degrade_reason", r)
        self.assertTrue(r.get("degrade_reason"))
        s, e = r["evidence_span"]
        self.assertEqual(text[s:e], r["evidence"])
        self.assertEqual(r["label"], "normal")

    def test_store_busy_timeout_and_concurrent_writes(self):
        s = store.Store(":memory:")
        try:
            self.assertEqual(s.conn.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
            errors = []

            def worker():
                try:
                    for i in range(10):
                        s.add_audit(f"u{i:04d}", "今晚七点图书馆自习", _audit(), published=True)
                except Exception as e:  # pragma: no cover
                    errors.append(e)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            st = s.stats()
            self.assertEqual(st["audit_total"], 40)
            self.assertEqual(len(s.list_audits(limit=50)), 40)
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
