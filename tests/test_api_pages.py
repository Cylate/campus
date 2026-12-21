"""Day 6 接口测试: 登录会话 / 发布落库 / 审核记录 / 已发布内容 / 页面静态检查。

直接调用路由函数（与 test_smoke.py 同风格），SQLite 用内存库隔离。
"""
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
import store  # noqa: E402


class TestPageAPI(unittest.TestCase):
    def setUp(self):
        self._orig_store = appmod.STORE
        appmod.STORE = store.Store(":memory:")
        appmod.ENGINE["llm"] = appmod.llm_client.LLMClient()

    def tearDown(self):
        appmod.STORE.close()
        appmod.STORE = self._orig_store

    # ---------- 登录会话 ----------
    def test_login_me_logout_cycle(self):
        r = appmod.login({"user_id": "u0050"})
        self.assertEqual(r["user_id"], "u0050")
        self.assertEqual(r["name"], "用户0050")
        self.assertEqual(len(r["token"]), 32)
        self.assertEqual(appmod.me(r["token"]), {"user_id": "u0050", "name": "用户0050"})
        self.assertTrue(appmod.logout(x_session_token=r["token"])["logged_out"])
        with self.assertRaises(HTTPException) as cm:
            appmod.me(r["token"])
        self.assertEqual(cm.exception.status_code, 401)

    def test_login_unknown_user_and_me_missing_token(self):
        with self.assertRaises(HTTPException) as cm:
            appmod.login({"user_id": "u9999"})
        self.assertEqual(cm.exception.status_code, 404)
        with self.assertRaises(HTTPException) as cm:
            appmod.me("")
        self.assertEqual(cm.exception.status_code, 401)
        self.assertFalse(appmod.logout(x_session_token="bad")["logged_out"])

    # ---------- 发布与审核落库 ----------
    def test_publish_ad_blocked_and_persisted(self):
        text = "专业代写，第三章课后题包过，加微信"
        r = appmod.publish({"text": text, "user_id": "u0050"})
        self.assertFalse(r["published"])
        self.assertIsNone(r["post_id"])
        self.assertEqual(r["audit"]["label"], "ad")
        self.assertGreater(r["record_id"], 0)
        self.assertEqual(appmod.posts(user_id="u0050"), [])
        recs = appmod.audit(limit=10)
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(rec["label"], "ad")
        self.assertFalse(rec["published"])
        s, e = rec["evidence_span"]
        self.assertEqual(rec["text"][s:e], rec["evidence"])
        self.assertTrue(rec["evidence"])

    def test_publish_normal_creates_post_and_audit_record(self):
        text = "今晚七点图书馆三楼自习，有人一起吗"
        r = appmod.publish({"text": text, "user_id": "u0050"})
        self.assertTrue(r["published"])
        self.assertEqual(r["audit"]["label"], "normal")
        self.assertIsNotNone(r["post_id"])
        got = appmod.posts(user_id="u0050")
        self.assertEqual(len(got), 1)
        p = got[0]
        self.assertEqual(p["text"], text)
        self.assertEqual(p["audit_id"], r["record_id"])
        self.assertEqual(p["label"], "normal")
        s, e = p["evidence_span"]
        self.assertEqual(text[s:e], p["evidence"])
        rec = appmod.audit(limit=10)[0]
        self.assertTrue(rec["published"])
        self.assertEqual(rec["record_id"], r["record_id"])

    def test_publish_validation(self):
        with self.assertRaises(HTTPException) as cm:
            appmod.publish({"text": "短"})
        self.assertEqual(cm.exception.status_code, 400)
        with self.assertRaises(HTTPException) as cm:
            appmod.publish({"text": "这是一条足够长的正常内容", "user_id": "u9999"})
        self.assertEqual(cm.exception.status_code, 404)

    def test_audit_filter_and_invalid_label(self):
        for t in ["今晚七点图书馆自习", "专业代写，加微信", "宿舍 3 栋 402 钥匙我配了一把"]:
            appmod.publish({"text": t, "user_id": "u0051"})
        self.assertEqual(len(appmod.audit(limit=10)), 3)
        self.assertEqual(appmod.audit(limit=10)[0]["label"], "privacy")  # 最新在前
        only_ad = appmod.audit(limit=10, label="ad")
        self.assertTrue(only_ad and all(x["label"] == "ad" for x in only_ad))
        with self.assertRaises(HTTPException) as cm:
            appmod.audit(label="bogus")
        self.assertEqual(cm.exception.status_code, 400)

    def test_degraded_audit_record_keeps_reason(self):
        class Broken(appmod.llm_client.LLMClient):
            def chat(self, messages, **kw):
                return "still not json"

        appmod.ENGINE["llm"] = Broken(backend="deepseek", api_key="sk-x")
        r = appmod.publish({"text": "专业代写，包过", "user_id": "u0050"})
        self.assertFalse(r["published"])
        rec = appmod.audit(limit=1)[0]
        self.assertTrue(rec["degraded"])
        self.assertEqual(rec["source"], "rule-fallback")
        self.assertEqual(rec["attempts"], 3)
        self.assertTrue(rec["degrade_reason"])

    # ---------- 统计 ----------
    def test_stats_counts_reflect_db(self):
        appmod.login({"user_id": "u0050"})
        appmod.publish({"text": "今晚七点图书馆自习", "user_id": "u0050"})
        appmod.publish({"text": "专业代写，加微信", "user_id": "u0050"})
        s = appmod.stats()
        self.assertEqual((s["audit_total"], s["posts_total"], s["blocked_total"]), (2, 1, 1))
        self.assertEqual(s["degraded_total"], 0)
        self.assertEqual(s["sessions"], 1)
        self.assertEqual(s["llm_backend"], "mock")


if __name__ == "__main__":
    unittest.main(verbosity=2)
