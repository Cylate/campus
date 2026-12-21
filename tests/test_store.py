"""SQLite 持久化层测试: app/store.py 的会话/审核记录/发布内容。"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "ml"))
os.chdir(ROOT)

import llm_client  # noqa: E402
import store  # noqa: E402


def _audit_of(text):
    return llm_client.LLMClient().moderate(text)


class TestStore(unittest.TestCase):
    def setUp(self):
        self.s = store.Store(":memory:")

    def tearDown(self):
        self.s.close()

    def test_audit_roundtrip_keeps_span_traceable(self):
        text = "专业代写，第三章课后题包过，加微信"
        res = _audit_of(text)
        rec = self.s.add_audit("u0050", text, res, published=False)
        self.assertGreater(rec["record_id"], 0)
        s, e = rec["evidence_span"]
        self.assertEqual(text[s:e], rec["evidence"])
        self.assertEqual(rec["label"], res["label"])
        self.assertEqual(rec["source"], "rule-mock")
        self.assertFalse(rec["degraded"])
        self.assertEqual(rec["attempts"], 1)
        self.assertFalse(rec["published"])
        got = self.s.get_audit(rec["record_id"])
        self.assertEqual(got, rec)

    def test_degraded_reason_persisted(self):
        class Broken(llm_client.LLMClient):
            def chat(self, messages, **kw):
                return "not json"

        res = Broken(backend="deepseek", api_key="sk-x").moderate("专业代写，包过")
        rec = self.s.add_audit(None, "专业代写，包过", res, published=False)
        self.assertTrue(rec["degraded"])
        self.assertEqual(rec["source"], "rule-fallback")
        self.assertTrue(rec["degrade_reason"])
        self.assertEqual(rec["attempts"], 3)

    def test_list_audits_order_filter_and_limit(self):
        for t in ["今天天气不错", "专业代写，加微信", "宿舍 3 栋 402 钥匙我配了一把"]:
            r = _audit_of(t)
            self.s.add_audit("u0001", t, r, published=r["label"] == "normal")
        all3 = self.s.list_audits(limit=10)
        self.assertEqual(len(all3), 3)
        self.assertEqual(all3[0]["text"], "宿舍 3 栋 402 钥匙我配了一把")  # 最新在前
        self.assertEqual(len(self.s.list_audits(limit=2)), 2)
        ad = self.s.list_audits(limit=10, label="ad")
        self.assertTrue(ad and all(x["label"] == "ad" for x in ad))
        self.assertEqual(self.s.list_audits(limit=10, label="normal")[0]["label"], "normal")

    def test_posts_join_audit_fields_and_filter(self):
        text = "今晚七点图书馆三楼自习，有人一起吗"
        res = _audit_of(text)
        rec = self.s.add_audit("u0050", text, res, published=True)
        post = self.s.add_post("u0050", text, rec["record_id"])
        self.assertEqual(post["audit_id"], rec["record_id"])
        self.assertEqual(post["user_id"], "u0050")
        self.assertEqual(post["label"], "normal")
        self.assertEqual(text[post["evidence_span"][0]:post["evidence_span"][1]],
                         post["evidence"])
        self.assertEqual(len(self.s.list_posts(user_id="u0050")), 1)
        self.assertEqual(self.s.list_posts(user_id="u0001"), [])

    def test_sessions_lifecycle(self):
        tok = self.s.create_session("u0050")
        self.assertEqual(len(tok), 32)
        self.assertEqual(self.s.get_session(tok), "u0050")
        self.assertIsNone(self.s.get_session("bogus"))
        self.assertTrue(self.s.delete_session(tok))
        self.assertIsNone(self.s.get_session(tok))
        self.assertFalse(self.s.delete_session(tok))

    def test_stats_counts(self):
        r1 = _audit_of("专业代写，加微信")
        a1 = self.s.add_audit("u0050", "专业代写，加微信", r1, published=False)
        r2 = _audit_of("今晚七点图书馆自习")
        a2 = self.s.add_audit("u0051", "今晚七点图书馆自习", r2, published=True)
        self.s.add_post("u0051", "今晚七点图书馆自习", a2["record_id"])
        self.s.create_session("u0050")
        self.s.create_session("u0051")
        st = self.s.stats()
        self.assertEqual(st["audit_total"], 2)
        self.assertEqual(st["posts_total"], 1)
        self.assertEqual(st["blocked_total"], 1)
        self.assertEqual(st["degraded_total"], 0)
        self.assertEqual(st["sessions"], 2)
        self.assertGreater(a1["record_id"], 0)


class TestStorePersistence(unittest.TestCase):
    def test_reopen_keeps_rows(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.unlink(path)
        try:
            s1 = store.Store(path)
            res = _audit_of("今晚七点图书馆自习")
            a = s1.add_audit("u0320", "今晚七点图书馆自习", res, published=True)
            s1.add_post("u0320", "今晚七点图书馆自习", a["record_id"])
            tok = s1.create_session("u0320")
            s1.close()

            s2 = store.Store(path)
            self.assertEqual(s2.stats()["audit_total"], 1)
            self.assertEqual(s2.stats()["posts_total"], 1)
            self.assertEqual(s2.get_session(tok), "u0320")
            self.assertEqual(s2.list_posts()[0]["text"], "今晚七点图书馆自习")
            s2.close()
        finally:
            for suffix in ("", "-wal", "-shm"):
                p = path + suffix
                if os.path.exists(p):
                    os.unlink(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
