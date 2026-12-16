"""冒烟回归测试: python -m unittest discover -s tests -v。"""
import csv
import json
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "app"))
os.chdir(ROOT)  # app.main 以相对路径加载 data/

import llm_client  # noqa: E402


def rows_of(name):
    with open(os.path.join("data", name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Scripted(llm_client.LLMClient):
    def __init__(self, outputs, **kw):
        super().__init__(**kw)
        self.outputs, self.i = list(outputs), 0

    def chat(self, messages, **kw):
        self.calls += 1
        self.last_degraded = False
        out = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return out


class TestDataSchema(unittest.TestCase):
    def test_row_counts_and_context_header(self):
        expect = {"users.csv": 320, "items.csv": 60, "social.csv": 971,
                  "interactions.csv": 5290, "texts.csv": 900, "context.csv": 5290}
        for name, n in expect.items():
            self.assertEqual(len(rows_of(name)), n, name)
        with open("data/context.csv", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        self.assertIn("is_evening", header)
        self.assertNotIn("is_weekend", header)


class TestEvidenceAndLLM(unittest.TestCase):
    def test_evidence_traceable_for_all_labels(self):
        cli = llm_client.LLMClient()
        for t in rows_of("texts.csv")[:30]:
            r = cli.moderate(t["text"])
            s, e = r["evidence_span"]
            self.assertEqual(t["text"][s:e], r["evidence"])
            self.assertTrue(r["evidence"] and r["evidence"] in t["text"])
            self.assertEqual(r["source"], "rule-mock")
            self.assertFalse(r["degraded"])

    def test_parse_retry_then_success(self):
        good = json.dumps({"label": "ad", "confidence": 0.8, "evidence": "加微信"},
                          ensure_ascii=False)
        s = Scripted(["这不是 JSON", "```json\n" + good + "\n```"],
                     backend="deepseek", api_key="sk-test")
        r = s.moderate("资料免费领，加微信")
        self.assertEqual((r["label"], r["source"], r["attempts"]), ("ad", "model", 2))
        self.assertEqual(s.retries, 1)

    def test_parse_exhausted_falls_back_to_rules_not_normal(self):
        s = Scripted(["still not json"], backend="deepseek", api_key="sk-test")
        r = s.moderate("专业代写，包过")
        self.assertEqual(r["label"], "ad")  # 规则兜底, 不静默放行 normal
        self.assertEqual(r["source"], "rule-fallback")
        self.assertTrue(r["degraded"])
        self.assertEqual(r["attempts"], 3)


class TestRecommendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import main as appmod
        appmod._warm()
        cls.app = appmod
        cls.inter = {}
        for r in appmod.DATA["inter"]:
            cls.inter.setdefault(r["user_id"], set()).add(r["item_id"])

    @staticmethod
    def _json(resp):
        return json.loads(resp.body) if hasattr(resp, "body") else resp

    def test_unseen_filter(self):
        recs = self._json(self.app.recommend("u0050", 10))
        self.assertEqual(len(recs), 10)
        self.assertFalse(any(r["fallback"] for r in recs))
        self.assertEqual(set(r["item_id"] for r in recs) & self.inter.get("u0050", set()), set())

    def test_power_user_fallback(self):
        recs = self._json(self.app.recommend("u0001", 5))
        self.assertEqual(len(recs), 5)
        self.assertTrue(all(r["fallback"] for r in recs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
