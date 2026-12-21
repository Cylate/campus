"""Day 6 页面源码检查: 四页面 / 证据高亮 span / 理由与降级展示 / 接口调用。"""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)


class TestPagesStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "app", "static", "index.html"), encoding="utf-8") as f:
            cls.html = f.read()

    def test_four_pages_and_tabs(self):
        for page in ("login", "publish", "feed", "audit"):
            self.assertIn(f'data-page="{page}"', self.html)
            self.assertIn(f'id="page-{page}"', self.html)
            self.assertIn(f'aria-controls="page-{page}"', self.html)
        for title in ("登录", "发布", "推荐流", "审核记录"):
            self.assertIn(title, self.html)

    def test_evidence_highlight_and_reason_display(self):
        self.assertIn("evidence_span", self.html)
        self.assertIn("<mark>", self.html)
        self.assertIn("推荐理由", self.html)
        self.assertIn("fallback", self.html)
        self.assertIn("degraded", self.html)
        self.assertIn("X-Session-Token", self.html)
        self.assertIn("热门兜底", self.html)
        self.assertIn("降级", self.html)

    def test_calls_all_backend_endpoints(self):
        for ep in ("/api/login", "/api/me", "/api/logout", "/api/publish",
                   "/api/recommend", "/api/audit", "/api/posts", "/api/stats"):
            self.assertIn(ep, self.html)

    def test_accessible_and_responsive_markup(self):
        self.assertIn('role="tablist"', self.html)
        self.assertIn('role="tabpanel"', self.html)
        self.assertIn("aria-live", self.html)
        self.assertIn("@media (max-width:640px)", self.html)
        self.assertIn("focus-visible", self.html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
