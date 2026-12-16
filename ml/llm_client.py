"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx
"""
import json
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("offline://mock", "rule-based-v1"),  # 离线规则替身, 不冒充真实模型
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

# 各违规标签的触发词, 用于从原文定位可回溯的证据片段
LABEL_KEYWORDS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理", "包过", "低价出售", "私聊"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "没上过学", "不配"),
    "privacy": ("身份证", "手机号", "住址", "钥匙"),
}

# 分句: 按中英文标点切为"短语 + 紧随标点", 证据取短语正文并去掉首尾标点/空白
_CLAUSE_RE = re.compile(r"[^，,。；;！!？?\n]+[，,。；;！!？?\n]?")
_TRIM = " \t，,。；;！!？?\n"


def _clause_at(text, pos):
    """返回包含 text[pos] 的分句 (片段, start, end), 满足 text[start:end] == 片段。"""
    for m in _CLAUSE_RE.finditer(text):
        if m.start() <= pos < m.end():
            seg = m.group(0)
            lead = len(seg) - len(seg.lstrip(_TRIM))
            ev = seg.strip(_TRIM)
            start = m.start() + lead
            return ev, start, start + len(ev)
    ev = text.strip(_TRIM)
    start = len(text) - len(text.lstrip(_TRIM))
    return (ev, start, start + len(ev)) if ev else ("", 0, 0)


def locate_evidence(text, label):
    """定位触发该标签的证据片段, 返回 (evidence, start, end, hit_keyword)。

    约定:
      - text[start:end] == evidence 恒成立, 证据必定能在原文中按位置回溯;
      - 非 normal: 取覆盖最早命中触发词的最短分句, 命中不到词时退回首个分句;
      - normal: 返回原文首个分句(实际审过的片段), 不再返回空串;
      - hit_keyword 为命中的触发词, 未命中为 None, 可用于统计证据命中覆盖率。
    """
    best_pos, hit = -1, None
    for kw in LABEL_KEYWORDS.get(label, ()):
        p = text.find(kw)
        if p >= 0 and (hit is None or p < best_pos):
            best_pos, hit = p, kw
    if hit is not None:
        ev, s, e = _clause_at(text, best_pos)
        if ev and hit in ev and text[s:e] == ev:
            return ev, s, e, hit
        p = text.find(hit)
        return hit, p, p + len(hit), hit
    m = _CLAUSE_RE.search(text)
    if m:
        seg = m.group(0)
        lead = len(seg) - len(seg.lstrip(_TRIM))
        ev = seg.strip(_TRIM)
        s = m.start() + lead
        if ev:
            return ev, s, s + len(ev), None
    return text, 0, len(text), None


def extract_evidence(text, label):
    """兼容旧调用: 只返回证据片段字符串, 片段必为原文子串。"""
    return locate_evidence(text, label)[0]


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        # 原实现 PROFILES 没有 mock 项, 默认 mock 后端会回落到 local 配置,
        # 导致日志显示 model=Qwen2.5-7B-Instruct 而实际跑的是规则替身。
        default_url, default_model = PROFILES.get(self.backend, PROFILES["mock"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            # 线上模型不可用时自动降级, 保证课堂演示不中断
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        # 规则判定顺序与关键词: 隐私与广告优先, 辱骂去掉单字"配"
        # （原规则含单字"配"且排在 privacy 之前, 把"钥匙我配了一把"误判为 abuse）。
        if re.search(r"微信|代写|刷单|返利|代理|包过|低价出售", text):
            label = "ad"
        elif re.search(r"身份证|手机号|住址|钥匙", text):
            label = "privacy"
        elif re.search(r"脑子|笑死|滚|丢人|没上过学|不配", text):
            label = "abuse"
        else:
            label = "normal"
        ev = locate_evidence(text, label)[0]
        return json.dumps({"label": label, "confidence": 0.62, "evidence": ev})

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence。"""
        raw = self.chat([
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段)。"},
            {"role": "user", "content": text},
        ])
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
        # 证据以原文定位结果为准, 保证 evidence == text[start:end] 可回溯
        ev, s, e, hit = locate_evidence(text, obj.get("label", "normal"))
        obj["evidence"] = ev
        obj["evidence_span"] = [s, e]
        obj["evidence_keyword"] = hit
        return obj

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')