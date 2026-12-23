"""生成实验报告 PDF：HTML → Edge 打印 → 目录页码回填 → 页脚页码 → 校验输出。

流程：
1) 用 Edge 无头打印 report.html（TOC 页码占位 00）得到第一遍 PDF；
2) 读取 PDF 每页文本，定位各章节标题所在页码（跳过目录页前的内容）；
3) 把真实页码回填到模板后重新打印；若页数或页码映射变化则再迭代；
4) 用 PyMuPDF 除封面外每页叠加页脚（左侧报告名/姓名，右侧“第 X 页 / 共 N 页”）；
5) 输出到 deliverables/实验报告_黄锴昊_2025404030210.pdf，并生成若干页 PNG 供目检。

用法：python build_report.py
"""
import html
import os
import re
import subprocess
import sys
import tempfile

import pymupdf as fitz

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "report.html")
OUT_PDF = os.path.abspath(os.path.join(HERE, "..", "实验报告_黄锴昊_2025404030210.pdf"))
WORK = os.path.join(tempfile.gettempdir(), "campus_report_build")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FOOTER_LEFT = "面向校园社群的大模型推荐与内容审核平台设计与优化 · 黄锴昊（2025404030210）"
FOOTER_COLOR = (0.39, 0.44, 0.52)
PG_RE = re.compile(r"\{\{PG:([A-Za-z0-9_]+)\}\}")
HEAD_RE = re.compile(r'<h([12])[^>]*data-key="([^"]+)"[^>]*>(.*?)</h\1>', re.S)


def norm(s):
    return re.sub(r"\s+", "", s).replace("\u3000", "")


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s))


TABLE_RE = re.compile(r"<table([^>]*)>(.*?)</table>", re.S)


def add_thead(html_text):
    """给含表头行的表格补 thead/tbody，使跨页时表头自动重复。"""
    def repl(m):
        attrs, inner = m.group(1), m.group(2)
        mm = re.match(r"\s*<tr>.*?</tr>", inner, re.S)
        if not mm or "<th" not in mm.group(0):
            return m.group(0)
        head = mm.group(0)
        rest = inner[mm.end():]
        return f"<table{attrs}><thead>{head}</thead><tbody>{rest}</tbody></table>"
    return TABLE_RE.sub(repl, html_text)


def render_pdf(html_text, out_pdf):
    html_text = add_thead(html_text)
    os.makedirs(WORK, exist_ok=True)
    tmp_html = os.path.join(HERE, "_render.html")
    with open(tmp_html, "w", encoding="utf-8") as f:
        f.write(html_text)
    ud = os.path.join(tempfile.gettempdir(), "edge_report_profile")
    url = "file:///" + tmp_html.replace("\\", "/")
    cmd = [EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--user-data-dir={ud}", "--run-all-compositor-stages-before-draw",
           "--virtual-time-budget=8000", f"--print-to-pdf={out_pdf}", url]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    if not os.path.exists(out_pdf) or os.path.getsize(out_pdf) < 20000:
        raise RuntimeError("PDF render failed: " + r.stderr.decode("utf-8", "ignore")[-600:])
    return out_pdf


def find_pages(pdf_path, headings):
    doc = fitz.open(pdf_path)
    texts = [norm(p.get_text()) for p in doc]
    start = None
    for i, t in enumerate(texts):
        if "ZQXMARKERBODYSTART" in t:
            start = i
            break
    if start is None:
        raise RuntimeError("body start marker not found in PDF")
    mapping = {}
    missing = []
    for key, heading_text in headings:
        target = norm(heading_text)
        found = None
        # 先全文找，再退化到前缀（防止个别标点差异）
        for probe in (target, target[:14], target[:10]):
            if not probe:
                continue
            for i in range(start, len(texts)):
                if probe in texts[i]:
                    found = i + 1
                    break
            if found:
                break
        if found:
            mapping[key] = found
        else:
            missing.append(key)
            mapping[key] = "?"
    doc.close()
    return mapping, missing, len(texts)


def stamp_footers(pdf_path, out_pdf):
    doc = fitz.open(pdf_path)
    n = doc.page_count
    for i, page in enumerate(doc):
        if i == 0:
            continue
        w, h = page.rect.width, page.rect.height
        # 页脚细线
        page.draw_line(fitz.Point(42.5, h - 38), fitz.Point(w - 42.5, h - 38),
                       color=(0.84, 0.88, 0.93), width=0.6)
        page.insert_text((42.5, h - 26), FOOTER_LEFT, fontname="china-s", fontsize=7.2,
                         color=FOOTER_COLOR)
        right = f"第 {i + 1} 页 / 共 {n} 页"
        tw = fitz.get_text_length(right, fontname="china-s", fontsize=7.2)
        page.insert_text((w - 42.5 - tw - 6, h - 26), right, fontname="china-s", fontsize=7.2,
                         color=FOOTER_COLOR)
    doc.set_metadata({
        "title": "面向校园社群的大模型推荐与内容审核平台设计与优化 · 实验报告",
        "author": "黄锴昊（2025404030210，25 计科 1 班）",
        "subject": "《人工智能》课程综合项目实验报告",
        "keywords": "校园推荐系统; SocialMF; 冷启动; 超参数搜索; 大模型审核; 证据回溯; FastAPI",
        "creator": "deliverables/report/build_report.py",
    })
    doc.save(out_pdf, garbage=3, deflate=True)
    doc.close()
    return n


def main():
    template = open(TEMPLATE, encoding="utf-8").read()
    headings = [(m.group(2), strip_tags(m.group(3)).strip()) for m in HEAD_RE.finditer(template)]
    keys = [k for k, _ in headings]
    print("headings:", len(keys))

    html1 = PG_RE.sub(lambda m: "00", template)
    pdf1 = render_pdf(html1, os.path.join(WORK, "pass1.pdf"))
    mapping, missing, n1 = find_pages(pdf1, headings)
    print("pass1 pages:", n1, "missing:", missing)

    # 回填页码并迭代到稳定
    final_pdf_tmp = os.path.join(WORK, "pass2.pdf")
    for it in range(4):
        html_next = PG_RE.sub(lambda m: str(mapping.get(m.group(1), "?")).rjust(2, "0"), template)
        tmp_pdf = os.path.join(WORK, f"iter{it}.pdf")
        render_pdf(html_next, tmp_pdf)
        new_map, miss2, n2 = find_pages(tmp_pdf, headings)
        print(f"iter{it}: pages={n2} missing={miss2} diff={[k for k in keys if mapping.get(k) != new_map.get(k)]}")
        if new_map == mapping and n2 == n1:
            final_pdf_tmp = tmp_pdf
            html_final = html_next
            break
        mapping, n1 = new_map, n2
        final_pdf_tmp = tmp_pdf
        html_final = html_next
    else:
        raise RuntimeError("TOC page numbers did not converge")

    with open(os.path.join(HERE, "_final.html"), "w", encoding="utf-8") as f:
        f.write(add_thead(html_final))
    n = stamp_footers(final_pdf_tmp, OUT_PDF)
    print("written", OUT_PDF, os.path.getsize(OUT_PDF), "bytes, pages", n)
    print("page map:", {k: mapping[k] for k in keys})


if __name__ == "__main__":
    main()
