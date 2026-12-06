"""把第4~8周的 Markdown 实验报告导出为独立 PDF（发给导师用）。

用法（需要 pandoc 和 playwright+chromium，以及中文字体）::

    python report/make_pdfs.py

输出到 report/pdf/。每份 PDF 开头有一个“本周新增测试用例”信息框；
报告里指向仓库文件的相对链接会改成 GitHub 链接，图片会直接嵌入。
"""
import base64
import mimetypes
import re
import subprocess
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
OUT_DIR = REPORT_DIR / "pdf"
REPO_URL = "https://github.com/shi1gesong/gui_AI_Agent/blob/main/"

# (输出文件名, 组成该 PDF 的 Markdown 列表, 本周新增测试数, 周次)
JOBS = [
    ("第4-8周综合报告.pdf", ["week4-8_综合报告.md"], 1887, "4~8"),
    ("第4周实验报告.pdf", ["week4_README.md", "week4_基础任务测试报告.md"], 469, 4),
    ("第5周实验报告.pdf", ["week5_README.md", "week5_微调效果对比报告.md"], 285, 5),
    ("第6周实验报告.pdf", ["week6_README.md", "week6_鲁棒性测试报告.md"], 538, 6),
    ("第7周实验报告.pdf", ["week7_README.md"], 292, 7),
    ("第7周_系统全面评估报告.pdf", ["week7_系统全面评估报告.md"], 292, 7),
    ("第8周实验报告.pdf", ["week8_README.md"], 303, 8),
    ("第8周_深度技术报告.pdf", ["week8_深度技术报告.md"], 303, 8),
]
CUMULATIVE = 2410  # 第2~8周累计新增测试用例

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
       font-size: 10.5pt; line-height: 1.6; color: #222; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 15pt; border-bottom: 1px solid #ccc; padding-bottom: 2px; margin-top: 1.4em; }
h3 { font-size: 12.5pt; }
h1, h2, h3, h4 { page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9pt; }
th, td { border: 1px solid #bbb; padding: 3px 6px; vertical-align: top; overflow-wrap: break-word; }
th { background: #f0f0f0; }
tr { page-break-inside: avoid; }
code { font-family: "Noto Sans Mono CJK SC", Consolas, monospace; font-size: 8.8pt;
       background: #f5f5f5; padding: 0 2px; }
pre { background: #f5f5f5; padding: 8px; font-size: 8.5pt; white-space: pre-wrap;
      word-break: break-all; border: 1px solid #e0e0e0; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 8px auto; page-break-inside: avoid; }
a { color: #1a5fb4; text-decoration: none; }
blockquote { border-left: 4px solid #ccc; margin: 0; padding-left: 10px; color: #555; }
.banner { border: 2px solid #2e7d32; background: #edf7ee; padding: 8px 12px;
          margin-bottom: 14px; font-size: 11pt; }
.banner b { color: #1b5e20; }
.part { page-break-before: always; }
"""


def _md_to_html(md_path: Path) -> str:
    """用 pandoc 把一个 Markdown 文件转成 HTML 片段。"""
    return subprocess.run(
        ["pandoc", "-f", "gfm", "-t", "html", str(md_path)],
        check=True, capture_output=True, text=True,
    ).stdout


def _fix_links(html: str, md_path: Path) -> str:
    """图片内嵌为 base64；指向仓库文件的相对链接改成 GitHub 链接。"""
    base = md_path.parent

    def img(m):
        src = m.group(1)
        p = (base / src).resolve()
        if src.startswith("http") or not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode()
        return f'src="data:{mime};base64,{data}"'

    def link(m):
        href = m.group(1)
        if href.startswith(("http", "#", "mailto:", "data:")):
            return m.group(0)
        path, _, frag = href.partition("#")
        rel = (base / path).resolve().relative_to(REPORT_DIR.parent).as_posix()
        return f'href="{REPO_URL}{rel}{"#" + frag if frag else ""}"'

    def short_cell(m):
        # 很短的单元格（如“第4周”“L1”）不折行，避免窄列被挤成一字一行
        text = re.sub(r"<[^>]+>", "", m.group(2))
        if len(text.strip()) <= 6:
            return f'<{m.group(1)} style="white-space:nowrap">{m.group(2)}</{m.group(1)}>'
        return m.group(0)

    html = re.sub(r"<(td|th)>(.*?)</\1>", short_cell, html, flags=re.S)
    html = re.sub(r'src="([^"]+)"', img, html)
    return re.sub(r'href="([^"]+)"', link, html)


def build_html(md_files, new_tests: int, week) -> str:
    """拼出一份完整的 HTML：信息框 + 各 Markdown 正文。"""
    banner = (
        f'<div class="banner"><b>第{week}周新增测试用例：{new_tests} 个</b>'
        f"（导师要求每周 ≥100 个）　|　第2~8周累计新增：{CUMULATIVE} 个<br>"
        f'代码与完整报告：<a href="https://github.com/shi1gesong/gui_AI_Agent">'
        f"github.com/shi1gesong/gui_AI_Agent</a>（main 分支）</div>"
    )
    parts = []
    for i, name in enumerate(md_files):
        md = REPORT_DIR / name
        body = _fix_links(_md_to_html(md), md)
        cls = ' class="part"' if i else ""
        parts.append(f"<section{cls}>{body}</section>")
    return (
        f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        f"<style>{CSS}</style></head><body>{banner}{''.join(parts)}</body></html>"
    )


def main() -> int:
    """依次生成所有 PDF，返回进程退出码。"""
    from playwright.sync_api import sync_playwright

    OUT_DIR.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception:  # 云端环境：浏览器装在固定路径
            browser = pw.chromium.launch(executable_path="/opt/pw-browsers/chromium")
        page = browser.new_page()
        for out, files, n, week in JOBS:
            page.set_content(build_html(files, n, week), wait_until="load")
            page.pdf(
                path=str(OUT_DIR / out), format="A4", print_background=True,
                display_header_footer=True, header_template="<span></span>",
                footer_template=(
                    '<div style="font-size:8px;width:100%;text-align:center;color:#888">'
                    '<span class="pageNumber"></span> / <span class="totalPages"></span></div>'
                ),
                margin={"top": "14mm", "bottom": "16mm", "left": "12mm", "right": "12mm"},
            )
            print("OK", out)
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
