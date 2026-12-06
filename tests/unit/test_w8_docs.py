"""第8周：代码整理与文档质量检查——每个模块 / 公开类 / 公开函数都有中文说明，README 与使用手册里的链接、命令都有效。

这些用例防止以后新增代码时漏写注释、改了文件名忘记改文档。
"""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["agent", "perception", "control", "apps", "data", "finetune", "demo"]
MODULES = sorted(p for pkg in PACKAGES for p in (ROOT / pkg).glob("*.py") if p.name != "__init__.py")
CJK = re.compile(r"[一-鿿]")


def _public(tree):
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
            yield n.name, n
            if isinstance(n, ast.ClassDef):
                for c in n.body:
                    if isinstance(c, ast.FunctionDef) and not c.name.startswith("_"):
                        yield f"{n.name}.{c.name}", c


def _rel(p):
    return str(p.relative_to(ROOT)).replace("\\", "/")


@pytest.mark.functional
def test_module_list_not_empty():
    assert len(MODULES) >= 40


@pytest.mark.functional
@pytest.mark.parametrize("path", MODULES, ids=_rel)
def test_module_and_public_api_documented(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree), f"{_rel(path)} 缺少模块说明"
    missing = [q for q, n in _public(tree) if not ast.get_docstring(n)]
    assert not missing, f"{_rel(path)} 缺少说明：{missing}"


@pytest.mark.functional
@pytest.mark.parametrize("path", MODULES, ids=_rel)
def test_module_docstring_written_in_chinese(path):
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    assert CJK.search(doc or ""), f"{_rel(path)} 的模块说明应使用中文"


@pytest.mark.boundary
def test_docstring_coverage_is_total():
    total = missing = 0
    for p in MODULES:
        for _, n in _public(ast.parse(p.read_text(encoding="utf-8"))):
            total += 1
            missing += not ast.get_docstring(n)
    assert total >= 300 and missing == 0


# ---------------- 文档链接与命令 ----------------
DOCS = [ROOT / "README.md", ROOT / "docs" / "使用手册.md", ROOT / "report" / "week8_README.md",
        ROOT / "report" / "week8_深度技术报告.md"]
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def _links(doc):
    for target in LINK.findall(doc.read_text(encoding="utf-8")):
        if not re.match(r"^(https?:|mailto:)", target):
            yield target


@pytest.mark.functional
@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_doc_exists(doc):
    assert doc.exists() and len(doc.read_text(encoding="utf-8")) > 500


@pytest.mark.functional
@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_resolve(doc):
    bad = [t for t in _links(doc) if not (doc.parent / t).exists()]
    assert not bad, f"{doc.name} 中的失效链接：{bad}"


def _commands(doc):
    return sorted(set(re.findall(r"python -m ([a-z_]+(?:\.[a-z_0-9]+)+)", doc.read_text(encoding="utf-8"))))


@pytest.mark.functional
@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_python_m_commands_point_to_real_modules(doc):
    bad = [m for m in _commands(doc) if not (ROOT / (m.replace(".", "/") + ".py")).exists()]
    assert not bad, f"{doc.name} 中的命令找不到模块：{bad}"


@pytest.mark.functional
@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_script_paths_in_docs_exist(doc):
    paths = re.findall(r"python ((?:tests|report|apps|scripts|demo)[\\/][\w\\/]+\.py)", doc.read_text(encoding="utf-8"))
    bad = [p for p in paths if not (ROOT / p.replace("\\", "/")).exists()]
    assert not bad, f"{doc.name} 中的脚本不存在：{bad}"


@pytest.mark.functional
def test_readme_lists_all_eight_weeks():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert all(f"第{i}周" in text for i in range(1, 9))


@pytest.mark.functional
def test_readme_links_week8_deliverables():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "week8_深度技术报告.md" in text and "demo.run_demo" in text and "docs/使用手册.md" in text


@pytest.mark.functional
@pytest.mark.parametrize("section", ["技术架构", "实现细节", "实验结果", "创新点", "不足", "演示视频"])
def test_tech_report_has_required_sections(section):
    text = (ROOT / "report" / "week8_深度技术报告.md").read_text(encoding="utf-8")
    assert section in text


@pytest.mark.functional
@pytest.mark.parametrize("fig", ["fig_arch.png", "fig_evolution.png", "fig_tests.png"])
def test_tech_report_figures_exist_and_referenced(fig):
    text = (ROOT / "report" / "week8_深度技术报告.md").read_text(encoding="utf-8")
    assert (ROOT / "report" / "week8_assets" / fig).exists() and fig in text


# ---------------- 命令行入口都能 --help ----------------
ENTRY_POINTS = ["agent.cli", "agent.monitor", "agent.eval_tasks", "agent.complex_tasks", "agent.basic_tasks",
                "demo.run_demo", "demo.compose"]


@pytest.mark.functional
@pytest.mark.parametrize("mod", ENTRY_POINTS)
def test_entry_point_help(mod, capsys):
    import importlib
    m = importlib.import_module(mod)
    with pytest.raises(SystemExit) as e:
        m.main(["--help"])
    assert e.value.code == 0 and capsys.readouterr().out.strip()


@pytest.mark.boundary
def test_requirements_list_opencv_for_demo():
    text = (ROOT / "requirements_win.txt").read_text(encoding="utf-8")
    assert "opencv-python" in text and "mss" in text


@pytest.mark.boundary
def test_demo_output_ignored_by_git():
    assert "demo_out/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
