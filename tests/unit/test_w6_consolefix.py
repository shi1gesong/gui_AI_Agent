"""第6周第三轮真机问题（2026-12-05）：联系人能点中了，但所有任务都“屏幕上找不到输入框「消息内容」”，
v2 识别前台的模拟聊天只得到 3~7 个元素、没有“发送”。
原因：运行 Agent 的命令行窗口在模拟聊天下面、和它的下半部分重叠；感知会把“命令行窗口矩形里的文字”过滤掉
（避免读到 Agent 自己打印的日志），于是“消息内容”“发送”被当成命令行文字丢掉了。
修复：前台窗口（include）有效时不再按命令行窗口过滤——前台窗口盖在所有窗口上面，范围内都是它自己的内容。
"""
import pytest

from perception.screen_parser import filter_by_region


def el(t, x1, y1, x2, y2):
    return {"text": t, "bbox": [x1, y1, x2, y2]}


CHAT = [100, 60, 920, 640]
CONSOLE = [60, 420, 1270, 715]
ELS = [el("张三", 120, 120, 170, 140), el("消息内容", 400, 580, 480, 600), el("发送", 800, 580, 850, 600),
       el("点击联系人“张三”", 960, 650, 1200, 670)]


@pytest.mark.functional
class TestConsoleOverlap:
    def test_foreground_keeps_overlapped_part(self):
        assert [e["text"] for e in filter_by_region(ELS, CHAT, [CONSOLE])] == ["张三", "消息内容", "发送"]

    def test_full_screen_still_excludes_console(self):
        assert [e["text"] for e in filter_by_region(ELS, None, [CONSOLE])] == ["张三"]

    def test_console_text_outside_foreground_dropped(self):
        assert "点击联系人“张三”" not in [e["text"] for e in filter_by_region(ELS, CHAT, [CONSOLE])]

    def test_invalid_include_falls_back_to_exclude(self):
        assert [e["text"] for e in filter_by_region(ELS, [0, 0, 0, 0], [CONSOLE])] == ["张三"]


@pytest.mark.boundary
class TestConsoleOverlapBoundary:
    def test_empty_exclude(self):
        assert len(filter_by_region(ELS, CHAT, [])) == 3

    def test_include_equals_console(self):
        """前台就是一个“像命令行”的窗口但被当成 include（调用方决定）：不再二次排除"""
        assert len(filter_by_region(ELS, CONSOLE, [CONSOLE])) == 3


@pytest.mark.functional
@pytest.mark.parametrize("engine", ["v1", "v2"])
@pytest.mark.parametrize("task", ["T4", "C2", "C4"])
def test_console_overlap_fault_passes(tmp_path, engine, task):
    from robustness_eval import run_case
    r = run_case(engine, task, "console_overlap", 0, tmp_path)
    assert r["success"] and not r["false_success"], r.get("error")


@pytest.mark.exception
def test_scope_note_reports_filtered(tmp_path):
    """目标不存在时的失败信息写明识别范围和过滤掉的元素数"""
    from robustness_eval import build
    from agent.basic_tasks import run_task, BasicTask
    agent, sim, ctx = build("v2", "console_overlap", 0, tmp_path)
    t = BasicTask("X", "x", "给赵六发送消息：你好", lambda c: (False, ""), None, None)
    r = run_task(agent, t, ctx)
    errs = [a.get("error") or "" for s in r["steps"] for a in s["attempts"] if not a.get("ok")]
    assert any("只识别了前台窗口" in e for e in errs) and any("识别全屏" in e for e in errs)
