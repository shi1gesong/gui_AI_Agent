"""第7周：20 任务测试集中的聊天类任务在 Xvfb 真实窗口上执行（真实截图、真实键鼠、真实剪贴板输入）

重点验证模拟桌面覆盖不到的地方：
  - W11 中英混合 + 末尾“!”：真实键盘/剪贴板输入后，聊天日志里的消息与指令逐字一致；
  - W10 长联系人名“文件传输助手”（列表最下面）能点中；
  - W15 连发两条、W20 真实弹窗打断。
"""
import pytest

from gui.test_xvfb_e2e import LayoutOCR, sent
from gui.test_xvfb_week6 import build_v2, desktop  # noqa: F401  （复用第6周 Xvfb 夹具）
from gui.xvfb_utils import tk_available

pytestmark = [pytest.mark.xvfb, pytest.mark.skipif(not tk_available(), reason="需要 tkinter")]


def _task(tid):
    from agent.eval_tasks import build_eval_tasks
    return {t.id: t for t in build_eval_tasks()}[tid]


def _xwin():
    try:
        from gui.x11_windows import XlibWindowProvider
        return XlibWindowProvider()
    except Exception:
        pytest.skip("需要 python-xlib")


@pytest.mark.functional
@pytest.mark.parametrize("tid", ["W09", "W10", "W11"])
def test_week7_chat_task_on_real_window(desktop, tid):  # noqa: F811
    from agent.eval_tasks import MSG
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]))
    r = agent.run(_task(tid).instruction)
    assert [(m["to"], m["text"]) for m in sent(desktop["log"])] == [MSG[tid]], \
        [(s["subtask"], s.get("error")) for s in r["steps"]]
    assert r["success"]


@pytest.mark.boundary
def test_week7_exclamation_typed_verbatim(desktop):  # noqa: F811
    """修复前“!”在拆解阶段就被丢掉；真实输入后日志里必须带“!”"""
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]))
    agent.run("给王五发送消息：OK, v2.0 ready!")
    assert [m["text"] for m in sent(desktop["log"])] == ["OK, v2.0 ready!"]


@pytest.mark.functional
def test_week7_w15_two_messages(desktop):  # noqa: F811
    from agent.eval_tasks import MSG
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]), windows=_xwin())   # 第二个目标要“切换到模拟聊天”
    r = agent.run(_task("W15").instruction)
    assert [(m["to"], m["text"]) for m in sent(desktop["log"])] == list(MSG["W15"])
    assert r["success"]


@pytest.mark.exception
def test_week7_w20_real_popup(desktop):  # noqa: F811
    from agent.eval_tasks import MSG
    desktop["extra"] += ["--popup-on-select"]
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]), windows=_xwin())
    r = agent.run(_task("W20").instruction)
    assert [(m["to"], m["text"]) for m in sent(desktop["log"])] == [MSG["W20"]], \
        [(s["subtask"], s.get("error")) for s in r["steps"]]


@pytest.mark.exception
def test_week7_stale_chat_window_not_used(desktop, tmp_path):  # noqa: F811
    """残留一个旧的同名聊天窗口（同一位置）：第二个目标“切换到模拟聊天”必须切回本次打开的窗口，
    两条消息都写进本次的日志（修复前第二条发到了旧窗口里，而且完成检查误报成功）"""
    import subprocess
    import sys
    import time
    from agent.eval_tasks import MSG
    from gui.test_xvfb_week6 import CHAT, GEOM
    x, y, w, h = GEOM
    stale_log = tmp_path / "stale.jsonl"
    stale = subprocess.Popen([sys.executable, str(CHAT), "--log", str(stale_log), "--borderless",
                              "--geometry", f"{w}x{h}+{x}+{y}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    desktop["procs"].append(stale)
    time.sleep(1.5)
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]), windows=_xwin())
    agent.run(_task("W15").instruction)
    assert [(m["to"], m["text"]) for m in sent(desktop["log"])] == list(MSG["W15"])
    assert sent(stale_log) == []
