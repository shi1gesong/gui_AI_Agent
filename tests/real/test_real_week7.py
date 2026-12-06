"""第7周 Windows 真机用例（默认跳过）—— 20 任务测试集里每个难度、每类应用各挑代表任务

    set GUI_AGENT_REAL_DEVICE=1
    pytest tests/real/test_real_week7.py -m real_device -v -s

运行期间不要动鼠标键盘。W08 会在默认浏览器新开一个必应搜索页。完整评测请用 python -m agent.eval_tasks。
"""
import sys
import time

import pytest

IS_WIN = sys.platform.startswith("win")


@pytest.fixture(scope="module")
def real7(tmp_path_factory):
    if not IS_WIN:
        pytest.skip("仅 Windows")
    from agent.basic_tasks import TaskContext
    from agent.eval_tasks import build_eval_tasks
    from agent.factory import AgentConfig, build_agent
    import tempfile
    from pathlib import Path
    out = tmp_path_factory.mktemp("week7_real")
    chat_log = out / "mock_chat.jsonl"
    cfg = AgentConfig(use_llm=False, chat_log=str(chat_log), run_dir=str(out / "runs"), engine="v2")
    agent, comp = build_agent(cfg, log=print)
    ctx = TaskContext(comp["app_manager"], Path(tempfile.gettempdir()) / "gui_agent_week4", chat_log)
    return agent, comp, ctx, {t.id: t for t in build_eval_tasks(ctx.work_dir)}, out


def _run(real7, tid):
    from agent.basic_tasks import run_task
    agent, comp, ctx, tasks, out = real7
    agent.trace_dir = out / tid
    comp["capture"].save_dir = agent.trace_dir
    r = run_task(agent, tasks[tid], ctx)
    time.sleep(1.0)
    return r


@pytest.mark.real_device
@pytest.mark.functional
@pytest.mark.parametrize("tid", ["W02", "W03", "W06", "W08", "W10", "W11", "W13", "W18"])
def test_real_week7_task(real7, tid):
    r = _run(real7, tid)
    assert r["success"], (r.get("error"), (r.get("check") or {}).get("message"))


@pytest.mark.real_device
@pytest.mark.multi_resolution
def test_real_week7_screen_info_recorded():
    from agent.eval_tasks import screen_info
    info = screen_info()
    assert "x" in info["physical"] and "x" in info["logical"] and float(info["scale"]) >= 1.0
