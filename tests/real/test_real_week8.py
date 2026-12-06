"""第8周 Windows 真机用例（默认跳过）：在真实桌面上录一个演示场景并合成成片

    set GUI_AGENT_REAL_DEVICE=1
    pytest tests/real/test_real_week8.py -m real_device -v -s

运行期间不要动鼠标键盘。完整演示视频请用 python -m demo.run_demo --no-llm。
"""
import sys

import pytest

IS_WIN = sys.platform.startswith("win")


@pytest.fixture(scope="module")
def real8(tmp_path_factory):
    if not IS_WIN:
        pytest.skip("仅 Windows")
    import tempfile
    from pathlib import Path
    from agent.basic_tasks import TaskContext
    from agent.eval_tasks import build_eval_tasks
    from agent.factory import AgentConfig, build_agent
    out = tmp_path_factory.mktemp("week8_real")
    chat_log = out / "mock_chat.jsonl"
    agent, comp = build_agent(AgentConfig(use_llm=False, chat_log=str(chat_log), run_dir=str(out / "runs"),
                                          engine="v2"), log=print)
    ctx = TaskContext(comp["app_manager"], Path(tempfile.gettempdir()) / "gui_agent_week4", chat_log)
    return agent, comp, ctx, {t.id: t for t in build_eval_tasks(ctx.work_dir)}, out


@pytest.mark.real_device
@pytest.mark.functional
@pytest.mark.parametrize("scene", ["S1", "S3"])
def test_real_week8_record_scene(real8, scene):
    import cv2
    from demo.compose import compose
    from demo.recorder import ScreenRecorder
    from demo.run_demo import record_demo
    from demo.scenes import select_scenes
    agent, comp, ctx, tasks, out = real8
    d = out / scene
    s = record_demo(agent, select_scenes(scene), tasks, ctx, d, recorder=ScreenRecorder(d / "raw.mp4"),
                    capture=comp["capture"], compose_fn=compose)
    assert s["results"][0]["success"], s["results"]
    cap = cv2.VideoCapture(str(d / "demo_final.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 10
    print(f"\n成片：{d / 'demo_final.mp4'}")
