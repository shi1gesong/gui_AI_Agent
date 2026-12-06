"""第8周：Xvfb 虚拟屏幕上的真实录屏、标题卡片和“录制 → 合成”完整流水线（真实 mss 截图、真实 Tk 窗口、真实键鼠）"""
import threading
import time

import pytest

from gui.test_xvfb_e2e import LayoutOCR, sent
from gui.test_xvfb_week6 import build_v2, desktop  # noqa: F401  （复用第6周 Xvfb 夹具）
from gui.xvfb_utils import tk_available

pytestmark = [pytest.mark.xvfb]


def _cv2_video_ok():
    try:
        import cv2
        return hasattr(cv2, "VideoCapture")
    except Exception:
        return False


needs_cv2 = pytest.mark.skipif(not _cv2_video_ok(), reason="需要 opencv-python")
needs_tk = pytest.mark.skipif(not tk_available(), reason="需要 tkinter")


@needs_cv2
@pytest.mark.functional
def test_real_screen_recording(tmp_path):
    import cv2
    from demo.recorder import ScreenRecorder
    rec = ScreenRecorder(tmp_path / "raw.mp4", fps=10, scale=0.5).start()
    time.sleep(1.2)
    info = rec.stop()
    cap = cv2.VideoCapture(str(tmp_path / "raw.mp4"))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert info["frames"] >= 8 and n == info["frames"] and info["error"] is None
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == tuple(info["size"])


@needs_cv2
@pytest.mark.functional
def test_recording_shows_cursor_marker(tmp_path):
    """mss 截图不含鼠标；录屏里应在鼠标位置画出红圈"""
    import cv2
    import pyautogui
    from demo.recorder import ScreenRecorder
    pyautogui.moveTo(300, 300)
    rec = ScreenRecorder(tmp_path / "raw.mp4", fps=10, scale=1.0).start()
    time.sleep(0.5)
    rec.stop()
    cap = cv2.VideoCapture(str(tmp_path / "raw.mp4"))
    ok, bgr = cap.read()
    patch = bgr[285:316, 285:316].astype(int)
    red = (patch[:, :, 2] > 150) & (patch[:, :, 1] < 120)
    assert ok and red.sum() > 10


@needs_cv2
@needs_tk
@pytest.mark.functional
def test_title_card_visible_then_closed():
    import mss
    import numpy as np
    from demo.title_card import show_card
    seen = {}

    def probe():
        time.sleep(0.8)
        with mss.mss() as s:
            img = np.asarray(s.grab(s.monitors[1]))
        seen["px"] = tuple(int(v) for v in img[5, 5, :3])     # BGRA
    th = threading.Thread(target=probe)
    th.start()
    t0 = time.time()
    show_card("S1  打开程序", "指令：打开计算器", seconds=1.5)
    th.join()
    assert 1.3 <= time.time() - t0 < 6
    assert seen["px"] == (0x3d, 0x23, 0x10)                  # 卡片背景 #10233d
    with mss.mss() as s:
        after = np.asarray(s.grab(s.monitors[1]))
    assert tuple(int(v) for v in after[5, 5, :3]) != (0x3d, 0x23, 0x10)


@needs_cv2
@needs_tk
@pytest.mark.functional
def test_record_and_compose_chat_scene(desktop, tmp_path):  # noqa: F811
    """真实窗口上录一个“发消息”场景并合成：消息发对、字幕里有任务分解与成功、步骤面板画进了视频"""
    import cv2
    from agent.basic_tasks import TaskContext
    from agent.eval_tasks import MSG, build_eval_tasks
    from demo.compose import compose
    from demo.recorder import ScreenRecorder
    from demo.run_demo import record_demo
    from demo.scenes import DemoScene
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]))
    ctx = TaskContext(agent.apps, tmp_path / "work", desktop["log"])
    tasks = {t.id: t for t in build_eval_tasks(ctx.work_dir)}
    out = tmp_path / "demo"
    scene = DemoScene("P2", "W09", "看屏幕发消息", "OCR 识别屏幕文字并点击。", "OCR 感知")
    s = record_demo(agent, [scene], tasks, ctx, out, recorder=ScreenRecorder(out / "raw.mp4", fps=8, scale=0.5),
                    gap_sec=0.2, compose_fn=lambda d: compose(d, log=lambda *a: None), log=lambda *a: None)
    assert s["success"] == 1 and [(m["to"], m["text"]) for m in sent(desktop["log"])] == [MSG["W09"]]
    srt = (out / "subtitles.srt").read_text(encoding="utf-8-sig")
    assert "任务分解" in srt and "任务成功" in srt
    cap = cv2.VideoCapture(str(out / "demo_final.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == s["recording"]["frames"] > 8
    assert "| P2 |" in (out / "分镜稿.md").read_text(encoding="utf-8")


@needs_cv2
@needs_tk
@pytest.mark.exception
def test_record_popup_scene_shows_recovery_caption(desktop, tmp_path):  # noqa: F811
    """W20 弹窗打断：字幕里要出现“发现新弹窗，自动关闭”"""
    try:
        from gui.x11_windows import XlibWindowProvider
        win = XlibWindowProvider()
    except Exception:
        pytest.skip("需要 python-xlib")
    from agent.basic_tasks import TaskContext
    from agent.eval_tasks import build_eval_tasks
    from demo.compose import compose
    from demo.recorder import ScreenRecorder
    from demo.run_demo import record_demo
    from demo.scenes import select_scenes
    desktop["extra"] += ["--popup-on-select"]
    agent = build_v2(desktop, LayoutOCR(desktop["layout"]), windows=win)
    ctx = TaskContext(agent.apps, tmp_path / "work", desktop["log"])
    tasks = {t.id: t for t in build_eval_tasks(ctx.work_dir)}
    out = tmp_path / "demo"
    s = record_demo(agent, select_scenes("S6"), tasks, ctx, out, recorder=ScreenRecorder(out / "raw.mp4", fps=8),
                    gap_sec=0.2, compose_fn=lambda d: compose(d, log=lambda *a: None), log=lambda *a: None)
    srt = (out / "subtitles.srt").read_text(encoding="utf-8-sig")
    assert s["results"][0]["success"], s["results"]
    assert "发现新弹窗" in srt or "自动恢复" in srt
