"""第6周第二轮真机问题（2026-12-05）：所有发消息任务都“屏幕上没有找到 张三”，v2 前台窗口识别连“发送”都没有。
原因：模拟聊天窗口打开后没有真正到前台（Windows 前台锁，activate 被拒），v2 只识别了前台的别的窗口。
修复：
  1. 感知只在“前台窗口就是当前要操作的程序”时才裁剪，否则识别全屏（AppManager.screen_regions(prefer=...)）
  2. 找不到目标的第 2 次尝试起改为识别全屏
  3. 激活窗口失败时：按 Alt 再激活；仍不行就最小化再还原
  4. 失败信息写明识别的是哪个窗口、多少个元素，方便下次排查
"""
import pytest

from control.app_manager import AppManager
from fakes import FakeWindowProvider


def mgr(titles, active=None, **kw):
    wp = FakeWindowProvider(titles)
    for i, w in enumerate(wp.wins):
        w.left, w.top, w.width, w.height = 100 * i, 50 * i, 400, 300
    if active is not None:
        wp.active = wp.wins[active]
    return AppManager(windows=wp, sleep=lambda s: None, **kw), wp


@pytest.mark.functional
class TestScreenRegionsPrefer:
    def test_prefer_matches_foreground_crops(self):
        m, wp = mgr(["GUI Agent 模拟聊天", "文档"], active=0)
        r = m.screen_regions(prefer=["模拟聊天"])
        assert r["include"] == [0, 0, 400, 300] and r["title"] == "GUI Agent 模拟聊天"

    def test_prefer_not_foreground_full_screen(self):
        m, wp = mgr(["GUI Agent 模拟聊天", "Visual Studio Code"], active=1)
        r = m.screen_regions(prefer=["模拟聊天"])
        assert r["include"] is None and r["title"] == ""

    def test_no_prefer_keeps_old_shape(self):
        m, wp = mgr(["GUI Agent 模拟聊天"], active=0)
        assert set(m.screen_regions()) == {"include", "exclude"}

    def test_empty_prefer_list_crops_foreground(self):
        m, wp = mgr(["记事本"], active=0)
        assert m.screen_regions(prefer=[])["include"] == [0, 0, 400, 300]


@pytest.mark.functional
class TestActivateFallback:
    def test_alt_then_activate(self):
        pressed = []

        class Ctl:
            def press_key(self, k):
                pressed.append(k)
        m, wp = mgr(["GUI Agent 模拟聊天", "文档"], active=1, controller=Ctl())
        w = wp.wins[0]
        calls = {"n": 0}

        def act():
            calls["n"] += 1
            if calls["n"] >= 2:          # 第一次被前台锁拒绝，按 Alt 后成功
                wp.active = w
        w.activate = act
        m._activate(w)
        assert pressed == ["alt"] and wp.active is w

    def test_minimize_restore(self):
        m, wp = mgr(["GUI Agent 模拟聊天", "文档"], active=1)
        w = wp.wins[0]
        w.activate = lambda: None
        w.minimize = lambda: setattr(w, "isMinimized", True)

        def restore():
            if w.isMinimized:
                w.isMinimized = False
                wp.active = w
        w.restore = restore
        m._activate(w)
        assert wp.active is w

    def test_already_active_no_extra(self):
        pressed = []

        class Ctl:
            def press_key(self, k):
                pressed.append(k)
        m, wp = mgr(["GUI Agent 模拟聊天"], active=0, controller=Ctl())
        m._activate(wp.wins[0])
        assert pressed == []


@pytest.mark.boundary
class TestActivateBoundary:
    def test_no_windows_provider(self):
        m = AppManager(windows=None, sleep=lambda s: None)

        class W:
            def activate(self):
                pass
        m._activate(W())     # 不报错

    def test_active_window_raises(self):
        m, wp = mgr(["a"], active=0)
        wp.active_window = lambda: (_ for _ in ()).throw(OSError("x"))
        assert m._is_active(wp.wins[0]) is True

    def test_activate_raising_everything(self):
        m, wp = mgr(["GUI Agent 模拟聊天", "文档"], active=1)
        w = wp.wins[0]

        def boom():
            raise OSError("Error code from Windows: 0")
        w.activate = w.minimize = w.restore = boom
        m._activate(w)       # 吞掉异常
        assert wp.active is wp.wins[1]


@pytest.mark.functional
class TestPerceiverFocus:
    def _p(self, region_fn):
        from perception.perceiver_v2 import PerceiverV2
        return PerceiverV2(capture=object(), ocr=object(), region_fn=region_fn)

    def test_prefer_passed_to_region_fn(self, tmp_path):
        from fault_desktop import FaultyDesktop
        from perception.perceiver_v2 import PerceiverV2
        sim = FaultyDesktop(tmp_path, faults=("foreground_other",))
        apps = sim.app_manager()
        apps.open("模拟聊天")
        p = PerceiverV2(capture=sim, ocr=sim, region_fn=apps.screen_regions, logical_size_fn=sim.logical_size,
                        save_frames=False)
        p.focus_keywords = []
        assert "张三" not in p.perceive().texts()           # 只识别前台小窗口：看不到联系人
        p.reset_cache()
        p.focus_keywords = ["模拟聊天"]
        assert "张三" in p.perceive().texts()               # 前台不是聊天：识别全屏

    def test_old_region_fn_without_prefer(self, tmp_path):
        from fault_desktop import FaultyDesktop
        from perception.perceiver_v2 import PerceiverV2
        sim = FaultyDesktop(tmp_path)
        apps = sim.app_manager()
        apps.open("模拟聊天")
        p = PerceiverV2(capture=sim, ocr=sim, region_fn=lambda: apps.screen_regions(),
                        logical_size_fn=sim.logical_size, save_frames=False)
        p.focus_keywords = ["模拟聊天"]
        assert "张三" in p.perceive().texts()

    def test_roi_window_in_summary(self, tmp_path):
        from fault_desktop import FaultyDesktop
        from perception.perceiver_v2 import PerceiverV2
        sim = FaultyDesktop(tmp_path)
        apps = sim.app_manager()
        apps.open("模拟聊天")
        p = PerceiverV2(capture=sim, ocr=sim, region_fn=apps.screen_regions, logical_size_fn=sim.logical_size,
                        save_frames=False)
        p.focus_keywords = ["模拟聊天"]
        assert "模拟聊天" in p.perceive().summary()["roi_window"]

    def test_roi_off_disables_filter(self, tmp_path):
        from fault_desktop import FaultyDesktop
        from perception.perceiver_v2 import PerceiverV2
        sim = FaultyDesktop(tmp_path, faults=("foreground_other",))
        apps = sim.app_manager()
        apps.open("模拟聊天")
        p = PerceiverV2(capture=sim, ocr=sim, region_fn=apps.screen_regions, logical_size_fn=sim.logical_size,
                        save_frames=False)
        p.roi = False
        assert "张三" in p.perceive().texts()


@pytest.mark.functional
@pytest.mark.parametrize("fault", ["focus_lock", "foreground_other"])
@pytest.mark.parametrize("task", ["T4", "C2", "C3", "C4"])
def test_v2_passes_focus_faults(tmp_path, fault, task):
    from robustness_eval import run_case
    r = run_case("v2", task, fault, 0, tmp_path)
    assert r["success"] and not r["false_success"], r.get("error")


@pytest.mark.exception
def test_error_message_names_roi_window(tmp_path):
    """目标确实不存在时，失败信息写明识别范围"""
    from robustness_eval import build
    from agent.basic_tasks import run_task, BasicTask
    agent, sim, ctx = build("v2", "none", 0, tmp_path)
    t = BasicTask("X", "x", "给赵六发送消息：你好", lambda c: (False, ""), None, None)
    r = run_task(agent, t, ctx)
    err = next(s["error"] for s in r["steps"] if not s["ok"])
    assert "赵六" in err and ("识别全屏" in err or "只识别了前台窗口" in err)


@pytest.mark.exception
def test_full_screen_fallback_event(tmp_path):
    """找不到目标的第 2 次尝试起改为识别全屏，并记录恢复事件；子任务结束后恢复 ROI"""
    from robustness_eval import build
    from agent.basic_tasks import run_task, BasicTask
    agent, sim, ctx = build("v2", "none", 0, tmp_path)
    t = BasicTask("X", "x", "给赵六发送消息：你好", lambda c: (False, ""), None, None)
    r = run_task(agent, t, ctx)
    step = next(s for s in r["steps"] if not s["ok"])
    assert any(a.get("roi") == "off" for a in step["attempts"]) and agent.perceiver.roi is True
