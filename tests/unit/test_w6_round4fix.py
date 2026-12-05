"""第6周第四轮真机问题（2026-12-05）：pytest 6/8，complex_tasks v2 14/18。

1. C5（联系人 4 秒后才出现）0/3：第 1 次只识别前台的模拟聊天，联系人还没出来；第 2 次起改为识别全屏，
   这时联系人已经出来了，但全屏模式会把“命令行窗口矩形里的文字”过滤掉，而命令行窗口在聊天窗口下面、
   盖住了联系人所在的区域 → “张三”被当成命令行文字过滤（过滤掉 6~9 个）。
   修复：screen_regions 额外给出 keep（前台的非命令行窗口），识别全屏时落在它里面的元素不按命令行过滤。
2. C2 每轮第一次：消息已经发出，但两次完成检查都没找到“张三：明天上午10点开会”（第 2、3 次运行都通过；
   云端真实 EasyOCR 同样的界面能识别出来）。最可能是检查时前台被别的窗口占了。
   修复：完成检查最多 3 次，第 2 次先把目标程序切回前台，第 3 次识别全屏；仍失败时写明识别范围、
   最接近的识别文字并保存截图。
"""
from pathlib import Path

import pytest

from agent.verifier import Postcondition, closest_texts
from perception.screen_parser import filter_by_region


def el(t, x1, y1, x2, y2):
    return {"text": t, "bbox": [x1, y1, x2, y2]}


CHAT = [100, 60, 920, 640]
CONSOLE = [60, 100, 1270, 715]
ELS = [el("张三", 110, 120, 300, 160), el("李四", 110, 170, 300, 210), el("发送", 800, 580, 850, 600),
       el("点击联系人“张三”", 960, 650, 1200, 670), el("文档", 20, 20, 60, 40)]


def names(els):
    return [e["text"] for e in els]


# ---------------------------------------------------------------- filter_by_region(keep=...)
@pytest.mark.functional
class TestKeepRegion:
    def test_full_screen_keeps_foreground_window(self):
        assert names(filter_by_region(ELS, None, [CONSOLE], keep=[CHAT])) == ["张三", "李四", "发送", "文档"]

    def test_without_keep_old_behavior(self):
        """修复前：全屏模式下联系人落在命令行矩形里被过滤（C5 的根因）"""
        assert names(filter_by_region(ELS, None, [CONSOLE])) == ["文档"]

    def test_console_text_outside_keep_still_dropped(self):
        assert "点击联系人“张三”" not in names(filter_by_region(ELS, None, [CONSOLE], keep=[CHAT]))

    def test_keep_ignored_when_include_valid(self):
        assert names(filter_by_region(ELS, CHAT, [CONSOLE], keep=[[0, 0, 1280, 720]])) == ["张三", "李四", "发送"]

    def test_multiple_keep(self):
        r = filter_by_region(ELS, None, [CONSOLE], keep=[[100, 100, 400, 165], [700, 560, 900, 620]])
        assert names(r) == ["张三", "发送", "文档"]


@pytest.mark.boundary
class TestKeepRegionBoundary:
    def test_invalid_keep_ignored(self):
        assert names(filter_by_region(ELS, None, [CONSOLE], keep=[[0, 0, 0, 0], None, [5, 5, 1]])) == ["文档"]

    def test_keep_none(self):
        assert names(filter_by_region(ELS, None, [CONSOLE], keep=None)) == ["文档"]

    def test_keep_without_exclude_is_noop(self):
        assert len(filter_by_region(ELS, None, [], keep=[CHAT])) == len(ELS)

    def test_center_on_keep_edge(self):
        e = [el("边", 90, 90, 110, 110)]            # 中心 (100,100) 正好在 keep 左上角
        assert names(filter_by_region(e, None, [CONSOLE], keep=[CHAT])) == ["边"]


# ---------------------------------------------------------------- AppManager.screen_regions keep
def _apps(active_title, extra=()):
    from control.app_manager import AppManager
    from fakes import FakeWindowProvider
    wp = FakeWindowProvider()
    rects = {}
    for t, r in [("管理员: Anaconda Prompt - python", (60, 100, 1270, 715)), *extra, (active_title, (100, 60, 920, 640))]:
        w = wp.add(t)
        w.left, w.top, w.width, w.height = r[0], r[1], r[2] - r[0], r[3] - r[1]
        rects[t] = w
    wp.active = rects[active_title]
    return AppManager(windows=wp), rects


@pytest.mark.functional
class TestScreenRegionsKeep:
    def test_keep_is_foreground_when_prefer_matches(self):
        apps, _ = _apps("GUI Agent 模拟聊天")
        r = apps.screen_regions(prefer=["模拟聊天"])
        assert r["keep"] == [[100, 60, 920, 640]] and r["include"] == [100, 60, 920, 640]

    def test_keep_is_foreground_when_prefer_mismatch(self):
        """前台不是目标程序：不裁剪（include None），但前台窗口仍在命令行上面，保留它"""
        apps, _ = _apps("欢迎 - Visual Studio Code")
        r = apps.screen_regions(prefer=["模拟聊天"])
        assert r["include"] is None and r["keep"] == [[100, 60, 920, 640]]

    def test_no_keep_key_without_prefer(self):
        apps, _ = _apps("GUI Agent 模拟聊天")
        assert "keep" not in apps.screen_regions()


@pytest.mark.boundary
class TestScreenRegionsKeepBoundary:
    def test_console_foreground_no_keep(self):
        apps, w = _apps("GUI Agent 模拟聊天")
        apps.windows.active = w["管理员: Anaconda Prompt - python"]
        r = apps.screen_regions(prefer=["模拟聊天"])
        assert r["keep"] == [] and r["include"] is None

    def test_no_window_provider(self):
        from control.app_manager import AppManager
        assert AppManager(windows=None).screen_regions(prefer=["x"]) == {}


# ---------------------------------------------------------------- PerceiverV2：全屏时使用 keep
@pytest.mark.functional
def test_perceiver_full_screen_passes_keep(tmp_path):
    from fault_desktop import FaultyDesktop
    from perception.perceiver_v2 import PerceiverV2
    sim = FaultyDesktop(tmp_path, faults=("slow_console",))
    apps = sim.app_manager()
    apps.open("模拟聊天")
    sim.sleep(5)                                    # 联系人已加载
    p = PerceiverV2(capture=sim, ocr=sim, logical_size_fn=sim.logical_size, region_fn=apps.screen_regions,
                    widgets=False, roi=False)
    p.focus_keywords = ["模拟聊天"]
    assert "张三" in p.perceive().texts()


@pytest.mark.exception
def test_perceiver_console_foreground_still_filters(tmp_path):
    """命令行窗口自己在前台（盖在聊天窗口上）：没有可保留的前台窗口，命令行矩形里的都过滤（不读自己的日志）"""
    from fault_desktop import FaultyDesktop
    from perception.perceiver_v2 import PerceiverV2
    sim = FaultyDesktop(tmp_path, faults=("slow_console",))
    apps = sim.app_manager()
    apps.open("模拟聊天")
    sim.sleep(5)
    sim.windows.active = next(w for w in sim.windows.wins if "Anaconda" in w.title)
    p = PerceiverV2(capture=sim, ocr=sim, logical_size_fn=sim.logical_size, region_fn=apps.screen_regions,
                    widgets=False, roi=False)
    p.focus_keywords = ["模拟聊天"]
    assert "张三" not in p.perceive().texts()


# ---------------------------------------------------------------- closest_texts / 失败诊断
@pytest.mark.functional
class TestClosestTexts:
    def test_finds_near_miss(self):
        r = closest_texts("张三：明天上午10点开会", ["联系人", "我 >张三", "明天上午1O点开会", "发送"])
        assert r[0] == "明天上午1O点开会" and "发送" not in r

    def test_order_best_first(self):
        r = closest_texts("天气已查好", ["天气", "天气已查", "天气已查好了吗"])
        assert r[0] in ("天气已查", "天气已查好了吗") and len(r) == 3

    def test_text_present_message_lists_nearest(self):
        ok, msg = Postcondition("text_present", {"text": "张三：明天上午10点开会"}).check(
            None, lambda: ["联系人", "明天上午1O点开会"])
        assert not ok and "最接近的" in msg and "明天上午1O点开会" in msg and "识别到 2 段文字" in msg

    def test_found_message_unchanged(self):
        ok, msg = Postcondition("text_present", {"text": "张三：好"}).check(None, lambda: ["我 → 张三：好"])
        assert ok and msg == "找到「张三：好」"


@pytest.mark.boundary
class TestClosestTextsBoundary:
    def test_empty(self):
        assert closest_texts("", ["a"]) == [] and closest_texts("abc", []) == [] and closest_texts("abc", None) == []

    def test_unrelated_filtered(self):
        assert closest_texts("张三：明天上午10点开会", ["文件传输助手", "发送"]) == []

    def test_k_limit_and_dedup(self):
        assert closest_texts("开会", ["开会", "开会", "开会了", "去开会", "开会吧"], k=2) == ["开会", "开会了"]

    def test_text_absent_message_no_nearest(self):
        ok, msg = Postcondition("text_absent", {"text": "错误"}).check(None, lambda: ["正常"])
        assert ok and "最接近" not in msg


# ---------------------------------------------------------------- 模拟桌面上的新故障（端到端）
@pytest.mark.functional
@pytest.mark.parametrize("fault", ["slow_console", "post_cover"])
@pytest.mark.parametrize("task", ["T4", "C2", "C3", "C4"])
def test_v2_passes_round4_faults(tmp_path, fault, task):
    from robustness_eval import run_case
    r = run_case("v2", task, fault, 0, tmp_path)
    assert r["success"] and not r["false_success"], r.get("error")


@pytest.mark.exception
@pytest.mark.parametrize("task", ["C2", "C3"])
def test_v1_fails_slow_console(tmp_path, task):
    """v1 没有全屏回退 + keep：联系人一直被当成命令行文字过滤（诚实失败，不误报成功）"""
    from robustness_eval import run_case
    r = run_case("v1", task, "slow_console", 0, tmp_path)
    assert not r["success"] and not r["false_success"]


@pytest.mark.exception
def test_post_cover_needs_second_check(tmp_path):
    """VS Code 盖住聊天记录：第 1 次检查看不到，切回聊天窗口后第 2 次通过，且只发了一次消息"""
    from agent.basic_tasks import run_task
    from agent.complex_tasks import build_complex_tasks
    from robustness_eval import build
    agent, sim, ctx = build("v2", "post_cover", 0, tmp_path)
    task = {t.id: t for t in build_complex_tasks(ctx.work_dir)}["C2"]
    r = run_task(agent, task, ctx)
    assert r["success"] and r["goals"][0]["post"]["checks"] >= 2
    assert sim.chat["sent"] == [("张三", "明天上午10点开会"), ("李四", "收到请回复")]


# ---------------------------------------------------------------- _check_post 的次数 / 诊断（假感知器）
class _Obs:
    def __init__(self, texts, extra=None):
        self.elements = [el(t, 0, 40 * i, 100, 40 * i + 20) for i, t in enumerate(texts)]
        self.extra = extra or {}

    def texts(self):
        return [e["text"] for e in self.elements]


class _Perc:
    def __init__(self, seq, roi=True):
        self.seq, self.roi, self.calls, self.rois, self.resets = list(seq), roi, 0, [], 0
        self.focus_keywords = []
        self.ocr = object()
        from PIL import Image
        self.last_image = Image.new("RGB", (8, 8))

    def perceive(self):
        self.rois.append(self.roi)
        t = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        return _Obs(t, {"roi_window": "GUI Agent 模拟聊天"})

    def reset_cache(self):
        self.resets += 1


def _agent(perc, tmp_path, apps=None):
    from agent.agent_v2 import GUIAgentV2
    return GUIAgentV2(perc, None, app_manager=apps, trace_dir=str(tmp_path), sleep=lambda s: None, log=lambda *a: None)


def _goal():
    from agent.decomposer import Goal
    return Goal("G1", "给张三发送消息：好了", [], app_keywords=["模拟聊天"],
                postconditions=[Postcondition("text_present", {"text": "张三：好了"})])


@pytest.mark.functional
class TestCheckPost:
    def test_third_check_full_screen(self, tmp_path):
        p = _Perc([["发送"], ["发送"], ["我 → 张三：好了"]])
        r = _agent(p, tmp_path)._check_post(_goal())
        assert r["ok"] and r["checks"] == 3 and p.rois == [True, True, False] and p.roi is True

    def test_passes_first_check(self, tmp_path):
        p = _Perc([["我 → 张三：好了"]])
        r = _agent(p, tmp_path)._check_post(_goal())
        assert r["ok"] and r["checks"] == 1 and p.resets == 0

    def test_failure_diagnosis_and_screenshot(self, tmp_path):
        p = _Perc([["联系人", "张三好"]])
        r = _agent(p, tmp_path)._check_post(_goal())
        msg = r["results"][0]["message"]
        assert not r["ok"] and r["checks"] == 3 and "最接近的" in msg and "识别全屏" in msg
        assert (tmp_path / "post_fail_G1.png").exists() and r["screenshot"].endswith("post_fail_G1.png")
        import json
        d = json.loads((tmp_path / "post_fail_G1.json").read_text(encoding="utf-8"))
        assert [e["text"] for e in d["elements"]] == ["联系人", "张三好"] and d["extra"]["roi_window"]

    def test_focus_keywords_set_to_goal_app(self, tmp_path):
        p = _Perc([["我 → 张三：好了"]])
        _agent(p, tmp_path)._check_post(_goal())
        assert p.focus_keywords == ["模拟聊天"]

    def test_refocus_before_second_check(self, tmp_path):
        from control.app_manager import AppManager
        from fakes import FakeWindowProvider
        wp = FakeWindowProvider()
        chat = wp.add("GUI Agent 模拟聊天")
        wp.add("欢迎 - Visual Studio Code")
        apps = AppManager(windows=wp)
        p = _Perc([["发送"], ["我 → 张三：好了"]])
        r = _agent(p, tmp_path, apps)._check_post(_goal())
        assert r["ok"] and r["checks"] == 2 and wp.active is chat


@pytest.mark.boundary
class TestCheckPostBoundary:
    def test_post_checks_one(self, tmp_path):
        p = _Perc([["发送"], ["我 → 张三：好了"]])
        a = _agent(p, tmp_path)
        a.post_checks = 1
        r = a._check_post(_goal())
        assert not r["ok"] and r["checks"] == 1

    def test_roi_restored_after_failure(self, tmp_path):
        p = _Perc([["x"]])
        _agent(p, tmp_path)._check_post(_goal())
        assert p.roi is True

    def test_roi_off_perceiver_untouched(self, tmp_path):
        p = _Perc([["x"], ["x"], ["x"]], roi=False)
        r = _agent(p, tmp_path)._check_post(_goal())
        assert p.rois == [False, False, False] and "识别全屏" in r["scope"]

    def test_roi_scope_named_when_roi_on(self, tmp_path):
        p = _Perc([["x"]])
        a = _agent(p, tmp_path)
        a.post_checks = 2
        r = a._check_post(_goal())
        assert "识别前台窗口「GUI Agent 模拟聊天」" in r["scope"]

    def test_no_postconditions(self, tmp_path):
        from agent.decomposer import Goal
        assert _agent(_Perc([["x"]]), tmp_path)._check_post(Goal("G", "d", []))["ok"]

    def test_no_trace_dir_no_screenshot(self, tmp_path):
        from agent.agent_v2 import GUIAgentV2
        p = _Perc([["x"]])
        a = GUIAgentV2(p, None, trace_dir=None, sleep=lambda s: None, log=lambda *a: None)
        r = a._check_post(_goal())
        assert not r["ok"] and "screenshot" not in r
