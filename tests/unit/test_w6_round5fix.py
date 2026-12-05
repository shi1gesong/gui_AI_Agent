"""第6周第五轮真机问题（2026-12-05）：pytest 7/8，complex_tasks 15/18，只剩 C5（0/3）。

现象：消息已经发出、聊天窗口在最前面，但完成检查 3 次都说屏幕上没有“张三：加载慢也能发出”。
用户发来的失败截图上用真实 EasyOCR 复现：这一行被识别成“我一张三:  加载慢也能发出”（箭头 → 认成“一”），
置信度 0.299，低于感知的过滤阈值 0.3，被整行丢掉。
修复：低于阈值（但 ≥ 0.1）的文字单独保留在 obs.extra["low_confidence"]，只给完成检查用，不参与点击定位。
"""
import json

import pytest
from PIL import Image

from perception.perceiver_v2 import PerceiverV2

LINE = "我一张三:  加载慢也能发出"


class _Cap:
    def __init__(self, tmp):
        self.save_dir = str(tmp)

    def capture_full_screen(self, monitor_index=1, save=False):
        return Image.new("RGB", (1280, 720), (255, 255, 255))


class _OCR:
    def __init__(self, items):
        self.items = items

    def detect(self, path):
        return [dict(i) for i in self.items]


def _r(text, x1, y1, x2, y2, conf):
    return {"text": text, "bbox": [x1, y1, x2, y2], "confidence": conf}


ITEMS = [_r("张三", 100, 180, 160, 210, 0.96), _r(LINE, 290, 172, 560, 202, 0.299),
         _r("发送", 890, 620, 950, 650, 0.25), _r("噪", 10, 10, 20, 20, 0.05)]


def _perc(tmp, items=ITEMS, **kw):
    p = PerceiverV2(capture=_Cap(tmp), ocr=_OCR(items), logical_size_fn=lambda: (1280, 720), widgets=False,
                    cache=False, incremental=False, merge=False, **kw)
    return p


@pytest.mark.functional
class TestLowConfidenceKept:
    def test_low_line_in_extra(self, tmp_path):
        o = _perc(tmp_path).perceive()
        assert LINE in [e["text"] for e in o.extra["low_confidence"]]

    def test_low_not_in_elements(self, tmp_path):
        """低置信度文字不参与点击定位"""
        o = _perc(tmp_path).perceive()
        assert o.texts() == ["张三"]

    def test_below_floor_dropped(self, tmp_path):
        o = _perc(tmp_path).perceive()
        assert "噪" not in [e["text"] for e in o.extra["low_confidence"]]

    def test_low_has_confidence_and_bbox(self, tmp_path):
        e = next(e for e in _perc(tmp_path).perceive().extra["low_confidence"] if e["text"] == LINE)
        assert e["confidence"] == 0.299 and e["bbox"] == [290, 172, 560, 202]

    def test_postcondition_matches_low_line(self, tmp_path):
        from agent.verifier import text_matches
        o = _perc(tmp_path).perceive()
        assert any(text_matches("张三：加载慢也能发出", e["text"]) for e in o.extra["low_confidence"])

    def test_low_text_corrected_by_lexicon(self, tmp_path):
        p = _perc(tmp_path, items=[_r("壬五", 100, 100, 150, 120, 0.2)])
        p.add_words(["王五"])
        assert [e["text"] for e in p.perceive().extra["low_confidence"]] == ["王五"]


@pytest.mark.boundary
class TestLowConfidenceBoundary:
    def test_disabled_with_none(self, tmp_path):
        p = _perc(tmp_path)
        p.low_confidence = None
        assert p.perceive().extra["low_confidence"] == []

    def test_floor_equal_to_threshold_disabled(self, tmp_path):
        p = _perc(tmp_path)
        p.low_confidence = p.min_confidence
        assert p.perceive().extra["low_confidence"] == []

    def test_exactly_threshold_is_normal_element(self, tmp_path):
        p = _perc(tmp_path, items=[_r("发送", 890, 620, 950, 650, 0.3)])
        o = p.perceive()
        assert o.texts() == ["发送"] and o.extra["low_confidence"] == []

    def test_low_filtered_by_region(self, tmp_path):
        p = _perc(tmp_path, roi=False)
        p.region_fn = lambda prefer=None: {"include": None, "exclude": [[280, 160, 600, 220]]}
        assert LINE not in [e["text"] for e in p.perceive().extra["low_confidence"]]

    def test_low_kept_inside_foreground_keep(self, tmp_path):
        p = _perc(tmp_path, roi=False)
        p.focus_keywords = ["模拟聊天"]
        p.region_fn = lambda prefer=None: {"include": [80, 80, 990, 710], "exclude": [[60, 100, 1270, 715]],
                                           "keep": [[80, 80, 990, 710]], "title": "GUI Agent 模拟聊天"}
        assert LINE in [e["text"] for e in p.perceive().extra["low_confidence"]]

    def test_empty_ocr(self, tmp_path):
        assert _perc(tmp_path, items=[]).perceive().extra["low_confidence"] == []


# ---------------------------------------------------------------- Agent：完成检查用低置信度文字
@pytest.mark.functional
class TestAgentUsesLowConfidence:
    def _agent(self, p, tmp_path):
        from agent.agent_v2 import GUIAgentV2
        return GUIAgentV2(p, None, trace_dir=str(tmp_path / "tr"), sleep=lambda s: None, log=lambda *a: None)

    def _goal(self):
        from agent.decomposer import Goal
        from agent.verifier import Postcondition
        return Goal("G1", "给张三发送消息：加载慢也能发出", [], app_keywords=["模拟聊天"],
                    postconditions=[Postcondition("text_present", {"text": "张三：加载慢也能发出"})])

    def test_texts_fn_includes_low(self, tmp_path):
        texts = self._agent(_perc(tmp_path), tmp_path)._texts_fn()()
        assert LINE in texts and "张三" in texts

    def test_check_post_passes_first_time(self, tmp_path):
        r = self._agent(_perc(tmp_path), tmp_path)._check_post(self._goal())
        assert r["ok"] and r["checks"] == 1

    def test_check_post_fails_without_low(self, tmp_path):
        """修复前的行为：低置信度整行被丢掉 → 检查失败"""
        p = _perc(tmp_path)
        p.low_confidence = None
        r = self._agent(p, tmp_path)._check_post(self._goal())
        assert not r["ok"]

    def test_split_low_fragments_joined(self, tmp_path):
        items = [_r("我一张三", 290, 172, 380, 202, 0.25), _r("加载慢也能发出", 388, 172, 560, 202, 0.28)]
        r = self._agent(_perc(tmp_path, items=items), tmp_path)._check_post(self._goal())
        assert r["ok"]

    def test_failure_json_lists_low(self, tmp_path):
        p = _perc(tmp_path, items=[_r("别的", 290, 172, 380, 202, 0.2)])
        r = self._agent(p, tmp_path)._check_post(self._goal())
        d = json.loads((tmp_path / "tr" / "post_fail_G1.json").read_text(encoding="utf-8"))
        assert not r["ok"] and d["low_confidence"][0]["text"] == "别的"


@pytest.mark.exception
def test_low_conf_text_not_clickable(tmp_path):
    """只有低置信度的“发送”时，规则决策不会去点它（宁可报找不到，也不点不可靠的位置）"""
    from agent.action_validator import fallback_action
    o = _perc(tmp_path).perceive()
    assert fallback_action("点击“发送”", o.elements) is None


# ---------------------------------------------------------------- 模拟桌面：ocr_low_conf 故障
@pytest.mark.functional
@pytest.mark.parametrize("task", ["T4", "C2", "C3", "C4"])
def test_v2_passes_ocr_low_conf(tmp_path, task):
    from robustness_eval import run_case
    r = run_case("v2", task, "ocr_low_conf", 0, tmp_path)
    assert r["success"] and not r["false_success"], r.get("error")


@pytest.mark.exception
def test_low_conf_fault_lowers_history_confidence(tmp_path):
    from fault_desktop import FaultyDesktop
    sim = FaultyDesktop(tmp_path, faults=("ocr_low_conf",))
    sim.app_manager().open("模拟聊天")
    sim.chat["selected"] = "张三"
    sim.chat["history"].append("我 → 张三：好")
    img = sim.capture_full_screen(save=False)
    p = tmp_path / "f.png"
    img.save(p)
    rows = {r["text"]: r["confidence"] for r in sim.detect(str(p))}
    assert rows.get("我 一 张三：好") == 0.29 and rows.get("发送") == 0.93
