"""第6周 Windows 真机问题修复（2026-12-04）

真机 complex_tasks --engine v2：C3 0/3、C4 0/3。在云端真实 EasyOCR 上复现出两个根因：
  1. C4：EasyOCR 把联系人“王五”识别成“壬五”（形近字），规则匹配分数 0.45 < 0.6 → “屏幕上没有找到王五”
  2. C3：消息已经发出，但聊天记录“我 → 张三：天气已查好”被 OCR 在全角冒号处拆成“>张三”“天气已查好”两个元素，
     完成检查逐个元素匹配“张三：天气已查好”→ 误判失败（任务检查器读日志却说已发送，两者矛盾）
修复：grounding/完成检查/纠错词表支持形近字；完成检查额外按“同一行拼接”的整行文字匹配。
"""
import pytest

from agent.action_validator import fallback_action
from agent.grounding import Grounder, OCR_CONFUSABLES, fold_confusables, match_score
from agent.verifier import Postcondition, check_postconditions, line_texts, text_matches
from perception.perceiver_v2 import correct_text


def el(text, x1, y1, x2, y2):
    return {"text": text, "bbox": [x1, y1, x2, y2], "confidence": 0.9}


# ---------------------------------------------------------------- 形近字
@pytest.mark.functional
class TestConfusables:
    @pytest.mark.parametrize("ocr,want", [("壬五", "王五"), ("天气己查好", "天气已查好"), ("天气巳查好", "天气已查好"),
                                          ("末读", "未读"), ("曰期", "日期"), ("〇K", "0K")])
    def test_fold_equal(self, ocr, want):
        assert fold_confusables(ocr) == fold_confusables(want)

    def test_match_score_lookalike_high(self):
        assert match_score("王五", "壬五") == 0.95

    def test_exact_beats_lookalike(self):
        r = Grounder().rank("王五", [el("壬五", 0, 0, 10, 10), el("王五", 0, 20, 10, 30)])
        assert r[0][1]["text"] == "王五"

    def test_fallback_clicks_lookalike_contact(self):
        a = fallback_action("点击联系人“王五”", [el("张三", 0, 0, 40, 20), el("壬五", 0, 100, 40, 120)])
        assert a and a["action_type"] == "click" and a["target_text"] == "壬五"

    def test_correct_text_two_char_lookalike(self):
        assert correct_text("壬五", ["王五"]) == "王五"

    def test_correct_text_lookalike_long(self):
        assert correct_text("天气己查好", ["天气已查好"]) == "天气已查好"

    def test_text_matches_lookalike_short(self):
        assert text_matches("张三：好了己", "我→张三:好了已")

    def test_text_matches_lookalike_in_line(self):
        assert text_matches("王五：计算器已打开", "我 → 壬五：计算器己打开")


@pytest.mark.boundary
class TestConfusablesBoundary:
    def test_different_name_still_rejected(self):
        """三/王 不是形近字：“张王”不能当成“张三”"""
        assert match_score("张三", "张王") < 0.6

    def test_fallback_does_not_click_wrong_contact(self):
        assert fallback_action("点击联系人“张三”", [el("张王", 0, 0, 40, 20)]) is None

    def test_correct_text_no_change_when_exact(self):
        assert correct_text("王五", ["王五", "壬五"]) is None

    def test_correct_text_short_nonconfusable(self):
        assert correct_text("张王", ["张三"]) is None

    def test_fold_empty(self):
        assert fold_confusables("") == "" and fold_confusables(None) == ""

    def test_table_maps_to_common_char(self):
        assert all(len(k) == 1 and len(v) == 1 and k != v for k, v in OCR_CONFUSABLES.items())

    def test_fold_idempotent(self):
        s = "壬己巳末士曰入夭囗〇"
        assert fold_confusables(fold_confusables(s)) == fold_confusables(s)

    def test_short_message_not_fuzzy(self):
        assert not text_matches("张三：好", "我 → 张王：好")


# ---------------------------------------------------------------- 同一行拼接
@pytest.mark.functional
class TestLineTexts:
    def test_split_history_line_joined(self):
        els = [el(">张三", 300, 100, 360, 125), el("天气已查好", 368, 100, 480, 125)]
        assert line_texts(els) == [">张三天气已查好"]

    def test_joined_line_matches_postcondition(self):
        els = [el("我 > 张三", 300, 100, 380, 125), el("天气已查好", 390, 101, 500, 126)]
        assert any(text_matches("张三：天气已查好", t) for t in line_texts(els))

    def test_order_by_x(self):
        els = [el("天气已查好", 368, 100, 480, 125), el(">张三", 300, 100, 360, 125)]
        assert line_texts(els) == [">张三天气已查好"]

    def test_two_lines_separate(self):
        els = [el(">张三", 300, 100, 360, 125), el("第一条", 368, 100, 450, 125),
               el(">李四", 300, 140, 360, 165), el("第二条", 368, 140, 450, 165)]
        assert line_texts(els) == [">张三第一条", ">李四第二条"]

    def test_single_elements_not_returned(self):
        assert line_texts([el("张三", 0, 0, 40, 20), el("李四", 0, 60, 40, 80)]) == []

    def test_slight_vertical_jitter(self):
        els = [el(">张三", 300, 100, 360, 125), el("明天开会", 368, 104, 470, 129)]
        assert line_texts(els) == [">张三明天开会"]


@pytest.mark.boundary
class TestLineTextsBoundary:
    def test_far_apart_not_joined(self):
        """同一高度但隔得很远（左侧联系人列表 vs 右侧聊天区）不拼"""
        els = [el("王五", 20, 200, 70, 225), el("天气已查好", 600, 200, 720, 225)]
        assert line_texts(els) == []

    def test_header_not_joined_with_input(self):
        """“当前聊天：张三”（标题行）和输入框里的文字在不同行：不能拼出假的“张三：消息”"""
        els = [el("当前聊天：张三", 300, 20, 460, 45), el("消息内容", 300, 520, 390, 545),
               el("天气已查好", 400, 520, 520, 545)]
        assert not any(text_matches("张三：天气已查好", t) for t in line_texts(els))

    def test_gap_ratio_respected(self):
        els = [el("A", 0, 0, 20, 20), el("B", 61, 0, 80, 20)]
        assert line_texts(els, gap_ratio=2.0) == [] and line_texts(els, gap_ratio=3.0) == ["AB"]

    def test_empty(self):
        assert line_texts([]) == [] and line_texts(None) == []

    def test_bad_elements_ignored(self):
        assert line_texts([{"text": "x"}, {"text": "", "bbox": [0, 0, 1, 1]}, "junk",
                           el(">张三", 0, 0, 40, 20), el("好", 44, 0, 60, 20)]) == [">张三好"]

    def test_three_fragments(self):
        els = [el("我", 0, 0, 16, 20), el(">张三", 20, 0, 70, 20), el("天气已查好", 74, 0, 170, 20)]
        assert line_texts(els) == ["我>张三天气已查好"]


# ---------------------------------------------------------------- 完成检查端到端（不需要屏幕）
@pytest.mark.functional
class TestPostconditionSplitLine:
    def test_text_present_with_joined_lines(self):
        els = [el(">张三", 300, 100, 360, 125), el("天气已查好", 368, 100, 480, 125)]
        texts = [e["text"] for e in els] + line_texts(els)
        r = check_postconditions([Postcondition("text_present", {"text": "张三：天气已查好"})], None, lambda: texts)
        assert r["ok"]

    def test_text_present_fails_without_join(self):
        """修复前的行为：逐个元素匹配就找不到（说明拼接是必要的）"""
        els = [el(">张三", 300, 100, 360, 125), el("天气已查好", 368, 100, 480, 125)]
        r = check_postconditions([Postcondition("text_present", {"text": "张三：天气已查好"})], None,
                                 lambda: [e["text"] for e in els])
        assert not r["ok"]

    def test_text_absent_still_sees_joined(self):
        els = [el(">张三", 300, 100, 360, 125), el("错误", 368, 100, 420, 125)]
        texts = [e["text"] for e in els] + line_texts(els)
        assert not check_postconditions([Postcondition("text_absent", {"text": "张三：错误"})], None,
                                        lambda: texts)["ok"]


# ---------------------------------------------------------------- v2 闭环 + 新故障（模拟桌面）
@pytest.mark.functional
@pytest.mark.parametrize("fault", ["ocr_lookalike", "ocr_split_line"])
@pytest.mark.parametrize("task", ["T4", "C2", "C3", "C4"])
def test_v2_passes_real_device_faults(tmp_path, fault, task):
    from robustness_eval import run_case
    r = run_case("v2", task, fault, 0, tmp_path)
    assert r["success"] and not r["false_success"], r.get("error")


@pytest.mark.exception
def test_split_line_fault_produces_two_elements(tmp_path):
    from fault_desktop import FaultyDesktop
    sim = FaultyDesktop(tmp_path, faults=("ocr_split_line",))
    sim.chat_log.write_text("", encoding="utf-8")
    apps = sim.app_manager()
    apps.open("模拟聊天")
    sim.chat["selected"] = "张三"
    sim.chat["history"].append("我 → 张三：天气已查好")
    img = sim.capture_full_screen(save=False)
    p = tmp_path / "f.png"
    img.save(p)
    texts = [r["text"] for r in sim.detect(str(p))]
    assert "我 → 张三" in texts and "天气已查好" in texts and "我 → 张三：天气已查好" not in texts


@pytest.mark.exception
def test_lookalike_fault_changes_contact(tmp_path):
    from fault_desktop import FaultyDesktop
    sim = FaultyDesktop(tmp_path, faults=("ocr_lookalike",))
    sim.app_manager().open("模拟聊天")
    img = sim.capture_full_screen(save=False)
    p = tmp_path / "f.png"
    img.save(p)
    texts = [r["text"] for r in sim.detect(str(p))]
    assert "壬五" in texts and "王五" not in texts
