"""第7周：20 任务测试集的定义、拆解、客观检查器、指标汇总"""
import json

import pytest

from agent.decomposer import Decomposer, split_clauses
from agent.eval_tasks import (APPS, LEVELS, MSG, EvalTask, aggregate, build_eval_tasks, check_all,
                              error_class_counts, make_check_file_contains, make_check_sent, make_check_window,
                              row_from_result, select_tasks, summary_markdown, wilson, write_rows)
from agent.planner import RulePlanner, strip_tail
from control.app_manager import AppManager

TASKS = build_eval_tasks()
BY_ID = {t.id: t for t in TASKS}
IDS = [t.id for t in TASKS]


# ---------------- 测试集结构 ----------------
@pytest.mark.functional
def test_exactly_20_tasks():
    assert len(TASKS) == 20 and IDS == [f"W{i:02d}" for i in range(1, 21)]


@pytest.mark.functional
def test_level_distribution():
    from collections import Counter
    assert Counter(t.level for t in TASKS) == {"L1": 6, "L2": 7, "L3": 7}


@pytest.mark.functional
def test_every_app_category_covered():
    assert {t.app for t in TASKS} == set(APPS)


@pytest.mark.functional
def test_names_and_instructions_unique():
    assert len({t.name for t in TASKS}) == 20
    assert len({t.instruction for t in TASKS}) == 20


@pytest.mark.functional
def test_l1_tasks_need_no_ocr():
    assert not any(t.needs_ocr for t in TASKS if t.level == "L1")


@pytest.mark.functional
def test_interference_tasks_have_sim_faults():
    assert BY_ID["W19"].sim_faults == ("slow_load",) and BY_ID["W20"].sim_faults == ("popup_on_select",)
    assert all(not t.sim_faults for t in TASKS if t.id not in ("W19", "W20"))


@pytest.mark.functional
def test_l3_tasks_are_harder():
    for t in TASKS:
        if t.level == "L3":
            assert t.goals >= 2 or "干扰" in t.tags or t.goals >= 4 or t.sim_faults


@pytest.mark.functional
def test_work_dir_used_for_files(tmp_path):
    ts = {t.id: t for t in build_eval_tasks(tmp_path)}
    for tid in ("W04", "W13", "W14"):
        assert str(tmp_path) in ts[tid].instruction


# ---------------- 每个任务都能被规则拆解，目标数与定义一致 ----------------
def _dec():
    apps = AppManager(spawn=lambda *a, **k: None, startfile=lambda *a: None, windows=None, search_paths=[])
    return Decomposer(RulePlanner(app_resolver=apps.resolve_app), mode="rule")


@pytest.mark.functional
@pytest.mark.parametrize("tid", IDS)
def test_task_decomposes_by_template(tid):
    g = _dec().decompose(BY_ID[tid].instruction)
    assert g.source.startswith("template"), g.source
    assert len(g.goals) == BY_ID[tid].goals


@pytest.mark.functional
@pytest.mark.parametrize("tid", ["W09", "W10", "W11", "W16", "W17", "W18", "W19", "W20"])
def test_message_content_kept_verbatim(tid):
    to, text = MSG[tid]
    plan = _dec().decompose(BY_ID[tid].instruction).to_plan()
    assert any(f"“{text}”" in s for s in plan.subtasks), plan.subtasks
    assert any(f"“{to}”" in s for s in plan.subtasks)


# ---------------- 第7周发现：消息末尾的“!”被当成句末标点吞掉 ----------------
@pytest.mark.boundary
@pytest.mark.parametrize("raw, expect", [
    ("打开浏览器！", "打开浏览器"), ("打开浏览器!", "打开浏览器"), ("打开浏览器。", "打开浏览器"),
    ("打开浏览器.", "打开浏览器"), ("给李四发送消息：好的!", "给李四发送消息：好的!"),
    ("给李四发送消息：好的！", "给李四发送消息：好的！"), ("给李四发送消息：好的。", "给李四发送消息：好的"),
    ("给张三发消息: v2.0.", "给张三发消息: v2.0."), ("  关闭计算器  ", "关闭计算器"), ("", ""),
    ("给张三发消息：真的吗？", "给张三发消息：真的吗？"), ("打开记事本!!", "打开记事本"),
])
def test_strip_tail(raw, expect):
    assert strip_tail(raw) == expect


@pytest.mark.boundary
def test_exclamation_kept_in_plan():
    plan = _dec().decompose("给李四发送消息：代码已提交!").to_plan()
    assert any("“代码已提交!”" in s for s in plan.subtasks), plan.subtasks


@pytest.mark.boundary
def test_exclamation_kept_in_last_clause():
    plan = _dec().decompose("打开计算器，然后给张三发送消息：好的！").to_plan()
    assert any("“好的！”" in s for s in plan.subtasks), plan.subtasks


@pytest.mark.boundary
def test_split_clauses_still_strips_plain_command():
    assert split_clauses("打开计算器，然后关闭计算器！") == ["打开计算器", "关闭计算器"]


@pytest.mark.boundary
def test_rule_planner_keeps_exclamation():
    p = RulePlanner().match("给王五发送消息：收到!")
    assert p is not None and p.params["message"] == "收到!"


# ---------------- 检查器 ----------------
class _Win:
    def __init__(self, title):
        self.title = title


class _Apps:
    def __init__(self, titles=()):
        self.titles = list(titles)

    def find_windows(self, keys):
        return [_Win(t) for t in self.titles if any(k.lower() in t.lower() for k in keys)]

    def active_title(self):
        return self.titles[-1] if self.titles else ""


class _Ctx:
    def __init__(self, tmp, titles=(), sends=()):
        self.apps = _Apps(titles)
        self.work_dir = tmp
        self.chat_log = tmp / "chat.jsonl"
        self.chat_log.write_text("".join(json.dumps({"event": "send", "to": a, "text": b}, ensure_ascii=False) + "\n"
                                         for a, b in sends), encoding="utf-8")


@pytest.mark.functional
def test_check_window_pass_and_fail(tmp_path):
    c = make_check_window(["计算器"], "计算器")
    assert c(_Ctx(tmp_path, ["计算器"]))[0]
    assert not c(_Ctx(tmp_path, ["记事本"]))[0]


@pytest.mark.functional
def test_check_sent_exact(tmp_path):
    c = make_check_sent([("张三", "你好")])
    assert c(_Ctx(tmp_path, sends=[("张三", "你好")]))[0]


@pytest.mark.exception
def test_check_sent_wrong_person(tmp_path):
    ok, msg = make_check_sent([("张三", "你好")])(_Ctx(tmp_path, sends=[("李四", "你好")]))
    assert not ok and "缺少" in msg


@pytest.mark.exception
def test_check_sent_duplicate_counts_as_failure(tmp_path):
    ok, msg = make_check_sent([("张三", "你好")])(_Ctx(tmp_path, sends=[("张三", "你好"), ("张三", "你好")]))
    assert not ok and "多发" in msg


@pytest.mark.boundary
def test_check_sent_duplicate_allowed_when_not_exact(tmp_path):
    assert make_check_sent([("张三", "你好")], exact_count=False)(
        _Ctx(tmp_path, sends=[("张三", "你好"), ("张三", "你好")]))[0]


@pytest.mark.exception
def test_check_sent_lost_exclamation_fails(tmp_path):
    """W11 的消息必须原样带“!”——修复前 Agent 会发出不带“!”的版本"""
    to, text = MSG["W11"]
    assert not BY_ID["W11"].check(_Ctx(tmp_path, sends=[(to, text.rstrip("!"))]))[0]
    assert BY_ID["W11"].check(_Ctx(tmp_path, sends=[(to, text)]))[0]


@pytest.mark.exception
def test_check_sent_empty_log(tmp_path):
    ctx = _Ctx(tmp_path)
    ctx.chat_log.unlink()
    assert not make_check_sent([("张三", "x")])(ctx)[0]


@pytest.mark.functional
def test_check_two_messages(tmp_path):
    assert BY_ID["W15"].check(_Ctx(tmp_path, sends=MSG["W15"]))[0]
    assert not BY_ID["W15"].check(_Ctx(tmp_path, sends=MSG["W15"][:1]))[0]


@pytest.mark.functional
def test_check_file_contains(tmp_path):
    (tmp_path / "a.txt").write_text("前缀 第7周评估记录", encoding="utf-8")
    assert make_check_file_contains("a.txt", "第7周评估记录")(_Ctx(tmp_path))[0]
    assert not make_check_file_contains("a.txt", "别的")(_Ctx(tmp_path))[0]


@pytest.mark.exception
def test_check_file_missing(tmp_path):
    ok, msg = make_check_file_contains("nope.txt", "x")(_Ctx(tmp_path))
    assert not ok and "不含" in msg


@pytest.mark.functional
def test_check_file_closed_requirement(tmp_path):
    (tmp_path / "n.txt").write_text("内容", encoding="utf-8")
    c = make_check_file_contains("n.txt", "内容", closed=True)
    assert c(_Ctx(tmp_path))[0]
    ok, msg = c(_Ctx(tmp_path, ["n.txt - 记事本"]))
    assert not ok and "仍在" in msg


@pytest.mark.functional
def test_check_all_combines(tmp_path):
    a = lambda ctx: (True, "A")  # noqa: E731
    b = lambda ctx: (False, "B")  # noqa: E731
    assert check_all(a, a)(None) == (True, "A；A")
    assert check_all(a, b)(None)[0] is False


@pytest.mark.functional
def test_w18_check_needs_all_three(tmp_path):
    to, text = MSG["W18"]
    ok_ctx = _Ctx(tmp_path, ["天气预报 - 搜索 - Microsoft Edge"], sends=[(to, text)])
    assert BY_ID["W18"].check(ok_ctx)[0]
    assert not BY_ID["W18"].check(_Ctx(tmp_path, ["天气预报 - 搜索 - Microsoft Edge", "计算器"], sends=[(to, text)]))[0]
    assert not BY_ID["W18"].check(_Ctx(tmp_path, ["必应 - Microsoft Edge"], sends=[(to, text)]))[0]


@pytest.mark.functional
def test_w08_english_query_check(tmp_path):
    assert BY_ID["W08"].check(_Ctx(tmp_path, ["GUI agent - 搜索 - Microsoft Edge"]))[0]
    assert not BY_ID["W08"].check(_Ctx(tmp_path, ["必应 - Microsoft Edge"]))[0]


@pytest.mark.functional
def test_w12_check_calc_closed(tmp_path):
    assert BY_ID["W12"].check(_Ctx(tmp_path, ["记事本"]))[0]
    assert not BY_ID["W12"].check(_Ctx(tmp_path, ["计算器"]))[0]


# ---------------- 任务筛选 ----------------
@pytest.mark.functional
def test_select_only():
    assert [t.id for t in select_tasks(TASKS, only="w09, W19")] == ["W09", "W19"]


@pytest.mark.functional
def test_select_level():
    assert len(select_tasks(TASKS, level="L1")) == 6 and len(select_tasks(TASKS, level="L2,L3")) == 14


@pytest.mark.functional
def test_select_app():
    assert {t.id for t in select_tasks(TASKS, app="跨应用")} == {"W16", "W17", "W18"}


@pytest.mark.exception
def test_select_unknown_task():
    with pytest.raises(ValueError):
        select_tasks(TASKS, only="W99")


@pytest.mark.exception
def test_select_unknown_level():
    with pytest.raises(ValueError):
        select_tasks(TASKS, level="L9")


@pytest.mark.boundary
def test_select_nothing_filters_nothing():
    assert len(select_tasks(TASKS)) == 20


# ---------------- 指标 ----------------
def _row(task="W01", level="L1", app="浏览器", success=True, sec=2.0, attempts=2, failed=0, engine="v2", **kw):
    r = {"task": task, "name": "x", "level": level, "app": app, "success": success, "sec": sec, "attempts": attempts,
         "failed_attempts": failed, "false_success": False, "retries": failed, "steps": attempts,
         "engine": engine, "error": "" if success else "错", "error_classes": ""}
    r.update(kw)
    return r


@pytest.mark.functional
def test_aggregate_rates():
    rows = [_row(), _row(success=False, failed=1, sec=4.0), _row(level="L2")]
    a = aggregate(rows, "level")
    assert a["L1"]["n"] == 2 and a["L1"]["success_rate"] == 0.5
    assert a["L1"]["avg_sec"] == 3.0 and a["L1"]["avg_sec_success"] == 2.0
    assert a["L1"]["step_error_rate"] == 0.25 and a["L1"]["runs_with_error"] == 0.5


@pytest.mark.boundary
def test_aggregate_zero_attempts():
    a = aggregate([_row(attempts=0)], "level")
    assert a["L1"]["step_error_rate"] == 0.0


@pytest.mark.boundary
def test_aggregate_empty():
    assert aggregate([], "level") == {}


@pytest.mark.functional
def test_error_class_counts():
    c = error_class_counts([_row(error_classes="popup:2;target_not_found:1"), _row(error_classes="popup:1")])
    assert c == {"popup": 3, "target_not_found": 1}


@pytest.mark.boundary
def test_error_class_counts_empty_and_bare():
    assert error_class_counts([_row(), _row(error_classes="no_effect")]) == {"no_effect": 1}


@pytest.mark.functional
@pytest.mark.parametrize("k, n, lo, hi", [(20, 20, 0.83, 1.0), (0, 20, 0.0, 0.17), (10, 20, 0.29, 0.71)])
def test_wilson_interval(k, n, lo, hi):
    a, b = wilson(k, n)
    assert a == pytest.approx(lo, abs=0.01) and b == pytest.approx(hi, abs=0.01)


@pytest.mark.boundary
def test_wilson_zero_n():
    assert wilson(0, 0) == (0.0, 0.0)


@pytest.mark.functional
def test_summary_markdown_sections():
    rows = [_row(), _row(task="W09", level="L2", app="聊天", success=False, failed=2, error_classes="popup:2")]
    md = summary_markdown(rows)
    for s in ("总成功率 1/2", "按难度", "按应用", "按任务", "错误类型", "popup", "W09"):
        assert s in md
    assert all("_all" not in r for r in rows)


@pytest.mark.functional
def test_row_from_result_v2():
    t = BY_ID["W09"]
    r = {"success": True, "check": {"ok": True}, "reflection": {"is_complete": True}, "sec": 3.21,
         "steps": [{"ok": True, "attempts": [{"ok": False}, {"ok": True}]}, {"ok": True, "attempts": [{"ok": True}]}],
         "robustness": {"retries": 1, "recoveries": 0, "error_classes": {"popup": 1}}}
    row = row_from_result(t, r, engine="v2")
    assert row["success"] and row["attempts"] == 3 and row["failed_attempts"] == 1
    assert row["error_classes"] == "popup:1" and row["level"] == "L2" and row["engine"] == "v2"


@pytest.mark.exception
def test_row_from_result_false_success():
    row = row_from_result(BY_ID["W09"], {"success": False, "check": {"ok": False, "message": "没发"},
                                         "reflection": {"is_complete": True}, "steps": []})
    assert row["false_success"] and row["error"] == "没发"


@pytest.mark.exception
def test_row_from_result_setup_error():
    row = row_from_result(BY_ID["W05"], {"success": False, "error": "setup 失败: x", "steps": []})
    assert not row["success"] and row["error"].startswith("setup") and row["attempts"] == 0


@pytest.mark.functional
def test_write_rows_utf8_bom(tmp_path):
    p = tmp_path / "x" / "r.csv"
    write_rows([_row()], p)
    assert p.read_bytes().startswith(b"\xef\xbb\xbf")


@pytest.mark.boundary
def test_write_rows_empty(tmp_path):
    write_rows([], tmp_path / "e.csv")
    assert (tmp_path / "e.csv").exists()


@pytest.mark.functional
def test_eval_task_dataclass_defaults():
    t = EvalTask("X", "n", "L1", "浏览器", "打开浏览器", lambda c: (True, ""))
    assert t.goals == 1 and not t.needs_ocr and t.sim_faults == () and t.tags == []


@pytest.mark.functional
def test_levels_constant():
    assert LEVELS == ("L1", "L2", "L3")


@pytest.mark.functional
def test_row_from_result_v1_errors_classified():
    """v1 没有 robustness.error_classes：用同一个分类器补上，v1/v2 的错误类型统计口径一致"""
    r = {"success": False, "check": {"ok": False}, "steps": [
        {"ok": False, "attempts": [{"ok": False, "error": "LookupError: 屏幕上找不到输入框「消息内容」"},
                                   {"ok": False, "error": "截图失败: 模拟 mss 抓屏错误"}]}]}
    row = row_from_result(BY_ID["W09"], r, engine="v1")
    assert row["error_classes"] == "perception:1;target_not_found:1"
