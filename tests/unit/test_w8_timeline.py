"""第8周：演示场景定义、时间线、字幕（SRT）与分镜稿"""
import json

import pytest

from demo.scenes import DEFAULT_SCENES, DemoScene, select_scenes
from demo.timeline import (ERROR_CN, KEY_EVENTS, Timeline, event_caption, srt_time, storyboard_markdown,
                           to_srt)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def ev(kind, ts, **kw):
    return {"event": kind, "ts": ts, **kw}


# ---------------- 场景 ----------------
@pytest.mark.functional
def test_six_default_scenes_in_order():
    assert [s.id for s in DEFAULT_SCENES] == ["S1", "S2", "S3", "S4", "S5", "S6"]


@pytest.mark.functional
def test_scenes_reference_existing_eval_tasks():
    from agent.eval_tasks import build_eval_tasks
    ids = {t.id for t in build_eval_tasks()}
    assert all(s.task_id in ids for s in DEFAULT_SCENES)


@pytest.mark.functional
def test_scenes_cover_all_difficulty_levels():
    from agent.eval_tasks import build_eval_tasks
    lv = {t.id: t.level for t in build_eval_tasks()}
    assert {lv[s.task_id] for s in DEFAULT_SCENES} == {"L1", "L2", "L3"}


@pytest.mark.functional
def test_scenes_include_recovery_showcase():
    assert any("recovery" in s.tags for s in DEFAULT_SCENES)


@pytest.mark.functional
@pytest.mark.parametrize("s", DEFAULT_SCENES, ids=lambda s: s.id)
def test_scene_has_title_narration_highlight(s):
    assert s.title and len(s.narration) >= 10 and s.highlight


@pytest.mark.functional
def test_select_scenes_empty_returns_all():
    assert select_scenes("") == DEFAULT_SCENES


@pytest.mark.functional
def test_select_scenes_by_scene_id_keeps_requested_order():
    assert [s.id for s in select_scenes("S3,S1")] == ["S3", "S1"]


@pytest.mark.functional
def test_select_scenes_by_task_id_and_lowercase():
    assert [s.id for s in select_scenes("w20, s2")] == ["S6", "S2"]


@pytest.mark.boundary
def test_select_scenes_duplicates_removed():
    assert [s.id for s in select_scenes("S1,W02,S1")] == ["S1"]


@pytest.mark.exception
def test_select_scenes_unknown_id_lists_available():
    with pytest.raises(ValueError, match="S1\\(W02\\)"):
        select_scenes("S9")


@pytest.mark.functional
def test_select_scenes_custom_list():
    custom = [DemoScene("P1", "W06", "打开程序", "一句话打开聊天程序，并确认窗口。")]
    assert select_scenes("P1", custom) == custom


# ---------------- 事件 → 字幕 ----------------
@pytest.mark.functional
def test_caption_plan_counts_goals_and_subtasks():
    e = ev("plan", 0, goals=[{"subtasks": [1, 2]}, {"subtasks": [3]}])
    assert event_caption(e) == "任务分解：2 个目标、3 个子任务"


@pytest.mark.functional
def test_caption_step_start():
    assert event_caption(ev("step_start", 0, index=3, subtask="点击联系人“张三”")) == "第 3 步：点击联系人“张三”"


@pytest.mark.functional
def test_caption_retry_uses_chinese_error_name():
    c = event_caption(ev("retry", 0, error_class="target_not_found", next_attempt=2))
    assert "没找到目标" in c and "第 2 次" in c


@pytest.mark.boundary
def test_caption_retry_unknown_class_kept_verbatim():
    assert "weird" in event_caption(ev("retry", 0, error_class="weird", next_attempt=2))


@pytest.mark.functional
@pytest.mark.parametrize("action,needle", [("dismiss_popup", "弹窗"), ("refocus", "切回"),
                                           ("full_screen", "全屏"), ("backoff", "等待")])
def test_caption_recover_actions(action, needle):
    assert needle in event_caption(ev("recover", 0, action=action, result="x"))


@pytest.mark.functional
def test_caption_dismiss_popup_lists_titles():
    assert event_caption(ev("recover", 0, action="dismiss_popup", result=["系统通知", "提示"])) == \
        "发现新弹窗，自动关闭「系统通知、提示」"


@pytest.mark.functional
def test_caption_run_end_success_and_failure():
    assert event_caption(ev("run_end", 0, success=True, sec=9.18)) == "任务成功，用时 9.2 秒"
    assert event_caption(ev("run_end", 0, success=False, sec=None)).startswith("任务失败")


@pytest.mark.functional
def test_caption_failed_step_shows_error():
    assert "找不到" in event_caption(ev("step_end", 0, ok=False, index=2, error="找不到输入框"))


@pytest.mark.boundary
def test_caption_successful_step_end_and_perceive_are_silent():
    assert event_caption(ev("step_end", 0, ok=True, index=1)) is None
    assert event_caption(ev("perceive", 0, sec=1.2)) is None
    assert event_caption({}) is None


@pytest.mark.boundary
def test_caption_long_subtask_truncated():
    c = event_caption(ev("step_start", 0, index=1, subtask="很" * 100))
    assert c.endswith("…") and len(c) < 60


@pytest.mark.functional
def test_error_names_cover_recovery_classes():
    from agent.recovery import recovery_actions
    for cls in ("target_not_found", "popup", "no_effect", "window_lost", "app_launch", "perception", "service"):
        assert recovery_actions(cls) is not None and cls in ERROR_CN


@pytest.mark.functional
def test_key_events_include_recovery_and_result():
    assert {"retry", "recover", "run_end", "plan"} <= set(KEY_EVENTS)


# ---------------- 时间线 ----------------
@pytest.mark.exception
def test_rel_before_start_raises():
    with pytest.raises(RuntimeError):
        Timeline().rel(1.0)


@pytest.mark.boundary
def test_rel_never_negative():
    tl = Timeline()
    tl.start(100.0)
    assert tl.rel(99.0) == 0.0 and tl.rel(102.5) == 2.5


@pytest.mark.functional
def test_start_defaults_to_clock():
    tl = Timeline(clock=Clock(55.0))
    tl.start()
    assert tl.t0 == 55.0


@pytest.mark.functional
def test_mark_records_clock_time():
    c = Clock(10.0)
    tl = Timeline(clock=c)
    m = tl.mark("scene_start", scene="S1")
    assert m == {"kind": "scene_start", "ts": 10.0, "scene": "S1"} and tl.marks == [m]


@pytest.mark.boundary
def test_add_events_skips_events_without_timestamp():
    tl = Timeline()
    tl.add_events([ev("plan", 1.0), {"event": "x"}, "garbage", ev("run_end", 2.0)], scene="S1")
    assert [e["event"] for e in tl.events] == ["plan", "run_end"] and all(e["scene"] == "S1" for e in tl.events)


@pytest.mark.functional
def test_add_events_file_reads_jsonl_and_skips_bad_lines(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_text(json.dumps(ev("plan", 1.0)) + "\n{坏行\n" + json.dumps(ev("run_end", 2.0)) + "\n", encoding="utf-8")
    tl = Timeline()
    assert tl.add_events_file(p, "S2") == 2 and len(tl.events) == 2


@pytest.mark.boundary
def test_add_events_file_missing_returns_zero(tmp_path):
    assert Timeline().add_events_file(tmp_path / "nope.jsonl") == 0


@pytest.mark.functional
def test_scene_spans():
    c = Clock(100.0)
    tl = Timeline(clock=c)
    tl.start()
    c.t = 103.0
    tl.mark("scene_start", scene="S1", title="打开程序", narration="n", highlight="h")
    c.t = 110.0
    tl.mark("scene_end", scene="S1", success=True, sec=6.5)
    assert tl.scene_spans() == [{"scene": "S1", "title": "打开程序", "narration": "n", "highlight": "h",
                                 "start": 3.0, "end": 10.0, "success": True, "sec": 6.5}]


@pytest.mark.boundary
def test_scene_spans_ignores_unclosed_scene():
    tl = Timeline(clock=Clock())
    tl.start()
    tl.mark("scene_start", scene="S1")
    assert tl.scene_spans() == []


@pytest.mark.functional
def test_save_and_load_roundtrip(tmp_path):
    tl = Timeline(clock=Clock(5.0))
    tl.start()
    tl.mark("title_card", text="片头", dur=3)
    tl.add_events([ev("plan", 6.0, goals=[])], "S1")
    tl.save(tmp_path / "timeline.json")
    tl2 = Timeline.load(tmp_path / "timeline.json")
    assert tl2.to_dict() == tl.to_dict()


# ---------------- 字幕排布 ----------------
def _tl(events, cards=()):
    tl = Timeline(clock=Clock(0.0))
    tl.start(0.0)
    for t, text, dur in cards:
        tl.marks.append({"kind": "title_card", "ts": t, "text": text, "dur": dur, "scene": ""})
    tl.add_events(events, "S1")
    return tl


@pytest.mark.functional
def test_cues_sorted_and_non_overlapping():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}]), ev("step_start", 1.1, index=1, subtask="a"),
           ev("step_start", 3.0, index=2, subtask="b"), ev("run_end", 6.0, success=True, sec=5)]
    cues = _tl(evs).cues()
    assert [c["start"] for c in cues] == sorted(c["start"] for c in cues)
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(cues, cues[1:]))


@pytest.mark.functional
def test_crowded_events_are_delayed_to_min_duration():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}]), ev("step_start", 1.05, index=1, subtask="a")]
    cues = _tl(evs).cues(min_dur=1.0)
    assert cues[1]["start"] == pytest.approx(2.0) and cues[0]["end"] == pytest.approx(2.0)


@pytest.mark.functional
def test_ordinary_caption_dropped_when_delay_too_long():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}])] + \
          [ev("step_start", 1.0 + i * 0.01, index=i, subtask=f"s{i}") for i in range(1, 6)]
    texts = [c["text"] for c in _tl(evs).cues(min_dur=1.0, max_delay=1.0)]
    assert len(texts) < 6 and texts[0].startswith("任务分解")


@pytest.mark.functional
def test_key_caption_kept_even_when_crowded():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}]), ev("step_start", 1.01, index=1, subtask="a"),
           ev("run_end", 1.02, success=True, sec=0.1)]
    assert any(c["text"].startswith("任务成功") for c in _tl(evs).cues(min_dur=1.0, max_delay=1.0))


@pytest.mark.functional
def test_narration_never_delayed_and_cuts_previous():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}]), ev("step_start", 1.5, index=1, subtask="a")]
    cues = _tl(evs, cards=[(1.8, "S2 旁白", 3.0)]).cues(min_dur=1.0)
    nar = [c for c in cues if c["kind"] == "narration"][0]
    assert nar["start"] == pytest.approx(1.8) and nar["end"] == pytest.approx(4.8)
    assert all(c["end"] <= 1.8 + 1e-9 for c in cues if c["start"] < 1.8)


@pytest.mark.functional
def test_single_goal_scene_hides_goal_captions():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}]), ev("goal_start", 2.0, goal="G1", description="x"),
           ev("goal_end", 5.0, goal="G1", ok=True)]
    assert not any("目标 G1" in c["text"] for c in _tl(evs).cues())


@pytest.mark.functional
def test_multi_goal_scene_shows_goal_captions():
    evs = [ev("plan", 1.0, goals=[{"subtasks": [1]}, {"subtasks": [2]}]),
           ev("goal_start", 3.0, goal="G1", description="x"), ev("goal_start", 6.0, goal="G2", description="y")]
    texts = [c["text"] for c in _tl(evs).cues()]
    assert any(t.startswith("目标 G1") for t in texts) and any(t.startswith("目标 G2") for t in texts)


@pytest.mark.boundary
def test_cues_capped_at_video_end():
    cues = _tl([ev("run_end", 9.5, success=True, sec=1)]).cues(end=10.0)
    assert cues[-1]["end"] == pytest.approx(10.0)


@pytest.mark.boundary
def test_cue_after_video_end_removed():
    assert _tl([ev("run_end", 12.0, success=True, sec=1)]).cues(end=10.0) == []


@pytest.mark.boundary
def test_last_cue_limited_to_max_duration():
    cues = _tl([ev("run_end", 1.0, success=True, sec=1)]).cues(max_dur=4.0)
    assert cues[0]["end"] - cues[0]["start"] == pytest.approx(4.0)


@pytest.mark.boundary
def test_no_events_no_cues():
    assert _tl([]).cues() == []


# ---------------- SRT / 分镜稿 ----------------
@pytest.mark.functional
@pytest.mark.parametrize("sec,txt", [(0, "00:00:00,000"), (1.5, "00:00:01,500"), (61.25, "00:01:01,250"),
                                     (3723.004, "01:02:03,004")])
def test_srt_time(sec, txt):
    assert srt_time(sec) == txt


@pytest.mark.boundary
def test_srt_time_negative_clamped():
    assert srt_time(-3) == "00:00:00,000"


@pytest.mark.functional
def test_to_srt_numbered_blocks():
    s = to_srt([{"start": 0, "end": 1.2, "text": "一"}, {"start": 1.2, "end": 2, "text": "二"}])
    assert s.startswith("1\n00:00:00,000 --> 00:00:01,200\n一\n") and "\n2\n00:00:01,200 --> 00:00:02,000\n二" in s


@pytest.mark.boundary
def test_to_srt_empty():
    assert to_srt([]) == ""


@pytest.mark.functional
def test_storyboard_contains_scene_rows_and_cues():
    spans = [{"scene": "S1", "title": "打开程序", "narration": "旁白", "highlight": "", "start": 3, "end": 9,
              "success": True}]
    cues = [{"start": 4, "end": 5, "text": "第 1 步：打开计算器", "scene": "S1", "kind": "event"}]
    md = storyboard_markdown(spans, cues, DEFAULT_SCENES)
    assert "| S1 | 00:00:03 ~ 00:00:09 | 打开程序 | 指令理解" in md and "成功" in md
    assert "`00:04` 第 1 步：打开计算器" in md


@pytest.mark.boundary
def test_storyboard_unknown_result_shows_dash():
    md = storyboard_markdown([{"scene": "X", "title": "t", "start": 0, "end": 1, "success": None}], [])
    assert "| - |" in md
