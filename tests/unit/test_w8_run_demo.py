"""第8周：一键录制流程（场景执行、时间线、结果、片头片尾、合成失败兜底）与命令行。Agent / 录屏全部用替身"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from demo.run_demo import INTRO_TITLE, build_parser, main, outro_text, record_demo, run_scenes
from demo.scenes import DEFAULT_SCENES, select_scenes
from demo.timeline import Timeline

TASKS = {s.task_id: SimpleNamespace(id=s.task_id, instruction=f"指令{s.task_id}") for s in DEFAULT_SCENES}


class FakeAgent:
    def __init__(self):
        self.trace_dir = None
        self.traces = []


def fake_run_task(fail=(), events=True, raise_on=()):
    """模拟 basic_tasks.run_task：在 agent.trace_dir 写 events.jsonl，返回结果"""
    import time

    def run(agent, task, ctx):
        agent.traces.append(Path(agent.trace_dir))
        if task.id in raise_on:
            raise RuntimeError("窗口没出现")
        if events:
            Path(agent.trace_dir).mkdir(parents=True, exist_ok=True)
            now = time.time()
            lines = [{"event": "plan", "ts": now, "goals": [{"subtasks": ["a"]}]},
                     {"event": "step_start", "ts": now, "index": 1, "subtask": "a"},
                     {"event": "run_end", "ts": now, "success": task.id not in fail, "sec": 1.0}]
            (Path(agent.trace_dir) / "events.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in lines), encoding="utf-8")
        ok = task.id not in fail
        return {"success": ok, "sec": 1.23, "error": None if ok else "检查没通过"}
    return run


class FakeRecorder:
    def __init__(self):
        self.t0, self.started, self.stopped = None, False, False

    def start(self):
        import time
        self.started, self.t0 = True, time.time()
        return self

    def stop(self):
        self.stopped = True
        return {"frames": 10, "duration": 1.25}


def _scenes(ids="S1,S3"):
    return select_scenes(ids)


# ---------------- run_scenes ----------------
@pytest.mark.functional
def test_run_scenes_results_and_trace_dirs(tmp_path):
    agent, tl = FakeAgent(), Timeline()
    tl.start()
    res = run_scenes(agent, _scenes(), TASKS, None, tmp_path, tl, run_task=fake_run_task(), sleep=lambda s: None,
                     log=lambda *a: None)
    assert [r["scene"] for r in res] == ["S1", "S3"] and all(r["success"] for r in res)
    assert agent.traces == [tmp_path / "runs" / "S1", tmp_path / "runs" / "S3"]


@pytest.mark.functional
def test_run_scenes_marks_and_events_on_timeline(tmp_path):
    tl = Timeline()
    tl.start()
    run_scenes(FakeAgent(), _scenes(), TASKS, None, tmp_path, tl, run_task=fake_run_task(), sleep=lambda s: None,
               log=lambda *a: None)
    kinds = [m["kind"] for m in tl.marks]
    assert kinds == ["scene_start", "scene_end", "scene_start", "scene_end"]
    assert {e["scene"] for e in tl.events} == {"S1", "S3"} and len(tl.events) == 6
    assert [s["scene"] for s in tl.scene_spans()] == ["S1", "S3"]


@pytest.mark.functional
def test_run_scenes_title_cards_shown_with_instruction(tmp_path):
    shown = []
    tl = Timeline()
    tl.start()
    run_scenes(FakeAgent(), _scenes("S6"), TASKS, None, tmp_path, tl, card=lambda t, b, s: shown.append((t, b, s)),
               card_sec=2.5, run_task=fake_run_task(), sleep=lambda s: None, log=lambda *a: None)
    assert shown[0][0] == "S6  弹窗打断与自动恢复" and "指令W20" in shown[0][1] and shown[0][2] == 2.5
    assert any(m["kind"] == "title_card" and m["dur"] == 2.5 for m in tl.marks)


@pytest.mark.functional
def test_run_scenes_capture_dir_follows_scene(tmp_path):
    cap = SimpleNamespace(save_dir=None)
    tl = Timeline()
    tl.start()
    run_scenes(FakeAgent(), _scenes("S2"), TASKS, None, tmp_path, tl, capture=cap, run_task=fake_run_task(),
               sleep=lambda s: None, log=lambda *a: None)
    assert cap.save_dir == tmp_path / "runs" / "S2"


@pytest.mark.exception
def test_run_scenes_failed_scene_recorded(tmp_path):
    tl = Timeline()
    tl.start()
    res = run_scenes(FakeAgent(), _scenes(), TASKS, None, tmp_path, tl, run_task=fake_run_task(fail=("W09",)),
                     sleep=lambda s: None, log=lambda *a: None)
    assert [r["success"] for r in res] == [True, False] and res[1]["error"] == "检查没通过"


@pytest.mark.exception
def test_run_scenes_exception_does_not_stop_later_scenes(tmp_path):
    tl = Timeline()
    tl.start()
    res = run_scenes(FakeAgent(), _scenes("S1,S2,S3"), TASKS, None, tmp_path, tl,
                     run_task=fake_run_task(raise_on=("W07",)), sleep=lambda s: None, log=lambda *a: None)
    assert [r["success"] for r in res] == [True, False, True] and "窗口没出现" in res[1]["error"]


@pytest.mark.exception
def test_run_scenes_unknown_task_raises(tmp_path):
    tl = Timeline()
    tl.start()
    with pytest.raises(KeyError, match="W02"):
        run_scenes(FakeAgent(), _scenes("S1"), {}, None, tmp_path, tl, run_task=fake_run_task(),
                   sleep=lambda s: None, log=lambda *a: None)


@pytest.mark.boundary
def test_run_scenes_without_event_file(tmp_path):
    tl = Timeline()
    tl.start()
    res = run_scenes(FakeAgent(), _scenes("S1"), TASKS, None, tmp_path, tl, run_task=fake_run_task(events=False),
                     sleep=lambda s: None, log=lambda *a: None)
    assert res[0]["events"] == 0 and tl.events == []


@pytest.mark.boundary
def test_run_scenes_gap_sleep_between_scenes(tmp_path):
    slept = []
    tl = Timeline()
    tl.start()
    run_scenes(FakeAgent(), _scenes(), TASKS, None, tmp_path, tl, gap_sec=0.7, run_task=fake_run_task(),
               sleep=slept.append, log=lambda *a: None)
    assert slept == [0.7, 0.7]


# ---------------- record_demo ----------------
@pytest.mark.functional
def test_record_demo_writes_results_and_timeline(tmp_path):
    rec = FakeRecorder()
    s = record_demo(FakeAgent(), _scenes(), TASKS, None, tmp_path, recorder=rec, run_task=fake_run_task(),
                    sleep=lambda x: None, log=lambda *a: None)
    assert rec.started and rec.stopped and s["success"] == 2 and s["total"] == 2
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert saved["recording"] == {"frames": 10, "duration": 1.25}
    tl = Timeline.load(tmp_path / "timeline.json")
    assert tl.t0 == rec.t0 and len(tl.scene_spans()) == 2


@pytest.mark.functional
def test_record_demo_intro_and_outro_cards(tmp_path):
    titles = []
    record_demo(FakeAgent(), _scenes("S1"), TASKS, None, tmp_path, card=lambda t, b, s: titles.append(t),
                card_sec=0.1, run_task=fake_run_task(), sleep=lambda x: None, log=lambda *a: None)
    assert titles[0] == INTRO_TITLE and titles[-1] == "演示结束" and len(titles) == 3


@pytest.mark.functional
def test_record_demo_calls_compose(tmp_path):
    called = []
    s = record_demo(FakeAgent(), _scenes("S1"), TASKS, None, tmp_path, recorder=FakeRecorder(),
                    compose_fn=lambda d: called.append(d) or {"final": "x.mp4"}, run_task=fake_run_task(),
                    sleep=lambda x: None, log=lambda *a: None)
    assert called == [tmp_path] and s["compose"] == {"final": "x.mp4"}


@pytest.mark.exception
def test_record_demo_compose_failure_keeps_raw(tmp_path):
    def boom(d):
        raise RuntimeError("编码器不可用")
    logs = []
    s = record_demo(FakeAgent(), _scenes("S1"), TASKS, None, tmp_path, recorder=FakeRecorder(), compose_fn=boom,
                    run_task=fake_run_task(), sleep=lambda x: None, log=logs.append)
    assert "编码器不可用" in s["compose_error"] and any("demo.compose" in m for m in logs)


@pytest.mark.boundary
def test_record_demo_without_recorder_skips_compose(tmp_path):
    called = []
    s = record_demo(FakeAgent(), _scenes("S1"), TASKS, None, tmp_path, recorder=None,
                    compose_fn=lambda d: called.append(d), run_task=fake_run_task(), sleep=lambda x: None,
                    log=lambda *a: None)
    assert called == [] and s["recording"] is None


# ---------------- 片尾文字 ----------------
@pytest.mark.functional
def test_outro_text_counts_and_average():
    t = outro_text([{"scene": "S1", "title": "a", "success": True, "sec": 2},
                    {"scene": "S2", "title": "b", "success": False, "sec": 4}])
    assert t.splitlines()[0] == "2 个场景，成功 1 个，平均用时 3.0 秒"
    assert "✓ S1 a" in t and "✗ S2 b" in t


@pytest.mark.boundary
def test_outro_text_empty():
    assert outro_text([]).startswith("0 个场景，成功 0 个")


# ---------------- 命令行 ----------------
@pytest.mark.functional
def test_parser_defaults():
    a = build_parser().parse_args([])
    assert (a.fps, a.scale, a.card_sec, a.scenes, a.no_llm, a.countdown) == (8.0, 0.5, 4.0, "", False, 5)


@pytest.mark.functional
def test_parser_options():
    a = build_parser().parse_args(["--scenes", "S3,S6", "--no-llm", "--fps", "10", "--no-record", "--no-card"])
    assert a.scenes == "S3,S6" and a.no_llm and a.fps == 10 and a.no_record and a.no_card


@pytest.mark.functional
def test_main_list_prints_scenes(capsys):
    assert main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(s.id in out for s in DEFAULT_SCENES)


@pytest.mark.exception
def test_main_unknown_scene_raises():
    with pytest.raises(ValueError):
        main(["--list", "--scenes", "S42"])
