"""第8周：成片合成（字幕条 / 场景标签 / 步骤面板叠加、字体查找、端到端合成）"""
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from demo.compose import Overlay, active_at, compose, draw_mark, find_font, step_states, wrap_to_width  # noqa: E402
from demo.timeline import Timeline  # noqa: E402


def _cv2_video_ok():
    try:
        import cv2
        return hasattr(cv2, "VideoWriter")
    except Exception:
        return False


needs_cv2 = pytest.mark.skipif(not _cv2_video_ok(), reason="需要 opencv-python")
FONT = find_font()


def evs(scene="S1", t0=0.0):
    return [{"event": "step_start", "ts": t0 + 1, "index": 1, "subtask": "打开计算器", "scene": scene},
            {"event": "step_end", "ts": t0 + 2, "index": 1, "ok": True, "scene": scene},
            {"event": "step_start", "ts": t0 + 3, "index": 2, "subtask": "点击发送", "scene": scene},
            {"event": "step_end", "ts": t0 + 4, "index": 2, "ok": False, "scene": scene}]


# ---------------- 步骤状态 ----------------
@pytest.mark.functional
@pytest.mark.parametrize("t,exp", [(0.5, []), (1.5, [(1, "打开计算器", "running")]),
                                   (2.5, [(1, "打开计算器", "ok")]),
                                   (3.5, [(1, "打开计算器", "ok"), (2, "点击发送", "running")]),
                                   (9.0, [(1, "打开计算器", "ok"), (2, "点击发送", "fail")])])
def test_step_states_over_time(t, exp):
    assert step_states(evs(), "S1", t, 0.0) == exp


@pytest.mark.boundary
def test_step_states_other_scene_ignored():
    assert step_states(evs("S2"), "S1", 9.0, 0.0) == []


@pytest.mark.boundary
def test_step_states_retry_restarts_running():
    e = evs() + [{"event": "step_start", "ts": 5, "index": 2, "subtask": "点击发送", "scene": "S1"}]
    assert step_states(e, "S1", 6.0, 0.0)[-1] == (2, "点击发送", "running")


@pytest.mark.functional
@pytest.mark.parametrize("t,exp", [(0.0, "a"), (0.99, "a"), (1.0, "b"), (2.5, None), (-1, None)])
def test_active_at(t, exp):
    items = [{"start": 0, "end": 1, "x": "a"}, {"start": 1, "end": 2, "x": "b"}]
    got = active_at(items, t)
    assert (got["x"] if got else None) == exp


# ---------------- 叠加层 ----------------
@pytest.mark.functional
def test_find_font_returns_existing_file(tmp_path):
    f = tmp_path / "font.ttc"
    f.write_bytes(b"x")
    assert find_font([str(tmp_path / "none.ttf"), str(f)]) == str(f)


@pytest.mark.boundary
def test_find_font_none_when_missing(tmp_path):
    assert find_font([str(tmp_path / "none.ttf")]) is None


@pytest.mark.boundary
def test_overlay_nothing_to_draw_returns_none():
    assert Overlay((320, 180), FONT).render(None, None, []) is None


@pytest.mark.functional
def test_overlay_subtitle_draws_bottom_band_only():
    a = Overlay((320, 180), FONT).render("任务成功", None, [])
    assert a.shape == (180, 320, 4)
    assert a[150:, :, 3].max() > 0 and a[:60, :, 3].max() == 0


@pytest.mark.functional
def test_overlay_scene_label_top_left():
    a = Overlay((320, 180), FONT).render(None, "S1 打开程序", [])
    assert a[:30, :60, 3].max() > 0 and a[100:, :, 3].max() == 0


@pytest.mark.functional
def test_overlay_step_panel_top_right():
    a = Overlay((640, 360), FONT).render(None, None, [(1, "打开计算器", "ok")])
    assert a[:40, 500:, 3].max() > 0 and a[:40, :100, 3].max() == 0


@pytest.mark.boundary
def test_overlay_panel_disabled():
    assert Overlay((320, 180), FONT, panel=False).render(None, None, [(1, "x", "ok")]) is None


@pytest.mark.boundary
def test_overlay_panel_shows_only_last_steps():
    ov = Overlay((640, 360), FONT, max_panel_steps=2)
    few = ov.render(None, None, [(1, "a", "ok"), (2, "b", "ok")])
    many = ov.render(None, None, [(i, "a", "ok") for i in range(1, 9)])
    assert (few[:, :, 3] > 0).sum() == pytest.approx((many[:, :, 3] > 0).sum(), rel=0.2)


@pytest.mark.functional
def test_overlay_cached_per_state():
    ov = Overlay((320, 180), FONT)
    a = ov.render("字幕", "S1", [(1, "x", "ok")])
    assert ov.render("字幕", "S1", [(1, "x", "ok")]) is a and len(ov._cache) == 1


@pytest.mark.functional
def test_blend_transparent_keeps_frame_and_opaque_replaces():
    frame = np.full((4, 4, 3), 100, np.uint8)
    ov = np.zeros((4, 4, 4), np.uint8)
    ov[0, 0] = (255, 0, 0, 255)
    out = Overlay.blend(frame, ov)
    assert tuple(out[0, 0]) == (255, 0, 0) and tuple(out[3, 3]) == (100, 100, 100)


@pytest.mark.boundary
def test_blend_none_returns_frame():
    frame = np.zeros((2, 2, 3), np.uint8)
    assert Overlay.blend(frame, None) is frame


# ---------------- 端到端合成 ----------------
def _fake_run(tmp_path, seconds=3, fps=8, size=(160, 90)):
    import cv2
    w = cv2.VideoWriter(str(tmp_path / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(seconds * fps):
        w.write(np.full((size[1], size[0], 3), (i * 7) % 255, np.uint8))
    w.release()
    tl = Timeline()
    tl.t0 = 1000.0
    tl.marks = [{"kind": "title_card", "ts": 1000.0, "text": "片头", "dur": 1, "scene": ""},
                {"kind": "scene_start", "ts": 1001.0, "scene": "S1", "title": "打开程序", "narration": "n"},
                {"kind": "scene_end", "ts": 1003.0, "scene": "S1", "success": True, "sec": 2}]
    tl.add_events(evs("S1", 1000.0), "S1")
    tl.save(tmp_path / "timeline.json")


@needs_cv2
@pytest.mark.functional
def test_compose_end_to_end(tmp_path):
    import cv2
    _fake_run(tmp_path)
    r = compose(tmp_path, log=lambda *a: None)
    cap = cv2.VideoCapture(r["final"])
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 24 and r["frames"] == 24
    assert (tmp_path / "subtitles.srt").read_text(encoding="utf-8-sig").startswith("1\n00:00:00,000")
    assert "S1" in (tmp_path / "分镜稿.md").read_text(encoding="utf-8")


@needs_cv2
@pytest.mark.functional
def test_compose_changes_pixels_where_overlay_drawn(tmp_path):
    import cv2
    _fake_run(tmp_path)
    compose(tmp_path, log=lambda *a: None)
    raw, fin = cv2.VideoCapture(str(tmp_path / "raw.mp4")), cv2.VideoCapture(str(tmp_path / "demo_final.mp4"))
    raw.set(cv2.CAP_PROP_POS_FRAMES, 12)
    fin.set(cv2.CAP_PROP_POS_FRAMES, 12)
    a, b = raw.read()[1], fin.read()[1]
    assert np.abs(a.astype(int) - b.astype(int)).max() > 50


@needs_cv2
@pytest.mark.boundary
def test_compose_without_font_still_works(tmp_path, monkeypatch):
    import demo.compose as C
    _fake_run(tmp_path)
    monkeypatch.setattr(C, "find_font", lambda candidates=None: None)
    msgs = []
    r = compose(tmp_path, log=msgs.append)
    assert r["font"] is None and any("中文字体" in m for m in msgs)


@needs_cv2
@pytest.mark.exception
def test_compose_missing_video_raises(tmp_path):
    Timeline().save(tmp_path / "timeline.json")
    (tmp_path / "timeline.json").write_text(json.dumps({"t0": 0, "marks": [], "events": []}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        compose(tmp_path, log=lambda *a: None)


@pytest.mark.exception
def test_compose_missing_timeline_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        compose(tmp_path, log=lambda *a: None)


# ---------------- 字幕折行 / 状态标记（2026-12-06 真机成片问题回归） ----------------
def _len_measure(t):
    return len(t) * 10.0


@pytest.mark.functional
def test_wrap_short_text_single_line():
    assert wrap_to_width("任务成功", _len_measure, 100) == ["任务成功"]


@pytest.mark.functional
def test_wrap_long_text_two_lines():
    assert wrap_to_width("一二三四五六七八", _len_measure, 50) == ["一二三四五", "六七八"]


@pytest.mark.boundary
def test_wrap_overflow_truncated_with_ellipsis():
    lines = wrap_to_width("一" * 30, _len_measure, 50, max_lines=2)
    assert len(lines) == 2 and lines[-1].endswith("…") and all(_len_measure(t) <= 50 for t in lines)


@pytest.mark.boundary
def test_wrap_exact_fit_no_ellipsis():
    assert wrap_to_width("一" * 10, _len_measure, 50) == ["一" * 5, "一" * 5]


@pytest.mark.boundary
@pytest.mark.parametrize("text", ["", None])
def test_wrap_empty(text):
    assert wrap_to_width(text, _len_measure, 50) == [""]


@pytest.mark.boundary
def test_wrap_single_char_wider_than_box_kept():
    assert len(wrap_to_width("宽", lambda t: 999.0, 50, max_lines=2)) == 1


@pytest.mark.functional
@pytest.mark.parametrize("state", ["ok", "fail", "running", "other"])
def test_draw_mark_draws_inside_box(state):
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    draw_mark(ImageDraw.Draw(img), state, 10, 10, 20, (255, 255, 255, 255))
    a = np.array(img)[:, :, 3]
    ys, xs = np.nonzero(a)
    assert len(xs) > 0 and xs.min() >= 8 and xs.max() <= 32 and ys.min() >= 8 and ys.max() <= 32


@pytest.mark.functional
def test_draw_mark_states_differ():
    from PIL import Image, ImageDraw
    outs = []
    for st in ("ok", "fail", "running"):
        img = Image.new("RGBA", (30, 30), (0, 0, 0, 0))
        draw_mark(ImageDraw.Draw(img), st, 5, 5, 20, (255, 255, 255, 255))
        outs.append(np.array(img)[:, :, 3] > 0)
    assert not (outs[0] == outs[1]).all() and not (outs[1] == outs[2]).all()


@pytest.mark.multi_resolution
@pytest.mark.parametrize("size", [(640, 360), (1280, 720), (1920, 1080)])
def test_overlay_long_subtitle_stays_inside_frame(size):
    w, h = size
    a = Overlay(size, FONT).render("这是一段很长很长的旁白字幕，" * 8, None, [])
    cols = np.nonzero(a[:, :, 3].max(axis=0))[0]
    assert cols.min() > 0 and cols.max() < w - 1


@pytest.mark.functional
def test_overlay_long_subtitle_uses_two_lines():
    short = Overlay((640, 360), FONT).render("短字幕", None, [])
    long_ = Overlay((640, 360), FONT).render("这是一段很长很长的旁白字幕，" * 8, None, [])
    rows = lambda a: np.nonzero(a[:, :, 3].max(axis=1))[0]
    assert (rows(long_).max() - rows(long_).min()) > (rows(short).max() - rows(short).min()) * 1.4
