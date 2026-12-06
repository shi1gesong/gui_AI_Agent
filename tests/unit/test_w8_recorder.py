"""第8周：录屏器（固定帧率、补帧、鼠标标记、DPI 换算）与标题卡片的纯函数部分。全部使用替身，不需要屏幕"""
import pytest

np = pytest.importorskip("numpy")

from demo.recorder import ScreenRecorder, draw_cursor, even_size, resize_rgb  # noqa: E402
from demo.title_card import wrap_text  # noqa: E402


def _cv2_ok():
    try:
        import cv2
        return hasattr(cv2, "circle") and hasattr(cv2, "resize")
    except Exception:
        return False


needs_cv2 = pytest.mark.skipif(not _cv2_ok(), reason="需要 opencv-python")


class FakeClock:
    """每次读时间前进 step 秒，模拟截图耗时"""

    def __init__(self, step=0.05):
        self.t, self.step = 100.0, step

    def __call__(self):
        self.t += self.step
        return self.t

    def sleep(self, s):
        self.t += s


class MemWriter:
    instances = []

    def __init__(self, path, fps, size):
        self.path, self.fps, self.size, self.frames, self.closed = path, fps, size, [], False
        MemWriter.instances.append(self)

    def write(self, rgb):
        assert (rgb.shape[1], rgb.shape[0]) == tuple(self.size)
        self.frames.append(rgb)

    def close(self):
        self.closed = True


def grabber(w=200, h=100, fail_on=()):
    n = {"i": 0}

    def grab():
        n["i"] += 1
        if n["i"] in fail_on:
            raise OSError("截屏失败")
        img = np.zeros((h, w, 3), np.uint8)
        img[:, :, 0] = n["i"] % 255
        return img
    return grab


def make(tmp_path, clock=None, **kw):
    clock = clock or FakeClock()
    kw.setdefault("grab", grabber())
    kw.setdefault("cursor", None)
    kw.setdefault("logical_size", None)
    return ScreenRecorder(tmp_path / "raw.mp4", writer_factory=MemWriter, clock=clock, sleep=clock.sleep, **kw), clock


# ---------------- 纯函数 ----------------
@pytest.mark.functional
@pytest.mark.parametrize("w,h,exp", [(1280, 720, (1280, 720)), (1281, 721, (1280, 720)), (1, 1, (2, 2)),
                                     (2560 * 0.5, 1440 * 0.5, (1280, 720)), (1366 * 0.5, 768 * 0.5, (682, 384))])
def test_even_size(w, h, exp):
    assert even_size(w, h) == exp


@needs_cv2
@pytest.mark.functional
def test_resize_rgb_changes_shape():
    img = np.zeros((100, 200, 3), np.uint8)
    assert resize_rgb(img, (100, 50)).shape == (50, 100, 3)


@needs_cv2
@pytest.mark.boundary
def test_resize_rgb_same_size_returns_same_object():
    img = np.zeros((100, 200, 3), np.uint8)
    assert resize_rgb(img, (200, 100)) is img


@needs_cv2
@pytest.mark.functional
def test_draw_cursor_marks_red_pixels():
    img = draw_cursor(np.zeros((100, 100, 3), np.uint8), (50, 50), radius=10)
    assert img[50, 50, 0] > 200 and img[50, 50, 2] < 100


@needs_cv2
@pytest.mark.boundary
@pytest.mark.parametrize("xy", [None, (-5, 10), (100, 10), (10, 1000)])
def test_draw_cursor_outside_or_missing_is_noop(xy):
    img = np.zeros((100, 100, 3), np.uint8)
    assert draw_cursor(img, xy).sum() == 0


@pytest.mark.functional
def test_wrap_text_splits_by_characters():
    assert wrap_text("一二三四五六七", 3) == "一二三\n四五六\n七"


@pytest.mark.boundary
def test_wrap_text_keeps_existing_newlines_and_zero_width():
    assert wrap_text("一二\n三四五", 2) == "一二\n三四\n五"
    assert wrap_text("abc", 0) == "abc"
    assert wrap_text(None, 5) == ""


# ---------------- 参数检查 ----------------
@pytest.mark.exception
@pytest.mark.parametrize("fps", [0, -1])
def test_invalid_fps_rejected(tmp_path, fps):
    with pytest.raises(ValueError):
        ScreenRecorder(tmp_path / "a.mp4", fps=fps)


@pytest.mark.exception
@pytest.mark.parametrize("scale", [0, 1.5, -0.5])
def test_invalid_scale_rejected(tmp_path, scale):
    with pytest.raises(ValueError):
        ScreenRecorder(tmp_path / "a.mp4", scale=scale)


# ---------------- 录制循环（替身时钟 + 内存写入器） ----------------
@needs_cv2
@pytest.mark.functional
def test_record_writes_scaled_frames(tmp_path):
    rec, _ = make(tmp_path, scale=0.5)
    rec.record_frames(n_max=5)
    w = MemWriter.instances[-1]
    assert rec.frames == 5 and len(w.frames) == 5 and w.size == (100, 50) and w.closed
    assert rec.info()["size"] == [100, 50]


@needs_cv2
@pytest.mark.functional
def test_duration_matches_frames_over_fps(tmp_path):
    rec, _ = make(tmp_path, fps=10, scale=1.0)
    rec.record_frames(n_max=20)
    assert rec.info()["duration"] == pytest.approx(2.0)


@needs_cv2
@pytest.mark.functional
def test_slow_capture_is_padded_with_duplicate_frames(tmp_path):
    """截图一次 0.5 秒、帧率 10：每次截图后要补 4 帧，视频时长才等于真实时长"""
    rec, clock = make(tmp_path, clock=FakeClock(step=0.25), fps=10, scale=1.0)
    rec.record_frames(n_max=30)
    assert rec.dropped > 0
    real = clock.t - rec.t0
    assert abs(rec.frames / rec.fps - real) < 1.0


@needs_cv2
@pytest.mark.exception
def test_capture_failure_reuses_last_frame(tmp_path):
    rec, _ = make(tmp_path, grab=grabber(fail_on=(3,)), scale=1.0)
    rec.record_frames(n_max=6)
    assert rec.frames == 6 and "截屏失败" in rec.error


@needs_cv2
@pytest.mark.boundary
def test_max_sec_stops_recording(tmp_path):
    rec, _ = make(tmp_path, clock=FakeClock(step=1.0), fps=2, scale=1.0, max_sec=5)
    rec.record_frames()
    assert "最长录制时间" in rec.error and rec.frames <= 14


@needs_cv2
@pytest.mark.functional
def test_cursor_mapped_from_logical_to_pixels(tmp_path):
    """DPI 150%：逻辑坐标 (100, 50) 在 2 倍像素的截图上应画在 (200, 100)"""
    seen = []
    import demo.recorder as R
    orig = R.draw_cursor

    def spy(img, xy, radius=10):
        seen.append(xy)
        return orig(img, xy, radius)
    R.draw_cursor = spy
    try:
        rec, _ = make(tmp_path, grab=grabber(400, 200), cursor=lambda: (100, 50), logical_size=lambda: (200, 100))
        rec.record_frames(n_max=1)
    finally:
        R.draw_cursor = orig
    assert seen[0] == (200.0, 100.0)


@needs_cv2
@pytest.mark.boundary
def test_cursor_unavailable_does_not_break(tmp_path):
    rec, _ = make(tmp_path, cursor=lambda: None, scale=1.0)
    rec.record_frames(n_max=2)
    assert rec.frames == 2 and rec.error is None


@needs_cv2
@pytest.mark.functional
def test_start_stop_in_background_thread(tmp_path):
    import time
    rec = ScreenRecorder(tmp_path / "raw.mp4", fps=20, scale=1.0, grab=grabber(), cursor=None, logical_size=None,
                         writer_factory=MemWriter)
    rec.start()
    assert rec.t0 is not None
    time.sleep(0.3)
    info = rec.stop()
    assert info["frames"] >= 2 and MemWriter.instances[-1].closed


@pytest.mark.exception
def test_start_raises_when_first_frame_fails(tmp_path):
    def bad():
        raise OSError("没有显示器")
    rec = ScreenRecorder(tmp_path / "raw.mp4", grab=bad, cursor=None, logical_size=None, writer_factory=MemWriter)
    with pytest.raises(RuntimeError, match="录屏启动失败"):
        rec.start()


@pytest.mark.boundary
def test_info_before_recording(tmp_path):
    info = ScreenRecorder(tmp_path / "raw.mp4").info()
    assert info["frames"] == 0 and info["duration"] == 0 and info["size"] is None
