"""屏幕录制：后台线程按固定帧率截屏写成 MP4（OpenCV），并把鼠标位置画成红圈（mss 截图本身不含鼠标）。

    rec = ScreenRecorder("raw.mp4", fps=8, scale=0.5)
    rec.start()
    ...  # 执行演示
    info = rec.stop()        # {"frames", "duration", "t0", "size", "dropped", ...}

设计要点：
- 截图比帧间隔慢时，用上一帧补齐，保证视频时长 = 真实时长（字幕时间才对得上）；补了多少帧记在 dropped。
- 2560×1440 默认缩到一半（1280×720），文件小、剪辑流畅，字仍然看得清。
- 截屏、写视频、取鼠标位置都可以注入替身，单元测试不需要真实屏幕。
"""
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Tuple


def default_grab(monitor_index: int = 1):
    """返回一个截屏函数：() -> RGB 的 numpy 数组（用 mss，线程内创建，避免跨线程句柄问题）"""
    state = {}

    def grab():
        import mss
        import numpy as np
        if "sct" not in state:
            state["sct"] = (getattr(mss, "MSS", None) or mss.mss)()
        sct = state["sct"]
        shot = sct.grab(sct.monitors[monitor_index])
        return np.asarray(shot)[:, :, 2::-1]     # BGRA → RGB
    return grab


def default_cursor() -> Optional[Tuple[int, int]]:
    """当前鼠标位置（逻辑坐标）；拿不到时返回 None"""
    try:
        import pyautogui
        p = pyautogui.position()
        return int(p[0]), int(p[1])
    except Exception:
        return None


def default_logical_size() -> Optional[Tuple[int, int]]:
    """逻辑屏幕尺寸（pyautogui 坐标系）；用来把鼠标位置换算到截图像素"""
    try:
        import pyautogui
        w, h = pyautogui.size()
        return int(w), int(h)
    except Exception:
        return None


class CvWriter:
    """OpenCV 视频写入器（mp4v 编码，Windows / Linux 都自带，不需要另装 ffmpeg）"""

    def __init__(self, path, fps: float, size: Tuple[int, int]):
        import cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.size = tuple(size)
        self._w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), self.size)
        if not self._w.isOpened():
            raise RuntimeError(f"无法创建视频文件 {path}（OpenCV 不支持 mp4v 编码？）")

    def write(self, rgb):
        """写一帧（RGB numpy 数组，尺寸必须等于 size）"""
        import cv2
        self._w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        """结束写入，生成可播放的文件"""
        self._w.release()


def resize_rgb(img, size: Tuple[int, int]):
    """把 RGB 数组缩放到 size=(宽, 高)（INTER_AREA，缩小时字更清楚）"""
    import cv2
    if (img.shape[1], img.shape[0]) == tuple(size):
        return img
    return cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)


def draw_cursor(img, xy: Optional[Tuple[float, float]], radius: int = 10):
    """在 RGB 数组上把鼠标位置画成红色圆圈 + 中心点（原地修改并返回）"""
    if xy is None:
        return img
    import cv2
    x, y = int(round(xy[0])), int(round(xy[1]))
    h, w = img.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return img
    cv2.circle(img, (x, y), radius, (230, 40, 40), 2, lineType=cv2.LINE_AA)
    cv2.circle(img, (x, y), 2, (230, 40, 40), -1, lineType=cv2.LINE_AA)
    return img


def even_size(w: float, h: float) -> Tuple[int, int]:
    """视频宽高取偶数（多数编码器要求）且至少 2"""
    return max(2, int(w) // 2 * 2), max(2, int(h) // 2 * 2)


class ScreenRecorder:
    """后台录屏。fps：帧率；scale：输出相对截图的缩放；max_sec：最长录制时间（防止忘记停止）"""

    def __init__(self, path, fps: float = 8.0, scale: float = 0.5, grab: Optional[Callable] = None,
                 cursor: Optional[Callable] = default_cursor, logical_size: Optional[Callable] = default_logical_size,
                 writer_factory: Callable = CvWriter, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, max_sec: float = 1800.0):
        if fps <= 0:
            raise ValueError(f"帧率必须为正数: {fps}")
        if not 0 < scale <= 1:
            raise ValueError(f"scale 必须在 (0, 1] 内: {scale}")
        self.path = Path(path)
        self.fps = float(fps)
        self.scale = float(scale)
        self.grab = grab
        self.cursor = cursor
        self.logical_size = logical_size
        self.writer_factory = writer_factory
        self.clock = clock
        self.sleep = sleep
        self.max_sec = max_sec
        self.frames = 0
        self.dropped = 0
        self.t0: Optional[float] = None
        self.size: Optional[Tuple[int, int]] = None
        self.error: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._writer = None

    def _cursor_px(self, shape) -> Optional[Tuple[float, float]]:
        if self.cursor is None:
            return None
        p = self.cursor()
        if p is None:
            return None
        lw_lh = self.logical_size() if self.logical_size else None
        h, w = shape[:2]
        if lw_lh and lw_lh[0] and lw_lh[1]:
            return p[0] * w / lw_lh[0], p[1] * h / lw_lh[1]     # DPI 缩放：逻辑坐标 → 截图像素
        return p

    def _frame(self, grab):
        img = grab()
        img = draw_cursor(img.copy(), self._cursor_px(img.shape), radius=max(6, int(12 * img.shape[1] / 2560 / self.scale)))
        if self.size is None:
            self.size = even_size(img.shape[1] * self.scale, img.shape[0] * self.scale)
        return resize_rgb(img, self.size)

    def record_frames(self, n_max: Optional[int] = None):
        """录制循环（start() 在线程里调用它；测试可直接调用并用 n_max 限制帧数）"""
        grab = self.grab or default_grab()
        interval = 1.0 / self.fps
        last = None
        try:
            first = self._frame(grab)
            self.t0 = self.clock()
            self._writer = self.writer_factory(self.path, self.fps, self.size)
            self._writer.write(first)
            self.frames, last = 1, first
            while not self._stop.is_set():
                if n_max is not None and self.frames >= n_max:
                    break
                elapsed = self.clock() - self.t0
                if elapsed > self.max_sec:
                    self.error = f"超过最长录制时间 {self.max_sec:g} 秒，自动停止"
                    break
                due = int(elapsed * self.fps) + 1          # 到现在为止应该有多少帧
                if self.frames < due:
                    try:
                        last = self._frame(grab)
                    except Exception as e:                 # 偶发截屏失败：沿用上一帧
                        self.error = f"截屏失败: {type(e).__name__}: {e}"
                    self._writer.write(last)
                    self.frames += 1
                    # 截屏太慢落后了：用当前帧补齐，保证视频时长与真实时间一致
                    due = int((self.clock() - self.t0) * self.fps) + 1
                    while self.frames < due and (n_max is None or self.frames < n_max):
                        self._writer.write(last)
                        self.frames += 1
                        self.dropped += 1
                else:
                    self.sleep(min(interval, max(0.001, (self.frames / self.fps) - elapsed)))
        finally:
            if self._writer is not None:
                self._writer.close()

    def start(self) -> "ScreenRecorder":
        """开始后台录制；等到第一帧写出（t0 确定）后才返回，最多等 10 秒"""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ScreenRecorder", daemon=True)
        self._thread.start()
        for _ in range(1000):
            if self.t0 is not None or self.error or not self._thread.is_alive():
                break
            time.sleep(0.01)
        if self.t0 is None:
            raise RuntimeError(f"录屏启动失败: {self.error or '10 秒内没有拿到第一帧'}")
        return self

    def _run(self):
        try:
            self.record_frames()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def stop(self) -> dict:
        """停止录制并返回统计信息"""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
        return self.info()

    def info(self) -> dict:
        """录制统计：文件、帧数、时长（秒）、尺寸、补帧数、错误"""
        return {"path": str(self.path), "frames": self.frames, "fps": self.fps,
                "duration": round(self.frames / self.fps, 3), "t0": self.t0,
                "size": list(self.size) if self.size else None, "dropped": self.dropped, "error": self.error}
