"""第8周：演示视频在不同屏幕分辨率 / 缩放下的尺寸与叠加层（字幕、步骤面板随分辨率缩放，不越界）"""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from demo.compose import Overlay, find_font  # noqa: E402
from demo.recorder import even_size  # noqa: E402

SCREENS = [(1280, 720), (1366, 768), (1920, 1080), (2560, 1440), (3840, 2160), (1440, 900)]


@pytest.mark.multi_resolution
@pytest.mark.parametrize("w,h", SCREENS)
def test_default_half_scale_video_size_even_and_proportional(w, h):
    vw, vh = even_size(w * 0.5, h * 0.5)
    assert vw % 2 == 0 and vh % 2 == 0 and abs(vw / vh - w / h) < 0.02


@pytest.mark.multi_resolution
@pytest.mark.parametrize("w,h", SCREENS)
def test_overlay_fits_inside_frame(w, h):
    vw, vh = even_size(w * 0.5, h * 0.5)
    a = Overlay((vw, vh), find_font()).render("给张三发送消息：今晚7点开会", "S3 看屏幕发消息",
                                              [(i, "在“消息内容”框中输入“今晚7点开会”", "ok") for i in range(1, 7)])
    assert a.shape == (vh, vw, 4)
    mid = a[int(vh * 0.3):int(vh * 0.7), int(vw * 0.2):int(vw * 0.6), 3]
    assert mid.max() == 0          # 画面中间（操作区域）不被遮挡


@pytest.mark.multi_resolution
@pytest.mark.parametrize("w,h", SCREENS)
def test_subtitle_font_scales_with_height(w, h):
    ov = Overlay(even_size(w * 0.5, h * 0.5), None)
    assert ov.fs_sub == max(14, int(ov.size[1] * 0.04)) and ov.fs_small < ov.fs_sub
