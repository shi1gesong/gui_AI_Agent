"""第7周 性能分析后的优化：高缩放屏幕（150%/200%）先按缩放比例缩小截图再 OCR，坐标按比例放回。
Xvfb 实测：窗口 OCR 耗时随缩放的平方增长（100% 2.1 秒、150% 4.3 秒、200% 7.4 秒），而 100% 时的识别率已经是 7/7。"""
import pytest
from PIL import Image

from perception.perceiver_v2 import PerceiverV2


class _Cap:
    def __init__(self, tmp, size):
        self.save_dir = str(tmp)
        self.size = size

    def capture_full_screen(self, monitor_index=1, save=False):
        img = Image.new("RGB", self.size, (255, 255, 255))
        from PIL import ImageDraw
        d = ImageDraw.Draw(img)
        d.rectangle([400, 200, 600, 260], fill=(0, 0, 0))
        return img


class _OCR:
    """记录送进来的图片尺寸；在缩小后的图里返回一个框（黑块的位置按实际图片比例算）"""

    def __init__(self):
        self.sizes = []

    def detect(self, path):
        im = Image.open(path)
        self.sizes.append(im.size)
        fx = im.size[0] / 1600
        return [{"text": "发送", "bbox": [400 * fx, 200 * fx, 600 * fx, 260 * fx], "confidence": 0.95}]


def _p(tmp, phys=(1600, 900), logical=(800, 450), **kw):
    ocr = _OCR()
    p = PerceiverV2(capture=_Cap(tmp, phys), ocr=ocr, logical_size_fn=lambda: logical, roi=False, cache=False,
                    incremental=False, widgets=False, save_frames=False, **kw)
    return p, ocr


@pytest.mark.multi_resolution
def test_auto_downscale_at_200_percent(tmp_path):
    p, ocr = _p(tmp_path)
    obs = p.perceive()
    assert ocr.sizes == [(800, 450)]
    e = obs.elements[0]
    # 逻辑坐标：物理 [400,200,600,260] / 2 = [200,100,300,130]，中心 (250,115)
    assert e["text"] == "发送" and e["bbox"] == pytest.approx([200, 100, 300, 130], abs=2)


@pytest.mark.multi_resolution
def test_no_downscale_at_100_percent(tmp_path):
    p, ocr = _p(tmp_path, logical=(1600, 900))
    obs = p.perceive()
    assert ocr.sizes == [(1600, 900)] and obs.elements[0]["bbox"] == pytest.approx([400, 200, 600, 260], abs=2)


@pytest.mark.multi_resolution
def test_downscale_at_125_percent(tmp_path):
    p, ocr = _p(tmp_path, phys=(1600, 900), logical=(1280, 720))
    p.perceive()
    assert ocr.sizes == [(1280, 720)]


@pytest.mark.multi_resolution
def test_no_downscale_below_threshold(tmp_path):
    p, ocr = _p(tmp_path, phys=(1600, 900), logical=(1455, 818))       # 110%
    p.perceive()
    assert ocr.sizes == [(1600, 900)]


@pytest.mark.multi_resolution
def test_threshold_configurable(tmp_path):
    p, ocr = _p(tmp_path, phys=(1600, 900), logical=(1280, 720), downscale_min=1.3)
    p.perceive()
    assert ocr.sizes == [(1600, 900)]


@pytest.mark.multi_resolution
def test_downscale_disabled(tmp_path):
    p, ocr = _p(tmp_path, ocr_downscale=None)
    p.perceive()
    assert ocr.sizes == [(1600, 900)]


@pytest.mark.multi_resolution
def test_fixed_factor(tmp_path):
    p, ocr = _p(tmp_path, logical=(1600, 900), ocr_downscale=0.5)
    obs = p.perceive()
    assert ocr.sizes == [(800, 450)] and obs.elements[0]["bbox"] == pytest.approx([400, 200, 600, 260], abs=2)


@pytest.mark.exception
@pytest.mark.parametrize("bad", [0, -1, 1.5])
def test_invalid_factor(bad, tmp_path):
    p, _ = _p(tmp_path, ocr_downscale=bad)
    with pytest.raises(ValueError):
        p.perceive()


@pytest.mark.boundary
def test_tiny_region_not_downscaled(tmp_path):
    p, _ = _p(tmp_path)
    p._down = 0.5
    out = p._ocr_region(Image.new("RGB", (1600, 900), "white"), [0, 0, 40, 40], "t")
    assert p.ocr.sizes[-1] == (40, 40) and out


@pytest.mark.boundary
def test_upscale_preprocess_wins(tmp_path):
    """第3次找不到目标时的“放大再识别”优先，不与缩小叠加"""
    p, ocr = _p(tmp_path, preprocess="upscale")
    p.perceive()
    assert ocr.sizes == [(3200, 1800)]


@pytest.mark.functional
@pytest.mark.parametrize("scale, expect", [((2.0, 2.0), 0.5), ((1.5, 1.5), 1 / 1.5), ((1.0, 1.0), 1.0),
                                           ((1.25, 1.25), 0.8), ((1.1, 1.1), 1.0), ((2.0, 1.0), 1.0), (None, 1.0)])
def test_downscale_factor(scale, expect, tmp_path):
    p, _ = _p(tmp_path)
    assert p.downscale_factor(scale) == pytest.approx(expect)
