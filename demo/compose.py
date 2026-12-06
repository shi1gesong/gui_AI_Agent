"""成片合成：在原始录屏（raw.mp4）上叠加字幕条、场景标签和步骤面板，输出 demo_final.mp4 + subtitles.srt + 分镜稿。

    python -m demo.compose demo_out\\20261206_150000             :: 重新合成
    python -m demo.compose demo_out\\20261206_150000 --no-panel  :: 不要右上角的步骤面板

字幕也单独导出成 SRT：想在剪映 / 必剪里精剪时，导入 raw.mp4 + subtitles.srt 即可，字幕可再编辑。
叠加层按“状态”缓存（字幕 / 场景 / 步骤没变就复用同一张透明图），几分钟的视频合成只要几十秒。
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from demo.scenes import DEFAULT_SCENES
    from demo.timeline import Timeline, storyboard_markdown, to_srt
except ImportError:  # 直接 python demo/compose.py 运行
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from demo.scenes import DEFAULT_SCENES
    from demo.timeline import Timeline, storyboard_markdown, to_srt

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def find_font(candidates=None) -> Optional[str]:
    """找一个能显示中文的字体文件；都没有时返回 None（字幕会变成方框，SRT 不受影响）"""
    for c in candidates or FONT_CANDIDATES:
        if Path(c).exists():
            return c
    return None


def wrap_to_width(text: str, measure, max_width: float, max_lines: int = 2) -> List[str]:
    """按像素宽度把字幕折成最多 max_lines 行（逐字累加，中文没有空格）；放不下的部分用“…”截断"""
    text = str(text or "")
    lines, cur = [], ""
    for ch in text:
        if cur and measure(cur + ch) > max_width:
            lines.append(cur)
            cur = ch
            if len(lines) == max_lines:
                break
        else:
            cur += ch
    else:
        lines.append(cur)
        return lines
    last = lines[-1]
    while last and measure(last + "…") > max_width:
        last = last[:-1]
    lines[-1] = last + "…"
    return lines


def draw_mark(d, state: str, x: float, y: float, size: float, color) -> None:
    """画步骤状态标记（不依赖字体）：ok 对勾、fail 叉、running 三角形，其他画小圆点"""
    s = size
    if state == "ok":
        d.line([(x, y + s * 0.55), (x + s * 0.4, y + s * 0.95), (x + s, y + s * 0.1)], fill=color, width=max(2, int(s / 6)))
    elif state == "fail":
        wd = max(2, int(s / 6))
        d.line([(x, y), (x + s, y + s)], fill=color, width=wd)
        d.line([(x, y + s), (x + s, y)], fill=color, width=wd)
    elif state == "running":
        d.polygon([(x, y), (x + s, y + s / 2), (x, y + s)], fill=color)
    else:
        d.ellipse([x + s * 0.35, y + s * 0.35, x + s * 0.65, y + s * 0.65], fill=color)


def step_states(events: List[dict], scene: str, t_rel: float, t0: float) -> List[Tuple[int, str, str]]:
    """某场景到视频时间 t_rel 为止的步骤状态：[(序号, 子任务, 状态)]，状态为 running / ok / fail"""
    steps: Dict[int, list] = {}
    for ev in events:
        if ev.get("scene") != scene or ev["ts"] - t0 > t_rel:
            continue
        k = ev.get("event")
        if k == "step_start":
            steps[ev.get("index")] = [ev.get("index"), str(ev.get("subtask") or ""), "running"]
        elif k == "step_end" and ev.get("index") in steps:
            steps[ev["index"]][2] = "ok" if ev.get("ok") else "fail"
    return [tuple(steps[i]) for i in sorted(steps, key=lambda x: (x is None, x))]


def active_at(items: List[dict], t: float) -> Optional[dict]:
    """items（带 start / end）里在时间 t 生效的那一个；没有返回 None"""
    for it in items:
        if it["start"] <= t < it["end"]:
            return it
    return None


class Overlay:
    """把字幕 / 场景标签 / 步骤面板画成一张 RGBA 透明图（PIL），再叠加到视频帧上"""

    COLOR = {"ok": (120, 230, 140), "fail": (255, 120, 110), "running": (255, 220, 120)}

    def __init__(self, size: Tuple[int, int], font_path: Optional[str] = None, panel: bool = True,
                 max_panel_steps: int = 8):
        from PIL import ImageFont
        self.size = tuple(size)
        self.panel = panel
        self.max_panel_steps = max_panel_steps
        w, h = self.size
        self.fs_sub = max(14, int(h * 0.04))
        self.fs_small = max(11, int(h * 0.024))
        self.font_path = font_path
        if font_path:
            self.f_sub = ImageFont.truetype(font_path, self.fs_sub)
            self.f_small = ImageFont.truetype(font_path, self.fs_small)
        else:
            self.f_sub = self.f_small = ImageFont.load_default()
        self._cache: Dict[tuple, object] = {}

    def render(self, subtitle: Optional[str], scene_label: Optional[str], steps) -> Optional[object]:
        """生成叠加层（numpy RGBA 数组）；什么都不用画时返回 None。相同内容只画一次"""
        key = (subtitle, scene_label, tuple(steps) if (self.panel and steps) else ())
        if key in self._cache:
            return self._cache[key]
        if not subtitle and not scene_label and not key[2]:
            self._cache[key] = None
            return None
        import numpy as np
        from PIL import Image, ImageDraw
        w, h = self.size
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        pad = max(6, int(h * 0.012))
        if subtitle:
            # 按字形实际上下边界排版（PIL 的 text 坐标含字体上留白，直接用字号排版会让第二行贴住框底）
            top, gh = self._glyph_box(d, self.f_sub)
            lines = wrap_to_width(subtitle, lambda t: d.textlength(t, font=self.f_sub), w * 0.9, max_lines=2)
            lh = gh + pad // 2
            tw = max(d.textlength(t, font=self.f_sub) for t in lines)
            by1 = h - pad * 2
            by0 = by1 - (lh * len(lines) - pad // 2) - pad * 1.6
            d.rounded_rectangle([max(0, (w - tw) / 2 - pad * 2), by0, min(w, (w + tw) / 2 + pad * 2), by1],
                                radius=pad, fill=(0, 0, 0, 170))
            for j, t in enumerate(lines):
                lw = d.textlength(t, font=self.f_sub)
                d.text(((w - lw) / 2, by0 + pad * 0.8 + j * lh - top), t, font=self.f_sub, fill=(255, 255, 255, 255))
        if scene_label:
            tw = d.textlength(scene_label, font=self.f_small)
            d.rounded_rectangle([pad, pad, pad * 3 + tw, pad * 3 + self.fs_small], radius=pad, fill=(7, 120, 220, 210))
            d.text((pad * 2, pad * 1.6), scene_label, font=self.f_small, fill=(255, 255, 255, 255))
        if key[2]:
            # 状态标记用图形画（✓ ✗ ▶ 这些符号微软雅黑里没有，2026-12-06 真机成片里显示成了方框）
            shown = list(key[2])[-self.max_panel_steps:]
            lines = [(f"{i}. {txt[:22]}{'…' if len(txt) > 22 else ''}", st) for i, txt, st in shown]
            top, gh = self._glyph_box(d, self.f_small)
            lh = gh + pad // 2
            ms = self.fs_small                                   # 标记占的宽度
            mk = gh * 0.8                                        # 标记边长，与字形同高居中
            pw = max(d.textlength(t, font=self.f_small) for t, _ in lines) + pad * 3 + ms
            px0 = w - pw - pad
            d.rounded_rectangle([px0, pad, w - pad, pad * 2.5 + lh * len(lines) - pad // 2], radius=pad,
                                fill=(20, 20, 20, 170))
            for j, (t, st) in enumerate(lines):
                y = pad * 1.75 + j * lh                          # 这一行字形的上边
                color = self.COLOR.get(st, (230, 230, 230))
                draw_mark(d, st, px0 + pad, y + (gh - mk) / 2, mk, color)
                d.text((px0 + pad * 2 + ms, y - top), t, font=self.f_small, fill=color)
        arr = np.asarray(img)
        self._cache[key] = arr
        return arr

    @staticmethod
    def _glyph_box(d, font) -> Tuple[float, float]:
        """中文字形相对 text 坐标的上边偏移与高度（用“国Ag”量，含上下伸部）"""
        x0, y0, x1, y1 = d.textbbox((0, 0), "国Ag", font=font)
        return y0, max(1, y1 - y0)

    @staticmethod
    def blend(frame_rgb, overlay_rgba):
        """把 RGBA 叠加层按透明度混合到 RGB 帧上，返回新数组"""
        if overlay_rgba is None:
            return frame_rgb
        import numpy as np
        a = overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0
        out = frame_rgb.astype(np.float32) * (1 - a) + overlay_rgba[:, :, :3].astype(np.float32) * a
        return out.astype(np.uint8)


def compose(out_dir, panel: bool = True, font: Optional[str] = None, raw_name: str = "raw.mp4",
            final_name: str = "demo_final.mp4", log=print) -> dict:
    """合成成片。out_dir 里需要 raw.mp4 与 timeline.json；返回 {final, srt, storyboard, frames, cues}"""
    import cv2
    out_dir = Path(out_dir)
    tl = Timeline.load(out_dir / "timeline.json")
    cap = cv2.VideoCapture(str(out_dir / raw_name))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开 {out_dir / raw_name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n / fps if n else None
    cues = tl.cues(end=duration)
    spans = tl.scene_spans()
    (out_dir / "subtitles.srt").write_text(to_srt(cues), encoding="utf-8-sig")
    (out_dir / "分镜稿.md").write_text(storyboard_markdown(spans, cues, DEFAULT_SCENES), encoding="utf-8")
    font = font or find_font()
    if not font:
        log("[合成] 没找到中文字体，视频里的字幕会显示成方框；subtitles.srt 不受影响")
    ov = Overlay((w, h), font, panel=panel)
    writer = cv2.VideoWriter(str(out_dir / final_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = i / fps
        cue = active_at(cues, t)
        sp = active_at(spans, t)
        steps = step_states(tl.events, sp["scene"], t, tl.t0) if (sp and panel) else []
        label = f"{sp['scene']} {sp['title']}" if sp else None
        rgba = ov.render(cue["text"] if cue else None, label, steps)
        if rgba is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            bgr = cv2.cvtColor(Overlay.blend(rgb, rgba), cv2.COLOR_RGB2BGR)
        writer.write(bgr)
        i += 1
    cap.release()
    writer.release()
    log(f"[合成] {i} 帧，{len(cues)} 条字幕 → {out_dir / final_name}")
    return {"final": str(out_dir / final_name), "srt": str(out_dir / "subtitles.srt"),
            "storyboard": str(out_dir / "分镜稿.md"), "frames": i, "cues": len(cues), "font": font}


def main(argv=None) -> int:
    """命令行入口：python -m demo.compose <输出目录> [--no-panel] [--font 字体文件]"""
    ap = argparse.ArgumentParser(prog="python -m demo.compose", description="录屏 + 时间线 → 带字幕的演示成片")
    ap.add_argument("out_dir")
    ap.add_argument("--no-panel", action="store_true", help="不画右上角的步骤面板")
    ap.add_argument("--font", default=None, help="中文字体文件（默认自动找微软雅黑 / 黑体 / Noto）")
    args = ap.parse_args(argv)
    compose(args.out_dir, panel=not args.no_panel, font=args.font)
    return 0


if __name__ == "__main__":
    sys.exit(main())
