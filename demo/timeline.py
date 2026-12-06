"""演示时间线：把“场景开始 / 结束”标记和 Agent 的监控事件（events.jsonl）对齐到视频时间，生成字幕和分镜稿。

所有时间都用绝对时间戳（time.time()），视频第 0 帧的时间戳记为 t0，字幕时间 = 事件时间 - t0。
"""
import json
import time
from pathlib import Path
from typing import Callable, Iterable, List, Optional

# 哪些监控事件进字幕，以及怎么说（观众看的，比终端日志更口语化）
_MAX_TEXT = 46
# 一定要让观众看到的事件（挤在一起时顺延而不是丢掉）
KEY_EVENTS = ("plan", "retry", "recover", "degrade", "run_end")
# 错误类型（agent.recovery.classify_error）的中文说法
ERROR_CN = {"target_not_found": "没找到目标", "popup": "被弹窗挡住", "no_effect": "动作没生效", "window_lost": "窗口不见了",
            "app_launch": "程序启动慢", "perception": "截图 / 识别失败", "service": "模型服务异常",
            "execution": "执行出错", "invalid_action": "动作不合法", "postcondition": "完成检查没通过"}


def _short(s, n: int = _MAX_TEXT) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def event_caption(ev: dict) -> Optional[str]:
    """把一条监控事件转成一句字幕；不需要上字幕的事件返回 None"""
    k = ev.get("event")
    if k == "plan":
        gs = ev.get("goals") or []
        n = sum(len(g.get("subtasks", [])) for g in gs)
        return f"任务分解：{len(gs)} 个目标、{n} 个子任务"
    if k == "goal_start":
        return f"目标 {ev.get('goal')}：{_short(ev.get('description'))}"
    if k == "step_start":
        return f"第 {ev.get('index')} 步：{_short(ev.get('subtask'))}"
    if k == "retry":
        cls = ev.get("error_class")
        return f"检测到问题：{ERROR_CN.get(cls, cls)}，准备第 {ev.get('next_attempt')} 次尝试"
    if k == "recover":
        a = str(ev.get("action"))
        if a == "dismiss_popup":
            r = ev.get("result")
            r = "、".join(map(str, r)) if isinstance(r, (list, tuple)) else r
            return "发现新弹窗，自动关闭" + (f"「{_short(r, 20)}」" if r else "")
        if a == "refocus":
            return "目标窗口不在前台，自动切回"
        if a == "full_screen":
            return "前台窗口里没找到目标，改为识别全屏"
        if a == "backoff":
            return "等待界面稳定后重试"
        return f"自动恢复：{_short(ev.get('result') or a)}"
    if k == "degrade":
        return f"服务不可用，降级为 {ev.get('to')}"
    if k == "step_end" and not ev.get("ok"):
        return f"第 {ev.get('index')} 步失败：{_short(ev.get('error'))}"
    if k == "goal_end":
        return f"目标 {ev.get('goal')} {'完成' if ev.get('ok') else '未完成'}"
    if k == "run_end":
        return f"任务{'成功' if ev.get('success') else '失败'}，用时 {float(ev.get('sec') or 0):.1f} 秒"
    return None


class Timeline:
    """记录演示过程中的标记（场景开始 / 结束、片头卡片）并收集各场景的 Agent 事件"""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.t0: Optional[float] = None
        self.marks: List[dict] = []
        self.events: List[dict] = []

    def start(self, t0: Optional[float] = None):
        """视频开始的时刻（录屏第一帧）；不传就取当前时间"""
        self.t0 = self.clock() if t0 is None else float(t0)

    def mark(self, kind: str, **data) -> dict:
        """记一个标记，返回它（含绝对时间 ts）"""
        m = {"kind": kind, "ts": round(self.clock(), 3), **data}
        self.marks.append(m)
        return m

    def add_events(self, events: Iterable[dict], scene: str = ""):
        """加入一个场景的 Agent 事件（只要带 ts 的）"""
        for ev in events:
            if isinstance(ev, dict) and isinstance(ev.get("ts"), (int, float)):
                self.events.append({**ev, "scene": scene})

    def add_events_file(self, path, scene: str = "") -> int:
        """读取 events.jsonl 加入时间线，返回读到的事件数（文件不存在返回 0）"""
        p = Path(path)
        if not p.exists():
            return 0
        evs = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                evs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        self.add_events(evs, scene)
        return len(evs)

    def rel(self, ts: float) -> float:
        """绝对时间 → 视频时间（秒，不小于 0）"""
        if self.t0 is None:
            raise RuntimeError("Timeline 还没有 start()")
        return max(0.0, float(ts) - self.t0)

    def scene_spans(self) -> List[dict]:
        """每个场景在视频里的起止时间：[{scene, title, start, end, success}]"""
        spans, open_ = [], {}
        for m in self.marks:
            if m["kind"] == "scene_start":
                open_[m.get("scene")] = m
            elif m["kind"] == "scene_end" and m.get("scene") in open_:
                s = open_.pop(m["scene"])
                spans.append({"scene": m["scene"], "title": s.get("title", ""), "narration": s.get("narration", ""),
                              "highlight": s.get("highlight", ""),
                              "start": self.rel(s["ts"]), "end": self.rel(m["ts"]), "success": m.get("success"),
                              "sec": m.get("sec")})
        return spans

    def cues(self, min_dur: float = 1.0, max_dur: float = 4.0, end: Optional[float] = None,
             max_delay: float = 1.0) -> List[dict]:
        """生成字幕条目 [{start, end, text, scene, kind}]，按时间排序、互不重叠。

        - 每条字幕至少显示 min_dur 秒（来不及看清的不要）、最多 max_dur 秒；下一条出现时上一条结束。
        - 几个事件挤在一起（如“任务分解”“目标 G1”“第 1 步”同时发生）时，后面的顺延到前一条显示满 min_dur；
          顺延超过 max_delay 秒的普通步骤字幕直接丢掉；重试 / 恢复 / 任务结果这类关键字幕最多顺延 3 倍 max_delay。
        - 只有 1 个目标的场景不显示“目标 Gx”字幕（与任务本身重复）。
        - 片头卡片的旁白（kind=narration）与卡片同时出现、从不顺延，并截断此前还没播完的字幕；
          end 是视频总时长，用来截断最后一条。
        """
        raw = []
        for m in self.marks:
            if m["kind"] == "title_card":
                raw.append({"t": self.rel(m["ts"]), "text": m.get("text", ""), "scene": m.get("scene", ""),
                            "kind": "narration", "dur": float(m.get("dur") or max_dur), "key": True})
        goals = {ev.get("scene", ""): len(ev.get("goals") or []) for ev in self.events if ev.get("event") == "plan"}
        for ev in self.events:
            if ev.get("event") in ("goal_start", "goal_end") and goals.get(ev.get("scene", ""), 0) <= 1:
                continue
            txt = event_caption(ev)
            if txt:
                key = ev.get("event") in KEY_EVENTS or (ev.get("event") == "step_end" and not ev.get("ok"))
                raw.append({"t": self.rel(ev["ts"]), "text": txt, "scene": ev.get("scene", ""), "kind": "event",
                            "dur": max_dur, "key": key})
        raw.sort(key=lambda r: r["t"])
        out = []
        for r in raw:
            start = r["t"]
            if r["kind"] == "narration":
                while out and out[-1]["start"] >= start:      # 顺延到旁白之后的字幕作废
                    out.pop()
            if out:
                prev = out[-1]
                earliest = prev["start"] + min(min_dur, prev["want"])
                if start < earliest and r["kind"] != "narration":   # 旁白与卡片同步出现，从不顺延
                    delay = earliest - start
                    if (delay > max_delay and not r["key"]) or delay > 3 * max_delay:
                        continue
                    start = earliest
                prev["end"] = min(prev["end"], start)
            stop = start + r["dur"]
            if end is not None:
                stop = min(stop, end)
            if stop - start < 0.05:
                continue
            out.append({"start": start, "end": stop, "text": r["text"], "scene": r["scene"], "kind": r["kind"],
                        "want": r["dur"]})
        return [{k: (round(v, 3) if k in ("start", "end") else v) for k, v in c.items() if k != "want"}
                for c in out if c["end"] - c["start"] >= 0.05]

    def to_dict(self) -> dict:
        """保存到 timeline.json 的内容"""
        return {"t0": self.t0, "marks": self.marks, "events": self.events}

    @classmethod
    def from_dict(cls, d: dict) -> "Timeline":
        """从 timeline.json 的内容恢复"""
        tl = cls()
        tl.t0 = d.get("t0")
        tl.marks = list(d.get("marks") or [])
        tl.events = list(d.get("events") or [])
        return tl

    def save(self, path):
        """写 timeline.json"""
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Timeline":
        """读 timeline.json"""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def srt_time(sec: float) -> str:
    """秒 → SRT 时间格式 00:01:02,345"""
    ms = int(round(max(0.0, float(sec)) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cues: List[dict]) -> str:
    """字幕条目 → SRT 文本（剪映 / 必剪可直接导入）"""
    blocks = []
    for i, c in enumerate(cues, 1):
        blocks.append(f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}\n")
    return "\n".join(blocks)


def storyboard_markdown(spans: List[dict], cues: List[dict], scenes=None, title: str = "系统演示视频分镜稿") -> str:
    """生成分镜稿（Markdown）：每个场景的时间段、旁白、要展示的能力、结果、字幕列表，方便在剪映里精剪"""
    hl = {s.id: s.highlight for s in (scenes or [])}
    lines = [f"# {title}", "", "| 场景 | 时间段 | 标题 | 展示能力 | 结果 |", "|---|---|---|---|---|"]
    for sp in spans:
        res = "成功" if sp.get("success") else ("失败" if sp.get("success") is False else "-")
        lines.append(f"| {sp['scene']} | {srt_time(sp['start'])[:-4]} ~ {srt_time(sp['end'])[:-4]} | {sp['title']} | "
                     f"{sp.get('highlight') or hl.get(sp['scene'], '')} | {res} |")
    for sp in spans:
        lines += ["", f"## {sp['scene']} {sp['title']}", "", f"旁白：{sp.get('narration', '')}", ""]
        for c in cues:
            if c["scene"] == sp["scene"]:
                lines.append(f"- `{srt_time(c['start'])[3:-4]}` {c['text']}")
    return "\n".join(lines) + "\n"
