"""云端 / Linux 预览：在 Xvfb 虚拟屏幕上录一段演示视频（真实 Tk 窗口 + 真实 EasyOCR + 真实键鼠事件）。

Windows 真机才有浏览器、记事本、计算器；Linux 上只有模拟聊天程序，所以预览只录聊天类场景。
用途：不用占用 Windows 电脑就能检查录屏、字幕、步骤面板、分镜稿整条流水线，并作为周报配图来源。

    python -m demo.xvfb_preview --out demo_out/xvfb_preview      # 约 2 分钟（首次加载 EasyOCR 另计）

需要：Xvfb、python3-tk、python-xlib、easyocr、opencv-python、中文字体（fonts-noto-cjk）。
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT, REPO_ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from demo.scenes import DemoScene  # noqa: E402

PREVIEW_SCENES = [
    DemoScene("P1", "W06", "打开程序", "一句话打开聊天程序，并确认窗口真的出现了。", "系统 API + 窗口校验"),
    DemoScene("P2", "W09", "看屏幕发消息",
              "截图后用 OCR 识别屏幕文字，找到联系人和输入框的位置，再用鼠标点击和键盘输入。", "OCR 感知 + 元素定位"),
    DemoScene("P3", "W15", "连发两条消息", "复合指令被拆成两个目标，依次完成，并检查没有多发。", "任务分解"),
    DemoScene("P4", "W19", "界面加载慢", "联系人 4 秒后才出现：找不到时自动等待、换识别范围后重试。", "错误分类 + 重试"),
    DemoScene("P5", "W20", "弹窗打断", "选中联系人后弹出通知挡住输入框：识别出新弹窗，自动关闭后继续。", "弹窗检测 + 自动恢复"),
]


def start_xvfb(resolution: str = "1280x720", display_num: int = 0):
    """启动 Xvfb 并设置 DISPLAY；返回进程。display_num=0 时自动选一个没被占用的编号"""
    if not display_num:
        display_num = next(n for n in range(140, 400) if not Path(f"/tmp/.X11-unix/X{n}").exists())
    disp = f":{display_num}"
    proc = subprocess.Popen(["Xvfb", disp, "-screen", "0", f"{resolution}x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if Path(f"/tmp/.X11-unix/X{display_num}").exists():
            break
        time.sleep(0.05)
    os.environ["DISPLAY"] = disp
    return proc


def build_linux_agent(out_dir: Path, chat_log: Path):
    """在 Xvfb 上组装 v2 Agent：真实截图 + EasyOCR + 真实键鼠 + Xlib 窗口管理（与 Windows 的 build_agent 对应）"""
    from agent.agent_v2 import GUIAgentV2
    from agent.decomposer import Decomposer
    from agent.executor import ControllerExecutor
    from agent.factory import LazyOCR
    from agent.planner import RulePlanner
    from control.app_manager import AppManager
    from control.mouse_keyboard import MouseKeyboardController
    from gui.x11_windows import XlibWindowProvider
    from perception.perceiver_v2 import PerceiverV2
    from perception.screenshot import ScreenCapture

    capture = ScreenCapture(save_dir=str(out_dir / "runs" / "init"))
    ctl = MouseKeyboardController()
    apps = AppManager(windows=XlibWindowProvider(), controller=ctl, mock_chat_log=str(chat_log), search_paths=[])
    perceiver = PerceiverV2(capture=capture, ocr=LazyOCR("easyocr"), region_fn=apps.screen_regions)
    ex = ControllerExecutor(ctl, app_manager=apps, settle_sec=0.3)
    agent = GUIAgentV2(perceiver, ex, decomposer=Decomposer(RulePlanner(open_wait=1, app_resolver=apps.resolve_app)),
                       act_mode="rule", app_manager=apps, trace_dir=str(out_dir / "runs" / "init"), log=print,
                       settle_sec=0.3, post_wait=0.5)
    return agent, {"app_manager": apps, "capture": capture, "perceiver": perceiver}


def main(argv=None) -> int:
    """命令行入口：python -m demo.xvfb_preview [--out 目录] [--resolution 1280x720]"""
    ap = argparse.ArgumentParser(prog="python -m demo.xvfb_preview", description="Xvfb 上录制演示预览视频")
    ap.add_argument("--out", default=str(REPO_ROOT / "demo_out" / "xvfb_preview"))
    ap.add_argument("--resolution", default="1280x720")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--scenes", default="", help="如 P2,P5（默认全部）")
    ap.add_argument("--card-sec", type=float, default=3.0)
    args = ap.parse_args(argv)
    if not sys.platform.startswith("linux"):
        print("xvfb_preview 只能在 Linux 上运行；Windows 请用 python -m demo.run_demo")
        return 2
    from demo.compose import compose
    from demo.recorder import ScreenRecorder
    from demo.run_demo import record_demo
    from demo.scenes import select_scenes
    from demo.title_card import show_card
    from agent.basic_tasks import TaskContext
    from agent.eval_tasks import build_eval_tasks

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    xvfb = start_xvfb(args.resolution)
    try:
        chat_log = out_dir / "mock_chat.jsonl"
        agent, comp = build_linux_agent(out_dir, chat_log)
        comp["perceiver"].ocr.detect(str(_blank_png(out_dir)))     # 先加载 EasyOCR，免得录进 30 秒空白
        ctx = TaskContext(comp["app_manager"], Path(tempfile.gettempdir()) / "gui_agent_week4", chat_log)
        tasks = {t.id: t for t in build_eval_tasks(ctx.work_dir)}
        scenes = select_scenes(args.scenes, PREVIEW_SCENES)
        rec = ScreenRecorder(out_dir / "raw.mp4", fps=args.fps, scale=1.0)
        summary = record_demo(agent, scenes, tasks, ctx, out_dir, recorder=rec, card=show_card,
                              card_sec=args.card_sec, gap_sec=1.0, capture=comp["capture"], compose_fn=compose)
    finally:
        xvfb.terminate()
        xvfb.wait(timeout=5)
    for r in summary["results"]:
        print(f"{'✓' if r['success'] else '✗'} {r['scene']} {r['title']} {r['sec']} 秒 {r.get('error') or ''}")
    return 0 if summary["success"] == summary["total"] else 1


def _blank_png(out_dir: Path) -> Path:
    from PIL import Image
    p = out_dir / "_warmup.png"
    Image.new("RGB", (64, 32), "white").save(p)
    return p


if __name__ == "__main__":
    sys.exit(main())
