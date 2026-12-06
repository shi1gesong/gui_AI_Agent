"""一键录制系统演示视频（第8周交付物）：依次执行演示场景并录屏，结束后自动合成带字幕的成片。

Windows（Anaconda Prompt）：
    conda activate gui-agent-win
    cd %USERPROFILE%\\Desktop\\gui_AI_Agent
    python -m demo.run_demo --no-llm                 :: 6 个场景约 3~4 分钟，期间不要动鼠标键盘
    python -m demo.run_demo --no-llm --scenes S3,S6  :: 只录部分场景

输出目录 demo_out\\<时间>\\：
    demo_final.mp4   成片（字幕 + 场景标签 + 右上角步骤面板）     raw.mp4  原始录屏（不带字幕，便于剪映精剪）
    subtitles.srt    字幕文件（剪映 / 必剪可导入后再改）          分镜稿.md 每个场景的时间段、旁白、字幕
    results.json     每个场景是否成功、用时                      timeline.json 视频时间线（重新合成用）
    runs\\S1...\\     每个场景的截图、事件日志（与 agent.monitor 相同格式）
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.scenes import DemoScene, select_scenes  # noqa: E402
from demo.timeline import Timeline  # noqa: E402

INTRO_TITLE = "桌面 GUI 智能体演示"
INTRO_BODY = ("基于多模态大模型的桌面 GUI 智能体：用一句中文指令操作电脑。\n"
              "屏幕感知（截图 + OCR）→ 任务分解 → 动作执行 → 效果校验 → 出错自动恢复")


def outro_text(results: List[dict]) -> str:
    """片尾卡片文字：成功场景数与平均用时"""
    n = len(results)
    ok = sum(1 for r in results if r.get("success"))
    secs = [float(r.get("sec") or 0) for r in results]
    avg = sum(secs) / n if n else 0.0
    lines = [f"{n} 个场景，成功 {ok} 个，平均用时 {avg:.1f} 秒"]
    for r in results:
        lines.append(f"{'✓' if r.get('success') else '✗'} {r.get('scene')} {r.get('title')}  {float(r.get('sec') or 0):.1f} 秒")
    return "\n".join(lines)


def run_scenes(agent, scenes: List[DemoScene], tasks: dict, ctx, out_dir: Path, timeline: Timeline,
               card: Optional[Callable] = None, card_sec: float = 4.0, gap_sec: float = 1.5,
               capture=None, run_task: Optional[Callable] = None, sleep: Callable = time.sleep,
               log: Callable = print) -> List[dict]:
    """依次执行场景：标题卡片 → 准备 → Agent 执行 → 清理，并把场景标记和 Agent 事件写进时间线。

    tasks：任务编号 → EvalTask；ctx：TaskContext；card：显示卡片的函数（None = 不显示）；
    capture：ScreenCapture，用来把每个场景的截图存进各自的 runs 目录。返回每个场景的结果列表。
    """
    if run_task is None:
        from agent.basic_tasks import run_task
    results = []
    for sc in scenes:
        task = tasks.get(sc.task_id)
        if task is None:
            raise KeyError(f"场景 {sc.id} 引用的任务 {sc.task_id} 不存在")
        timeline.mark("scene_start", scene=sc.id, title=sc.title, narration=sc.narration, task=sc.task_id,
                      highlight=sc.highlight,
                      instruction=task.instruction)
        if card is not None:
            timeline.mark("title_card", scene=sc.id, text=f"{sc.id} {sc.title}：{sc.narration}", dur=card_sec)
            card(f"{sc.id}  {sc.title}", f"指令：{task.instruction}\n\n{sc.narration}", card_sec)
        trace = Path(out_dir) / "runs" / sc.id
        agent.trace_dir = trace
        if capture is not None:
            capture.save_dir = trace
        log(f"\n======== {sc.id} {sc.title}（{sc.task_id}）：{task.instruction} ========")
        t0 = time.time()
        try:
            r = run_task(agent, task, ctx)
        except Exception as e:  # 一个场景出错不影响后面的场景
            r = {"success": False, "error": f"{type(e).__name__}: {e}"}
        sec = round(float(r.get("sec") or (time.time() - t0)), 2)
        n_ev = timeline.add_events_file(trace / "events.jsonl", scene=sc.id)
        timeline.mark("scene_end", scene=sc.id, success=bool(r.get("success")), sec=sec)
        res = {"scene": sc.id, "task": sc.task_id, "title": sc.title, "instruction": task.instruction,
               "success": bool(r.get("success")), "sec": sec, "error": r.get("error") or r.get("check_msg"),
               "events": n_ev}
        results.append(res)
        log(f"  → {'成功' if res['success'] else '失败'}，{sec} 秒" + (f"：{res['error']}" if not res["success"] else ""))
        sleep(gap_sec)
    return results


def record_demo(agent, scenes, tasks, ctx, out_dir, recorder=None, card=None, card_sec: float = 4.0,
                gap_sec: float = 1.5, capture=None, compose_fn: Optional[Callable] = None,
                run_task: Optional[Callable] = None, sleep: Callable = time.sleep, log: Callable = print) -> dict:
    """完整流程：开始录屏 → 片头 → 各场景 → 片尾 → 停止录屏 → 保存时间线 / 结果 → 合成成片"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tl = Timeline()
    if recorder is not None:
        recorder.start()
        tl.start(recorder.t0)
    else:
        tl.start()
    if card is not None:
        tl.mark("title_card", scene="", text=INTRO_TITLE + "：用一句中文指令操作电脑", dur=card_sec)
        card(INTRO_TITLE, INTRO_BODY, card_sec)
    results = run_scenes(agent, scenes, tasks, ctx, out_dir, tl, card=card, card_sec=card_sec, gap_sec=gap_sec,
                         capture=capture, run_task=run_task, sleep=sleep, log=log)
    if card is not None:
        tl.mark("title_card", scene="", text="演示结束：" + outro_text(results).splitlines()[0], dur=card_sec)
        card("演示结束", outro_text(results), card_sec + 1)
    rec_info = recorder.stop() if recorder is not None else None
    tl.save(out_dir / "timeline.json")
    summary = {"results": results, "recording": rec_info,
               "success": sum(1 for r in results if r["success"]), "total": len(results)}
    (out_dir / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if recorder is not None and compose_fn is not None:
        try:
            summary["compose"] = compose_fn(out_dir)
        except Exception as e:
            summary["compose_error"] = f"{type(e).__name__}: {e}"
            log(f"[合成] 失败：{summary['compose_error']}（原始录屏 raw.mp4 仍可用，可稍后运行 python -m demo.compose {out_dir}）")
    return summary


def build_parser():
    """命令行参数"""
    ap = argparse.ArgumentParser(prog="python -m demo.run_demo", description="录制 GUI Agent 系统演示视频")
    ap.add_argument("--scenes", default="", help="只录部分场景，如 S1,S3（默认全部 6 个）")
    ap.add_argument("--no-llm", action="store_true", help="不连 Ollama（演示场景都能用规则完成，推荐）")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ocr", default="easyocr", choices=["easyocr", "paddleocr"])
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--scale", type=float, default=0.5, help="视频相对屏幕的缩放（2560×1440 × 0.5 = 1280×720）")
    ap.add_argument("--card-sec", type=float, default=4.0, help="每张标题卡片显示几秒")
    ap.add_argument("--gap-sec", type=float, default=1.5, help="场景之间停顿几秒")
    ap.add_argument("--no-record", action="store_true", help="只执行场景不录屏（彩排用）")
    ap.add_argument("--no-card", action="store_true", help="不显示标题卡片")
    ap.add_argument("--no-compose", action="store_true", help="录完不自动合成字幕版")
    ap.add_argument("--countdown", type=int, default=5)
    ap.add_argument("--out", default=None, help="输出目录（默认 demo_out/<时间>）")
    ap.add_argument("--list", action="store_true", help="列出演示场景")
    return ap


def main(argv=None) -> int:
    """命令行入口：python -m demo.run_demo [--no-llm] [--scenes S1,S3]"""
    args = build_parser().parse_args(argv)
    scenes = select_scenes(args.scenes)
    if args.list:
        for s in scenes:
            print(f"{s.id}  {s.task_id}  {s.title:<10} {s.highlight}")
        return 0
    import tempfile
    from agent.basic_tasks import TaskContext
    from agent.eval_tasks import build_eval_tasks
    from agent.factory import AgentConfig, build_agent
    from demo.compose import compose
    from demo.recorder import ScreenRecorder
    from demo.title_card import show_card

    out_dir = Path(args.out) if args.out else REPO_ROOT / "demo_out" / time.strftime("%Y%m%d_%H%M%S")
    chat_log = out_dir / "mock_chat.jsonl"
    cfg = AgentConfig(use_llm=not args.no_llm, ocr_engine=args.ocr, chat_log=str(chat_log),
                      run_dir=str(out_dir / "runs" / "init"), engine="v2")
    if args.model:
        cfg.model = args.model
    agent, comp = build_agent(cfg)
    ctx = TaskContext(comp["app_manager"], Path(tempfile.gettempdir()) / "gui_agent_week4", chat_log)
    tasks = {t.id: t for t in build_eval_tasks(ctx.work_dir)}
    print(f"即将录制 {len(scenes)} 个场景：" + "、".join(f"{s.id} {s.title}" for s in scenes))
    print("建议：先把 Anaconda Prompt 窗口缩小，拖到屏幕右下角；关掉无关窗口和消息提醒。")
    print(f"{args.countdown} 秒后开始，期间请不要操作鼠标键盘（紧急停止：把鼠标甩到屏幕任意一角）")
    time.sleep(max(0, args.countdown))
    recorder = None if args.no_record else ScreenRecorder(out_dir / "raw.mp4", fps=args.fps, scale=args.scale)
    summary = record_demo(agent, scenes, tasks, ctx, out_dir, recorder=recorder,
                          card=None if args.no_card else show_card, card_sec=args.card_sec, gap_sec=args.gap_sec,
                          capture=comp.get("capture"), compose_fn=None if args.no_compose else compose)
    print("\n" + outro_text(summary["results"]))
    if summary.get("compose"):
        print(f"\n成片：{summary['compose']['final']}\n字幕：{summary['compose']['srt']}")
    print(f"输出目录：{out_dir}")
    return 0 if summary["success"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
