"""
第7周：不同分辨率 / 缩放下的真实感知与端到端表现（Xvfb 虚拟屏幕 + 真实 EasyOCR + 真实鼠标键盘）

模拟桌面的“OCR”是从像素反查的，不受字号影响；真实 OCR 对字号很敏感。这个脚本在 Linux 虚拟屏幕上
用真实 Tk 窗口（apps/mock_chat.py）复现 Windows 的“分辨率 × 缩放”：
  - Xvfb -screen WxH  决定屏幕分辨率；
  - Xvfb -dpi D       决定 Tk 字号的像素大小（96 = 100%，144 = 150%，192 = 200%），窗口尺寸同比例放大，
                      与 Windows 显示缩放的效果一致（同样的界面，文字和控件按比例变大）。

每个配置测两件事：
  1. 感知：全屏 OCR 与只识别聊天窗口（v2 的 ROI）各一次，对照 mock_chat --layout 导出的真实控件文字，
     统计控件文字召回率（完全一致 / 可匹配 = grounding.match_score ≥ 0.8）、平均置信度、耗时（3 次取中位数）；
  2. 端到端：v2.0 + 真实 EasyOCR 依次执行 W09、W10、W11、W15（发消息类任务，都需要 OCR 定位），
     用聊天日志客观判定成功，记录耗时（默认每个任务 2 次）。

运行（Linux，需要 Xvfb、python3-tk、xclip、easyocr）：
    python tests/xvfb_resolution_eval.py                         # 全部 7 个配置，结果写到 report/week7_assets/
    python tests/xvfb_resolution_eval.py --configs 1920x1080@96 --tasks W09
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO, REPO / "agent", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CHAT = REPO / "apps" / "mock_chat.py"
CONFIGS = ["1280x720@96", "1920x1080@72", "1920x1080@96", "2560x1440@96", "2560x1440@144", "3840x2160@96",
           "3840x2160@192"]
E2E_TASKS = ["W09", "W10", "W11", "W15"]
BASE_WIN = (900, 600)
REPEAT = int(os.environ.get("W7_REPEAT", "2"))      # 端到端每个任务重复次数


def parse(cfg: str):
    res, _, dpi = cfg.partition("@")
    w, h = (int(x) for x in res.lower().split("x"))
    return w, h, int(dpi or 96)


def win_geom(cfg: str):
    w, h, dpi = parse(cfg)
    f = dpi / 96
    ww, wh = min(w - 40, round(BASE_WIN[0] * f)), min(h - 40, round(BASE_WIN[1] * f))
    return 20, 20, ww, wh


def recall(items, layout, thr=0.8):
    """layout 中每个控件文字能否在 OCR 结果里找到：exact 完全一致；match 用 grounding 的匹配分数 ≥ thr"""
    from agent.grounding import match_score, normalize_text
    texts = [it["text"] for it in layout if normalize_text(it["text"])]
    got = [e["text"] for e in items]
    exact = sum(1 for t in texts if any(normalize_text(t) == normalize_text(g) for g in got))
    match = sum(1 for t in texts if any(match_score(t, g) >= thr for g in got))
    miss = [t for t in texts if not any(match_score(t, g) >= thr for g in got)]
    return {"targets": len(texts), "exact": exact, "match": match, "missed": miss}


# ---------------------------------------------------------------------- #
# worker：在已设置好 DISPLAY 的子进程里跑一个配置
# ---------------------------------------------------------------------- #
def worker(cfg: str, tasks, out_json: Path, downscale: bool = False):
    import pyautogui  # noqa: F401  （按当前 DISPLAY 初始化）
    from agent.agent_v2 import GUIAgentV2
    from agent.basic_tasks import TaskContext
    from agent.decomposer import Decomposer
    from agent.eval_tasks import build_eval_tasks
    from agent.executor import ControllerExecutor
    from agent.planner import RulePlanner
    from control.app_manager import AppManager
    from control.mouse_keyboard import MouseKeyboardController
    from perception.ocr_detector import OCRDetector
    from perception.perceiver_v2 import PerceiverV2
    from perception.screenshot import ScreenCapture
    from PIL import Image

    tmp = Path(tempfile.mkdtemp(prefix="w7res_"))
    x, y, w, h = win_geom(cfg)
    procs = []
    layout, log = tmp / "layout.json", tmp / "chat.jsonl"

    def spawn(cmd, **kw):
        if layout.exists():
            layout.unlink()
        cmd = list(cmd) + ["--layout", str(layout), "--borderless", "--geometry", f"{w}x{h}+{x}+{y}"]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for _ in range(200):
            if layout.exists():
                break
            time.sleep(0.05)
        time.sleep(0.5)

    def kill_all():
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=5)
        procs.clear()

    from gui.x11_windows import XlibWindowProvider
    xwin = XlibWindowProvider()          # 多目标任务（W15）的“切换到模拟聊天”需要窗口提供者
    ocr = OCRDetector(engine="easyocr")
    w0, h0, dpi0 = parse(cfg)
    down = (96 / dpi0) if (downscale and dpi0 > 96) else None     # Linux 下没有逻辑/物理坐标之分，直接给固定系数
    result = {"downscale": down, "config": cfg, "screen": "x".join(map(str, parse(cfg)[:2])), "dpi": parse(cfg)[2],
              "scale": parse(cfg)[2] / 96, "window": [x, y, w, h]}

    # ---------- 1. 感知 ----------
    spawn([sys.executable, str(CHAT), "--log", str(log)])
    lay = json.loads(layout.read_text(encoding="utf-8"))
    import mss
    with mss.mss() as s:
        g = s.grab(s.monitors[1])
        img = Image.frombytes("RGB", g.size, g.rgb)
    full_path = tmp / "full.png"
    img.save(full_path)
    roi_path = tmp / "roi.png"
    roi_img = img.crop((x, y, x + w, y + h))
    if down:
        roi_img = roi_img.resize((round(w * down), round(h * down)), Image.LANCZOS)
    roi_img.save(roi_path)
    ocr.detect(str(roi_path))                       # 预热模型
    for name, path in (("full", full_path), ("roi", roi_path)):
        secs = []
        for _ in range(3):                          # 取 3 次的中位数，减少 CPU 抖动的影响
            t = time.perf_counter()
            items = ocr.detect(str(path))
            secs.append(time.perf_counter() - t)
        sec = sorted(secs)[1]
        rc = recall(items, lay)
        confs = [float(e.get("confidence", 0)) for e in items]
        result[name] = {"sec": round(sec, 2), "n_items": len(items), **rc,
                        "mean_conf": round(sum(confs) / len(confs), 3) if confs else 0.0}
    kill_all()

    # ---------- 2. 端到端 ----------
    defs = {t.id: t for t in build_eval_tasks(tmp / "work")}
    e2e = []
    for tid in [t for _ in range(REPEAT) for t in tasks]:
        task = defs[tid]
        log.write_text("", encoding="utf-8")
        ctl = MouseKeyboardController()
        apps = AppManager(spawn=spawn, windows=xwin, controller=ctl, mock_chat_log=str(log), search_paths=[],
                          sleep=time.sleep)
        p = PerceiverV2(capture=ScreenCapture(save_dir=str(tmp / f"shots_{tid}")), ocr=ocr,
                        region_fn=lambda: {"include": [x, y, x + w, y + h], "exclude": []},
                        ocr_downscale=down)
        agent = GUIAgentV2(p, ControllerExecutor(ctl, app_manager=apps, settle_sec=0.3),
                           decomposer=Decomposer(RulePlanner(open_wait=1)), act_mode="rule", app_manager=apps,
                           trace_dir=str(tmp / f"trace_{tid}"), log=lambda *a, **k: None, settle_sec=0.3,
                           post_wait=0.5)
        ctx = TaskContext(apps, tmp / "work", log)
        t0 = time.perf_counter()
        try:
            r = agent.run(task.instruction)
            err = r.get("error") or next((s.get("error") for s in r.get("steps", []) if not s.get("ok")), "")
        except Exception as e:
            r, err = {"success": False}, f"{type(e).__name__}: {e}"
        sec = time.perf_counter() - t0
        ok_check, msg = task.check(ctx)
        rb = r.get("robustness") or {}
        e2e.append({"task": tid, "success": bool(r.get("success")) and ok_check, "check_ok": ok_check,
                    "agent_ok": bool(r.get("success")), "sec": round(sec, 1), "retries": rb.get("retries", 0),
                    "error": (str(err or "") or ("" if ok_check else msg))[:140]})
        kill_all()
        time.sleep(0.3)
    result["e2e"] = e2e
    kill_all()
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------- #
# 主进程：为每个配置起一个 Xvfb，再在子进程里跑 worker
# ---------------------------------------------------------------------- #
def run_config(cfg: str, tasks, out_dir: Path, display_no: int, downscale: bool = False) -> dict:
    w, h, dpi = parse(cfg)
    while Path(f"/tmp/.X11-unix/X{display_no}").exists():   # 别连到残留的旧虚拟屏幕上（上面可能还开着旧窗口）
        display_no += 1
    disp = f":{display_no}"
    xv = subprocess.Popen(["Xvfb", disp, "-screen", "0", f"{w}x{h}x24", "-dpi", str(dpi), "-nolisten", "tcp"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if Path(f"/tmp/.X11-unix/X{display_no}").exists():
                break
            time.sleep(0.05)
        if xv.poll() is not None:
            return {"config": cfg, "error": f"Xvfb {disp} 启动失败"}
        out_json = out_dir / f"res_{cfg.replace('@', '_')}{'_ds' if downscale else ''}.json"
        env = dict(os.environ, DISPLAY=disp)
        subprocess.run([sys.executable, __file__, "--worker", cfg, "--tasks", ",".join(tasks), "--json", str(out_json)]
                       + (["--downscale"] if downscale else []), env=env, check=False, timeout=1800)
        return json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {"config": cfg,
                                                                                            "error": "worker 失败"}
    finally:
        xv.terminate()
        xv.wait(timeout=5)


def to_markdown(results) -> str:
    lines = ["| 配置（分辨率@DPI） | 缩放 | 全屏 OCR 耗时(秒) | 窗口 OCR 耗时(秒) | 全屏 控件可匹配 | 窗口 控件可匹配 | "
             "窗口 完全一致 | 平均置信度 | 端到端成功 | 端到端平均耗时(秒) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "full" not in r:
            lines.append(f"| {r['config']} | – | 失败: {r.get('error')} |||||||| ")
            continue
        f, o, e = r["full"], r["roi"], r.get("e2e", [])
        ok = sum(x["success"] for x in e)
        tag = f"{r['config']}（缩小 {r['downscale']:.2f} 后识别）" if r.get("downscale") else r["config"]
        lines.append(f"| {tag} | {r['scale']:.0%} | {f['sec']:.2f} | {o['sec']:.2f} | {f['match']}/{f['targets']} | "
                     f"{o['match']}/{o['targets']} | {o['exact']}/{o['targets']} | {o['mean_conf']:.2f} | "
                     f"{ok}/{len(e)} | {sum(x['sec'] for x in e) / max(1, len(e)):.1f} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="第7周 不同分辨率/缩放下的真实感知与端到端评测（Xvfb）")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--tasks", default=",".join(E2E_TASKS))
    ap.add_argument("--out", default=str(REPO / "report" / "week7_assets"))
    ap.add_argument("--repeat", type=int, default=REPEAT, help="端到端每个任务重复几次")
    ap.add_argument("--downscale", action="store_true", help="高缩放配置先按缩放比例缩小再 OCR（第7周优化）")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--json", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    tasks = [t for t in args.tasks.split(",") if t]
    os.environ["W7_REPEAT"] = str(args.repeat)
    if args.worker:
        worker(args.worker, tasks, Path(args.json), args.downscale)
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    t0 = time.time()
    for i, cfg in enumerate(c for c in args.configs.split(",") if c):
        print(f"[{time.time() - t0:.0f}s] {cfg} …", flush=True)
        results.append(run_config(cfg, tasks, out, 140 + i, args.downscale))
        r = results[-1]
        if "e2e" in r:
            print(f"   OCR 窗口 {r['roi']['match']}/{r['roi']['targets']}  {r['roi']['sec']}s；端到端 "
                  f"{sum(x['success'] for x in r['e2e'])}/{len(r['e2e'])}", flush=True)
    # 合并输出目录里已有的各配置结果（可以分几次只重跑部分配置）
    key = lambda r: (r.get("config"), bool(r.get("downscale")))  # noqa: E731
    done = {key(r): r for r in results}
    for f in out.glob("res_*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        done.setdefault(key(r), r)
    order = {c: i for i, c in enumerate(CONFIGS)}
    results = sorted(done.values(), key=lambda r: (bool(r.get("downscale")), order.get(r.get("config"), 99),
                                                   str(r.get("config"))))
    (out / "resolution_real.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["# 第7周 不同分辨率 / 缩放下的真实感知与端到端（Xvfb + 真实 EasyOCR）", "", to_markdown(results), "",
          "## 端到端失败明细", ""]
    for r in results:
        for e in r.get("e2e", []):
            if not e["success"]:
                md.append(f"- {r['config']} {e['task']}：{e['error']}")
        if r.get("roi", {}).get("missed"):
            md.append(f"- {r['config']} 窗口 OCR 未识别到：{r['roi']['missed']}")
    (out / "resolution_real.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
