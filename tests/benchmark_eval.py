"""
第7周全面评估（模拟桌面）：20 个任务 × 6 种显示配置 × 2 种环境 × 2 个引擎 × N 个种子

  显示配置（逻辑分辨率 @ 缩放）：1280x720@100%、1366x768@100%、1920x1080@100%、1920x1080@125%、
                                 2560x1440@100%、3840x2160@150%（截图物理像素 = 逻辑 × 缩放）
  环境：clean    无随机干扰（只有 W19/W20 自带的加载慢、弹窗）
        noisy    每次运行从“可恢复故障”里随机抽 1 种叠加（OCR 漏字/错字、点击被吞、焦点被抢、截图失败…）
  引擎：v1（第4周闭环）与 v2（第6周鲁棒版），用同一份任务拆解，只比较执行阶段

模拟桌面（tests/fault_desktop.py）的截图是真的按像素画出来的，“OCR”从像素反查，
所以缩放、裁剪、坐标换算都和真实屏幕一样走完整流程；耗时用虚拟时钟计（不含真实 OCR 的计算时间，
真实 OCR 的分辨率影响见 tests/xvfb_resolution_eval.py）。

运行（仓库根目录，任何机器都可以，不动真实鼠标）：
    python tests/benchmark_eval.py                     # 默认 2 个种子，结果写到 report/week7_assets/
    python tests/benchmark_eval.py --seeds 1 --configs 1920x1080@1.0 --envs clean
"""
import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (REPO, REPO / "agent", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.agent_v2 import GUIAgentV2  # noqa: E402
from agent.basic_tasks import TaskContext, run_task  # noqa: E402
from agent.decomposer import Decomposer  # noqa: E402
from agent.eval_tasks import (aggregate, build_eval_tasks, error_class_counts, row_from_result,  # noqa: E402
                              summary_markdown, write_rows)
from agent.executor import ControllerExecutor  # noqa: E402
from agent.gui_agent import GUIAgent  # noqa: E402
from agent.planner import HybridPlanner, RulePlanner  # noqa: E402
from fault_desktop import FaultyDesktop  # noqa: E402
from perception.perceiver_v2 import PerceiverV2  # noqa: E402
from perception.screen_parser import ScreenPerceiver  # noqa: E402

CONFIGS = ["1280x720@1.0", "1366x768@1.0", "1920x1080@1.0", "1920x1080@1.25", "2560x1440@1.0", "3840x2160@1.5"]
ENVS = ("clean", "noisy")
# noisy 环境随机抽取的“可恢复”故障（第6周评测中 v2 能处理的那些；不含设计上必然失败的 slow_load_long/ocr_blind）
NOISE_FAULTS = ("ocr_flaky", "ocr_typo", "lost_click", "focus_steal", "screenshot_fail", "popup_timed",
                "ocr_lookalike", "ocr_split_line", "ocr_low_conf", "post_cover")


def parse_config(cfg: str):
    res, _, scale = cfg.partition("@")
    w, h = (int(x) for x in res.lower().split("x"))
    return (w, h), float(scale or 1.0)


def pick_noise(task_id: str, seed: int) -> str:
    """每个 (任务, 种子) 固定抽一种故障：不同显示配置、不同引擎面对同一种故障，便于对比"""
    return random.Random(f"{task_id}-{seed}").choice(NOISE_FAULTS)


def build(engine: str, logical, dpi: float, faults, seed: int, tmp: Path):
    sim = FaultyDesktop(tmp, logical=logical, dpi=dpi, faults=faults, seed=seed)
    apps = sim.app_manager()
    log = lambda *a, **k: None  # noqa: E731
    rule = RulePlanner(app_resolver=apps.resolve_app)
    executor = ControllerExecutor(sim, app_manager=apps, sleep=sim.sleep)
    if engine == "v1":
        perceiver = ScreenPerceiver(capture=sim, ocr=sim, logical_size_fn=sim.logical_size, region_fn=apps.screen_regions)
        agent = GUIAgent(perceiver, executor, planner=HybridPlanner("rule", rule), act_mode="rule",
                         sleep=sim.sleep, log=log, trace_dir=None)
    else:
        perceiver = PerceiverV2(capture=sim, ocr=sim, logical_size_fn=sim.logical_size, region_fn=apps.screen_regions,
                                save_frames=False)
        agent = GUIAgentV2(perceiver, executor, decomposer=Decomposer(rule, mode="rule"), act_mode="rule",
                           app_manager=apps, sleep=sim.sleep, log=log, trace_dir=str(tmp / "trace"), settle_sec=0.2)
    ctx = TaskContext(apps, tmp / "work", sim.chat_log, sleep=sim.sleep)
    return agent, sim, ctx


def run_case(engine: str, task_id: str, config: str, env: str, seed: int, tmp: Path) -> dict:
    logical, dpi = parse_config(config)
    tasks = {t.id: t for t in build_eval_tasks(tmp / "work")}
    task = tasks[task_id]
    noise = pick_noise(task_id, seed) if env == "noisy" else ""
    faults = tuple(task.sim_faults) + ((noise,) if noise else ())
    agent, sim, ctx = build(engine, logical, dpi, faults, seed, tmp)
    if engine == "v1":
        plan = Decomposer(RulePlanner(app_resolver=ctx.apps.resolve_app)).decompose(task.instruction).to_plan()
        orig = agent.run
        agent.run = lambda ins, checker=None: orig(ins, checker=checker, plan=plan)
    t0 = time.perf_counter()
    try:
        res = run_task(agent, task, ctx)
    except Exception as e:  # 评测框架本身不应因单个用例崩溃
        res = {"success": False, "error": f"{type(e).__name__}: {e}", "steps": []}
    res["sec"] = round(sim.t, 2)          # 虚拟时钟（与真实等待时间一致的口径）
    return row_from_result(task, res, engine=engine, config=config, env=env, noise=noise, seed=seed,
                           physical=f"{round(logical[0] * dpi)}x{round(logical[1] * dpi)}", scale=dpi,
                           wall_sec=round(time.perf_counter() - t0, 3), ocr_calls=sim.ocr_calls)


def evaluate(task_ids=None, configs=CONFIGS, envs=ENVS, engines=("v1", "v2"), seeds=2, progress=None):
    task_ids = task_ids or [t.id for t in build_eval_tasks()]
    rows, n = [], 0
    with tempfile.TemporaryDirectory() as d:
        for cfg in configs:
            for env in envs:
                for tid in task_ids:
                    for seed in range(seeds):
                        for eng in engines:
                            n += 1
                            tmp = Path(d) / f"{eng}_{tid}_{cfg.replace('@', '_')}_{env}_{seed}"
                            rows.append(run_case(eng, tid, cfg, env, seed, tmp))
                            if progress:
                                progress(n, rows[-1])
    return rows


def compare_markdown(rows, key, order=None, label=None) -> str:
    v1 = aggregate([r for r in rows if r["engine"] == "v1"], key)
    v2 = aggregate([r for r in rows if r["engine"] == "v2"], key)
    keys = order or sorted(set(v1) | set(v2), key=str)
    lines = [f"| {label or key} | v1 成功率 | v2 成功率 | v1 / v2 平均耗时(秒) | v1 / v2 步骤错误率 | v2 平均重试 |",
             "|---|---|---|---|---|---|"]
    for k in keys:
        a, b = v1.get(k), v2.get(k)
        if not a and not b:
            continue
        a = a or {"success": 0, "n": 0, "success_rate": 0, "avg_sec": 0, "step_error_rate": 0}
        b = b or {"success": 0, "n": 0, "success_rate": 0, "avg_sec": 0, "step_error_rate": 0, "avg_retries": 0}
        lines.append(f"| {k} | {a['success']}/{a['n']} = {a['success_rate']:.0%} | {b['success']}/{b['n']} = "
                     f"{b['success_rate']:.0%} | {a['avg_sec']:.1f} / {b['avg_sec']:.1f} | "
                     f"{a['step_error_rate']:.1%} / {b['step_error_rate']:.1%} | {b.get('avg_retries', 0):.2f} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="第7周全面评估（模拟桌面）")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--envs", default=",".join(ENVS))
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out", default=str(REPO / "report" / "week7_assets"))
    args = ap.parse_args(argv)
    configs = [c for c in args.configs.split(",") if c]
    envs = [e for e in args.envs.split(",") if e]
    tids = [t for t in args.tasks.split(",") if t] or None
    total = len(configs) * len(envs) * len(tids or build_eval_tasks()) * args.seeds * 2
    t0 = time.time()

    def progress(n, r):
        if n % 100 == 0 or n == total:
            print(f"  {n}/{total}  {time.time() - t0:.0f}s", flush=True)

    rows = evaluate(tids, configs, envs, seeds=args.seeds, progress=progress)
    out = Path(args.out)
    write_rows(rows, out / "sim_cases.csv")
    v2 = [r for r in rows if r["engine"] == "v2"]
    md = ["# 第7周全面评估（模拟桌面）", "",
          f"- {len(tids or build_eval_tasks())} 个任务 × {len(configs)} 种显示配置 × {len(envs)} 种环境 × {args.seeds} 个种子 × "
          f"2 个引擎 = {len(rows)} 次运行，用时 {time.time() - t0:.0f} 秒", "",
          "## v1 与 v2 对比：按环境", "", compare_markdown(rows, "env", list(envs), "环境"), "",
          "## 按难度", "", compare_markdown(rows, "level", ["L1", "L2", "L3"], "难度"), "",
          "## 按应用", "", compare_markdown(rows, "app", ["浏览器", "计算器", "记事本", "文件", "聊天", "跨应用"], "应用"), "",
          "## 按显示配置", "", compare_markdown(rows, "config", configs, "显示配置"), "",
          "## 按故障（noisy 环境）", "", compare_markdown([r for r in rows if r["env"] == "noisy"], "noise", None, "故障"), "",
          "## v2 明细", "", summary_markdown(v2, "v2.0 全部运行").split("\n", 2)[2]]
    (out / "sim_summary.md").write_text("\n".join(md), encoding="utf-8")
    summary = {"rows": len(rows), "by_engine": aggregate(rows, "engine"),
               "v2_by_level": aggregate(v2, "level"), "v2_by_app": aggregate(v2, "app"),
               "v2_by_config": aggregate(v2, "config"), "v2_error_classes": dict(error_class_counts(v2)),
               "v1_error_classes": dict(error_class_counts([r for r in rows if r["engine"] == "v1"]))}
    (out / "sim_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
