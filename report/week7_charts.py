"""
第7周性能分析可视化：读取评测结果，画出《系统全面评估报告》用到的图（Matplotlib）

输入（都在 report/week7_assets/ 下，缺哪个就跳过对应的图）：
  sim_cases.csv           tests/benchmark_eval.py 的模拟桌面评测（20 任务 × 6 显示配置 × clean/noisy × v1/v2）
  resolution_real.json    tests/xvfb_resolution_eval.py 的真实 EasyOCR 分辨率/缩放实验
  real_*.csv              真机 python -m agent.eval_tasks 的 results.csv（复制进来，文件名以 real_ 开头）
  real_by_task.csv        或者：真机 summary.md 里“按任务”表整理成的汇总（engine,task,level,app,runs,success,avg_sec）
输出：report/week7_assets/fig*.png

运行：python report/week7_charts.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ASSETS = HERE / "week7_assets"
# 参考配色（dataviz 参考调色板 light 模式 1、2 号位；文字用中性色，不用系列色）
C_V2, C_V1, C_ALT = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LEVELS = ["L1", "L2", "L3"]
LEVEL_NAMES = {"L1": "L1 简单", "L2": "L2 中等", "L3": "L3 困难"}
APPS = ["浏览器", "计算器", "记事本", "文件", "聊天", "跨应用"]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
                 "PingFang SC"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 13,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                         "savefig.dpi": 150, "savefig.bbox": "tight"})
    return plt


def read_csv(path: Path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("success", "false_success", "check_ok", "agent_complete", "needs_ocr"):
            if k in r:
                r[k] = str(r[k]).strip().lower() == "true"
        for k in ("sec", "attempts", "failed_attempts", "retries", "steps", "goals"):
            if k in r and r[k] not in ("", None):
                r[k] = float(r[k])
    return rows


def rate(rows, key, val, engine=None):
    rs = [r for r in rows if r.get(key) == val and (engine is None or r.get("engine") == engine)]
    return (sum(r["success"] for r in rs) / len(rs), len(rs)) if rs else (None, 0)


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bar_labels(ax, bars, fmt="{:.0%}"):
    for b in bars:
        v = b.get_height()
        if v is None:
            continue
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)


def grouped_success(plt, rows, key, cats, labels, title, out, note=""):
    import numpy as np
    x = np.arange(len(cats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cats) + 2), 4))
    for i, (eng, color) in enumerate((("v1", C_V1), ("v2", C_V2))):
        vals = [rate(rows, key, c, eng)[0] or 0 for c in cats]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=color, label=f"{eng}.0", zorder=2)
        _bar_labels(ax, bars)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("任务成功率")
    ax.set_title(title, loc="left", pad=28)
    _grid(ax)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
    if note:
        fig.text(0.01, -0.02, note, fontsize=8, color=INK2, ha="left", va="top")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_time_by_level(plt, rows, out):
    import numpy as np
    v2 = [r for r in rows if r["engine"] == "v2" and r["success"]]
    data = [[r["sec"] for r in v2 if r["level"] == lv] for lv in LEVELS]
    fig, ax = plt.subplots(figsize=(6, 4))
    bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=True,
                    medianprops={"color": INK, "linewidth": 1.5}, flierprops={"marker": "o", "markersize": 4,
                                                                             "markerfacecolor": C_V2, "alpha": 0.4})
    for p in bp["boxes"]:
        p.set(facecolor=C_V2 + "55", edgecolor=C_V2)
    for i, d in enumerate(data, 1):
        if d:
            ax.annotate(f"均值 {np.mean(d):.1f}s", (i, max(d)), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(1, 4), [LEVEL_NAMES[lv] for lv in LEVELS])
    ax.set_ylabel("执行时间（秒，虚拟时钟）")
    ax.set_title("v2.0 成功运行的执行时间分布（模拟桌面）", loc="left")
    _grid(ax)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_noise(plt, rows, out):
    import numpy as np
    noisy = [r for r in rows if r.get("env") == "noisy"]
    faults = sorted({r["noise"] for r in noisy}, key=lambda f: rate(noisy, "noise", f, "v1")[0] or 0)
    y = np.arange(len(faults))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(faults) + 1.5))
    for i, (eng, color) in enumerate((("v1", C_V1), ("v2", C_V2))):
        vals = [rate(noisy, "noise", f, eng)[0] or 0 for f in faults]
        bars = ax.barh(y + (0.5 - i) * (h + 0.02), vals, h, color=color, label=f"{eng}.0", zorder=2)
        for b in bars:
            ax.annotate(f"{b.get_width():.0%}", (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, faults)
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("随机干扰环境：每种故障下的任务成功率", loc="left", pad=28)
    _grid(ax, "x")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_error_classes(plt, rows, out):
    import numpy as np
    from agent.eval_tasks import error_class_counts
    c1 = error_class_counts([r for r in rows if r["engine"] == "v1"])
    c2 = error_class_counts([r for r in rows if r["engine"] == "v2"])
    keys = [k for k, _ in (c1 + c2).most_common(8)]
    if not keys:
        return None
    y = np.arange(len(keys))[::-1]
    h = 0.38
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(keys) + 1.5))
    for i, (eng, c, color) in enumerate((("v1", c1, C_V1), ("v2", c2, C_V2))):
        bars = ax.barh(y + (0.5 - i) * (h + 0.02), [c.get(k, 0) for k in keys], h, color=color, label=f"{eng}.0",
                       zorder=2)
        for b in bars:
            ax.annotate(f"{int(b.get_width())}", (b.get_width(), b.get_y() + b.get_height() / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, keys)
    ax.set_xlabel("失败的动作尝试次数（含之后自动恢复的）")
    ax.set_title("错误类型分布（模拟桌面，全部运行）", loc="left", pad=28)
    _grid(ax, "x")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_resolution(plt, res, out_time, out_acc):
    import numpy as np
    res = [r for r in res if "full" in r]
    if not res:
        return []
    labels = [f"{r['screen']}\n{r['scale']:.0%}" + ("\n先缩小再识别" if r.get("downscale") else "") for r in res]
    x = np.arange(len(res))
    w = 0.38
    fig, ax = plt.subplots(figsize=(1.3 * len(res) + 2, 4))
    for i, (k, name, color) in enumerate((("full", "全屏识别（v1 方式）", C_V1), ("roi", "只识别聊天窗口（v2 方式）", C_V2))):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), [r[k]["sec"] for r in res], w, color=color, label=name, zorder=2)
        _bar_labels(ax, bars, "{:.1f}")
    ax.set_xticks(x, labels)
    ax.set_ylabel("单帧 EasyOCR 耗时（秒，CPU）")
    ax.set_title("不同分辨率 / 缩放下的 OCR 耗时（Xvfb + 真实 EasyOCR）", loc="left", pad=28)
    _grid(ax)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
    fig.savefig(out_time)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(1.3 * len(res) + 2, 4))
    acc = [r["roi"]["match"] / max(1, r["roi"]["targets"]) for r in res]
    e2e = [sum(e["success"] for e in r.get("e2e", [])) / max(1, len(r.get("e2e", []))) for r in res]
    b1 = ax.bar(x - 0.2, acc, 0.38, color=C_ALT, label="控件文字召回率（窗口 OCR）", zorder=2)
    b2 = ax.bar(x + 0.2, e2e, 0.38, color=C_V2, label="端到端任务成功率（v2.0）", zorder=2)
    _bar_labels(ax, b1)
    _bar_labels(ax, b2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("不同分辨率 / 缩放下的识别率与端到端成功率", loc="left", pad=28)
    _grid(ax)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
    fig.savefig(out_acc)
    plt.close(fig)
    return [out_time, out_acc]


def fig_real(plt, rows, out):
    """真机结果：按难度的成功率与平均耗时（两张子图，各自一个 y 轴）"""
    import numpy as np
    engines = [e for e in ("v1", "v2") if any(r.get("engine") == e for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(LEVELS))
    w = 0.38 if len(engines) > 1 else 0.5
    for i, eng in enumerate(engines):
        color = C_V2 if eng == "v2" else C_V1
        off = (i - (len(engines) - 1) / 2) * (w + 0.02)
        sr = [rate(rows, "level", lv, eng)[0] or 0 for lv in LEVELS]
        b = axes[0].bar(x + off, sr, w, color=color, label=f"{eng}.0", zorder=2)
        _bar_labels(axes[0], b)
        t = [np.mean([r["sec"] for r in rows if r["level"] == lv and r.get("engine") == eng] or [0]) for lv in LEVELS]
        b = axes[1].bar(x + off, t, w, color=color, label=f"{eng}.0", zorder=2)
        _bar_labels(axes[1], b, "{:.1f}s")
    for ax in axes:
        ax.set_xticks(x, [LEVEL_NAMES[lv] for lv in LEVELS])
        _grid(ax)
    axes[0].set_ylim(0, 1.15)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_title("Windows 真机：任务成功率", loc="left", pad=28)
    axes[1].set_title("Windows 真机：平均执行时间", loc="left", pad=28)
    axes[1].set_ylabel("秒")
    if len(engines) > 1:
        axes[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2)
    fig.savefig(out)
    plt.close(fig)
    return out


def expand_by_task(path: Path):
    """按任务汇总表 → 每次运行一行（耗时用该任务的平均值；只用于按难度求成功率与平均耗时，结果与逐条数据一致）"""
    with open(path, encoding="utf-8-sig") as f:
        out = []
        for r in csv.DictReader(f):
            n, ok = int(r["runs"]), int(r["success"])
            out += [{"engine": r["engine"], "task": r["task"], "level": r["level"], "app": r.get("app", ""),
                     "success": i < ok, "sec": float(r["avg_sec"])} for i in range(n)]
    return out


def make_all(assets: Path = ASSETS):
    plt = setup_mpl()
    made = []
    sim = assets / "sim_cases.csv"
    if sim.exists():
        rows = read_csv(sim)
        made.append(grouped_success(plt, rows, "level", LEVELS, [LEVEL_NAMES[lv] for lv in LEVELS],
                                    "按难度的任务成功率（模拟桌面，clean + noisy）", assets / "fig1_success_by_level.png"))
        made.append(grouped_success(plt, rows, "app", APPS, APPS, "按应用的任务成功率（模拟桌面，clean + noisy）",
                                    assets / "fig2_success_by_app.png"))
        made.append(fig_time_by_level(plt, rows, assets / "fig3_time_by_level.png"))
        made.append(fig_noise(plt, rows, assets / "fig4_success_by_fault.png"))
        made.append(fig_error_classes(plt, rows, assets / "fig5_error_classes.png"))
    res = assets / "resolution_real.json"
    if res.exists():
        made += fig_resolution(plt, json.loads(res.read_text(encoding="utf-8")), assets / "fig6_ocr_time_by_resolution.png",
                               assets / "fig7_accuracy_by_resolution.png")
    real = sorted(p for p in assets.glob("real_*.csv") if p.name != "real_by_task.csv")
    rows = [r for p in real for r in read_csv(p)]
    agg = assets / "real_by_task.csv"
    if agg.exists():
        rows += expand_by_task(agg)
    if rows:
        made.append(fig_real(plt, rows, assets / "fig8_real_device.png"))
    return [m for m in made if m]


if __name__ == "__main__":
    for p in make_all():
        print(p)
