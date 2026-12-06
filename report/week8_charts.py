"""
第8周《深度技术报告》配图（Matplotlib）：系统架构图、八周关键指标演进、各周测试用例数。

数字全部来自前几周报告里的实测结果（出处写在每个数据旁边的注释里），不是模拟或估算。
运行：python report/week8_charts.py   → report/week8_assets/fig_arch.png、fig_evolution.png、fig_tests.png
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from report.week7_charts import C_ALT, C_V1, C_V2, GRID, INK, INK2, setup_mpl  # noqa: E402

ASSETS = HERE / "week8_assets"

# ---- 成功率（%）：v1.0 vs v2.0 ----
SUCCESS = [
    ("故障注入评测\n22 种故障 × 990 次", 73.2, 96.0),        # week6_鲁棒性测试报告 一、结论 725/990、950/990
    ("模拟桌面 20 任务\n720 次", 82.5, 99.2),                 # week7_系统全面评估报告 4.1 594/720、714/720
    ("Windows 真机 20 任务", 95.0, 100.0),                   # week7 11.1 v1 19/20、v2 60/60
]
FALSE_SUCCESS = [("故障注入评测", 20, 0), ("模拟桌面 20 任务", 12, 0)]   # 误报成功次数（同上两份报告）
PERCEPTION = [("全屏 OCR\n(v1)", 5.20), ("只识别前台窗口\n(v2)", 1.52), ("画面未变\n读缓存", 0.04)]  # week6 一、结论
# ---- 每周新增测试用例（各周 README / 报告） ----
TESTS = [("第2-3周", 523), ("第4周", 469), ("第5周", 285), ("第6周", 538), ("第7周", 292), ("第8周", 303)]


def fig_arch(plt):
    """系统架构图：指令 → 分解 → 感知 / 决策 / 执行 / 校验 → 恢复 → 反思，外加监控与模型服务"""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=color, lw=2))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=12, color=INK, weight="bold")
        ax.text(x + w / 2, y + (h - 0.45) / 2, sub, ha="center", va="center", fontsize=9, color=INK2,
                linespacing=1.5)

    def arrow(x1, y1, x2, y2, text="", color=INK2, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.5,
                                     color=color, connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, text, ha="center", fontsize=8.5, color=INK2)

    box(0.2, 4.3, 2.1, 1.4, "用户指令", "命令行 / 交互模式\nagent/cli.py", INK2)
    box(2.9, 4.3, 2.6, 1.4, "任务分解", "规则模板 + LLM 兜底\n目标 = 子任务 + 后置条件\ndecomposer.py", C_V2)
    box(0.2, 1.9, 2.5, 1.7, "屏幕感知", "mss 截图 → EasyOCR\n前台窗口 ROI / 缓存 / 增量\nDPI 坐标换算\nperceiver_v2.py", C_V2)
    box(3.2, 1.9, 2.5, 1.7, "决策", "规则（hybrid 默认）\nqwen3:8b（Ollama）\nQwen2-VL + LoRA（VLM）\ngui_agent.py", C_V2)
    box(6.2, 1.9, 2.5, 1.7, "执行", "grounding 文字 → 坐标\npyautogui 键鼠\n程序 / 窗口管理\nexecutor.py", C_V2)
    box(9.2, 1.9, 2.6, 1.7, "效果校验", "前后截图对比\n后置条件（窗口 / 文字 / 文件）\nverifier.py", C_V2)
    box(6.2, 4.3, 2.8, 1.4, "错误分类与恢复", "12 类错误 → 重试 / 关弹窗 /\n切回窗口 / 退避 / 熔断降级\nrecovery.py", C_V1)
    box(9.5, 4.3, 2.3, 1.4, "反思与结果", "规则 / LLM 反思\n客观检查器判定成功", INK2)
    box(0.2, 0.15, 11.6, 1.2, "", "", C_ALT)
    ax.text(6.0, 0.95, "实时监控与日志（monitor.py）：events.jsonl · status.json · metrics.json · agent.log · 截图",
            ha="center", fontsize=10.5, color=INK)
    ax.text(6.0, 0.45, "第8周演示工具（demo/）：录屏 + 字幕 + 步骤面板，直接读取同一份事件日志",
            ha="center", fontsize=10, color=INK2)

    arrow(2.3, 5.0, 2.9, 5.0)
    arrow(3.1, 4.3, 1.3, 3.6)
    ax.text(1.45, 4.05, "逐个子任务", ha="center", fontsize=8.5, color=INK2)
    arrow(2.7, 2.75, 3.2, 2.75)
    arrow(5.7, 2.75, 6.2, 2.75)
    arrow(8.7, 2.75, 9.2, 2.75)
    arrow(10.0, 3.6, 8.6, 4.3, color=C_V1)
    ax.text(9.05, 3.8, "失败", ha="center", fontsize=8.5, color=C_V1)
    arrow(6.2, 4.55, 2.6, 3.6, color=C_V1)
    ax.text(4.75, 3.72, "恢复后重试（换识别范围 / 预处理）", ha="center", fontsize=8.5, color=C_V1)
    arrow(11.0, 3.6, 11.0, 4.3)
    ax.text(11.1, 3.92, "全部目标完成", ha="left", fontsize=8.5, color=INK2)
    ax.set_title("桌面 GUI 智能体 v2.0 系统架构", fontsize=15, color=INK, pad=6)
    return fig


def fig_evolution(plt):
    """三个小图：成功率（v1 vs v2）、误报成功次数、单次感知耗时。不同量纲分开画，不用双纵轴"""
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1.0, 1.0]})
    ax = axes[0]
    x = np.arange(len(SUCCESS))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, [s[1] for s in SUCCESS], w, color=C_V1, label="v1.0（第4周）")
    b2 = ax.bar(x + w / 2 + 0.01, [s[2] for s in SUCCESS], w, color=C_V2, label="v2.0（第6周起）")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}%", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, [s[0] for s in SUCCESS], fontsize=9)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("任务成功率（%）")
    ax.set_title("任务成功率")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)

    ax = axes[1]
    x = np.arange(len(FALSE_SUCCESS))
    b1 = ax.bar(x - w / 2 - 0.01, [s[1] for s in FALSE_SUCCESS], w, color=C_V1, label="v1.0")
    b2 = ax.bar(x + w / 2 + 0.01, [s[2] for s in FALSE_SUCCESS], w, color=C_V2, label="v2.0")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{int(b.get_height())}", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, [s[0] for s in FALSE_SUCCESS], fontsize=9)
    ax.set_ylabel("次数")
    ax.set_title("误报成功（说完成了其实没完成）")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)

    ax = axes[2]
    vals = [p[1] for p in PERCEPTION]
    bars = ax.bar(range(len(vals)), vals, 0.55, color=[C_V1, C_V2, C_V2])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f} 秒", ha="center",
                fontsize=9, color=INK)
    ax.set_xticks(range(len(vals)), [p[0] for p in PERCEPTION], fontsize=9)
    ax.set_ylabel("秒 / 次（EasyOCR CPU）")
    ax.set_title("单次屏幕感知耗时")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.suptitle("v1.0 → v2.0 关键指标（数据来自第6、7周实测）", fontsize=14, color=INK)
    fig.tight_layout()
    return fig


def fig_tests(plt):
    """每周新增测试用例数（单系列，标题给出累计）"""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names, vals = [t[0] for t in TESTS], [t[1] for t in TESTS]
    bars = ax.bar(names, vals, 0.55, color=C_V2)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, str(int(b.get_height())), ha="center",
                fontsize=10, color=INK)
    ax.axhline(100, color=INK2, lw=1, ls="--")
    ax.text(-0.45, 70, "每周 100 个的要求", ha="left", fontsize=9, color=INK2,
            bbox=dict(fc="white", ec="none", pad=1))
    ax.set_ylabel("新增测试用例")
    ax.set_title(f"各周新增测试用例（累计 {sum(vals)} 个）")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main() -> int:
    """生成全部配图"""
    plt = setup_mpl()
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, fn in (("fig_arch.png", fig_arch), ("fig_evolution.png", fig_evolution), ("fig_tests.png", fig_tests)):
        fig = fn(plt)
        fig.savefig(ASSETS / name)
        plt.close(fig)
        print(f"已生成 {ASSETS / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
