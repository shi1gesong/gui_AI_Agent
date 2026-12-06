"""
第7周《系统全面评估》：20 个不同难度的桌面任务测试集 + 真机批量评测脚本

难度分级（按“目标数 / 是否需要屏幕定位 / 是否有干扰”）：
  L1 简单   单目标，1~2 个动作，只靠系统 API（打开/关闭程序、打开文件），不需要 OCR 定位
  L2 中等   单目标但要在屏幕上定位控件并输入，或两个简单目标串联
  L3 困难   3 个及以上目标、跨程序，或界面有干扰（加载慢、弹窗）

  编号  难度 应用      任务
  W01   L1  浏览器    打开浏览器
  W02   L1  计算器    打开计算器
  W03   L1  记事本    打开记事本
  W04   L1  文件      打开指定文件
  W05   L1  计算器    关闭计算器（测试前先打开）
  W06   L1  聊天      打开模拟聊天
  W07   L2  浏览器    搜索“天气预报”
  W08   L2  浏览器    搜索英文“GUI agent”（含空格）
  W09   L2  聊天      给张三发消息
  W10   L2  聊天      给“文件传输助手”发消息（长名称、列表最下面）
  W11   L2  聊天      给李四发中英混合 + 标点的消息
  W12   L2  计算器    打开计算器，然后关闭计算器
  W13   L2  文件      打开文件 → 输入 → 保存
  W14   L3  文件      打开文件 → 输入 → 保存 → 关闭标签页
  W15   L3  聊天      连发两条消息
  W16   L3  跨应用    浏览器搜索后发消息
  W17   L3  跨应用    打开计算器 → 发消息 → 关闭计算器
  W18   L3  跨应用    搜索 → 打开计算器 → 发消息 → 关闭计算器（4 个目标）
  W19   L3  聊天      界面加载慢（联系人 4 秒后才出现）
  W20   L3  聊天      弹窗打断（选中联系人后弹出模态通知）

判定“成功”与第4、6周一致：Agent 自己认为完成 且 客观检查器通过（检查窗口、文件内容、聊天日志，不看 Agent 自述）。

运行（Windows，Anaconda Prompt，运行期间不要动鼠标键盘）：
    python -m agent.eval_tasks --no-llm --repeat 3                 # 20 个任务各 3 次（v2）
    python -m agent.eval_tasks --no-llm --repeat 3 --engine v1     # 同样的任务用 v1 跑（对比）
    python -m agent.eval_tasks --no-llm --level L1                 # 只跑某个难度
    python -m agent.eval_tasks --no-llm --only W09,W19 --tag 1920x1080
    python -m agent.eval_tasks --paraphrase                        # 指令改写测试（不动鼠标；加 --no-llm 只看规则）
结果写入 report/week7_results/<时间>_<引擎>_<tag>/：results.csv、summary.md、每次运行的 trace。
"""
import argparse
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.basic_tasks import (BROWSER_TITLES, CALC_TITLES, DEMO_FILE_NAME, TaskContext, _norm,  # noqa: E402
                               check_browser_foreground, check_calc_closed, check_file_window, make_check_search,
                               read_chat_log, run_task, setup_calc, setup_demo_file, teardown_demo_file)
from agent.complex_tasks import (setup_chat, setup_note, teardown_chat, teardown_chat_calc,  # noqa: E402
                                 teardown_note)

LEVELS = ("L1", "L2", "L3")
LEVEL_NAMES = {"L1": "简单", "L2": "中等", "L3": "困难"}
APPS = ("浏览器", "计算器", "记事本", "文件", "聊天", "跨应用")
NOTEPAD_TITLES = ["记事本", "Notepad"]
CHAT_TITLES = ["GUI Agent 模拟聊天"]

EDIT_FILE_NAME = "gui_agent_week7_edit.txt"
NOTE_FILE_NAME = "gui_agent_week7_note.txt"
EDIT_TEXT = "第7周评估记录"
NOTE_TEXT = "GUI Agent 第7周综合测试"
EN_QUERY = "GUI agent"
MSG = {
    "W09": ("张三", "今晚7点开会"),
    "W10": ("文件传输助手", "周报已上传"),
    "W11": ("李四", "周五下午3点 review 代码!"),
    "W15": [("张三", "评估开始"), ("李四", "请准备数据")],
    "W16": ("张三", "天气已查好"),
    "W17": ("王五", "计算器已打开"),
    "W18": ("李四", "四步任务完成"),
    "W19": ("张三", "加载慢也能发出"),
    "W20": ("张三", "弹窗测试通过"),
}


@dataclass
class EvalTask:
    """第7周评估任务：在 BasicTask 的基础上增加难度（L1/L2/L3）、应用类别和标签，便于分组统计"""
    id: str
    name: str
    level: str
    app: str
    instruction: str
    check: Callable[[TaskContext], Tuple[bool, str]]
    setup: Optional[Callable[[TaskContext], None]] = None
    teardown: Optional[Callable[[TaskContext], None]] = None
    goals: int = 1
    needs_ocr: bool = False             # 是否需要在屏幕上定位控件（OCR）
    sim_faults: Tuple[str, ...] = ()    # 模拟桌面评测时对应的界面干扰
    tags: List[str] = field(default_factory=list)


# ---------------- 检查器 ----------------
def make_check_window(keywords, label):
    """生成检查器：存在标题含 keywords 之一的窗口"""
    def check(ctx: TaskContext):
        wins = ctx.apps.find_windows(keywords)
        return bool(wins), (f"已打开{label}「{wins[0].title}」" if wins else f"没有标题含 {keywords} 的窗口")
    return check


def _sent(ctx, to, text) -> bool:
    return any(r.get("event") == "send" and r.get("to") == to and _norm(text) in _norm(r.get("text"))
               for r in read_chat_log(ctx.chat_log))


def _sent_list(ctx):
    return [(r.get("to"), r.get("text")) for r in read_chat_log(ctx.chat_log) if r.get("event") == "send"]


def make_check_sent(pairs, exact_count: bool = True):
    """检查每条消息都发给了对的人；exact_count=True 时还要求没有多发（防止重复发送）"""
    def check(ctx: TaskContext):
        got = _sent_list(ctx)
        miss = [(to, t) for to, t in pairs if not _sent(ctx, to, t)]
        extra = len(got) - len(pairs)
        ok = not miss and (not exact_count or extra <= 0)
        if ok:
            return True, "消息全部发送正确"
        why = f"缺少 {miss}" if miss else f"多发了 {extra} 条"
        return False, f"{why}，实际发送 {got}"
    return check


def file_path(ctx: TaskContext, name: str) -> Path:
    """评估任务使用的测试文件路径（在工作目录下）"""
    return ctx.work_dir / name


def make_check_file_contains(name: str, text: str, closed: bool = False):
    """生成检查器：文件内容包含 text；closed=True 时还要求编辑窗口已经关闭"""
    def check(ctx: TaskContext):
        p = file_path(ctx, name)
        content = p.read_text(encoding="utf-8-sig", errors="replace") if p.exists() else ""
        saved = _norm(text) in _norm(content)
        left = [w.title for w in ctx.apps.find_windows([name])] if closed else []
        ok = saved and not left
        msg = ("文件已保存" if saved else f"文件内容不含「{text}」（实际: {content[:40]!r}）")
        if closed:
            msg += "，窗口已关闭" if not left else f"，窗口仍在: {left}"
        return ok, msg
    return check


def check_all(*checks):
    """把多个检查器组合成一个：全部通过才算通过，说明文字用分号连接"""
    def check(ctx: TaskContext):
        res = [c(ctx) for c in checks]
        return all(ok for ok, _ in res), "；".join(m for _, m in res)
    return check


# ---------------- setup / teardown ----------------
def make_setup_file(name: str):
    """生成准备函数：在工作目录创建一个空文件"""
    def setup(ctx: TaskContext):
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        file_path(ctx, name).write_text("", encoding="utf-8")
    return setup


def make_teardown_window(keywords_or_name):
    """生成清理函数：对应程序的窗口还开着就关掉（出错不影响下一个任务）"""
    def teardown(ctx: TaskContext):
        name = keywords_or_name
        try:
            if ctx.apps.find_windows(ctx.apps.title_keywords(name)):
                ctx.apps.close(name)
        except Exception:
            pass
    return teardown


def ensure_closed(name: str):
    """测试前确认程序没开着：否则“打开计算器”会因为窗口本来就在而虚假通过"""
    def setup(ctx: TaskContext):
        try:
            if ctx.apps.find_windows(ctx.apps.title_keywords(name)):
                ctx.apps.close(name)
                ctx.sleep(0.5)
        except Exception:
            pass
    return setup


def chain(*fns):
    """把多个准备 / 清理函数串成一个，依次执行（None 会被跳过）"""
    def run(ctx: TaskContext):
        for f in fns:
            if f is not None:
                f(ctx)
    return run


def teardown_browser(ctx: TaskContext):
    """浏览器窗口保留（与第4周一致，关浏览器可能丢掉用户自己的标签页）"""
    return None


def build_eval_tasks(work_dir: Optional[Path] = None) -> List[EvalTask]:
    """构造 20 个评估任务 W01~W20（L1 6 个 / L2 7 个 / L3 7 个）"""
    wd = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "gui_agent_week4"
    demo, edit, note = wd / DEMO_FILE_NAME, wd / EDIT_FILE_NAME, wd / NOTE_FILE_NAME
    m = MSG
    (c1, t1), (c2, t2) = m["W15"]
    chat_setup = lambda args=(): (lambda ctx: setup_chat(ctx, list(args)))  # noqa: E731
    return [
        # ---------------- L1 简单 ----------------
        EvalTask("W01", "打开浏览器", "L1", "浏览器", "打开浏览器", check_browser_foreground, teardown=teardown_browser),
        EvalTask("W02", "打开计算器", "L1", "计算器", "打开计算器", make_check_window(CALC_TITLES, "计算器"),
                 ensure_closed("计算器"), make_teardown_window("计算器")),
        EvalTask("W03", "打开记事本", "L1", "记事本", "打开记事本", make_check_window(NOTEPAD_TITLES, "记事本"),
                 None, make_teardown_window("记事本")),
        EvalTask("W04", "打开指定文件", "L1", "文件", f"打开文件 {demo}", check_file_window,
                 setup_demo_file, teardown_demo_file),
        EvalTask("W05", "关闭计算器", "L1", "计算器", "关闭计算器", check_calc_closed, setup_calc),
        EvalTask("W06", "打开模拟聊天", "L1", "聊天", "打开模拟聊天", make_check_window(CHAT_TITLES, "模拟聊天"),
                 chat_setup(), teardown_chat),
        # ---------------- L2 中等 ----------------
        EvalTask("W07", "搜索中文", "L2", "浏览器", "在浏览器中搜索天气预报", make_check_search("天气预报"),
                 teardown=teardown_browser),
        EvalTask("W08", "搜索英文（含空格）", "L2", "浏览器", f"在浏览器中搜索{EN_QUERY}", make_check_search(EN_QUERY),
                 teardown=teardown_browser, tags=["英文"]),
        EvalTask("W09", "发送消息", "L2", "聊天", f"给{m['W09'][0]}发送消息：{m['W09'][1]}", make_check_sent([m["W09"]]),
                 chat_setup(), teardown_chat, needs_ocr=True),
        EvalTask("W10", "长联系人名", "L2", "聊天", f"给{m['W10'][0]}发送消息：{m['W10'][1]}",
                 make_check_sent([m["W10"]]), chat_setup(), teardown_chat, needs_ocr=True, tags=["长名称"]),
        EvalTask("W11", "中英混合+标点", "L2", "聊天", f"给{m['W11'][0]}发送消息：{m['W11'][1]}",
                 make_check_sent([m["W11"]]), chat_setup(), teardown_chat, needs_ocr=True, tags=["英文", "标点"]),
        EvalTask("W12", "打开再关闭", "L2", "计算器", "打开计算器，然后关闭计算器", check_calc_closed,
                 ensure_closed("计算器"), make_teardown_window("计算器"), goals=2),
        EvalTask("W13", "编辑并保存", "L2", "文件", f"打开文件 {edit}，然后输入“{EDIT_TEXT}”，然后保存",
                 make_check_file_contains(EDIT_FILE_NAME, EDIT_TEXT), make_setup_file(EDIT_FILE_NAME),
                 make_teardown_window(str(edit)), goals=3),
        # ---------------- L3 困难 ----------------
        EvalTask("W14", "编辑保存并关闭", "L3", "文件",
                 f"打开文件 {note}，然后输入“{NOTE_TEXT}”，然后保存，最后按 ctrl+w 关闭标签页",
                 make_check_file_contains(NOTE_FILE_NAME, NOTE_TEXT, closed=True), make_setup_file(NOTE_FILE_NAME),
                 make_teardown_window(str(note)), goals=4),
        EvalTask("W15", "连发两条消息", "L3", "聊天", f"给{c1}发送消息：{t1}，然后给{c2}发送消息：{t2}",
                 make_check_sent(m["W15"]), chat_setup(), teardown_chat, goals=2, needs_ocr=True),
        EvalTask("W16", "搜索后通知", "L3", "跨应用", f"在浏览器中搜索天气预报，然后给{m['W16'][0]}发送消息：{m['W16'][1]}",
                 check_all(make_check_search("天气预报"), make_check_sent([m["W16"]])), chat_setup(), teardown_chat,
                 goals=2, needs_ocr=True),
        EvalTask("W17", "跨三个程序", "L3", "跨应用",
                 f"打开计算器，然后给{m['W17'][0]}发送消息：{m['W17'][1]}，最后关闭计算器",
                 check_all(make_check_sent([m["W17"]]), check_calc_closed), chain(ensure_closed("计算器"), chat_setup()),
                 teardown_chat_calc, goals=3, needs_ocr=True),
        EvalTask("W18", "四步长链", "L3", "跨应用",
                 f"在浏览器中搜索天气预报，然后打开计算器，然后给{m['W18'][0]}发送消息：{m['W18'][1]}，最后关闭计算器",
                 check_all(make_check_search("天气预报"), make_check_sent([m["W18"]]), check_calc_closed),
                 chain(ensure_closed("计算器"), chat_setup()), teardown_chat_calc, goals=4, needs_ocr=True),
        EvalTask("W19", "界面加载慢", "L3", "聊天", f"给{m['W19'][0]}发送消息：{m['W19'][1]}",
                 make_check_sent([m["W19"]]), chat_setup(["--load-delay", "4"]), teardown_chat, needs_ocr=True,
                 sim_faults=("slow_load",), tags=["干扰"]),
        EvalTask("W20", "弹窗打断", "L3", "聊天", f"给{m['W20'][0]}发送消息：{m['W20'][1]}",
                 make_check_sent([m["W20"]]), chat_setup(["--popup-on-select"]), teardown_chat, needs_ocr=True,
                 sim_faults=("popup_on_select",), tags=["干扰"]),
    ]


def select_tasks(tasks: List[EvalTask], only: str = "", level: str = "", app: str = "") -> List[EvalTask]:
    """按编号（only）、难度（level）、应用（app）筛选任务；编号写错时报错并列出可用编号"""
    out = list(tasks)
    if only:
        wanted = {t.strip().upper() for t in only.split(",") if t.strip()}
        unknown = wanted - {t.id for t in tasks}
        if unknown:
            raise ValueError(f"未知任务 {sorted(unknown)}")
        out = [t for t in out if t.id in wanted]
    if level:
        lv = {x.strip().upper() for x in level.split(",") if x.strip()}
        if lv - set(LEVELS):
            raise ValueError(f"未知难度 {sorted(lv - set(LEVELS))}，可选 {LEVELS}")
        out = [t for t in out if t.level in lv]
    if app:
        ap = {x.strip() for x in app.split(",") if x.strip()}
        out = [t for t in out if t.app in ap]
    return out


# ---------------- 指令改写（泛化）测试 ----------------
# 每个任务 2 种日常说法。规则模板只认固定句式；这里量化“换个说法”以后：
#   correct  拆出的子任务与标准写法完全一致
#   fallback 模板不认识 → 交给 LLM 规划（--no-llm 时报错，不会乱执行）
#   wrong    模板“认识”但理解错了（危险：会执行错误的动作，例如把两句话当成一条消息发出去）
# 第7周用它量化本项目与 UI-TARS / Claude Computer Use（端到端大模型理解指令）在语言泛化上的差距。
PARAPHRASES = {
    "W01": ["帮我把浏览器打开", "启动浏览器"],
    "W02": ["启动计算器", "帮我打开一下计算器"],
    "W03": ["请打开记事本", "开一个记事本"],
    "W05": ["把计算器关掉", "退出计算器"],
    "W06": ["打开聊天软件", "启动模拟聊天"],
    "W07": ["用浏览器查一下天气预报", "上网搜索天气预报"],
    "W08": ["在浏览器里搜一下GUI agent", "百度一下GUI agent"],
    "W09": ["跟张三说一声：今晚7点开会", "发消息给张三：今晚7点开会"],
    "W10": ["告诉文件传输助手：周报已上传", "给文件传输助手发一条消息：周报已上传"],
    "W11": ["发消息给李四：周五下午3点 review 代码!", "给李四发条消息：周五下午3点 review 代码!"],
    "W12": ["打开计算器后再关闭它", "先打开计算器，再关闭计算器"],
    "W15": ["给张三发个消息说评估开始，再告诉李四请准备数据", "先给张三发送消息：评估开始，再给李四发送消息：请准备数据"],
    "W16": ["搜一下天气预报，然后通知张三：天气已查好", "先在浏览器中搜索天气预报，接着给张三发送消息：天气已查好"],
    "W17": ["打开计算器，给王五发消息：计算器已打开，然后关掉计算器",
            "先打开计算器，再给王五发送消息：计算器已打开，最后关闭计算器"],
}


def _subtasks(decomposer, text):
    try:
        g = decomposer.decompose(text)
    except ValueError:
        return None, "fallback"
    if not g.goals or not g.source.startswith("template"):
        return None, "fallback"
    res = getattr(decomposer, "app_resolver", None)

    def norm(st):                       # “打开聊天软件”与“打开模拟聊天”是同一个程序
        m = re.match(r"^(打开|关闭|切换到)“?(.+?)”?$", st)
        if m and res and res(m.group(2)):
            return f"{m.group(1)}{res(m.group(2))}"
        return st
    return [norm(x) for x in g.to_plan().subtasks], g.source


def paraphrase_probe(decomposer, tasks: Optional[List[EvalTask]] = None) -> List[dict]:
    """用规则拆解器比较“标准写法”与“改写说法”的子任务（decomposer 用 mode='rule'）"""
    tasks = {t.id: t for t in (tasks or build_eval_tasks())}
    out = []
    for tid, variants in PARAPHRASES.items():
        ref, _ = _subtasks(decomposer, tasks[tid].instruction)
        for v in variants:
            got, src = _subtasks(decomposer, v)
            verdict = "fallback" if got is None else ("correct" if got == ref else "wrong")
            out.append({"task": tid, "level": tasks[tid].level, "text": v, "verdict": verdict, "source": src,
                        "got": got or [], "expected": ref or []})
    return out


# ---------------- 指标 ----------------
def _error_classes(rb: dict, failed: list) -> dict:
    """v2 自带错误分类；v1 没有，就用同一个分类器对失败尝试的错误信息分类，保证两者口径一致"""
    if rb.get("error_classes"):
        return dict(rb["error_classes"])
    from agent.recovery import classify_error
    out = {}
    for a in failed:
        if a.get("error") is None and a.get("ok") is None:
            continue
        c = classify_error(a.get("error"), a.get("action"))
        out[c] = out.get(c, 0) + 1
    return out


def row_from_result(task: EvalTask, r: dict, **extra) -> dict:
    """把一次运行结果整理成评估表的一行（真机与模拟桌面共用）"""
    steps = r.get("steps", [])
    attempts = [a for s in steps for a in s.get("attempts", [])] or [{"ok": s.get("ok")} for s in steps]
    failed = [a for a in attempts if not a.get("ok")]
    rb = r.get("robustness") or {}
    check = r.get("check") or {}
    agent_ok = bool((r.get("reflection") or {}).get("is_complete")) if "reflection" in r else bool(r.get("success"))
    err = (r.get("error") or next((s.get("error") for s in steps if not s.get("ok")), "")
           or ("" if check.get("ok") else check.get("message", "")))
    row = {"task": task.id, "name": task.name, "level": task.level, "app": task.app, "goals": task.goals,
           "needs_ocr": task.needs_ocr, "success": bool(r.get("success")), "check_ok": bool(check.get("ok")),
           "agent_complete": agent_ok, "false_success": agent_ok and not bool(check.get("ok")),
           "steps": len(steps), "attempts": len(attempts), "failed_attempts": len(failed),
           "retries": rb.get("retries", max(0, len(attempts) - len(steps))), "recoveries": rb.get("recoveries", 0),
           "error_classes": ";".join(f"{k}:{v}" for k, v in sorted(_error_classes(rb, failed).items())),
           "sec": round(float(r.get("sec", 0) or 0), 2), "error": str(err or "")[:160]}
    row.update(extra)
    return row


def _rate(a, b):
    return a / b if b else 0.0


def aggregate(rows: List[dict], key: str) -> dict:
    """按 key（level / app / task / config / engine …）汇总：成功率、平均耗时、步骤错误率、误报、重试"""
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(key)].append(r)
    out = {}
    for k, rs in groups.items():
        n = len(rs)
        att = sum(r["attempts"] for r in rs)
        ok_secs = [r["sec"] for r in rs if r["success"]]
        out[k] = {"n": n, "success": sum(r["success"] for r in rs),
                  "success_rate": _rate(sum(r["success"] for r in rs), n),
                  "avg_sec": _rate(sum(r["sec"] for r in rs), n),
                  "avg_sec_success": _rate(sum(ok_secs), len(ok_secs)),
                  "step_error_rate": _rate(sum(r["failed_attempts"] for r in rs), att),
                  "runs_with_error": _rate(sum(1 for r in rs if r["failed_attempts"]), n),
                  "false_success": sum(r["false_success"] for r in rs),
                  "avg_retries": _rate(sum(r["retries"] for r in rs), n),
                  "avg_steps": _rate(sum(r["steps"] for r in rs), n)}
    return out


def error_class_counts(rows: List[dict]) -> Counter:
    """统计结果行里的错误类型次数（error_classes 列格式为 类型:次数;类型:次数）"""
    c = Counter()
    for r in rows:
        for part in filter(None, str(r.get("error_classes") or "").split(";")):
            k, _, v = part.partition(":")
            c[k] += int(v or 1)
    return c


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """成功率的 95% Wilson 置信区间（小样本下比正态近似可靠）"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def summary_markdown(rows: List[dict], title: str = "第7周 20 任务评估结果") -> str:
    """生成评估结果的 Markdown 摘要：总体、按难度 / 应用的成功率（含 95% 置信区间）、耗时、错误类型"""
    lines = [f"# {title}", ""]
    for r in rows:
        r.setdefault("_all", "ALL")
    tot = aggregate(rows, "_all").get("ALL")
    if tot:
        lo, hi = wilson(tot["success"], tot["n"])
        lines += [f"**总成功率 {tot['success']}/{tot['n']} = {tot['success_rate']:.1%}**（95% 置信区间 {lo:.0%}~{hi:.0%}），"
                  f"平均耗时 {tot['avg_sec']:.1f} 秒，步骤错误率 {tot['step_error_rate']:.1%}，"
                  f"误报成功 {tot['false_success']} 次", ""]
    lines += ["## 按难度", "", "| 难度 | 成功/次数 | 成功率 | 平均耗时(秒) | 步骤错误率 | 平均重试 |", "|---|---|---|---|---|---|"]
    by = aggregate(rows, "level")
    for lv in LEVELS:
        if lv in by:
            a = by[lv]
            lines.append(f"| {lv} {LEVEL_NAMES[lv]} | {a['success']}/{a['n']} | {a['success_rate']:.0%} | "
                         f"{a['avg_sec']:.1f} | {a['step_error_rate']:.1%} | {a['avg_retries']:.2f} |")
    lines += ["", "## 按应用", "", "| 应用 | 成功/次数 | 成功率 | 平均耗时(秒) | 步骤错误率 |", "|---|---|---|---|---|"]
    by = aggregate(rows, "app")
    for ap in APPS:
        if ap in by:
            a = by[ap]
            lines.append(f"| {ap} | {a['success']}/{a['n']} | {a['success_rate']:.0%} | {a['avg_sec']:.1f} | "
                         f"{a['step_error_rate']:.1%} |")
    lines += ["", "## 按任务", "", "| 任务 | 难度 | 成功/次数 | 平均耗时(秒) | 失败原因（首个） |", "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"]].append(r)
    for tid in sorted(groups):
        rs = groups[tid]
        err = next((r["error"] for r in rs if not r["success"]), "")
        lines.append(f"| {tid} {rs[0]['name']} | {rs[0]['level']} | {sum(r['success'] for r in rs)}/{len(rs)} | "
                     f"{sum(r['sec'] for r in rs) / len(rs):.1f} | {err} |")
    ec = error_class_counts(rows)
    if ec:
        lines += ["", "## 错误类型（失败的尝试，含已自动恢复的）", "", "| 类型 | 次数 |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in ec.most_common()]
    for r in rows:
        r.pop("_all", None)
    return "\n".join(lines) + "\n"


def write_rows(rows: List[dict], path: Path):
    """把结果行写成 CSV（utf-8-sig，Excel 直接打开不乱码）"""
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else ["task"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def screen_info() -> dict:
    """真机：记录屏幕物理分辨率、逻辑分辨率和缩放比例，写进结果表，便于不同分辨率之间对比"""
    info = {"physical": "", "logical": "", "scale": ""}
    try:
        import mss
        with mss.mss() as s:
            m = s.monitors[1]
            info["physical"] = f"{m['width']}x{m['height']}"
    except Exception:
        pass
    try:
        import pyautogui
        w, h = pyautogui.size()
        info["logical"] = f"{w}x{h}"
        if info["physical"]:
            pw = int(info["physical"].split("x")[0])
            info["scale"] = f"{pw / w:.2f}"
    except Exception:
        pass
    return info


def run_paraphrase(use_llm: bool = False, model: Optional[str] = None) -> int:
    """打印改写测试结果；启用 LLM 时，模板不认识的说法再交给 LLM 规划，打印出来人工核对"""
    from agent.decomposer import Decomposer
    from agent.planner import RulePlanner
    from control.app_manager import AppManager
    apps = AppManager(spawn=lambda *a, **k: None, startfile=lambda *a: None, windows=None, search_paths=[])
    dec = Decomposer(RulePlanner(app_resolver=apps.resolve_app), mode="rule")
    res = paraphrase_probe(dec)
    llm_plan = None
    if use_llm:
        from agent.factory import AgentConfig, build_agent
        cfg = AgentConfig(use_llm=True)
        if model:
            cfg.model = model
        agent, _ = build_agent(cfg)
        llm_plan = getattr(agent.planner, "llm_plan", None)
    names = {"correct": "✓ 与标准写法一致", "fallback": "→ 模板不认识（交给 LLM）", "wrong": "✗ 理解错误"}
    for r in res:
        print(f"{r['task']} [{r['level']}] {names[r['verdict']]}：{r['text']}")
        if r["verdict"] == "wrong":
            print(f"      得到 {r['got']}\n      应为 {r['expected']}")
        if r["verdict"] == "fallback" and llm_plan:
            try:
                print(f"      LLM 规划：{llm_plan(r['text'])}")
            except Exception as e:
                print(f"      LLM 规划失败：{type(e).__name__}: {e}")
    c = Counter(r["verdict"] for r in res)
    print(f"\n共 {len(res)} 条：一致 {c['correct']}，交给 LLM {c['fallback']}，理解错误 {c['wrong']}")
    return 0


def main(argv=None):
    """命令行入口：python -m agent.eval_tasks [--no-llm] [--repeat 3] [--level L3] [--paraphrase]"""
    from agent.factory import AgentConfig, build_agent

    ap = argparse.ArgumentParser(description="第7周 20 任务全面评估（会真实操作鼠标键盘）")
    ap.add_argument("--only", default="", help="只跑部分任务，如 W09,W19")
    ap.add_argument("--level", default="", help="只跑某些难度，如 L1 或 L2,L3")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--engine", default="v2", choices=["v1", "v2"])
    ap.add_argument("--act", default="hybrid", choices=["hybrid", "llm", "rule"])
    ap.add_argument("--planner", default="auto", choices=["auto", "rule", "llm"])
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ocr", default="easyocr", choices=["easyocr", "paddleocr"])
    ap.add_argument("--tag", default="", help="给这次运行起个名字，如 2560x1440_100 或 1920x1080_125")
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--paraphrase", action="store_true", help="只做指令改写测试（不操作鼠标键盘）")
    args = ap.parse_args(argv)
    if args.paraphrase:
        return run_paraphrase(use_llm=not args.no_llm, model=args.model)

    scr = screen_info()
    tag = args.tag or (f"{scr['physical']}_{scr['scale']}" if scr["physical"] else "")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else REPO_ROOT / "report" / "week7_results" / "_".join(
        x for x in (stamp, args.engine, tag) if x)
    chat_log = out_dir / "mock_chat.jsonl"
    cfg = AgentConfig(planner=args.planner, act_mode=args.act, use_llm=not args.no_llm, ocr_engine=args.ocr,
                      chat_log=str(chat_log), run_dir=str(out_dir / "runs" / "init"), engine=args.engine)
    if args.model:
        cfg.model = args.model
    agent, comp = build_agent(cfg)
    if args.engine == "v1":
        from agent.decomposer import Decomposer
        v1_decomposer = Decomposer(agent.planner.rule, llm_plan=agent.planner.llm_plan, mode=agent.planner.mode)
    ctx = TaskContext(comp["app_manager"], Path(tempfile.gettempdir()) / "gui_agent_week4", chat_log)
    tasks = select_tasks(build_eval_tasks(ctx.work_dir), args.only, args.level)

    print(f"屏幕：物理 {scr['physical']}，逻辑 {scr['logical']}，缩放 {scr['scale']}")
    print(f"实时查看执行状态（另开一个 Anaconda Prompt）：python -m agent.monitor --base {out_dir}")
    print(f"引擎 {args.engine}：即将执行 {len(tasks)} 个任务 × {args.repeat} 次，{args.countdown} 秒后开始，"
          "期间请不要操作鼠标键盘（紧急停止：把鼠标甩到屏幕任意一角）")
    time.sleep(max(0, args.countdown))
    rows = []
    for rep in range(1, args.repeat + 1):
        for t in tasks:
            agent.trace_dir = out_dir / "runs" / f"{t.id}_run{rep}"
            comp["capture"].save_dir = agent.trace_dir
            print(f"\n======== {t.id} [{t.level}] {t.name}（第 {rep} 次，{args.engine}）========")
            t0 = time.time()
            if args.engine == "v1":
                plan = v1_decomposer.decompose(t.instruction).to_plan()
                orig_run = agent.run
                agent.run = lambda ins, checker=None, _p=plan, _r=orig_run: _r(ins, checker=checker, plan=_p)
                r = run_task(agent, t, ctx)
                agent.run = orig_run
            else:
                r = run_task(agent, t, ctx)
            if not r.get("sec"):
                r["sec"] = round(time.time() - t0, 2)
            rows.append(row_from_result(t, r, run=rep, engine=args.engine, config=tag,
                                        physical=scr["physical"], scale=scr["scale"]))
            print(f"  → {'成功' if rows[-1]['success'] else '失败'}，{rows[-1]['sec']} 秒  {rows[-1]['error']}")
            time.sleep(1.0)
    write_rows(rows, out_dir / "results.csv")
    text = summary_markdown(rows, f"第7周 20 任务评估结果（{args.engine}，{tag or '本机'}）")
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n结果目录: {out_dir}")
    return 0 if all(r["success"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
