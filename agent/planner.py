"""
任务规划（第4周新增）：规则模板 + LLM 规划的混合规划器

第3周只用 LLM 规划，qwen3:8b 对“打开浏览器搜索X”会拆出“打开默认浏览器 / 在地址栏输入…”这类
不同写法的子任务，每次都不一样，后面的 Acting 也跟着不稳定。第4周的 5 个基础任务有固定套路，
先用规则模板匹配，匹配成功时直接给出“可被规则 100% 解析”的标准子任务；匹配不上的指令再交给 LLM。

  模式 auto：先模板，匹配失败再 LLM（默认）
  模式 rule：只用模板，匹配失败直接报错（不需要 Ollama）
  模式 llm ：只用 LLM（与第3周一致，用于对比实验）

标准子任务写法（每一条都能被 agent/action_validator.py 的 SubtaskIntent 唯一解析成一个动作）：
  打开X / 打开文件“路径” -> open_app      关闭X -> close_app        等待N秒 -> wait
  按 ctrl+l …           -> hotkey        按回车 -> key             点击“X” -> click
  在“X”框中输入“Y”       -> 点击 X 后 type   直接输入“Y”并按回车 -> 向当前焦点 type + enter
"""
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

_Q = "[“”\"'‘’「」『』]"
_SPLIT_RE = re.compile(r"\s*(?:，\s*然后|,\s*然后|然后|，\s*再|；|;|，\s*接着|接着)\s*")

DEFAULT_CHAT_APP = "模拟聊天"


@dataclass
class Plan:
    """规划结果：子任务列表 + 来源（template:<任务> / llm / empty）+ 命中的模板与参数"""
    subtasks: List[str]
    source: str                    # template:<task_id> / llm / empty
    task_ids: List[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    def to_dict(self):
        """转成可 JSON 序列化的字典"""
        return {"subtasks": self.subtasks, "source": self.source, "task_ids": self.task_ids, "params": self.params}


def strip_tail(s: str) -> str:
    """去掉指令末尾的句号/感叹号。带消息内容（含冒号）的指令只去掉中文句号：
    “给李四发送消息：代码已提交!”里的“!”是消息内容的一部分（第7周评估发现会被吞掉）。"""
    s = (s or "").strip()
    return s.rstrip("。") if ("：" in s or ":" in s) else s.rstrip("。.!！")


# 第7周指令改写测试发现：模板会把“…，再告诉李四…”整段当成消息内容、把“打开计算器后再关闭它”当成程序名。
# 自由文本参数里夹带了下一步动作时，宁可判定“模板不认识”（交给 LLM 或报错），也不执行错误的动作。
_EMBEDDED_ACTION_RE = re.compile(r"[，,；;]\s*(?:然后|接着|之后|随后|最后|再|并且?)?\s*"
                                 r"(?:告诉|通知|给|向|发|打开|启动|关闭|关掉|退出|搜索|搜|查|输入|保存)")
_APP_JUNK_RE = re.compile(r"后再|然后|之后|再把|再关|并且|[，,；;]|它$")


def has_embedded_action(text: str) -> bool:
    """文字里是否还藏着第二个动作（如“打开记事本输入你好”），有的话模板不应吞掉整句"""
    return bool(_EMBEDDED_ACTION_RE.search(text or ""))


def _quoted(raw: str) -> bool:
    raw = (raw or "").strip()
    return bool(raw) and bool(re.match(_Q, raw[0]))


def _strip_quotes(s: str) -> str:
    return re.sub(rf"^{_Q}+|{_Q}+$", "", (s or "").strip()).strip()


class RulePlanner:
    """5 个基础任务（+ 通用打开/关闭程序）的规则模板"""

    SEARCH_RE = re.compile(
        rf"^(?:请)?(?:打开浏览器(?:并|然后|，|,)?\s*)?(?:在|用)?(?:默认)?(?:浏览器|必应|bing|网上)?(?:中|里|上)?\s*"
        rf"(?:搜索|搜一下|搜|查找|查询|查一下)(?:一下)?\s*[:：]?\s*(?P<q>.+?)\s*$", re.IGNORECASE)
    OPEN_BROWSER_RE = re.compile(r"^(?:请)?(?:帮我)?(?:打开|启动|运行)(?:一下)?(?:默认的?)?(?:浏览器|网页浏览器)$")
    MESSAGE_RES = [
        re.compile(rf"^(?:请)?(?:(?:用|在)(?P<app>.+?)(?:里|中|上)?)?\s*(?:给|向)\s*(?P<to>[^\s，,：:{_Q[1:-1]}]+?)\s*"
                   rf"发(?:送)?(?:一条|一个|个|条)?(?:消息|信息|微信)?\s*(?:说)?\s*[:：，,]?\s*(?P<msg>.+?)\s*$"),
        re.compile(rf"^(?:请)?(?:(?:用|在)(?P<app>.+?)(?:里|中|上)?)?\s*发(?:送)?(?:一条)?(?:消息|信息)\s*"
                   rf"[“\"']?(?P<msg>[^”\"']+?)[”\"']?\s*给\s*(?P<to>[^\s，,：:]+?)\s*$"),
        re.compile(rf"^(?:请)?(?:(?:用|在)(?P<app>.+?)(?:里|中|上)?)?\s*发(?:送)?(?:消息|信息)给\s*(?P<to>[^\s，,：:]+?)\s*"
                   rf"[:：，,]\s*(?P<msg>.+?)\s*$"),
    ]
    OPEN_FILE_RE = re.compile(
        rf"^(?:请)?(?:帮我)?(?:打开|双击打开|查看)(?:一下)?(?:文件|文档)?\s*{_Q}?(?P<path>(?:[A-Za-z]:[\\/]|~[\\/]|%\w+%)?"
        rf"[^“”\"'‘’「」]*?\.[A-Za-z0-9]{{1,5}}){_Q}?\s*(?:文件)?$")
    CLOSE_RE = re.compile(rf"^(?:请)?(?:帮我)?(?:关闭|关掉|退出)(?:一下)?\s*{_Q}?(?P<app>[^“”\"'‘’「」]+?){_Q}?\s*$")
    OPEN_APP_RE = re.compile(rf"^(?:请)?(?:帮我)?(?:打开|启动|运行)(?:一下)?\s*{_Q}?(?P<app>[^“”\"'‘’「」]+?){_Q}?\s*$")

    def __init__(self, chat_app: str = DEFAULT_CHAT_APP, app_resolver: Optional[Callable[[str], Optional[str]]] = None,
                 open_wait: float = 2.0):
        """app_resolver: 判断“打开X”里的 X 是否是已知程序（通常传 AppManager.resolve_app）"""
        self.chat_app = chat_app
        self.app_resolver = app_resolver
        self.open_wait = open_wait

    # ---- 单个任务模板 ----
    def _w(self, sec=None):
        return f"等待{(self.open_wait if sec is None else sec):g}秒"

    def browser(self):
        """“打开浏览器”的子任务模板"""
        return ["打开浏览器", self._w()]

    def search(self, query: str):
        """“在浏览器中搜索 X”的子任务模板：打开浏览器 → ctrl+L 聚焦地址栏 → 输入并回车"""
        return self.browser() + ["按 ctrl+l 聚焦地址栏", f"直接输入“{query}”并按回车", self._w()]

    def open_file(self, path: str):
        """“打开文件 X”的子任务模板"""
        return [f"打开文件“{path}”", self._w()]

    def send_message(self, to: str, msg: str, app: Optional[str] = None):
        """“给 X 发消息 Y”的子任务模板；微信用 ctrl+F 搜索联系人，模拟聊天直接点击联系人"""
        app = app or self.chat_app
        if "微信" in app or "wechat" in app.lower():
            return ["打开微信", self._w(3), "按 ctrl+f 搜索联系人", f"直接输入“{to}”", self._w(2), "按回车",
                    f"直接输入“{msg}”并按回车"]
        return [f"打开{app}", self._w(), f"点击联系人“{to}”", f"在“消息内容”框中输入“{msg}”", "点击“发送”", self._w(1)]

    def close_app(self, app: str):
        """“关闭 X”的子任务模板"""
        return [f"关闭{app}", self._w(1)]

    def open_app(self, app: str):
        """“打开 X”的子任务模板"""
        return [f"打开{app}", self._w()]

    # ---- 匹配 ----
    def match_one(self, text: str) -> Optional[Plan]:
        """用模板匹配单个子句（不含“然后”等连接词），匹配不上返回 None"""
        t = strip_tail(text)
        if not t:
            return None
        if self.OPEN_BROWSER_RE.match(t):
            return Plan(self.browser(), "template:open_browser", ["open_browser"])
        for rx in self.MESSAGE_RES:
            m = rx.match(t)
            if m:
                to, msg = _strip_quotes(m.group("to")), _strip_quotes(m.group("msg"))
                if not _quoted(m.group("msg")) and has_embedded_action(msg):
                    return None
                if to and msg and msg not in ("消息", "信息", "微信", "一条消息", "条消息", "息"):
                    app = _strip_quotes(m.group("app") or "") or None
                    return Plan(self.send_message(to, msg, app), "template:send_message", ["send_message"],
                                {"to": to, "message": msg, "app": app or self.chat_app})
        m = self.SEARCH_RE.match(t)
        if m and _strip_quotes(m.group("q")):
            q = _strip_quotes(m.group("q"))
            if not _quoted(m.group("q")) and has_embedded_action(q):
                return None
            return Plan(self.search(q), "template:search", ["search"], {"query": q})
        m = self.OPEN_FILE_RE.match(t)
        if m:
            path = _strip_quotes(m.group("path"))
            return Plan(self.open_file(path), "template:open_file", ["open_file"], {"path": path})
        m = self.CLOSE_RE.match(t)
        if m:
            app = _strip_quotes(m.group("app"))
            if _APP_JUNK_RE.search(app):
                return None
            return Plan(self.close_app(app), "template:close_app", ["close_app"], {"app": app})
        m = self.OPEN_APP_RE.match(t)
        if m:
            app = _strip_quotes(m.group("app"))
            if _APP_JUNK_RE.search(app):
                return None
            if self.app_resolver is None or self.app_resolver(app):
                return Plan(self.open_app(app), "template:open_app", ["open_app"], {"app": app})
        return None

    def match(self, instruction: str) -> Optional[Plan]:
        """含“然后/；/接着”时先拆成几段，每段都匹配上才算成功；否则整句匹配"""
        parts = [p for p in _SPLIT_RE.split((instruction or "").strip()) if p.strip()]
        if len(parts) >= 2:
            plans = [self.match_one(p) for p in parts]
            if all(plans):
                subtasks, ids, params = [], [], {}
                for i, p in enumerate(plans):
                    subtasks += p.subtasks
                    ids += p.task_ids
                    params.update({f"{k}_{i + 1}": v for k, v in p.params.items()})
                return Plan(subtasks, "template:" + "+".join(ids), ids, params)
        return self.match_one(instruction)


class HybridPlanner:
    """混合规划器：auto 模式模板优先、模板不认识再调用 LLM；rule 只用模板；llm 只用 LLM"""
    MODES = ("auto", "rule", "llm")

    def __init__(self, mode: str = "auto", rule: Optional[RulePlanner] = None, llm_plan: Optional[Callable] = None):
        """llm_plan: callable(instruction) -> List[str]，通常是 BaseGUIAgent.plan"""
        if mode not in self.MODES:
            raise ValueError(f"不支持的规划模式 {mode!r}，可选 {self.MODES}")
        if mode == "llm" and llm_plan is None:
            raise ValueError("llm 规划模式需要提供 llm_plan（启用 LLM）")
        self.mode = mode
        self.rule = rule or RulePlanner()
        self.llm_plan = llm_plan

    def plan(self, instruction: str) -> Plan:
        """把指令规划成 Plan；LLM 不可用或输出为空时如实返回空计划（source 记录原因）"""
        if not (instruction or "").strip():
            return Plan([], "empty")
        if self.mode in ("auto", "rule"):
            p = self.rule.match(instruction)
            if p:
                return p
            if self.mode == "rule" or self.llm_plan is None:
                raise ValueError(f"规则模板无法识别指令「{instruction}」，请启用 LLM 规划（--planner auto/llm）")
        subtasks = self.llm_plan(instruction)
        return Plan(list(subtasks or []), "llm")
