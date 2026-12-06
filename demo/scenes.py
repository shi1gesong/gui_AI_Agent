"""演示场景：每个场景 = 一个评估任务（agent/eval_tasks.py 的 W01~W20）+ 标题 + 旁白。

场景按“由浅入深”排列，覆盖项目的核心能力：
    S1 打开程序（系统 API）      S2 浏览器搜索（键盘操作）       S3 发消息（OCR 看屏幕 + 定位点击）
    S4 编辑保存关闭（多步）      S5 跨三个程序（任务分解）       S6 弹窗打断（错误检测 + 自动恢复）
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DemoScene:
    """一个演示场景：task_id 指向 build_eval_tasks() 里的任务；narration 是片头卡片和字幕里的旁白"""
    id: str
    task_id: str
    title: str
    narration: str
    highlight: str = ""                      # 这一段想让观众注意的能力，写进分镜稿
    tags: List[str] = field(default_factory=list)


DEFAULT_SCENES: List[DemoScene] = [
    DemoScene("S1", "W02", "打开程序",
              "一句话打开计算器：规则模板识别出“打开”意图，直接调用系统接口，并确认窗口真的出现了。",
              "指令理解 → 系统 API → 窗口校验", ["L1", "system"]),
    DemoScene("S2", "W07", "浏览器搜索",
              "在浏览器中搜索天气预报：打开浏览器、聚焦地址栏、输入关键词并回车，最后检查标题栏确认搜索成功。",
              "多步键盘操作 + 结果校验", ["L2", "keyboard"]),
    DemoScene("S3", "W09", "看屏幕发消息",
              "给张三发消息：截图后用 OCR 识别屏幕文字，在界面上找到联系人和输入框的位置，再用鼠标点击和输入。",
              "OCR 感知 + 元素定位（grounding）+ DPI 坐标换算", ["L2", "ocr"]),
    DemoScene("S4", "W14", "编辑、保存并关闭",
              "打开文件、输入内容、保存、关闭：每一步执行前后对比截图，确认动作真的生效。",
              "多步任务 + 动作效果校验", ["L3", "file"]),
    DemoScene("S5", "W17", "跨三个程序",
              "一条复合指令涉及三个程序：任务分解器把它拆成三个目标，每个目标完成后检查后置条件。",
              "复杂任务分解 + 后置条件", ["L3", "cross_app"]),
    DemoScene("S6", "W20", "弹窗打断与自动恢复",
              "选中联系人时突然弹出通知窗口挡住输入框：系统识别出新弹窗，自动关闭后继续，把消息正确发出。",
              "错误检测 + 自动恢复（v2.0 核心）", ["L3", "recovery"]),
]


def select_scenes(only: str = "", scenes: Optional[List[DemoScene]] = None) -> List[DemoScene]:
    """按场景编号（S1,S3）或任务编号（W09）筛选；空字符串返回全部。编号写错时抛 ValueError"""
    scenes = list(DEFAULT_SCENES if scenes is None else scenes)
    if not (only or "").strip():
        return scenes
    wanted = [w.strip().upper() for w in only.split(",") if w.strip()]
    out = []
    for w in wanted:
        hit = [s for s in scenes if s.id.upper() == w or s.task_id.upper() == w]
        if not hit:
            raise ValueError(f"没有场景 {w}，可用：" + ", ".join(f"{s.id}({s.task_id})" for s in scenes))
        out.extend(h for h in hit if h not in out)
    return out
