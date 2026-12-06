"""片头 / 场景标题卡片：全屏深色背景 + 大标题 + 旁白，显示几秒后自动关闭（会被录进视频）。

卡片在 Agent 开始执行之前就关掉了，不会被 OCR 看到、也不会挡住要操作的窗口。
"""
import sys
from typing import Optional, Tuple


def wrap_text(text: str, width: int) -> str:
    """按字符数折行（中文没有空格，不能用 textwrap 按单词折）"""
    text = str(text or "")
    if width <= 0:
        return text
    out = []
    for para in text.split("\n"):
        while len(para) > width:
            out.append(para[:width])
            para = para[width:]
        out.append(para)
    return "\n".join(out)


def card_font() -> str:
    """卡片字体：Windows 用微软雅黑，其他系统用 Tk 能找到的中文字体"""
    if sys.platform.startswith("win"):
        return "Microsoft YaHei"
    try:
        from apps.mock_chat import pick_font
        return pick_font()
    except Exception:
        return "TkDefaultFont"


def show_card(title: str, body: str = "", seconds: float = 4.0, footer: str = "",
              geometry: Optional[Tuple[int, int, int, int]] = None) -> None:
    """显示一张卡片 seconds 秒后关闭（阻塞）。geometry=(x, y, 宽, 高)，默认铺满屏幕"""
    import tkinter as tk
    root = tk.Tk()
    root.title("GUI Agent 演示")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    x, y, w, h = geometry or (0, 0, sw, sh)
    root.geometry(f"{w}x{h}+{x}+{y}")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg="#10233d")
    font = card_font()
    big, mid, small = max(20, h // 14), max(12, h // 34), max(10, h // 48)
    # 标题底边固定在 42% 高度、正文顶边固定在 48% 高度：正文行数再多也只向下长，不会盖住标题
    # （2026-12-06 真机片尾卡片 7 行正文居中放置时向上长，压住了“演示结束”）
    tk.Label(root, text=title, fg="white", bg="#10233d", font=(font, big, "bold")).place(relx=0.5, rely=0.42,
                                                                                         anchor="s")
    if body:
        tk.Label(root, text=wrap_text(body, max(10, int(w * 0.8 / (mid * 1.4)))), fg="#cfe3ff", bg="#10233d",
                 font=(font, mid), justify="center").place(relx=0.5, rely=0.48, anchor="n")
    if footer:
        tk.Label(root, text=footer, fg="#7f9cc0", bg="#10233d", font=(font, small)).place(relx=0.5, rely=0.9,
                                                                                         anchor="center")
    root.after(int(max(0.1, seconds) * 1000), root.destroy)
    root.mainloop()
    try:
        root.update()
    except Exception:
        pass
