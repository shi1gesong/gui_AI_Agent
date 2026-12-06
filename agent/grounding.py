"""
文本 → OCR 元素 → 屏幕坐标 的 grounding（第4周新增）

第3周的 Acting 只输出 target_text（例如「发送」），没有把文字换算成可以点击的坐标。
本模块在 OCR 结果里为 target_text 找到最匹配的元素，返回其 bbox 中心点：

  1. 归一化：去空白、转小写、全角转半角、去掉常见标点（OCR 常把「发送」识别成「发 送」「发送。」）
  2. 打分：完全一致 1.0 > 一方包含另一方（按长度比例 0.7~0.95）> difflib 相似度（≥ min_score 才接受）
  3. 同分时优先 OCR 置信度高、面积小（更贴近按钮本身）、位置靠上的元素
  4. 元素坐标（屏幕截图的物理像素）在 perception/screen_parser.py 中已换算成 pyautogui 的逻辑坐标，
     这里也提供 scale_point() 供单独使用（DPI 缩放 ≠ 100% 时截图像素 ≠ 鼠标坐标）
"""
import difflib
import re
import unicodedata
from typing import List, Optional, Sequence, Tuple

_PUNCT_RE = re.compile(r"[\s​·•。.，,、:：;；!！?？()（）\[\]【】<>《》\"'“”‘’|_\-—~…]+")


# 目标文字长度 / 元素文字长度 低于该比例时，不认为“元素包含目标”是匹配
LONG_TEXT_RATIO = 0.4


def normalize_text(s) -> str:
    """文字归一化：全角转半角（NFKC）、去掉标点和空白、转小写，用于模糊匹配"""
    s = unicodedata.normalize("NFKC", str(s or ""))
    return _PUNCT_RE.sub("", s).lower()


# OCR 常见的“形近字”混淆：只在字形几乎一样、EasyOCR 实测会认错的字之间折叠（左边 → 右边）。
# 2026-12-04 真机 C4：模拟聊天里的“王五”被识别成“壬五”，规则找不到联系人。
OCR_CONFUSABLES = {"壬": "王", "己": "已", "巳": "已", "末": "未", "士": "土", "曰": "日", "入": "人", "夭": "天",
                   "囗": "口", "〇": "0"}
_CONFUSE_TABLE = str.maketrans(OCR_CONFUSABLES)


def fold_confusables(s: str) -> str:
    """把形近字折叠成同一个字（先 normalize_text 再调用）"""
    return str(s or "").translate(_CONFUSE_TABLE)


def match_score(target: str, text: str) -> float:
    """target 与某个 OCR 文本的匹配分数，0~1"""
    t, e = normalize_text(target), normalize_text(text)
    if not t or not e:
        return 0.0
    if t == e:
        return 1.0
    ft, fe = fold_confusables(t), fold_confusables(e)
    if ft == fe:
        return 0.95          # 只差形近字：低于完全一致，两者都在屏幕上时优先选完全一致的
    if ft != t or fe != e:
        t, e = ft, fe
    if t in e or e in t:
        short, long_ = sorted((len(t), len(e)))
        if t in e and len(t) / len(e) < LONG_TEXT_RATIO:
            # 目标只是一大段文字里的几个字（例如命令行窗口里打印的整句子任务
            # “4.在“消息内容”框中输入…”），这不是同一个控件。2026-11-24 真机 T4 就是这样点错的
            return 0.45
        return 0.7 + 0.25 * short / long_
    return difflib.SequenceMatcher(None, t, e).ratio() * 0.9


def bbox_center(bbox: Sequence) -> Optional[Tuple[int, int]]:
    """边框 [x1, y1, x2, y2] 的中心点；格式不对返回 None"""
    if not bbox or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if x2 < x1 or y2 < y1:
        return None
    return int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))


def scale_point(point: Tuple[float, float], scale: Tuple[float, float] = (1.0, 1.0),
                offset: Tuple[float, float] = (0, 0)) -> Tuple[int, int]:
    """截图像素坐标 -> 鼠标逻辑坐标：(x / sx + ox, y / sy + oy)"""
    sx, sy = scale
    if sx <= 0 or sy <= 0:
        raise ValueError(f"缩放比例必须为正数，实际 {scale}")
    return int(round(point[0] / sx + offset[0])), int(round(point[1] / sy + offset[1]))


class Grounder:
    """元素定位（grounding）：把“点击发送”里的目标文字匹配到 OCR 识别出的元素上，得到点击坐标。

    打分（match_score）：完全一致 1.0；只差 OCR 形近字（如 王/壬）0.95；包含关系 0.7~0.95（目标只是长段文字的一小部分时降到 0.45）；
    否则按序列相似度。低于 min_score 视为找不到。
    """
    def __init__(self, min_score: float = 0.6, min_confidence: float = 0.0):
        self.min_score = min_score
        self.min_confidence = min_confidence

    def rank(self, target: str, elements: List[dict]) -> List[Tuple[float, dict]]:
        """按与 target 的匹配分数从高到低返回 [(分数, 元素)]，已过滤低置信度和低分元素"""
        scored = []
        for e in elements or []:
            if not isinstance(e, dict):
                continue
            if float(e.get("confidence", 1.0) or 0.0) < self.min_confidence:
                continue
            sc = match_score(target, e.get("text"))
            if sc >= self.min_score:
                scored.append((sc, e))

        def key(item):
            sc, e = item
            bbox = e.get("bbox") or [0, 0, 0, 0]
            try:
                area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                top = bbox[1]
            except (TypeError, IndexError):
                area, top = float("inf"), float("inf")
            return (-round(sc, 3), -float(e.get("confidence", 1.0) or 0.0), area, top)

        return sorted(scored, key=key)

    def locate(self, target: str, elements: List[dict]) -> Optional[dict]:
        """返回 {"element", "score", "point"}；找不到或该元素没有有效 bbox 时返回 None"""
        for sc, e in self.rank(target, elements):
            pt = bbox_center(e.get("bbox"))
            if pt is not None:
                return {"element": e, "score": round(sc, 3), "point": pt}
        return None
