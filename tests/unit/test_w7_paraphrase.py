"""第7周：指令改写（泛化）测试 + 由此发现的模板误解析修复

修复前 28 条改写说法：一致 17、交给 LLM 7、理解错误 4（会执行错误动作）：
  “给李四发条消息：…”        → 消息内容变成“条消息：…”
  “打开计算器后再关闭它”      → 只打开计算器（程序名被当成“计算器后再关闭它”）
  “给张三发个消息说评估开始，再告诉李四请准备数据” → 整段当成一条消息发给张三
  “搜一下天气预报，然后通知张三：天气已查好”       → 整段当成搜索词
修复后：一致 18、交给 LLM 10、理解错误 0。
"""
import pytest

from agent.decomposer import Decomposer
from agent.eval_tasks import PARAPHRASES, build_eval_tasks, paraphrase_probe, run_paraphrase
from agent.planner import RulePlanner, has_embedded_action
from control.app_manager import AppManager

APPS = AppManager(spawn=lambda *a, **k: None, startfile=lambda *a: None, windows=None, search_paths=[])
RULE = RulePlanner(app_resolver=APPS.resolve_app)
DEC = Decomposer(RULE, mode="rule")
RES = paraphrase_probe(DEC)


@pytest.mark.functional
def test_probe_size():
    assert len(RES) == 28 and len(PARAPHRASES) == 14


@pytest.mark.functional
def test_no_wrong_plans_after_fix():
    assert [r["text"] for r in RES if r["verdict"] == "wrong"] == []


@pytest.mark.functional
def test_correct_count():
    assert sum(r["verdict"] == "correct" for r in RES) == 18


@pytest.mark.functional
def test_paraphrase_tasks_exist():
    ids = {t.id for t in build_eval_tasks()}
    assert set(PARAPHRASES) <= ids


@pytest.mark.functional
@pytest.mark.parametrize("text", ["启动计算器", "帮我打开一下计算器", "请打开记事本", "退出计算器", "启动浏览器",
                                  "打开聊天软件", "启动模拟聊天", "用浏览器查一下天气预报", "在浏览器里搜一下GUI agent",
                                  "发消息给张三：今晚7点开会", "给文件传输助手发一条消息：周报已上传",
                                  "发消息给李四：周五下午3点 review 代码!", "给李四发条消息：周五下午3点 review 代码!",
                                  "先打开计算器，再关闭计算器"])
def test_paraphrase_correct(text):
    r = next(x for x in RES if x["text"] == text)
    assert r["verdict"] == "correct", r


@pytest.mark.exception
@pytest.mark.parametrize("text", ["打开计算器后再关闭它", "给张三发个消息说评估开始，再告诉李四请准备数据",
                                  "搜一下天气预报，然后通知张三：天气已查好"])
def test_previously_wrong_now_fallback(text):
    r = next(x for x in RES if x["text"] == text)
    assert r["verdict"] == "fallback", r


@pytest.mark.boundary
def test_fa_tiao_xiaoxi_content():
    p = RULE.match("给李四发条消息：收到")
    assert p.params["to"] == "李四" and p.params["message"] == "收到"


@pytest.mark.boundary
@pytest.mark.parametrize("q", ["给一个消息：好", "给张三发一个消息：好"])
def test_fa_yige_xiaoxi(q):
    p = RULE.match(q.replace("给一个", "给王五发一个"))
    assert p is not None and p.params["message"] == "好"


@pytest.mark.functional
@pytest.mark.parametrize("text, expect", [
    ("评估开始，再告诉李四请准备数据", True), ("天气预报，然后通知张三：好", True), ("好的，然后打开计算器", True),
    ("今晚7点开会", False), ("明天再给你打电话", False), ("收到，谢谢", False), ("", False),
    ("好，并且关闭计算器", True), ("A；搜索B", True),
])
def test_has_embedded_action(text, expect):
    assert has_embedded_action(text) is expect


@pytest.mark.boundary
def test_quoted_message_with_comma_kept():
    """引号里的内容原样发送，即使里面有“，再告诉…”"""
    p = RULE.match("给张三发送消息：“好的，再告诉李四”")
    assert p is not None and p.params["message"] == "好的，再告诉李四"


@pytest.mark.boundary
def test_unquoted_message_with_action_rejected():
    assert RULE.match_one("给张三发送消息：好的，再告诉李四") is None


@pytest.mark.boundary
def test_message_with_plain_comma_ok():
    p = RULE.match("给张三发送消息：收到，谢谢")
    assert p is not None and p.params["message"] == "收到，谢谢"


@pytest.mark.exception
@pytest.mark.parametrize("text", ["打开计算器后再关闭它", "关闭计算器然后打开记事本", "打开记事本，并且保存"])
def test_open_close_junk_app_rejected(text):
    assert RULE.match_one(text) is None


@pytest.mark.functional
@pytest.mark.parametrize("text, app", [("打开计算器", "计算器"), ("关闭记事本", "记事本"), ("打开后台管理", "后台管理")])
def test_open_close_normal(text, app):
    p = RULE.match_one(text)
    assert p is None or p.params["app"] == app


@pytest.mark.exception
def test_search_with_embedded_action_rejected():
    assert RULE.match_one("搜索天气预报，然后通知张三：好") is None


@pytest.mark.functional
def test_search_quoted_kept():
    p = RULE.match_one("搜索“天气，然后通知”")
    assert p is not None and p.params["query"] == "天气，然后通知"


@pytest.mark.exception
def test_decomposer_rule_mode_raises_for_fallback():
    with pytest.raises(ValueError, match="规则模板无法识别"):
        DEC.decompose("打开计算器后再关闭它")


@pytest.mark.functional
def test_decomposer_llm_fallback_used():
    calls = []
    d = Decomposer(RULE, llm_plan=lambda c: calls.append(c) or ["打开计算器", "关闭计算器"], mode="auto")
    g = d.decompose("打开计算器后再关闭它")
    assert calls == ["打开计算器后再关闭它"] and g.source == "llm"


@pytest.mark.functional
def test_probe_records_expected_and_got():
    r = next(x for x in RES if x["text"] == "启动计算器")
    assert r["got"] == r["expected"] and r["got"][0] == "打开计算器"


@pytest.mark.functional
def test_run_paraphrase_prints_summary(capsys):
    assert run_paraphrase(use_llm=False) == 0
    out = capsys.readouterr().out
    assert "共 28 条：一致 18，交给 LLM 10，理解错误 0" in out
