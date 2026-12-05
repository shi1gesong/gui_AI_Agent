"""第7周 Xvfb 分辨率实验中发现：屏幕上残留一个旧的同名聊天窗口时，“切换到模拟聊天”切到了旧窗口，
消息发到旧窗口里；旧窗口的聊天记录里恰好有同样的文字，完成检查也通过了 → 误报成功。
修复：AppManager 记住本次 open() 打开的是哪个窗口，activate() 遇到多个同名窗口时优先切回它。"""
import pytest

from control.app_manager import MOCK_CHAT_TITLE, AppManager
from fakes import FakeLauncher, FakeWindowProvider


def _mgr(titles=()):
    wins = FakeWindowProvider(titles, launch_map={"mock_chat.py": MOCK_CHAT_TITLE, "calc": "计算器",
                                                  "notepad": "无标题 - 记事本"})
    launcher = FakeLauncher(wins)
    mgr = AppManager(spawn=launcher.spawn, startfile=launcher.startfile, windows=wins, sleep=lambda s: None,
                     search_paths=[], open_timeout=1, poll=0.25)
    return mgr, wins


@pytest.mark.exception
def test_switch_prefers_window_opened_this_run():
    mgr, wins = _mgr([MOCK_CHAT_TITLE])          # 残留的旧窗口
    old = wins.wins[0]
    assert mgr.open("模拟聊天")["ok"]
    new = wins.wins[-1]
    assert new is not old
    wins.active = old                              # 旧窗口被点到前面
    r = mgr.activate("模拟聊天")
    assert r["ok"] and wins.active is new and new.activated >= 1


@pytest.mark.functional
def test_switch_single_window_unchanged():
    mgr, wins = _mgr([MOCK_CHAT_TITLE])
    assert mgr.activate("模拟聊天")["ok"] and wins.active is wins.wins[0]


@pytest.mark.boundary
def test_switch_falls_back_when_opened_window_closed():
    mgr, wins = _mgr([MOCK_CHAT_TITLE])
    old = wins.wins[0]
    mgr.open("模拟聊天")
    wins.wins[-1].close()
    assert mgr.activate("模拟聊天")["ok"] and wins.active is old


@pytest.mark.functional
def test_remember_per_app():
    mgr, wins = _mgr(["计算器"])
    mgr.open("计算器")
    calc_new = wins.wins[-1]
    mgr.open("模拟聊天")
    wins.active = wins.wins[0]
    mgr.activate("计算器")
    assert wins.active is calc_new


@pytest.mark.boundary
def test_pick_without_any_open_returns_first():
    mgr, wins = _mgr([MOCK_CHAT_TITLE, MOCK_CHAT_TITLE])
    assert mgr._pick([MOCK_CHAT_TITLE], wins.wins) is wins.wins[0]
