"""第7周：模拟桌面全面评测（tests/benchmark_eval.py）—— 20 个任务在多种分辨率/缩放下端到端跑通，
随机干扰环境可复现，v1 在干扰任务上如实失败；评测图表与分辨率实验的辅助函数"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import benchmark_eval as be  # noqa: E402
import xvfb_resolution_eval as xre  # noqa: E402
from agent.eval_tasks import build_eval_tasks  # noqa: E402

IDS = [t.id for t in build_eval_tasks()]


# ---------------- 20 个任务 × 3 种显示配置，v2 在无干扰环境全部成功 ----------------
@pytest.mark.multi_resolution
@pytest.mark.parametrize("config", ["1280x720@1.0", "1920x1080@1.25", "2560x1440@1.0"])
@pytest.mark.parametrize("tid", IDS)
def test_v2_clean_success(tid, config, tmp_path):
    r = be.run_case("v2", tid, config, "clean", 0, tmp_path)
    assert r["success"], r["error"]
    assert not r["false_success"]


@pytest.mark.multi_resolution
@pytest.mark.parametrize("tid", ["W09", "W11", "W18"])
def test_v2_4k_150_percent(tid, tmp_path):
    r = be.run_case("v2", tid, "3840x2160@1.5", "clean", 0, tmp_path)
    assert r["success"], r["error"]
    assert r["physical"] == "5760x3240" and r["scale"] == 1.5


# ---------------- v1 在干扰任务上如实失败（不误报） ----------------
@pytest.mark.exception
@pytest.mark.parametrize("tid", ["W19", "W20"])
def test_v1_fails_interference_honestly(tid, tmp_path):
    r = be.run_case("v1", tid, "1280x720@1.0", "clean", 0, tmp_path)
    assert not r["success"] and not r["false_success"]


@pytest.mark.functional
@pytest.mark.parametrize("tid", ["W01", "W07", "W13", "W17"])
def test_v1_passes_simple_tasks(tid, tmp_path):
    assert be.run_case("v1", tid, "1920x1080@1.0", "clean", 0, tmp_path)["success"]


# ---------------- 随机干扰环境 ----------------
@pytest.mark.boundary
def test_pick_noise_deterministic():
    assert be.pick_noise("W09", 1) == be.pick_noise("W09", 1)
    assert all(be.pick_noise(t, s) in be.NOISE_FAULTS for t in IDS for s in range(3))


@pytest.mark.boundary
def test_pick_noise_varies():
    assert len({be.pick_noise(t, s) for t in IDS for s in range(3)}) >= 6


@pytest.mark.exception
@pytest.mark.parametrize("tid", ["W09", "W10", "W11", "W15", "W16"])
@pytest.mark.parametrize("seed", [0, 1])
def test_v2_noisy_chat_tasks(tid, seed, tmp_path):
    r = be.run_case("v2", tid, "1920x1080@1.0", "noisy", seed, tmp_path)
    assert r["noise"] in be.NOISE_FAULTS
    assert r["success"], (r["noise"], r["error"])


@pytest.mark.exception
def test_noisy_records_noise_column(tmp_path):
    r = be.run_case("v2", "W01", "1280x720@1.0", "noisy", 0, tmp_path)
    assert r["env"] == "noisy" and r["noise"] == be.pick_noise("W01", 0)


@pytest.mark.functional
def test_clean_has_no_noise(tmp_path):
    assert be.run_case("v2", "W02", "1280x720@1.0", "clean", 0, tmp_path)["noise"] == ""


@pytest.mark.functional
def test_interference_costs_time(tmp_path):
    slow = be.run_case("v2", "W19", "1280x720@1.0", "clean", 0, tmp_path / "a")
    fast = be.run_case("v2", "W09", "1280x720@1.0", "clean", 0, tmp_path / "b")
    assert slow["success"] and slow["sec"] > fast["sec"] + 2 and slow["retries"] >= 1


@pytest.mark.functional
def test_l3_slower_than_l1(tmp_path):
    a = be.run_case("v2", "W18", "1280x720@1.0", "clean", 0, tmp_path / "a")
    b = be.run_case("v2", "W02", "1280x720@1.0", "clean", 0, tmp_path / "b")
    assert a["sec"] > b["sec"] and a["steps"] > b["steps"]


# ---------------- 配置解析与汇总 ----------------
@pytest.mark.functional
@pytest.mark.parametrize("cfg, logical, dpi", [("1280x720@1.0", (1280, 720), 1.0), ("3840x2160@1.5", (3840, 2160), 1.5),
                                               ("1920x1080", (1920, 1080), 1.0), ("2560X1440@1.25", (2560, 1440), 1.25)])
def test_parse_config(cfg, logical, dpi):
    assert be.parse_config(cfg) == (logical, dpi)


@pytest.mark.exception
def test_parse_config_bad():
    with pytest.raises(ValueError):
        be.parse_config("big@1")


@pytest.mark.functional
def test_evaluate_small_grid():
    rows = be.evaluate(["W01", "W09"], ["1280x720@1.0"], ["clean"], seeds=1)
    assert len(rows) == 4 and {r["engine"] for r in rows} == {"v1", "v2"}


@pytest.mark.functional
def test_compare_markdown():
    rows = be.evaluate(["W02"], ["1280x720@1.0"], ["clean"], seeds=1)
    md = be.compare_markdown(rows, "level", ["L1", "L2"])
    assert "| L1 | 1/1 = 100% | 1/1 = 100%" in md and "L2" not in md.split("\n", 2)[2]


@pytest.mark.functional
def test_main_writes_outputs(tmp_path):
    be.main(["--seeds", "1", "--configs", "1280x720@1.0", "--envs", "clean", "--tasks", "W01,W20", "--out", str(tmp_path)])
    assert (tmp_path / "sim_cases.csv").exists() and (tmp_path / "sim_summary.md").exists()
    s = json.loads((tmp_path / "sim_summary.json").read_text(encoding="utf-8"))
    assert s["rows"] == 4 and s["by_engine"]["v2"]["success"] == 2 and s["by_engine"]["v1"]["success"] == 1


# ---------------- 图表 ----------------
@pytest.mark.functional
def test_charts_from_sim_and_resolution(tmp_path):
    sys.path.insert(0, str(HERE.parent / "report"))
    import week7_charts as wc
    be.main(["--seeds", "1", "--configs", "1280x720@1.0", "--envs", "clean,noisy", "--tasks", "W01,W09,W19",
             "--out", str(tmp_path)])
    res = [{"config": "1920x1080@96", "screen": "1920x1080", "scale": 1.0,
            "full": {"sec": 5.0, "match": 7, "targets": 7}, "roi": {"sec": 1.5, "match": 6, "targets": 7, "exact": 6},
            "e2e": [{"success": True}, {"success": False}]}, {"config": "x", "error": "worker 失败"}]
    (tmp_path / "resolution_real.json").write_text(json.dumps(res), encoding="utf-8")
    made = wc.make_all(tmp_path)
    names = {Path(p).name for p in made}
    assert {"fig1_success_by_level.png", "fig4_success_by_fault.png", "fig6_ocr_time_by_resolution.png",
            "fig7_accuracy_by_resolution.png"} <= names
    assert all(Path(p).stat().st_size > 5000 for p in made)


@pytest.mark.functional
def test_chart_real_device(tmp_path):
    sys.path.insert(0, str(HERE.parent / "report"))
    import week7_charts as wc
    from agent.eval_tasks import write_rows
    write_rows([{"task": "W01", "level": "L1", "engine": "v2", "success": True, "sec": 3.0},
                {"task": "W18", "level": "L3", "engine": "v2", "success": False, "sec": 40.0},
                {"task": "W18", "level": "L3", "engine": "v1", "success": False, "sec": 30.0}], tmp_path / "real_a.csv")
    made = wc.make_all(tmp_path)
    assert [Path(p).name for p in made] == ["fig8_real_device.png"]


@pytest.mark.boundary
def test_charts_nothing_to_draw(tmp_path):
    sys.path.insert(0, str(HERE.parent / "report"))
    import week7_charts as wc
    assert wc.make_all(tmp_path) == []


@pytest.mark.functional
def test_read_csv_types(tmp_path):
    sys.path.insert(0, str(HERE.parent / "report"))
    import week7_charts as wc
    (tmp_path / "a.csv").write_text("task,success,sec,attempts\nW01,True,2.5,3\nW02,False,1,0\n", encoding="utf-8")
    rows = wc.read_csv(tmp_path / "a.csv")
    assert rows[0]["success"] is True and rows[1]["success"] is False and rows[0]["sec"] == 2.5


# ---------------- 分辨率实验辅助函数 ----------------
@pytest.mark.functional
@pytest.mark.parametrize("cfg, expect", [("1920x1080@96", (1920, 1080, 96)), ("3840x2160@192", (3840, 2160, 192)),
                                         ("1280x720", (1280, 720, 96))])
def test_xre_parse(cfg, expect):
    assert xre.parse(cfg) == expect


@pytest.mark.multi_resolution
@pytest.mark.parametrize("cfg, size", [("1920x1080@96", (900, 600)), ("2560x1440@144", (1350, 900)),
                                       ("3840x2160@192", (1800, 1200)), ("1920x1080@72", (675, 450)),
                                       ("1280x720@192", (1240, 680))])
def test_xre_window_scales_with_dpi(cfg, size):
    assert xre.win_geom(cfg)[2:] == size


@pytest.mark.functional
def test_xre_recall_exact_and_fuzzy():
    layout = [{"text": "张三"}, {"text": "王五"}, {"text": "发送"}, {"text": "  "}]
    items = [{"text": "张三"}, {"text": "壬五"}]
    r = xre.recall(items, layout)
    assert r["targets"] == 3 and r["exact"] == 1 and r["match"] == 2 and r["missed"] == ["发送"]


@pytest.mark.boundary
def test_xre_recall_empty():
    assert xre.recall([], [])["targets"] == 0


@pytest.mark.functional
def test_xre_markdown():
    md = xre.to_markdown([{"config": "a", "scale": 1.5, "full": {"sec": 3, "match": 7, "targets": 7},
                           "roi": {"sec": 1, "match": 6, "targets": 7, "exact": 5, "mean_conf": 0.8},
                           "e2e": [{"success": True, "sec": 10}]}, {"config": "b", "error": "x"}])
    assert "| a | 150% | 3.00 | 1.00 | 7/7 | 6/7 | 5/7 | 0.80 | 1/1 | 10.0 |" in md and "失败" in md
