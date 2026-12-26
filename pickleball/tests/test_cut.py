"""計分板 → 每一分誰發球、誰得分；加上擊球聲 → 每一分的時間。影片是合成的（broadcast.py）。"""
import shutil

import numpy as np
import pytest

pytest.importorskip("PIL")
if shutil.which("ffmpeg") is None:
    pytest.skip("沒有 ffmpeg", allow_module_level=True)

from broadcast import make, rules  # noqa: E402

from pickleball_analyzer import board  # noqa: E402
from pickleball_analyzer.cut import cut  # noqa: E402


@pytest.fixture(scope="module")
def match(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("match") / "match.mp4")
    return path, make(path, n=10, seed=3)


def test_every_rally_of_a_match(match):
    path, truth = match
    assert len({q["game"] for q in truth}) == 2  # 有換局
    got = cut(path)
    rows = got["rallies"]
    assert len(rows) == len(truth) and got["note"] == []
    for r, q in zip(rows, truth):
        a = r["auto"]
        assert (a["serve"]["v"], a["winner"]["v"]) == ("AB"[q["row"]], "AB"[q["won"]]) and a["serve"]["c"] == "高"
        assert r["play"][0] < q["hits"][0] and r["play"][1] > q["hits"][-1]  # 播放的範圍包住整分
        assert abs(a["start"]["v"] - q["hits"][0]) < 1.6 and abs(a["end"]["v"] - q["hits"][-1] - 0.9) < 1.6
    assert [bool(r["auto"]["new_game"]["v"]) for r in rows[1:]] == [a["game"] != b["game"] for a, b in zip(truth, truth[1:])]


def test_the_scoreboard_change_is_found_to_a_fifth_of_a_second(match):
    path, truth = match
    b = board.read(path)
    points = board.decode(b.looks, b.dots)
    board.sharpen(path, b, points)
    assert b.dots and len(points) == len(truth) + 1  # 最後那一個是還沒打完的
    assert np.abs([p.after - q["change"] for p, q in zip(points, truth)]).max() < 0.25


def test_without_dots_the_server_is_only_a_guess(tmp_path):
    truth = make(tmp_path / "m.mp4", n=6, seed=5, dots=False)
    got = cut(str(tmp_path / "m.mp4"))
    assert any("圓點" in n for n in got["note"])
    assert all(r["auto"]["serve"]["c"] != "高" for r in got["rallies"]) and len(got["rallies"]) <= len(truth)


def test_silent_video_still_lists_the_rallies(tmp_path):
    truth = make(tmp_path / "m.mp4", n=5, seed=6, sound=False)
    got = cut(str(tmp_path / "m.mp4"))
    assert len(got["rallies"]) == len(truth) and any("沒有聲音" in n for n in got["note"])
    assert all(r["auto"]["start"]["c"] == "低" for r in got["rallies"])
    assert [r["auto"]["serve"]["v"] for r in got["rallies"]] == ["AB"[q["row"]] for q in truth]


# ---------------------------------------------------------------- 只有規則，不必有影片
def looks(truth, rng, wrong=0.0, blank=0.0, every=2.0):
    """每 every 秒看一次計分板，有些看錯、有些看不到。"""
    out, state, t = [], (truth[0]["row"], truth[0]["server"], truth[0]["points"]), 0.0
    for k, q in enumerate(truth):
        for _ in range(int(20 / every)):
            r, s, p = state
            if rng.random() < wrong:
                p = (int(rng.integers(0, 12)), p[1])
            out.append(board.Look(t, True, r, s, p, 0.95) if rng.random() >= blank else board.Look(t))
            t += every
        state = q["after"]
    out += [board.Look(t + k * every, True, state[0], state[1], state[2], 0.95) for k in range(3)]
    return out


@pytest.mark.parametrize("wrong, blank", [(0, 0), (0.12, 0), (0, 0.5), (0.1, 0.3)])
def test_rules_repair_what_was_misread(wrong, blank):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        truth = rules(45, rng)
        got = board.decode(looks(truth, rng, wrong, blank))[:-1]
        assert [(p.row, p.won, p.points) for p in got] == [(q["row"], q["won"], q["points"]) for q in truth], (seed, len(got))


def test_a_hidden_scoreboard_does_not_lose_rallies():
    rng = np.random.default_rng(1)
    truth = rules(30, rng)
    q = looks(truth, rng)
    a, b = 10 * 20.0 - 1, 12 * 20.0 + 1  # 第 11、12 分整段看不到計分板
    q = [x if not a < x.t < b else board.Look(x.t) for x in q]
    got = board.decode(q)[:-1]
    assert len(got) == len(truth)
    assert all(p.sure == "高" for p in got[:9]) and any(p.sure != "高" for p in got[9:13])


def test_a_referee_correction_is_flagged():
    rng = np.random.default_rng(2)
    truth = rules(12, rng, points=(5, 5))
    q = looks(truth, rng)
    for x in q[60:]:  # 改分：上面那一隊少兩分
        x.points = (max(0, x.points[0] - 2), x.points[1])
    got = board.decode(q)
    assert any(p.row < 0 for p in got) or any(p.sure == "低" for p in got)


def test_nothing_to_read():
    assert board.decode([]) == [] and board.decode([board.Look(float(k)) for k in range(9)]) == []
