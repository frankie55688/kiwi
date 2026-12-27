"""計分板 → 每一分誰發球、誰得分；加上擊球聲 → 每一分的時間。影片是合成的（broadcast.py）。"""
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

pytest.importorskip("PIL")
if shutil.which("ffmpeg") is None:
    pytest.skip("沒有 ffmpeg", allow_module_level=True)

from broadcast import make, rules  # noqa: E402

from pickleball_analyzer import board  # noqa: E402
from pickleball_analyzer.cut import closing, cut  # noqa: E402
from pickleball_analyzer.marks import UNSURE  # noqa: E402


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


def clip(path, out, a, b):
    """剪出第 a 秒到第 b 秒。"""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}", "-i", path, "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-g", "10", "-c:a", "aac", str(out)], check=True)
    return str(out)


@pytest.mark.parametrize("k", [1, 6])
def test_a_clip_of_a_single_rally(match, tmp_path, k):
    """只剪一分，計分板從頭到尾都沒有變：就是一分。沒看過發球記號換邊，所以發球隊只能是「中」；得分隊看不到，不能猜。"""
    path, truth = match
    got = cut(clip(path, tmp_path / "c.mp4", truth[k - 1]["change"] + 0.5, truth[k]["change"] - 0.5))
    assert len(got["rallies"]) == 1
    a = got["rallies"][0]["auto"]
    assert (a["serve"]["v"], a["serve"]["c"]) == ("AB"[truth[k]["row"]], "中") and a["winner"]["v"] == UNSURE


def test_a_clip_that_starts_after_a_rally_is_over(match, tmp_path):
    """影片從上一分剛打完的時候開始：計分板馬上就變，可是那一分不在影片裡。後面幾分都要對。"""
    path, truth = match
    got = cut(clip(path, tmp_path / "c.mp4", truth[3]["change"] - 1.5, truth[6]["change"] + 3))
    assert [(r["auto"]["serve"]["v"], r["auto"]["winner"]["v"]) for r in got["rallies"]] == [("AB"[q["row"]], "AB"[q["won"]]) for q in truth[4:7]]
    assert len(got["note"]) == 1 and "開始之前" in got["note"][0]


def test_the_scoreboard_change_is_found_to_a_fifth_of_a_second(match):
    path, truth = match
    b = board.read(path)
    points = board.decode(b.looks, b.dots)
    board.sharpen(path, b, points)
    assert b.dots and len(points) == len(truth) + 1  # 最後那一個是還沒打完的
    assert np.abs([p.after - q["change"] for p, q in zip(points, truth)]).max() < 0.25


def test_a_change_behind_a_missing_scoreboard_is_not_guessed(match, tmp_path, monkeypatch):
    """這一分打到一半計分板就不見了，回來的時候已經是新的比分：只知道是在那中間變的，不能拿沒有計分板的畫面來猜。"""
    path, truth = match
    k = next(k for k in range(2, len(truth) - 1) if truth[k]["server"] == 2 and truth[k]["won"] != truth[k]["row"])  # 換邊發球：原來那一隊的圓點會全部不見，和沒有計分板最像
    a, b = truth[k]["change"] - 6.0, truth[k]["change"] + 4.0
    out = str(tmp_path / "gone.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-vf", f"drawbox=x=0:y=0:w=iw/2:h=ih/3:color=0x5A7828:t=fill:enable='between(t,{a:.2f},{b:.2f})'", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-g", "20", "-c:a", "copy", out], check=True)
    q = board.read(out)
    points, peek = board.decode(q.looks, q.dots), board._peek

    def there(c, *a):
        assert c[:, :c.shape[1] // 2, 1].std() > 3  # 沒有計分板的畫面，連看都不要看
        return peek(c, *a)

    monkeypatch.setattr(board, "_peek", there)
    board.sharpen(out, q, points)
    assert [(p.row, p.won) for p in points[:len(truth)]] == [(z["row"], z["won"]) for z in truth]
    assert points[k].before < a + 0.3 and points[k].after > b - 0.3


def test_without_dots_the_server_is_only_a_guess(tmp_path):
    truth = make(tmp_path / "m.mp4", n=6, seed=5, dots=False)
    got = cut(str(tmp_path / "m.mp4"))
    assert any("圓點" in n for n in got["note"])
    assert all(r["auto"]["serve"]["c"] != "高" for r in got["rallies"]) and len(got["rallies"]) <= len(truth)


@pytest.mark.parametrize("seed, more", [(1, {"dots": "number", "grow": True}), (4, {"box": (230, 120, 20)})])
def test_other_scoreboards_read_the_same(tmp_path, seed, more):
    """發球記號寫成數字、分數印在鮮豔的底色上：一樣讀得到每一分誰發球、第幾位、誰得分。"""
    truth = make(tmp_path / "m.mp4", n=9, seed=seed, sound=False, **more)
    b = board.read(str(tmp_path / "m.mp4"))
    assert b.dots and not b.single
    got = [p for p in board.decode(b.looks, b.dots) if p.won >= 0]
    assert [(p.row, p.server, p.points, p.won) for p in got] == [(q["row"], q["server"], q["points"], q["won"]) for q in truth]
    assert all(p.sure == "高" for p in got)


@pytest.mark.parametrize("seed, dots", [(1, "one"), (7, "bar")])
def test_a_board_that_only_marks_the_team(tmp_path, seed, dots):
    """只標哪一隊發球：第一位發球員輸掉的那一分，計分板完全沒有變，靠規則和擊球聲補上，而且要說清楚。"""
    truth = make(tmp_path / "m.mp4", n=12, seed=seed, points=(4, 3), dots=dots)
    hidden = [q["server"] == 1 and q["won"] != q["row"] for q in truth]
    assert sum(hidden[:-1]) >= 1 and not hidden[-1]  # 真的有看不出來的分
    got = cut(str(tmp_path / "m.mp4"))
    assert any("第幾位發球員" in n for n in got["note"])
    rows = got["rallies"]
    assert [(r["auto"]["serve"]["v"], r["auto"]["winner"]["v"]) for r in rows] == [("AB"[q["row"]], "AB"[q["won"]]) for q in truth]
    for r, q, h in zip(rows, truth, hidden):
        assert r["play"][0] < q["hits"][0] and r["play"][1] > q["hits"][-1] and abs(r["auto"]["start"]["v"] - q["hits"][0]) < 1.6
        assert not h or r["auto"]["winner"]["c"] != "高"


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


def test_the_serving_dots_are_the_ones_that_take_turns():
    """隊名裡一直亮著的圓點不是發球的圓點；影片再短也一樣。"""
    dot = lambda x, y: board.Mark(int(x) - 6, int(y) - 6, int(x) + 6, int(y) + 6, np.ones((12, 12)))
    rows, logo = (62.0, 96.0), dot(206, 96)
    serve = lambda r, n: [dot((347, 412)[r] + 16 * j, rows[r]) for j in range(n)]
    turns = [(0, 2)] * 3 + [(1, 1)] * 4 + [(1, 2)] * 3
    got, lanes, _ = board._serving({k: [logo, *serve(r, n)] for k, (r, n) in enumerate(turns)}, rows, 21.0)
    assert [got[k] for k in range(len(turns))] == turns and [round(x) for x in lanes] == [347, 412]
    got, lanes, _ = board._serving({k: [logo, *serve(1, 1)] for k in range(9)}, rows, 21.0)
    assert got == {}  # 只有一隊發球的一小段：分不出哪一個才是，不猜
    got, lanes, _ = board._serving({k: [logo, *serve(0, 1 + (k > 4))] for k in range(9)}, rows, 21.0)
    assert [got[k] for k in range(9)] == [(0, 1 + (k > 4)) for k in range(9)]  # 中途換成第二位發球員：認得出來


def test_a_title_over_the_scoreboard_is_not_a_serving_dot():
    """計分板被別的字蓋住的那幾張（分數讀不到），字裡像圓點的東西不能決定發球記號在哪裡。"""
    dot = lambda x, y: board.Mark(int(x) - 6, int(y) - 6, int(x) + 6, int(y) + 6, np.ones((12, 12)))
    rows = (62.0, 96.0)
    frames = {k: [dot(347, rows[0]), dot(363, rows[0])] if 2 <= k < 27 else [dot(90, rows[1])] for k in range(30)}
    got, lanes, _ = board._serving(frames, rows, 21.0, clear=range(2, 27))
    assert all(r == 0 for r, _ in got.values())
    got, lanes = board._always(frames, rows, 21.0)
    assert set(got) == set(range(2, 27)) and set(got.values()) == {(0, 2)} and [round(x) for x in lanes[0]] == [347] and lanes[1] == []
    for k in range(30):  # 還有一個一直亮著的點：分不出哪一個才是，不猜
        frames[k].append(dot(206, rows[1]))
    assert board._always(frames, rows, 21.0)[0] == {}


def test_a_reset_and_a_rally_cannot_share_two_seconds():
    """計分板剛歸零的那一瞬間，不可能又打完一分。"""
    q = [board.Look(0.0, True, 1, 1)] + [board.Look(0.5 * k, True, 0, 2, (1, 0), 0.95) for k in range(1, 50)]
    got = board.decode(q)
    assert len(got) == 1 and (got[0].row, got[0].server, got[0].points, got[0].won) == (0, 2, (1, 0), -1)


def test_a_change_after_the_last_key_frame_still_counts(tmp_path, monkeypatch):
    """影片在最後一分的計分板剛變之後就結束：那幾秒沒有關鍵幀，也要看到。"""
    truth = make(tmp_path / "m.mp4", n=5, seed=9, gap=5, tail=1.2)
    assert truth[-1]["change"] % 5 + 1.2 < 5  # 最後一次變動之後真的沒有關鍵幀
    monkeypatch.setattr(sys.modules["pickleball_analyzer.cut"], "STEADY", 1.1)  # 順便看：計分板常常不在的話，不能拿它認重播，也要說清楚
    got = cut(str(tmp_path / "m.mp4"), face=str(tmp_path / "face.npz"))
    assert [(r["auto"]["serve"]["v"], r["auto"]["winner"]["v"]) for r in got["rallies"]] == [("AB"[q["row"]], "AB"[q["won"]]) for q in truth]
    assert len(got["note"]) == 1 and "重播" in got["note"][0] and not (tmp_path / "face.npz").exists()


@pytest.mark.parametrize("seed, more", [(4, {"rest": 25.0}), (7, {"rest": 25.0, "grow": True}), (3, {"grow": True, "replay": (2, 6)})])
def test_games_end_in_different_ways(tmp_path, seed, more):
    """一局打完：計分板停在最後的比分才歸零（不能多算一分）；每局往右多一欄（要跟著看新的那一欄）；插播重播。"""
    truth = make(tmp_path / "m.mp4", n=9, seed=seed, points=(9, 9), **more)
    assert sum(bool(q["final"]) for q in truth) == 1  # 真的有換局
    got = cut(str(tmp_path / "m.mp4"), face=str(tmp_path / "face.npz"))
    rows = got["rallies"]
    assert [(r["auto"]["serve"]["v"], r["auto"]["winner"]["v"]) for r in rows] == [("AB"[q["row"]], "AB"[q["won"]]) for q in truth] and got["note"] == []
    assert [bool(r["auto"]["new_game"]["v"]) for r in rows[1:]] == [a["game"] != b["game"] for a, b in zip(truth, truth[1:])]
    assert all(r["play"][0] < q["hits"][0] and r["play"][1] > q["hits"][-1] for r, q in zip(rows, truth))
    face = board.Face.load(str(tmp_path / "face.npz"))
    cap = cv2.VideoCapture(str(tmp_path / "m.mp4"))
    for k, q in enumerate(truth):
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (q["hits"][-1] + 4.0))
        assert face.there(cap.read()[1]) == (k not in more.get("replay", ()))


def test_the_end_of_a_match_is_not_another_rally():
    rng = np.random.default_rng(3)
    truth = rules(40, rng, points=(8, 8))
    end = next(k for k, q in enumerate(truth) if q["final"])
    q = looks(truth[: end + 1], rng)[:-3] + [board.Look(900.0 + 2 * k, True, None, None, truth[end]["final"][2], 0.95) for k in range(5)]
    got = board.decode(q)
    assert len(got) == end + 1 and got[-1].won == truth[end]["won"] and got[-1].sure == "高"


def test_the_last_point_of_a_match_belongs_to_the_server():
    """比賽一結束，計分板就收掉，看不到最後一分變了。發球隊差 1 分就贏、之後計分板又沒有再出現，就是發球隊得分；其他情形不能猜。"""
    last = lambda row, points, won=-1: board.Point(900.0, float("inf"), row, 2, points, won)  # noqa: E731
    assert closing(last(0, (10, 5)), 1100.0) and closing(last(1, (5, 10)), 1100.0) and closing(last(0, (12, 11)), 1100.0)
    assert not closing(last(0, (10, 5)), 920.0)  # 影片馬上就結束了：可能只是剪到這裡
    assert not closing(last(1, (10, 5)), 1100.0)  # 發球的不是領先的那一隊
    assert not closing(last(0, (10, 10)), 1100.0) and not closing(last(0, (9, 5)), 1100.0)  # 再得 1 分還贏不了
    assert not closing(last(0, (10, 5), won=1), 1100.0)


def test_nothing_to_read():
    assert board.decode([]) == [] and board.decode([board.Look(float(k)) for k in range(9)]) == []
