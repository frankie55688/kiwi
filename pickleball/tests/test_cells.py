"""細看一分：球的候選 → 球路 → 每一拍、總拍數、信心。球和人都是模擬的。"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pickleball_analyzer import cells, solve
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court
from pickleball_analyzer.decoder import DRAG_K, Event, Flight
from pickleball_analyzer.events import RallyTrack
from pickleball_analyzer.marks import EMPTY, UNSURE
from pickleball_analyzer.synthetic import SynthCamera, simulate_tracks

BACK = SynthCamera(position=(10, 57.5, 10.6), target=(10, 18, 0.0), focal=640.0, width=960, height=540)
LAG = 0.17


def watch(seed, start=0.0, shots=(5, 9), last=np.inf):
    """模擬的一分 → (解出來的 Scene, 每一段來回, 標準答案)。start：從第幾秒才開始看得到；last：影片到第幾秒就結束。"""
    d = simulate_tracks(seed, n_rallies=1, shots_range=shots, cams=[BACK], foot_noise=0.3)
    n, fps, hits = int(min(len(d["traj"]), last * d["fps"])), d["fps"], np.array([h["t"] for h in d["gt"]["hits"]])
    P = np.repeat(Camera(Court(BACK.corners()), (960, 540)).P[None], n, 0)
    ball, d["feet"] = np.where((np.arange(n) / fps < start)[:, None], np.nan, d["traj"][:n]), {k: v[:n] for k, v in d["feet"].items()}
    s = solve.Scene(100.0 + np.arange(n) / fps, fps, np.zeros(n, int), P, ball, d["feet"], {}, [])
    solve.decode(s, np.sort(np.r_[100.0 + hits + LAG, 100.4, 103.1]), LAG)
    return s, [cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies], d["gt"]


def row(serve, winner):
    return {"auto": {"serve": cells.cell(serve, "高"), "winner": cells.cell(winner, "高")}}


def sides(gt):
    return ["near" if h["pid"] < 3 else "far" for h in gt["hits"]]


@pytest.fixture(scope="module")
def seen():
    return {k: watch(k) for k in (1400, 1401, 1403, 1405)}


def test_a_whole_rally_fills_the_row(seen):
    good = 0
    for s, plays, gt in seen.values():
        who, team = sides(gt), {"near": "A", "far": "B"}
        won = gt["rallies"][0]["winner"]
        got, shots = cells.fill(row(team[who[0]], team[won]), plays, ("near", 9.0))
        if got["total"]["v"] != len(who):
            assert got["total"]["c"] != "高"  # 數錯的時候，不可以說很有把握
            continue
        good += 1
        assert [q["team"] for q in shots] == [team[w] for w in who] and [q["n"] for q in shots] == list(range(1, len(who) + 1))
        assert np.abs([q["t"] - 100 - h["t"] for q, h in zip(shots, gt["hits"])]).max() < 0.12
        assert abs(got["start"]["v"] - 100 - gt["hits"][0]["t"]) < 0.12 and got["end"]["v"] > shots[-1]["t"]
        assert all(("y" not in q) or (q["y"] > 0) == (q["side"] == "近端") for q in shots)
    assert good >= 3


def test_where_the_return_lands(seen):
    """非截擊區線到底線分三等份，離底線 1.52 公尺以內是「後」。落點由球路算出來，和模擬的標準答案比。"""
    checked = 0
    for s, plays, gt in seen.values():
        who, team = sides(gt), {"near": "A", "far": "B"}
        if len(who) < 3:
            continue
        a, b = gt["hits"][1]["t"], gt["hits"][2]["t"]
        y = next(q["xy"][1] for q in gt["bounces"] if a < q["t"] <= b)
        deep = min(y, 44 - y) * 0.3048
        got = cells.fill(row(team[who[0]], team[gt["rallies"][0]["winner"]]), plays, ("near", 9.0), s)[0]["second"]
        if abs(deep - 1.523) > 0.15:
            assert got["v"] == ("後" if deep < 1.523 else "中"), (deep, got)
            checked += 1
    assert checked >= 3


def test_a_count_the_scoreboard_contradicts_is_not_given(seen):
    """照球路看是另一隊得分：拍數一定少算或多算了，差幾拍不知道，就填「無法判斷」，把看到幾拍寫在原因裡。"""
    for s, plays, gt in seen.values():
        who, team = sides(gt), {"near": "A", "far": "B"}
        won = gt["rallies"][0]["winner"]
        p = cells.main_play(plays, who[0])
        if p.winner != won:
            continue
        got, _ = cells.fill(row(team[who[0]], "AB"[team[won] == "A"]), plays, ("near", 9.0))
        seen_ = cells.fill(row(team[who[0]], team[won]), plays, ("near", 9.0))[0]["total"]["v"]
        assert (got["total"]["v"], got["total"]["c"]) == (UNSURE, "低") and "計分板不一樣" in got["total"]["why"] and f"看到 {seen_} 拍" in got["total"]["why"]
        assert all(got[f]["v"] not in (EMPTY, "結束", "無") for f in ("third", "fourth", "fifth", "net") if f in got)  # 照總拍數推的也不能給


def filled(s, gt, plays=None):
    who, team = sides(gt), {"near": "A", "far": "B"}
    plays = plays or [cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies]
    return cells.fill(row(team[who[0]], team[gt["rallies"][0]["winner"]]), plays, ("near", 9.0), s)[0]


def bent(track, k, px):
    """第 k 段球路和畫面差很多（追到別的東西）。"""
    f = [replace(q, rmse_px=px, n_obs=9) if i == k else q for i, q in enumerate(track.flights)]
    n = sum(q.n_obs for q in f)
    return replace(track, flights=f, rmse_px=float(np.sqrt(sum(q.n_obs * q.rmse_px**2 for q in f) / n)))


def test_one_bad_flight_only_spoils_the_cells_that_need_it():
    s, plays, gt = watch(1403, shots=(9, 10))
    good, q = filled(s, gt, plays), s.rallies[0]
    assert all(good[f]["v"] != UNSURE for f in ("total", "second", "third", "fourth"))
    hits = [i for i, e in enumerate(q.events) if e.kind == "hit"]
    s.rallies = [bent(q, hits[6], 40.0)]  # 第七拍打出去的那一段
    got = filled(s, gt)
    assert all(got[f] == good[f] for f in ("second", "third", "fourth", "fifth", "net"))
    assert got["total"]["c"] == "低" and "對不起來" in got["total"]["why"]  # 中間有一段對不起來，總拍數就不能有把握
    s.rallies = [bent(q, hits[2], 40.0)]  # 第三拍
    got = filled(s, gt)
    assert got["third"]["v"] == got["fourth"]["v"] == UNSURE and got["second"] == good["second"]


def test_what_happens_after_the_ball_is_dead_does_not_matter():
    s, plays, gt = watch(1403, shots=(9, 10))
    good, q, p = filled(s, gt, plays), s.rallies[0], plays[0]
    t = max(q.events[-1].t, p.over - 100.0) + 0.05
    ev = [*q.events, Event("bounce", t + 0.4, np.array([10.0, 60.0, 0.0]))]
    s.rallies = [replace(q, events=ev, flights=[*q.flights, replace(q.flights[-1], t0=t, t1=t + 0.4)], end=t + 0.4)]
    s.rallies = [bent(s.rallies[0], len(q.flights), 150.0)]
    assert s.rallies[0].rmse_px > 3 * cells.OFF
    got = filled(s, gt)
    assert all(got[f] == good[f] for f in ("total", "second", "third", "fourth", "fifth", "net"))


def piece(s, track, a, b):
    """只留第 a 到第 b 個事件：中間看不到球，一分被拆成幾段的樣子。"""
    ev = track.events[a:b + 1]
    return cells.play(RallyTrack(ev[0].t, ev[-1].t, ev, track.flights[a:b], track.rmse_px), s.feet, s.fps, s.t, s.ball)


@pytest.mark.parametrize("seed, n", [(1504, 3), (1507, 3), (1500, 4)])
def test_a_return_is_not_taken_for_a_serve_out_of_the_box(seed, n):
    """沒拍到發球，接發球的人又站在底線後面：不要把接發球當成發球、說它沒有落在發球區。計分板說是另一邊發的。"""
    s, plays, gt = watch(seed, shots=(3, 5))
    whole = plays[0].raw
    hit = [i for i, e in enumerate(whole.events) if e.kind == "hit"]
    q = piece(s, whole, hit[1], len(whole.events) - 1).raw
    p = cells.play(replace(q, events=[replace(q.events[0], role="serve"), *q.events[1:]]), s.feet, s.fps, s.t, s.ball)
    assert p.served and p.reason == "serve_fault"  # 只看這一段的話，真的會看錯
    got, shots = cells.fill(row(*({"near": "A", "far": "B"}[x] for x in (sides(gt)[0], gt["rallies"][0]["winner"]))), [p], ("near", 9.0), s)
    assert got["total"]["v"] == n and [q["n"] for q in shots] == list(range(1, n + 1)) and shots[0]["c"] == "低"
    assert "沒看到發球" in got["total"]["why"] and "計分板不一樣" not in got["total"]["why"]


def test_a_rally_in_two_pieces_is_not_taken_for_a_short_one():
    """計分板兩次變動之間只會有一分：打了三拍、看不到球、後面又在打，總拍數就是不知道，不可以把前面三拍當成整分。"""
    s, plays, gt = watch(1403, shots=(9, 10))
    who, team, whole = sides(gt), {"near": "A", "far": "B"}, plays[0].raw
    hit = [i for i, e in enumerate(whole.events) if e.kind == "hit"]
    r, good = row(team[who[0]], team[gt["rallies"][0]["winner"]]), filled(s, gt, plays)
    got, shots = cells.fill(r, [piece(s, whole, 0, hit[3] - 1), piece(s, whole, hit[5], len(whole.events) - 1)], ("near", 9.0), s)
    assert got["total"]["v"] == got["fourth"]["v"] == got["fifth"]["v"] == got["net"]["v"] == UNSURE and "看不到球" in got["total"]["why"]
    assert got["second"] == good["second"] and got["third"]["v"] == good["third"]["v"] and len(shots) == 3  # 看得到的那幾拍照樣填
    assert abs(got["end"]["v"] - good["end"]["v"]) < 0.05 and got["end"]["c"] == "低"  # 播放的時候，後半段也要播
    got, shots = cells.fill(r, [piece(s, whole, 0, hit[2] - 1), piece(s, whole, hit[4], len(whole.events) - 1)], ("near", 9.0), s)
    assert got["third"]["v"] == got["total"]["v"] == UNSURE and got["second"]["v"] == good["second"]["v"] and len(shots) == 2  # 不是「沒有第三拍」
    got, shots = cells.fill(r, [piece(s, whole, hit[1], hit[3] - 1), piece(s, whole, hit[5], len(whole.events) - 1)], ("near", 9.0), s)
    assert got["total"]["v"] == UNSURE and [q["n"] for q in shots] == [1, 2, 3] and shots[0]["c"] == "低"  # 前面那一段從接發球開始：後半段的第一拍不是發球


def test_a_ball_still_flying_after_the_end_is_a_doubt():
    """照球路看已經結束了，畫面上球卻還在飛：後面多半還有好幾拍，總拍數不可以說很有把握。"""
    s, plays, gt = watch(1403, shots=(9, 10))
    whole = plays[0].raw
    hit = [i for i, e in enumerate(whole.events) if e.kind == "hit"]
    assert cells.adrift(plays, plays[0].shots[0]["at"], plays[0].over, s)[1] < 0.5 and "球在飛" not in filled(s, gt, plays)["total"].get("why", "")
    cut = piece(s, whole, 0, hit[5])
    assert cells.adrift([cut], cut.shots[0]["at"], cut.over, s)[1] > cells.LATE
    got = filled(s, gt, [cut])["total"]
    assert got["c"] == "低" and "球在飛" in got["why"]
    cut = piece(s, whole, hit[4], len(whole.events) - 1)
    assert cells.adrift([cut], cut.shots[0]["at"], cut.over, s)[0] > cells.EARLY and "第一拍之前還有" in filled(s, gt, [cut])["total"]["why"]


def test_a_rally_said_to_end_early_is_checked_for_what_follows():
    """說沒幾拍就結束：之後還有球在飛、或還有好幾聲像擊球，可能只是跟丟了球，不可以說很有把握。拍數不變。"""
    def early(n, dead, late=0.0, clicks=()):
        p = cells.Play([{"at": 1.0 + k, "t": 1.0 + k, "side": "near" if k % 2 == 0 else "far", "contact": [10.0, 40.0, 2.0]} for k in range(n)], True, 1.0, n + dead, "near", "out")
        return cells.hasty(p, n, late, SimpleNamespace(clicks=np.array(clicks) if len(clicks) else None))

    more = [3.6, 4.3, 5.1]  # 第三拍在第 3 秒
    assert early(3, 0.5) == early(3, 1.0) == early(3, 1.0, 0.2, more[:2]) == ""
    assert early(3, 0.5, clicks=more) == ""  # 很快就死球，看得很清楚：後面的聲音是別的（撿球、隔壁場）
    assert "在飛" in early(3, 0.5, 0.5) and "聲音" in early(3, 1.0, clicks=more)
    assert early(7, 1.0, 0.9, [7.6, 8.3, 9.1]) == ""  # 已經打了好幾拍：本來就會結束
    assert "發球失誤" in early(1, 0.5)

    s, plays, gt = watch(1410, shots=(4, 5))
    s.clicks = np.array([q["at"] for q in plays[0].shots])
    before, last = filled(s, gt, plays)["total"], plays[0].shots[-1]["at"]
    assert before["v"] == len(gt["hits"]) == 4 and before["c"] == "高"
    plays[0].over = max(plays[0].over, last + 1.0)
    s.clicks = np.r_[s.clicks, last + 0.5, last + 1.2, last + 2.0]
    got = filled(s, gt, plays)["total"]
    assert got["v"] == before["v"] and got["c"] == "中" and "後面沒看到球" in got["why"]


def test_two_quick_silent_shots_are_a_doubt(monkeypatch):
    """兩拍隔不到 0.36 秒、又都聽不到聲音：多半是跟到別的東西多算的。沒有錄音、或聽得到其中一拍，就不多說。"""
    s, plays, gt = watch(1403, shots=(9, 10))
    p, before = plays[0], filled(s, gt, plays)["total"]
    at = np.array([q["at"] for q in p.shots])
    s.clicks = at + 0.02
    assert not cells.unheard(p, s) and filled(s, gt, plays)["total"] == before
    s.clicks = np.delete(at, [4, 5])
    assert not cells.unheard(p, s)  # 隔得夠久：只是沒錄到
    monkeypatch.setattr(cells, "CLOSE", 9.0)
    assert cells.unheard(p, s) == [4]
    got = filled(s, gt, plays)["total"]
    assert got["v"] == before["v"] and got["c"] != "高" and "第 5 和 6 拍" in got["why"] and "聽不到聲音" in got["why"]
    s.clicks = None
    assert not cells.unheard(p, s) and filled(s, gt, plays)["total"] == before


def test_a_last_touch_at_the_net_is_a_doubt():
    """最後一「拍」貼著網子：多半是球碰到網子彈開，不是有人打。"""
    s, plays, gt = watch(1403, shots=(9, 10))
    whole = plays[0].raw
    k = max(i for i, e in enumerate(whole.events) if e.kind == "hit")
    assert abs(whole.events[k].pos[1] - 22) > cells.AT_NET and "貼著網子" not in filled(s, gt, plays)["total"].get("why", "")
    side = np.sign(whole.events[k].pos[1] - 22)
    ev = [replace(e, pos=np.array([e.pos[0], 22 + 2.0 * side, 1.5])) if i == k else e for i, e in enumerate(whole.events)]
    got = filled(s, gt, [cells.play(replace(whole, events=ev), s.feet, s.fps, s.t, s.ball)])["total"]
    assert got["c"] != "高" and "貼著網子" in got["why"]


def test_a_torn_rally_is_solved_again_as_one(monkeypatch):
    """中間有幾個點認錯，被當成「死球之後馬上又有人打」：要用「一分裡不會再開始一次」重解。撿球、隨手打回去的一拍不算。"""
    track = lambda *t: RallyTrack(t[0], t[-1], [Event("hit", x, np.zeros(3)) for x in t], [], 1.0)  # noqa: E731
    assert solve.torn([track(1, 2, 3), track(4, 5)]) and not solve.torn([track(1, 2, 3), track(4)]) and not solve.torn([track(1), track(2, 3, 4)]) and not solve.torn([track(1, 2), track(6, 7)])
    dead, tap = lambda t: replace(Event("bounce", t, np.zeros(3)), dead=True), lambda t: Event("tap", t, np.zeros(3))  # noqa: E731
    over = track(1, 2, 3)
    over.events += [dead(3.4), tap(3.6), tap(3.8)]
    late = track(1, 2, 3)
    late.events += [dead(3.4), dead(3.9), tap(4.5)]
    assert solve.torn([over]) and not solve.torn([late])  # 真的死球之後，沒有人 0.2 秒就再打一下
    s = watch(1400)[0]
    asked, torn, one = [], [track(1, 2, 3), track(4, 5)], [track(1, 2, 3, 4, 5)]
    monkeypatch.setattr(solve, "reconstruct", lambda P, ball, fps, feet, cfg, **k: asked.append(cfg) or (torn if cfg is solve.LIVE else one))
    assert solve.decode(s) == one and asked == [solve.LIVE, solve.WHOLE]
    one = [track(1, 2, 3, 4)]  # 只多一拍：可能是死球之後順手碰的，不改
    assert solve.decode(s) == torn
    torn, asked = [track(1, 2, 3, 4, 5)], []
    assert solve.decode(s) == torn and asked == [solve.LIVE]


def test_positions_are_not_trusted_when_only_some_court_lines_fit():
    s, plays, gt = watch(1403, shots=(9, 10))
    good = filled(s, gt, plays)
    s.fit = np.full(len(s.t), 0.8)
    assert filled(s, gt, plays) == good
    s.fit = np.full(len(s.t), 0.3)
    got = filled(s, gt, plays)
    assert got["second"]["v"] == got["net"]["v"] == UNSURE and "場地線" in got["second"]["why"] and "場地線" in got["net"]["why"]
    assert got["third"]["v"] == good["third"]["v"] and got["third"]["c"] == "低" and got["total"]["c"] != "高"
    for p in plays:
        for k, q in enumerate(p.shots):
            q["foot"] = (5.0, 10.0 + k)
    who, team = sides(gt), {"near": "A", "far": "B"}
    read = lambda: cells.fill(row(team[who[0]], team[gt["rallies"][0]["winner"]]), plays, ("near", 9.0), s)[1]  # noqa: E731
    assert not any("x" in q for q in read()) and all("場地線" in q["why"] and q["c"] == "中" for q in read())  # 每一拍的擊球位置也不能填
    s.fit = None
    assert all("x" in q and q["c"] == "高" for q in read())


@pytest.mark.parametrize("seed", [1400, 1403])
def test_an_unseen_serve_is_counted_from_the_side(seed):
    """剛好切鏡頭，沒看到發球：第一個看得到的是接發球方打的，所以漏了一拍。"""
    _, _, gt = watch(seed)
    who, team = sides(gt), {"near": "A", "far": "B"}
    s, plays, gt = watch(seed, start=gt["hits"][0]["t"] + 0.7)
    got, shots = cells.fill(row(team[who[0]], team[gt["rallies"][0]["winner"]]), plays, ("near", 9.0))
    assert got["total"]["v"] == len(who) and got["total"]["c"] == "中" and "沒看到發球" in got["total"]["why"]
    assert shots[0]["c"] == "低" and shots[0]["team"] == team[who[0]] and shots[1]["n"] == 2 and got["start"]["c"] == "中"


def test_a_clip_that_ends_in_the_middle_of_a_rally():
    """影片在打到一半的時候結束：不知道總共幾拍、有沒有到網前，但看得到的那幾拍照樣填。"""
    _, _, gt = watch(1403, shots=(9, 10))
    who, team = sides(gt), {"near": "A", "far": "B"}
    s, plays, gt = watch(1403, shots=(9, 10), last=gt["hits"][5]["t"] + 0.4)
    r = {"auto": {"serve": cells.cell(team[who[0]], "高"), "winner": cells.cell(UNSURE, "低")}, "edge": [False, True]}
    got, shots = cells.fill(r, plays, ("near", 9.0), s)
    assert got["total"]["v"] == UNSURE and "打完之前就結束了" in got["total"]["why"] and "6 拍" in got["total"]["why"], got["total"]
    assert got["net"]["v"] not in ("沒到", "無") and got["third"]["v"] != EMPTY and len(shots) == 6 and got["end"]["c"] == "低"
    got = cells.fill({**r, "edge": [False, False]}, plays, ("near", 9.0), s)[0]["total"]  # 不是影片的結尾：照看到的算，但是沒有計分板可以核對，不能說很有把握
    assert got["v"] == 6 and got["c"] != "高" and "計分板" in got["why"]
    for p in plays:
        p.over = s.t[-1] - 2.3
    got = cells.fill(r, plays, ("near", 9.0), s)[0]  # 影片結束之前就跟丟了，計分板也還沒變：可能還在打
    assert got["total"]["v"] == UNSURE and "打完了沒有" in got["total"]["why"] and "6 拍" in got["total"]["why"] and got["net"]["v"] != "沒到"
    assert cells.fill({**r, "auto": {**r["auto"], "winner": cells.cell("A", "高")}}, plays, ("near", 9.0), s)[0]["total"]["v"] == 6  # 計分板變了，就是打完了


def test_a_clip_that_starts_in_the_middle_of_a_rally():
    _, _, gt = watch(1403, shots=(9, 10))
    who, team = sides(gt), {"near": "A", "far": "B"}
    s, _, gt = watch(1403, start=gt["hits"][3]["t"] + 0.2, shots=(9, 10))
    s = replace(s, t=np.maximum(s.t - 100.0 - gt["hits"][3]["t"], 0.0))  # 影片從第 4 拍打完才開始
    plays = [cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies]
    r = {**row(team[who[0]], team[gt["rallies"][0]["winner"]]), "edge": [True, False]}
    got, shots = cells.fill(r, plays, ("near", 9.0), s)
    assert all(got[f]["v"] == UNSURE and "一開始就已經在打了" in got[f]["why"] for f in ("total", "second", "third", "fourth", "fifth", "net"))
    assert all(q["c"] == "低" for q in shots)
    assert got["start"]["v"] == 0.0 and got["start"]["c"] == "低" and all(q["t"] >= 0 for q in shots)  # 不能寫影片開始之前的時間


def test_nothing_to_see():
    got, shots = cells.fill(row("A", "B"), [], ("near", 9.0))
    assert shots == [] and all(got[f]["v"] == UNSURE and got[f]["why"] for f in cells.SHOTS)  # 每一格都寫原因，不會空著


def test_short_rallies_decide_the_later_cells():
    ev = [("serve", 1.0, "near"), ("return", 2.0, "far")]
    p = cells.Play([{"at": t, "t": t, "side": s, "foot": [10.0, 46.0 if s == "near" else -2.0], "contact": [10.0, 45.0 if s == "near" else -1.0, 2.0]} for _, t, s in ev], True, 1.0, 3.0, "near", "out", raw=RallyTrack(1.0, 3.0))
    got, _ = cells.fill(row("A", "A"), [p], ("near", 9.0))
    assert {f: got[f]["v"] for f in ("total", "third", "fourth", "fifth", "net")} == {"total": 2, "third": EMPTY, "fourth": "結束", "fifth": "無", "net": "無"}


def test_which_end_the_team_is_on():
    """整場一起看：中間有一分看錯邊、有兩分沒看到，不影響；換局才換場。"""
    rows = [{"serve": s, "side": e, "new_game": g} for s, e, g in
            [("A", "far", False), ("B", "near", False), ("B", None, False), ("A", "near", False), ("A", "far", False), ("B", "near", False),
             ("A", "near", True), ("B", "far", False), ("B", None, False), ("A", "near", False)]]
    got = cells.ends(rows)
    assert [g[0] for g in got] == ["far"] * 6 + ["near"] * 4 and min(g[1] for g in got) > 1.0
    assert cells.ends([]) == [] and cells.ends([{"serve": None, "side": None}]) == [(None, 0.0)]


# ---------------------------------------------------------------- 第二拍落點、球種
def shot(back, mph, up, z=2.0, stop=None):
    """從離網 back 呎的地方打一球 → (擊球事件, 飛行)。up：仰角；stop：飛到離網幾呎就停（0 = 掛網），沒有就飛到落地。"""
    v = mph / 0.6818 * np.array([0.0, -np.cos(np.radians(up)), np.sin(np.radians(up))])
    f = Flight(1.0, 1.0, np.array([10.0, 22.0 + back, z]), v, DRAG_K * np.linalg.norm(v), np.array([0.0, 0.0, -32.17]), n_obs=20)
    t = np.linspace(1.0, 5.0, 4000)
    x = f.pos(t)
    f.t1 = float(t[np.argmax((x[:, 2] <= 0) if stop is None else (x[:, 1] <= 22.0 + stop))])
    return Event("hit", 1.0, f.p0, v_out=v, side="near", player=1), f


@pytest.mark.parametrize("back, mph, up, want", [
    (22, 52, 10, "抽球"), (22, 25, 27, "吊球"), (22, 40, 52, "其他"),  # 從底線：抽、吊、挑高
    (5, 28, 12, "抽球"), (9, 15, 30, "吊球"),  # 在網前，28 mph 就是攻擊；15 mph 是軟球
    (22, 42, 15, "抽球"), (22, 37, 15, UNSURE), (22, 31, 34, UNSURE),  # 不快不慢、又高又深但不到挑高球：不硬猜
])
def test_the_kind_of_a_shot_comes_from_its_path(back, mph, up, want):
    e, f = shot(back, mph, up)
    p, s = court([(6.0, 6.0)] * 3)
    p.raw = RallyTrack(1.0, f.t1, [e, Event("bounce", f.t1, f.pos(f.t1), side="far")], [f], 0.5)
    got = cells.stroke(p, 0, s, False)
    assert got["v"] == want and (got["c"] == "高" or got["why"]), (got, cells.flatness(e, f))
    if want == UNSURE:
        assert ("挑高球" if up > 30 else "抽球") in got["why"] and "吊球" in got["why"] and not any(c.isdigit() for c in got["why"])  # 說得出在哪兩種中間；不寫球速


def test_a_hit_right_after_the_end_means_it_went_on():
    """看起來結束了，對方卻馬上又打一拍，球也看得很清楚：擦網過去了，其實還在打。這個拍數不可能對，就不要填。"""
    s, plays, gt = watch(1410, shots=(4, 5))
    p, before = plays[0], filled(s, gt, plays)["total"]
    assert before["c"] == "高" and p.winner

    def extra(gap, side=None, seen=20):
        t = p.over + gap
        hit = {**p.shots[-1], "side": side or cells.other_side(p.shots[-1]["side"]), "at": t, "t": t}
        return cells.Play([hit], True, t, t + 1, raw=RallyTrack(t, t + 1, [], [SimpleNamespace(t0=t, t1=t + 1, n_obs=seen)], 0.5))

    got = filled(s, gt, [p, extra(0.5)])
    assert got["total"]["v"] == UNSURE and got["total"]["c"] == "低" and "又打了一拍" in got["total"]["why"] and f"看到 {before['v']} 拍" in got["total"]["why"]
    assert got["second"] == filled(s, gt, plays)["second"] and got["third"] == filled(s, gt, plays)["third"]  # 前面幾拍都看到了，照填
    assert got["end"]["c"] == "低"
    for q in (extra(4.0), extra(0.5, p.shots[-1]["side"]), extra(0.5, seen=3)):  # 隔很久、同一隊撿球、只閃過幾張：不算
        assert filled(s, gt, [p, q])["total"]["c"] == "高"


def test_a_ball_on_the_tape_with_nobody_near_is_not_a_shot():
    """最後一拍就在網子上，那一隊的人都搆不到：是球碰到網子。有人在旁邊、或有人沒看到，就不能這樣說。"""
    def tape(y=22.2, feet=((8.0, 11.0), (14.0, 10.0))):
        p = cells.Play([{"t": 1.0, "side": "near"}, {"t": 2.0, "side": "far", "contact": [10.0, y, 2.7]}])
        return cells.taped(p, SimpleNamespace(fps=30, t=np.arange(90) / 30, feet={3 + k: np.tile(q, (90, 1)) for k, q in enumerate(feet)}))

    assert tape() and not tape(y=18.5) and not tape(feet=((8.0, 11.0), (11.0, 17.0)))
    assert not tape(feet=((8.0, 11.0), (np.nan, np.nan))) and not tape(feet=((8.0, 11.0),))


def test_a_shot_answered_at_once_was_hit_hard():
    """看不出球路，但對方很快就打回來：吊球飛不了那麼快。隔得久的不猜，可能是抽球落地之後才打。"""
    def third(gap, blind=(), far=(10.0, 14.0)):
        p, s = court([(6.0, 6.0)] * 3)
        p.shots = [{"t": 5.0, "at": 5.0, "side": "near", "foot": [10.0, 42.0]}, {"t": 5.0 + gap, "at": 5.0 + gap, "side": "far", "foot": far}]
        p.blind, p.raw = list(blind), RallyTrack(5.0, 6.0, [Event("hit", 5.0, np.array([10.0, 41.0, 2.0]), side="near", player=1)], [], 0.5)
        return cells.stroke(p, 0, s, False)

    assert (third(0.45)["v"], third(0.45)["c"]) == ("抽球", "中") and third(0.45, [1])["c"] == "低"
    assert third(1.0)["v"] == third(0.45, far=None)["v"] == UNSURE


def test_a_netted_shot_is_judged_by_its_path_too():
    for mph, up, want in ((52, 4, "抽球"), (24, 20, "吊球")):
        e, f = shot(22, mph, up, stop=0.0)
        assert 0 < f.pos(f.t1)[2] < 3.2 and (cells.flatness(e, f)[0] > 0) == (want == "抽球")


def test_a_dink_at_the_net_on_the_fifth_shot_is_other():
    e, f = shot(9, 15, 30)
    for where, want in ((2.4, "其他"), (5.0, "吊球")):
        p, s = court([(where, 2.0)] * 3)
        p.shots = [{**q, "player": 1} for q in p.shots if q["t"] == 5.0]
        e.t, f.t0, f.t1 = 5.0, 5.0, 5.0 + f.t1 - f.t0
        p.raw = RallyTrack(5.0, f.t1, [e, Event("bounce", f.t1, f.pos(f.t1), side="far")], [f], 0.5)
        assert cells.stroke(p, 0, s, True)["v"] == want and cells.stroke(p, 0, s, False)["v"] == "吊球"


@pytest.mark.parametrize("deep, sd, want", [(1.0, 0.2, ("後", "高")), (2.5, 0.2, ("中", "高")), (1.50, 0.2, (UNSURE, "低")), (1.35, 0.8, ("後", "低")), (4.4, 0.3, ("中", "高"))])
def test_the_return_near_the_dividing_line(deep, sd, want):
    p, s = court([(6.0, 6.0)] * 3)
    s.ball[:] = 100.0
    land = Event("bounce", 2.6, np.array([10.0, 44 - deep / 0.3048, 0.0]), side="near", pos_sd=np.array([sd, sd, 0.0]))
    p.raw = RallyTrack(1.0, 9.0, [land], [], 0.5)
    got = cells.landed(p, 0, 9, False, s)
    assert (got["v"], got["c"]) == want and (got["c"] == "高" or got["why"])
    assert cells.landed(p, 2, 9, False, s)["v"] == UNSURE  # 沒拍到接發球
    assert cells.landed(p, 0, 1, False, s)["v"] == cells.landed(p, 0, 2, True, s)["v"] == "無"  # 發球失誤、接發球失誤


# ---------------------------------------------------------------- 第四拍
def volley(z, came, went, bounce=None, seen=True, wrong=0.0, y=30.0):
    """近端的人站在 (10, y)，在腳前面 2.3 呎、離地 z 呎的地方碰到球；came、went：進來和出去多快（ft/s）；bounce：幾秒前落地；wrong：球路算出來的位置沿著視線差幾呎。"""
    p, s = court([(6.0, 6.0)] * 3)
    s.feet[1][:], s.ball[:] = (10.0, y), 100.0
    see = lambda X: (lambda q: [*(q[:2] / q[2]), 1.0])(s.P[0] @ np.r_[X, 1.0])
    body = np.zeros((17, 3))
    for k, h in {5: 4.7, 6: 4.7, 11: 3.0, 12: 3.0}.items():  # 肩膀、髖關節多高 → 腰是 3.43 呎
        body[k] = see([10.0 + (0.6 if k % 2 else -0.6), y, h])
    s.tracks = {1: {i: (10.0, y, None, body) for i in range(0, 360, 3)}}
    s.joints = {1: {i: body for i in range(0, 360, 3)}} if seen else {}
    pos = np.array([11.5, y - 2.3, z])
    ray = pos - np.array(BACK.position)
    e = Event("hit", 4.0, pos + wrong * ray / np.linalg.norm(ray), np.array([0.0, came, 0.0]), np.array([0.0, -went, 0.0]), 1, "near", pos_sd=np.array([0.2, 1.1, 0.25]), speed_sd=1.5)
    p.shots = [{**q, "player": 1} for q in p.shots]
    land = [] if bounce is None else [Event("bounce", 4.0 - bounce, np.array([11.0, y - 4, 0.0]), side="near")]
    p.raw = RallyTrack(1.0, 10.0, [*land, e], [], 0.5)
    return p, s


@pytest.mark.parametrize("kw, want", [
    ({"z": 4.6, "came": 50, "went": 45}, ("高", "高")), ({"z": 2.2, "came": 28, "went": 38}, ("低", "高")),
    ({"z": 4.6, "came": 50, "went": 45, "wrong": 1.5}, ("高", "高")), ({"z": 2.2, "came": 28, "went": 38, "wrong": -1.5}, ("低", "高")),  # 前後的距離算錯一點沒關係
    ({"z": 4.6, "came": 50, "went": 18}, ("高擋", "中")), ({"z": 2.2, "came": 50, "went": 18}, ("低擋", "中")),  # 只彈回來三成多：球拍沒有動
    ({"z": 3.45, "came": 50, "went": 45}, (UNSURE, "低")),  # 剛好和腰一樣高
    ({"z": 2.2, "came": 26, "went": 21}, (UNSURE, "低")),  # 球拍輕輕送一下：是擋還是揮？
    ({"z": 2.2, "came": 28, "went": 38, "bounce": 0.3}, ("落地", "高")), ({"z": 0.4, "came": 28, "went": 38, "bounce": 0.05}, ("落地", "中")),
    ({"z": 2.2, "came": 28, "went": 38, "seen": False}, (UNSURE, "低")),
])
def test_how_the_fourth_shot_meets_the_ball(kw, want):
    p, s = volley(**kw)
    got = cells.contact(p, 3, s)
    assert (got["v"], got["c"]) == want and (got["c"] == "高" or got["why"]), got
    assert not any(c.isdigit() for c in got.get("why", ""))  # 跟同一個人的腰比，不換算成公分


def test_the_waist_is_measured_on_the_same_person():
    p, s = volley(3.0, 30, 30)
    assert cells.tall(s, 1, 4.0)[0] == pytest.approx(3.0 + 0.25 * 1.7, abs=0.02)
    assert cells.tall(s, 2, 4.0) is None
    e = p.raw.events[0]
    assert cells.push(e)[0] == pytest.approx((30 - cells.KEEP * 30) / (1 + cells.KEEP))


# ---------------------------------------------------------------- 到網前
def court(where, unseen=()):
    """發球方（近端 1、2）在第 5、7、9 拍的時候離網幾公尺；unseen：第幾拍附近看不到 2 號。→ (Play, Scene)"""
    fps, n = 30.0, 360
    P = np.repeat(Camera(Court(BACK.corners()), (960, 540)).P[None], n, 0)
    at = {k + 1: 1.0 + k for k in range(9)}
    feet = {1: np.full((n, 2), 5.0), 2: np.full((n, 2), 15.0), 3: np.full((n, 2), [5.0, 13.0]), 4: np.full((n, 2), [15.0, 13.0])}
    for z in (1, 2):
        feet[z][:, 1] = 22 + np.interp(np.arange(n) / fps, [at[k] for k in (1, 3, 5, 7, 9)], [7.2, 6.7, *(w[z - 1] for w in where)]) / 0.3048
    gone = np.zeros(n, bool)
    for k in unseen:
        gone |= np.abs(np.arange(n) / fps - at[k]) < 0.5
    tracks = {z: {i: 0 for i in range(0, n, 3) if z != 2 or not gone[i]} for z in feet}
    s = solve.Scene(np.arange(n) / fps, fps, np.zeros(n, int), P, np.zeros((n, 2)), feet, tracks, [])
    shots = [{"t": at[k], "at": at[k], "side": "near" if k % 2 else "far", "contact": [10.0, 30.0 if k % 2 else 14.0, 2.0]} for k in at]
    return cells.Play(shots, True, 1.0, 10.0, "near", "winner", raw=RallyTrack(1.0, 10.0, [Event("hit", 1.0, np.array([5.0, 46.0, 2.0]))], [], 0.5)), s


@pytest.mark.parametrize("where, unseen, want", [
    ([(2.0, 2.4), (2.0, 2.0), (2.0, 2.0)], (), (5, "高")),
    ([(2.0, 5.5), (2.9, 1.8), (2.0, 2.0)], (), (7, "高")),  # 第五拍只有一個人到，不算
    ([(6.0, 6.0), (5.0, 2.0), (2.0, 2.2)], (), (9, "高")),
    ([(6.0, 6.0), (5.0, 2.0), (2.0, 4.5)], (), ("沒到", "高")),
    ([(2.0, 3.13), (6.0, 6.0), (6.0, 6.0)], (), (UNSURE, "低")),  # 剛好在界線上
    ([(6.0, 6.0), (2.0, 2.0), (2.0, 2.0)], (7,), (UNSURE, "低")),  # 該看的那一拍看不到人
    ([(2.0, 2.0), (6.0, 2.0), (2.0, 2.0)], (7,), (5, "高")),  # 早就到了，後面看不到沒關係
    ([(6.0, 2.0), (2.0, 2.0), (2.0, 2.0)], (5,), (7, "高")),  # 看得到的那一位還很遠，就一定還沒到
])
def test_when_both_servers_are_at_the_net(where, unseen, want):
    """非截擊區線離網 2.13 公尺，後面 1 公尺內（3.13 公尺以內）才算；兩個人都要到。"""
    got = cells.arrive(*(lambda p, s: (p, 0, "near", s))(*court(where, unseen)))
    assert (got["v"], got["c"]) == want and (got["c"] == "高" or got["why"])


def test_a_moment_without_a_court_is_unknown_not_a_crash():
    """碰球的那一刻剛好找不到球場（切鏡頭、被擋住）：不知道人站在哪裡，那一格填「無法判斷」，不能讓程式停下來。"""
    p, s = court([(2.0, 2.4), (2.0, 2.0), (2.0, 2.0)])
    assert cells.arrive(p, 0, "near", s)["v"] == 5
    s.P[int(5.0 * 30) - 3:int(5.0 * 30) + 4] = np.nan
    d, sd, gap = cells.stand(s, 1, 5.0)
    assert d == pytest.approx(2.0 / 0.3048, abs=0.1) and sd > 5 and gap > cells.LOOK_S
    assert cells.arrive(p, 0, "near", s)["v"] == UNSURE
    s.feet[1][:] = np.nan
    assert np.isnan(cells.stand(s, 1, 9.0)[0]) and cells.arrive(p, 0, "near", s)["v"] == UNSURE and not cells._as_return(p, s) and not cells._as_third(p, s)


def test_a_missed_shot_makes_the_number_less_sure():
    p, s = court([(2.0, 2.0)] * 3)
    r = {"auto": {"serve": cells.cell("A", "高"), "winner": cells.cell("A", "高")}}
    assert cells.fill(r, [p], ("near", 9.0), s)[0]["net"] == {"v": 5, "c": "高"}
    p.blind = [3]
    got = cells.fill(r, [p], ("near", 9.0), s)[0]
    assert got["net"]["c"] == "中" and got["total"]["c"] == "中"


def test_without_a_scoreboard_the_server_is_whoever_serves():
    p, s = court([(6.0, 6.0), (2.0, 2.0), (2.0, 2.0)])
    got, shots = cells.fill({"auto": {}}, [p], (None, 0.0), s)
    assert got["net"] == {"v": 7, "c": "高"} and [q.get("team") for q in shots] == [None] * 9 and shots[0]["side"] == "近端"
    p.served, p.shots = False, p.shots[1:]  # 沒看到發球：看到的第一拍是接發球，發球的是對面
    got = cells.fill({"auto": {}}, [p], (None, 0.0), s)[0]
    assert got["net"]["v"] == 7 and got["net"]["c"] == "中" and got["total"]["v"] == 9 and got["total"]["c"] != "高"


def test_a_ball_hidden_before_the_fourth_shot():
    r = {"auto": {"serve": cells.cell("A", "高"), "winner": cells.cell("A", "高")}}
    p, s = volley(2.2, 28, 38)
    assert cells.fill(r, [p], ("near", 9.0), s)[0]["fourth"] == {"v": "低", "c": "高"}
    p.blind = [1]
    got = cells.fill(r, [p], ("near", 9.0), s)[0]["fourth"]
    assert got["v"] == "低" and got["c"] == "中" and "第幾拍" in got["why"]
    p.blind = [6]  # 第七拍前面才看不到，和第四拍沒關係
    assert cells.fill(r, [p], ("near", 9.0), s)[0]["fourth"]["c"] == "高"


# ---------------------------------------------------------------- 球的候選
def test_shoes_and_impossible_jumps_are_not_the_ball():
    r, P = np.random.default_rng(0), np.repeat(Camera(Court(BACK.corners()), (960, 540)).P[None], 90, 0)
    t = np.arange(90) / 30
    true = np.column_stack([400 + 60 * t, 150 - 80 * t + 40 * t * t])
    cands = []
    for i in range(90):
        q = [[700, 300, 0.7]]  # 一直停在那裡的鞋子
        if not 40 <= i < 46:  # 球被擋住幾格
            q.append([*(true[i] + r.normal(0, 0.4, 2)), 0.6])
        else:
            q.append([330 - 4 * (i - 40), 95.0, 0.9])  # 這時候旁邊剛好有東西在動
        cands.append(np.array(q))
    got = solve.ball_track(cands, 30.0, P)
    ok = np.isfinite(got[:, 0])
    assert ok[:40].mean() > 0.95 and ok[46:].mean() > 0.95 and not ok[40:46].any()
    assert np.abs(got[ok] - true[ok]).max() < 3


@pytest.mark.parametrize("what", ["jump", "still", "drop", "hit", "top"])
def test_only_things_that_cannot_be_a_ball_are_dropped(what):
    """跳到旁邊的東西上又跳回來，不是球；突然轉向、變快（擊球）、在最高點停一下，都是球。"""
    r, n = np.random.default_rng(2), 60
    P, t = np.repeat(Camera(Court(BACK.corners()), (960, 540)).P[None], n, 0), np.arange(n) / 30.0
    true = np.column_stack([300 + 240 * t, 300 - 120 * t + 60 * t * t])
    fake, hidden = {}, []
    if what == "jump":  # 認錯 5 張：跳開 90 個像素，慢慢動，又跳回來
        fake = {i: true[25] + [90 - 3 * (i - 25), 10] for i in range(25, 30)}
    elif what == "still":  # 球被擋住很久，這時候認到一個停著不動的東西
        hidden, fake = range(20, 33), {i: np.array([520.0, 130.0]) for i in range(24, 32)}
    elif what == "drop":  # 只看得到旁邊的東西，沒有別的
        hidden, fake = range(20, 30), {i: np.array([700.0, 420.0]) + r.normal(0, 0.2, 2) for i in range(22, 27)}
    elif what == "hit":  # 第 30 張被打到：反方向、快四倍
        true[30:] = true[30] + np.column_stack([-900 * (t[30:] - t[30]), -200 * (t[30:] - t[30])])
        true = true[:44]
    else:  # 高吊球正對著鏡頭：最高點那幾張幾乎不動
        true = np.column_stack([np.full(n, 480.0), 100 + 170 * (t - 1) ** 2])
    n = len(true)
    cands = [np.array([[*(fake[i] if i in fake else true[i] + r.normal(0, 0.3, 2)), 0.85]]) if i in fake or i not in hidden else np.zeros((0, 3)) for i in range(n)]
    got = solve.ball_track(cands, 30.0, P[:n])
    ok, real = np.isfinite(got[:, 0]), np.array([i not in fake and i not in hidden for i in range(n)])
    assert not ok[~real].any() and ok[real].mean() > 0.97


# ---------------------------------------------------------------- 聲音
def test_the_delay_of_the_sound_is_heard():
    r = np.random.default_rng(1)
    hits = np.sort(r.uniform(0, 600, 300))
    heard = hits[r.random(300) < 0.75]
    clicks = np.sort(np.r_[heard + r.normal(0.16, 0.04, len(heard)), r.uniform(0, 600, 500)])
    assert solve.lag_of(hits, clicks) == pytest.approx(0.16, abs=0.02)
    assert solve.lag_of(np.sort(r.uniform(0, 600, 300)), clicks) is None  # 對不起來就說不知道
    assert solve.lag_of(hits[:5], clicks) is None and solve.lag_of(hits, np.zeros(0)) is None
    cost = solve.hearing(np.array([5.16]), np.arange(300) / 30, 0.16)
    assert int(np.argmin(cost)) == 150 and cost[150] < 0 < cost[0]
