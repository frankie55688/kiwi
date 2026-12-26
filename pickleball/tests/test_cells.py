"""細看一分：球的候選 → 球路 → 每一拍、總拍數、信心。球和人都是模擬的。"""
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


def watch(seed, start=0.0, shots=(5, 9)):
    """模擬的一分 → (解出來的 Scene, 每一段來回, 標準答案)。start：從第幾秒才開始看得到。"""
    d = simulate_tracks(seed, n_rallies=1, shots_range=shots, cams=[BACK], foot_noise=0.3)
    n, fps, hits = len(d["traj"]), d["fps"], np.array([h["t"] for h in d["gt"]["hits"]])
    P = np.repeat(Camera(Court(BACK.corners()), (960, 540)).P[None], n, 0)
    ball = np.where((np.arange(n) / fps < start)[:, None], np.nan, d["traj"])
    s = solve.Scene(100.0 + np.arange(n) / fps, fps, np.zeros(n, int), P, ball, d["feet"], {}, [], np.inf)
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


def test_a_wrong_scoreboard_lowers_the_confidence(seen):
    for s, plays, gt in seen.values():
        who, team = sides(gt), {"near": "A", "far": "B"}
        won = gt["rallies"][0]["winner"]
        p = cells.main_play(plays, who[0])
        if p.winner != won:
            continue
        got, _ = cells.fill(row(team[who[0]], "AB"[team[won] == "A"]), plays, ("near", 9.0))
        assert got["total"]["c"] == "低" and "計分板不一樣" in got["total"]["why"]


@pytest.mark.parametrize("seed", [1400, 1403])
def test_an_unseen_serve_is_counted_from_the_side(seed):
    """剛好切鏡頭，沒看到發球：第一個看得到的是接發球方打的，所以漏了一拍。"""
    _, _, gt = watch(seed)
    who, team = sides(gt), {"near": "A", "far": "B"}
    s, plays, gt = watch(seed, start=gt["hits"][0]["t"] + 0.7)
    got, shots = cells.fill(row(team[who[0]], team[gt["rallies"][0]["winner"]]), plays, ("near", 9.0))
    assert got["total"]["v"] == len(who) and got["total"]["c"] == "中" and "沒看到發球" in got["total"]["why"]
    assert shots[0]["c"] == "低" and shots[0]["team"] == team[who[0]] and shots[1]["n"] == 2 and got["start"]["c"] == "中"


def test_nothing_to_see():
    got, shots = cells.fill(row("A", "B"), [], ("near", 9.0))
    assert got["total"]["v"] == UNSURE and got["total"]["why"] and shots == []


def test_short_rallies_decide_the_later_cells():
    ev = [("serve", 1.0, "near"), ("return", 2.0, "far")]
    p = cells.Play([{"at": t, "t": t, "side": s, "foot": [10.0, 46.0 if s == "near" else -2.0]} for _, t, s in ev], True, 1.0, 3.0, "near", "out")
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
    (22, 42, 15, UNSURE),  # 不快不慢：不硬猜
])
def test_the_kind_of_a_shot_comes_from_its_path(back, mph, up, want):
    e, f = shot(back, mph, up)
    p, s = court([(6.0, 6.0)] * 3)
    p.raw = RallyTrack(1.0, f.t1, [e, Event("bounce", f.t1, f.pos(f.t1), side="far")], [f], 0.5)
    got = cells.stroke(p, 0, s, False)
    assert got["v"] == want and (got["c"] == "高" or got["why"]), (got, cells.flatness(e, f))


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
    s = solve.Scene(np.arange(n) / fps, fps, np.zeros(n, int), P, np.zeros((n, 2)), feet, tracks, [], np.inf)
    shots = [{"t": at[k], "at": at[k], "side": "near" if k % 2 else "far"} for k in at]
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


def test_a_missed_shot_makes_the_number_less_sure():
    p, s = court([(2.0, 2.0)] * 3)
    r = {"auto": {"serve": cells.cell("A", "高"), "winner": cells.cell("A", "高")}}
    assert cells.fill(r, [p], ("near", 9.0), s)[0]["net"] == {"v": 5, "c": "高"}
    p.blind = [3]
    got = cells.fill(r, [p], ("near", 9.0), s)[0]
    assert got["net"]["c"] == "中" and got["total"]["c"] == "中"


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
