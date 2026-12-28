"""哪一個候選是球（sift.py）、球路和計分板對不上的時候再挑一次結尾、沒看到的發球和最後一拍。都是模擬的。"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_cells import BACK, court, row, sides, watch

from pickleball_analyzer import cells, sift, solve, study
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court, other_side
from pickleball_analyzer.decoder import NEVER, Event, Flight
from pickleball_analyzer.events import RallyTrack
from pickleball_analyzer.synthetic import SynthCamera


# ---------------------------------------------------------------- 哪一個才是球
def flying(n=60):
    t = np.arange(n) / 30.0
    return np.column_stack([300 + 240 * t, 300 - 120 * t + 60 * t * t])


@pytest.mark.parametrize("what", ["still", "slow", "foot", "pasted"])
def test_things_that_do_not_move_like_a_ball_lose(what):
    """網路把別的東西看成球，分數還比真的球高：停著的、慢慢走的、黏在腳上的、貼在畫面上的圖，都要輸給真的球。"""
    n, true, r = 60, flying(), np.random.default_rng(3)
    t, people, screen = np.arange(n) / 30.0, None, None
    fake = {"still": np.full((n, 2), [620.0, 400.0]), "slow": np.column_stack([600 + 15 * t, 400 + 6 * t]),
            "foot": np.column_stack([500 + 90 * np.sin(5 * t), 420 + 10 * t]), "pasted": np.column_stack([700 - 300 * t, 80 + 0 * t])}[what]
    if what == "foot":
        people = []
        for q in fake:
            kp = np.column_stack([np.full(17, q[0]), np.linspace(q[1] - 150, q[1], 17), np.ones(17)])
            people.append(kp[None])
    if what == "pasted":  # 鏡頭在轉：貼上去的圖在畫面上不動，換算到球場上就一直在動
        screen = [np.array([[700.0, 80.0, 0.95], [*(q + [300 * s, 0]), 0.6]]) for q, s in zip(true, t)]
    cands = [np.array([[*(a + r.normal(0, 0.3, 2)), 0.95], [*(b + r.normal(0, 0.3, 2)), 0.6]]) for a, b in zip(fake, true)]
    got = sift.odds(cands, 30.0, people, screen)
    assert got.shape == (n, sift.TOP) and np.isnan(got[:, 2:]).all()
    mid = slice(12, 48)
    assert (got[mid, 1] > got[mid, 0] + 0.5).mean() > 0.95 and (got[mid, 1] > 0).mean() > 0.95
    seen = solve.ball_track(cands, 30.0, None, people, screen)
    assert np.isfinite(seen[mid, 0]).mean() > 0.95 and np.nanmax(np.abs(seen - true)) < 3


def test_the_ball_is_not_mistaken_for_a_still_thing_at_the_top_of_a_lob():
    n = 60
    t = np.arange(n) / 30.0
    lob = np.column_stack([np.full(n, 480.0), 100 + 170 * (t - 1) ** 2])
    got = sift.odds([np.array([[*q, 0.85]]) for q in lob], 30.0)[:, 0]
    assert (got > 0).mean() > 0.9


def test_empty_frames_and_more_candidates_than_needed():
    many = np.column_stack([np.linspace(0, 900, 7), np.linspace(10, 500, 7), np.linspace(0.9, 0.3, 7)])
    cands = [np.zeros((0, 3)), many, np.zeros((0, 3)), many[:1]]
    got = sift.odds(cands, 30.0, [np.zeros((0, 17, 3))] * 4, cands)
    assert np.isnan(got[0]).all() and np.isfinite(got[1]).all() and np.isfinite(got[3, 0]) and np.isnan(got[3, 1:]).all()
    assert solve.ball_track(cands, 30.0).shape == (4, 2) and sift.odds([], 30.0).shape == (0, sift.TOP)


# ---------------------------------------------------------------- 照計分板再挑一次結尾
def ended(plays):
    p = max(plays, key=lambda q: len(q.shots))
    return p.winner, len(p.shots), p.raw.extra


def test_the_scoreboard_picks_between_two_likely_endings():
    """最後一拍打完，球往底線飛、快落地就看不到了：界內還是出界，光看球路分不出來。計分板說是誰贏，就挑說得通的那一種；和球路完全不合的，不會硬湊。"""
    changed = kept = 0
    for seed in (1400, 1403):
        s, plays, gt = watch(seed)
        won, n, _ = ended(plays)
        for side in ("near", "far"):
            before = s.rallies
            solve.decode(s, None, None, cells.judge(side, s.feet, s.fps, s.t, s.ball))
            got = ended([cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies])
            if side == won:
                assert got == (won, n, 0.0)  # 本來就說得通：什麼都不變
            elif got[2] >= NEVER:
                kept += 1  # 沒有說得通的
            else:
                assert got[0] in (side, None) and got[2] > 0
                changed += 1
            s.rallies = before
    assert changed + kept == 2


def fake(side_last, winner, extra=0.0, n=5):
    """n 拍，最後一拍是 side_last 打的；winner：照球路看是誰贏。"""
    who = [side_last if (n - 1 - k) % 2 == 0 else other_side(side_last) for k in range(n)]
    shots = [{"t": 1.0 + k, "at": 1.0 + k, "side": w, "contact": [10.0, 30.0, 2.0]} for k, w in enumerate(who)]
    raw = RallyTrack(1.0, n + 1.0, [Event("hit", 1.0, np.zeros(3)), Event("bounce", n + 1.0, np.zeros(3))], [], 0.5, extra)
    return cells.Play(shots, True, 1.0, n + 1.0, winner, "winner", raw=raw)


@pytest.mark.parametrize("again, want", [
    (fake("near", "near", 3.0), "new"), (fake("near", None, 3.0), "new"),
    (fake("far", "far", 0.0), "old"), (fake("near", "near", NEVER + 5), "old"), (None, "old"),
    (fake("near", "near", 3.0, n=2), "old")])  # 為了對上計分板，把前面看到的好幾拍都不要了：不可以
def test_only_contradicting_rallies_are_solved_again(monkeypatch, again, want):
    """第一分和計分板一樣，不動；第二分不一樣，重挑一次：說得通才換，不然留著原來的。"""
    rows = [{"id": k, "auto": {"serve": cells.cell("A", "高"), "winner": cells.cell("A", "高")}} for k in "ab"]
    first, second, asked = fake("near", "near"), fake("far", "far", n=6), []
    main = {"cam": np.zeros(9, int), "shots": [SimpleNamespace(spot=np.zeros(3))], "where": solve.Stand([np.zeros(3)], [False], {(False,): 0.0})}
    scene = lambda: SimpleNamespace(feet={}, fps=30.0, t=np.arange(9.0), ball=np.zeros((9, 2)), rallies=["old"], **main)  # noqa: E731
    seen = {"a": SimpleNamespace(scene=scene(), plays=[first]), "b": SimpleNamespace(scene=scene(), plays=[second])}

    def decode(s, clicks, lag, judge, sure):
        asked.append((s, judge))
        s.rallies = ["new"] if again else []

    monkeypatch.setattr(study.solve, "decode", decode)
    monkeypatch.setattr(study.cells, "play", lambda q, *a: again)
    monkeypatch.setattr(study.cells, "ends", lambda rows: [("near", 9.0)] * len(rows))
    study._settle(rows, seen, 0.1, np.zeros(0))
    assert [s for s, _ in asked] == [seen["b"].scene] and seen["a"].plays == [first] and seen["a"].scene.rallies == ["old"]
    assert seen["b"].scene.rallies == [want] and seen["b"].plays == ([again] if want == "new" else [second])
    assert want == "old" or again.raw.extra >= 1.0  # 照計分板挑的，一定會寫明，信心不會是「高」


def test_an_ending_chosen_by_the_scoreboard_is_never_certain():
    s, plays, gt = watch(1403, shots=(9, 10))
    who, team = sides(gt), {"near": "A", "far": "B"}
    r = row(team[who[0]], team[gt["rallies"][0]["winner"]])
    assert cells.fill(r, plays, ("near", 9.0), s)[0]["total"]["c"] == "高"
    for paid, level in ((0.2, "高"), (3.0, "中"), (12.0, "低")):
        plays[0].raw.extra = paid
        got = cells.fill(r, plays, ("near", 9.0), s)[0]["total"]
        assert got["c"] == level and ("兩種可能" in got.get("why", "")) == (level != "高")


def test_a_rally_is_looked_for_again_where_there_must_be_one(monkeypatch):
    """計分板變了一次，這段時間裡就一定有一分。看得到的球太少、算成沒有人在打球，就再找一次；找到的不太可靠，信心只到「低」，也不拿來推別的。"""
    s, plays, gt = watch(1403, shots=(9, 10))
    n, asked, real = 4, [], solve.reconstruct
    track = lambda: [RallyTrack(1.0, n + 1.0, [Event("hit", 1.0 + k, np.zeros(3)) for k in range(n)], [], 1.0)]  # noqa: E731
    monkeypatch.setattr(solve, "reconstruct", lambda P, ball, fps, feet, cfg, **k: asked.append(cfg) or (track() if cfg is solve.SURE else []))
    assert solve.decode(s) == [] and asked == [solve.LIVE]  # 沒說一定有一分，就不硬找
    got = solve.decode(s, sure=True)
    assert len(got) == 1 and got[0].forced and asked == [solve.LIVE, solve.LIVE, solve.SURE]
    n = solve.FOUND - 1
    assert solve.decode(s, sure=True) == []  # 一兩拍：可能只是發球前在拍球
    monkeypatch.setattr(solve, "reconstruct", real)
    asked.clear()
    assert not any(r.forced for r in solve.decode(s, sure=True))  # 看得出球路的，不受影響

    who, team = sides(gt), {"near": "A", "far": "B"}
    r = row(team[who[0]], team[gt["rallies"][0]["winner"]])
    s.shots, s.where = [SimpleNamespace(spot=np.zeros(3))], solve.Stand([np.zeros(3)], [False], {(False,): 0.0})
    sure = cells.fill(r, plays, ("near", 9.0), s)[0]
    assert sure["total"]["c"] == "高" and study._serve(study.Seen(None, [], [], s, plays))
    for p in plays:
        p.raw.forced = True
    got = cells.fill(r, plays, ("near", 9.0), s)[0]
    assert {f: got[f]["v"] for f in cells.SHOTS} == {f: sure[f]["v"] for f in cells.SHOTS} and all(got[f]["c"] == "低" for f in cells.SHOTS)
    assert cells.FORCED in got["total"]["why"] and study._serve(study.Seen(None, [], [], s, plays)) is None


def test_an_impossibly_fast_exchange_is_not_an_answer(monkeypatch):
    """兩邊對抽最快也要 0.2 秒多：切鏡頭的時候認錯球，會算出隔 0.1 秒的兩拍。不夠久的兩拍，要罰得到。"""
    s, _, _ = watch(1400, shots=(12, 14))
    volleys = lambda: [b.t - a.t for r in s.rallies for a, b in zip(r.events, r.events[1:]) if a.kind == b.kind == "hit"]  # noqa: E731
    assert volleys() and min(volleys()) > solve.LIVE.quickest and 0.2 < solve.LIVE.quickest == solve.WHOLE.quickest < 0.25
    for name in ("LIVE", "WHOLE"):  # 把門檻調到不可能，就一拍截擊都不會有
        monkeypatch.setattr(solve, name, replace(getattr(solve, name), quickest=9.0, cost_quick=1e6))
    solve.decode(s)
    assert s.rallies and not volleys()


# ---------------------------------------------------------------- 用聲音、不用聲音各算一次
def test_an_answer_that_needs_the_sound_is_less_sure():
    c = cells.cell
    got = {"total": c(7, "高"), "third": c("吊球", "中", "看不清楚"), "fourth": c("低", "低"), "fifth": c("抽球", "高"), "net": c(cells.UNSURE, "低", "被擋住"), "start": c(3.0, "高")}
    cells.twice(got, {"total": c(5, "高"), "third": c(cells.UNSURE, "低"), "fourth": c("高", "中"), "fifth": c("抽球", "低"), "net": c("沒到", "高"), "start": c(4.0, "高")})
    assert [(got[f]["v"], got[f]["c"]) for f in got] == [(7, "中"), ("吊球", "低"), ("低", "低"), ("抽球", "高"), (cells.UNSURE, "低"), (3.0, "高")]  # 答案不改，只是比較沒把握
    assert "「5」" in got["total"]["why"] and got["third"]["why"] == "看不清楚；不用聲音就看不出來" and "「高」" in got["fourth"]["why"] and "why" not in got["fifth"] and got["net"]["why"] == "被擋住"


def test_every_rally_is_also_solved_without_the_sound(monkeypatch):
    """不用聲音的那一次只算一次，聲音晚幾秒由它來量：用聲音算出來的時間會往聲音靠，拿來量會越量越偏。"""
    s, _, gt = watch(1403)
    asked, decode, clicks = [], solve.decode, np.array([h["t"] + 0.12 for h in gt["hits"]])
    monkeypatch.setattr(solve, "scene", lambda raw, where: s)
    monkeypatch.setattr(solve, "decode", lambda scene, *a, **k: asked.append(a) or decode(scene, *a, **k))
    w = study.Seen(None, [], [])
    study._solve(w, None, None, clicks)
    assert w.plays is w.deaf and asked == [()] and s.clicks is None
    deaf = w.deaf
    study._solve(w, None, 0.12, clicks)
    assert w.deaf is deaf and w.plays is not deaf and len(asked) == 2 and s.clicks is not None
    study._solve(w, None, 0.13, clicks)
    assert len(asked) == 2  # 差不到一張畫面，不用重算
    study._solve(w, None, 0.18, clicks)
    assert len(asked) == 3 and w.deaf is deaf
    at = np.cumsum(np.random.default_rng(1).uniform(0.5, 1.6, 30))
    play = lambda off: [SimpleNamespace(shots=[{"at": t + off} for t in at], raw=SimpleNamespace(forced=False))]  # noqa: E731
    assert abs(study._together([SimpleNamespace(cut=[], proof=[], deaf=play(0.0), plays=play(0.06))], at + 0.12)[1] - 0.12) < 0.02


# ---------------------------------------------------------------- 看不到的那一拍
def test_a_last_shot_that_is_only_heard():
    """球飛到得分那一隊的人手邊就不見了，那一刻有擊球聲：多算一拍，那一拍的球種不亂猜。沒有聲音、離人很遠、本來就是得分隊打的，都不算。"""
    def case(n=4, click=0.0, at=(5.0, 14.0, 5.0), winner="B", last="far"):
        p = fake(last, None, n=n)
        p.reason, p.winner = "unknown", None
        p.raw.events[-1] = Event("end", n + 0.6, np.array(at))
        t = np.arange(300) / 30.0
        feet = {1: np.full((300, 2), [5.0, 30.0]), 2: np.full((300, 2), [15.0, 30.0]), 3: np.full((300, 2), [5.0, 13.0]), 4: np.full((300, 2), [15.0, 13.0])}
        s = solve.Scene(100.0 + t, 30.0, np.zeros(300, int), np.zeros((300, 3, 4)), np.zeros((300, 2)), feet, {z: {i: 0 for i in range(300)} for z in feet}, [])
        s.clicks = np.array([90.0, 100 + n + 0.6 + click])
        return cells.unseen(p, winner, s), p, s

    at, p, s = case(last="near", winner="far")
    assert at == pytest.approx(104.6, abs=0.04)
    assert case(last="near", winner="far", click=0.3)[0] is None and case(last="near", winner="far", at=(10.0, 4.0, 5.0))[0] is None
    assert case(last="far", winner="far")[0] is None
    s.clicks = None
    assert cells.unseen(p, "far", s) is None


def landed(click, stands=(5.5, 12.5), out_v=(0.0, -12.0, 8.0), n=4):
    """最後一拍是近端打的，落在遠端界內，再彈向遠端的 3 號身邊。click：落地之後幾秒有聲音。→ (Play, Scene)"""
    p, a, t = fake("near", "near", n=n), n + 0.6, np.arange(300) / 30.0
    p.raw.events[-1] = Event("bounce", a, np.array([5.0, 14.0, 0.12]))
    p.raw.events.append(Event("bounce", a + 0.55, np.array([5.0, 7.0, 0.12]), dead=True))
    p.raw.flights.append(Flight(a, a + 0.55, np.array([5.0, 14.0, 0.12]), np.array(out_v), 0.0, np.array([0.0, 0.0, -32.2])))
    feet = {1: np.full((300, 2), [5.0, 30.0]), 2: np.full((300, 2), [15.0, 30.0]), 3: np.full((300, 2), stands), 4: np.full((300, 2), [15.0, 4.0])}
    s = solve.Scene(100.0 + t, 30.0, np.zeros(300, int), np.repeat(Camera(Court(BACK.corners()), (960, 540)).P[None], 300, 0), np.zeros((300, 2)), feet, {z: {i: 0 for i in range(300)} for z in feet}, [])
    s.clicks = np.array([90.0, 100.0 + a, 100.0 + a + click])
    for q in p.shots:
        q["at"] += 100.0
    p.over += 100.0
    return p, s


def test_a_ball_that_was_touched_but_not_returned_counts():
    """落地之後經過對方手邊、那一刻又有聲音：有碰到、沒接好，也算一拍（信心不會是「高」）。落地聲、離人很遠、沒有聲音的都不算。"""
    p, s = landed(0.15)
    assert cells.grazed(p, s) == pytest.approx(104.75, abs=0.02)
    got, shots = cells.fill(row("B", "A"), [p], ("near", 9.0), s)
    assert got["total"]["v"] == 5 and got["total"]["c"] == "中" and "沒有接好" in got["total"]["why"]
    assert shots[-1]["n"] == 5 and shots[-1]["side"] == "遠端" and shots[-1]["team"] == "B" and shots[-1]["c"] == "低"
    for case in (landed(0.03), landed(0.15, stands=(15.0, 4.0)), landed(2.0)):
        assert cells.grazed(*case) is None
        assert cells.fill(row("B", "A"), [case[0]], ("near", 9.0), case[1])[0]["total"]["v"] == 4
    p.touch = True  # 一落地就跟丟了，旁邊有人：聽到聲音就算
    p.raw.events, p.raw.flights = p.raw.events[:-1], []
    assert cells.grazed(p, s) == pytest.approx(104.75, abs=0.02)


@pytest.mark.parametrize("v_out, gone", [((3.0, 25.0, 4.0), True), ((20.0, 12.0, 4.0), False), ((0.0, -30.0, 4.0), False)])
def test_a_ball_that_flies_past_a_player_was_not_hit(v_out, gone):
    """最後那一下，球照原來的方向繼續往他身後飛：沒有人碰到。轉了方向、打回去的都算。"""
    p = fake("near", "far", n=5)
    p.raw.events = [Event("hit", 4.0, np.array([5.0, 12.0, 3.0])), Event("hit", 5.0, np.array([5.0, 30.0, 2.0]), np.array([2.0, 32.0, -3.0]), np.array(v_out)), Event("bounce", 5.1, np.array([5.0, 31.0, 0.1]))]
    assert cells.passed(p) == gone


def split(s, p, k, n):
    """把一整分拆成兩段：第 k 拍（從 1 算）打完之後，接下來 n 拍都看不到球。→ (前段, 後段)"""
    ev, hits = p.raw.events, [e.t for e in p.raw.events if e.kind == "hit"]
    a, b = hits[k - 1], hits[k + n - 1] if n else hits[k - 1] + 0.05
    land = [e for e in ev if e.kind == "bounce" and a < e.t < hits[k]]
    first = [e for e in ev if e.t <= a + 0.01] + land + ([] if land else [Event("end", a + 0.15, np.zeros(3))])
    f = next(f for f in p.raw.flights if f.t0 - 0.01 <= b + 0.03 < f.t1)
    x = b + 0.4 * (f.t1 - b)  # 後段：下一拍打出來之後，飛到一半才又看到
    second = [Event("start", x, f.pos(x), None, f.vel(x), side=None), *(e for e in ev if e.t > x)]
    cut = lambda e: RallyTrack(e[0].t, e[-1].t, e, [q for q in p.raw.flights if q.t1 > e[0].t + 0.02 and q.t0 < e[-1].t - 0.02], 0.5)
    return tuple(cells.play(cut(e), s.feet, s.fps, s.t, s.ball) for e in (first, second))


def test_shots_missing_in_a_short_gap_are_worked_out_or_left_open():
    """中間有一段看不到球：照前後的球路，只有一種拍數說得通才填，而且要對；說不準就是 None，不能硬湊。"""
    right = none = 0
    for seed in (1403, 1406, 1410):
        s, plays, gt = watch(seed, shots=(12, 14))
        p = max(plays, key=lambda q: len(q.shots))
        assert len(p.shots) >= 11
        for n in (0, 1, 2, 3):
            for k in range(3, len(p.shots) - n - 2):
                a, b = split(s, p, k, n)
                got = cells.between(a, b, s)
                if got is None:
                    none += 1
                    continue
                assert len(got) == n, (seed, n, k, got)
                right += 1
                if n == 1:
                    assert abs(got[0] - p.shots[k]["at"]) < 0.5
    assert right > none  # 說不準的不算錯，可是不能什麼都說不準


def test_a_rally_with_a_gap_is_filled_in_as_one():
    s, plays, gt = watch(1403, shots=(12, 14))
    p = max(plays, key=lambda q: len(q.shots))
    who, team = sides(gt), {"near": "A", "far": "B"}
    r, end = row(team[who[0]], team[gt["rallies"][0]["winner"]]), ("near", 9.0)
    whole, seen = cells.fill(r, [p], end, s)
    got, shots = cells.fill(r, split(s, p, 5, 1), end, s)
    assert got["total"]["v"] == whole["total"]["v"] == len(shots) and got["total"]["c"] != "高" and "推算" in got["total"]["why"]
    assert [q["n"] for q in shots] == [q["n"] for q in seen] and [q["side"] for q in shots] == [q["side"] for q in seen]
    assert shots[5]["c"] == "低" and "推算" in shots[5]["why"] and abs(got["end"]["v"] - whole["end"]["v"]) < 0.2
    assert all(got[f]["v"] == whole[f]["v"] for f in ("second", "third", "fourth", "fifth"))
    early, _ = cells.fill(r, split(s, p, 3, 1), end, s)  # 看不到的正好是第四拍：那一格不能填
    assert early["total"]["v"] == whole["total"]["v"] and early["fourth"]["v"] == cells.UNSURE and early["third"]["v"] == whole["third"]["v"]


def test_a_low_camera_is_never_certain():
    """鏡頭貼在球員背後、離地不到兩公尺：球常被擋住、遠近看不準，每一格最多只能標「中」，還要寫原因。"""
    p, s = court([(2.0, 2.4), (2.0, 2.0), (2.0, 2.0)])
    r, tall = row("A", "A"), cells.fill(row("A", "A"), [p], ("near", 9.0), s)[0]
    assert tall["total"]["c"] == tall["net"]["c"] == "高"
    down = SynthCamera(position=(10, 58.0, 4.7), target=(10, 18, 3.0), focal=640.0, width=960, height=540)
    s.P[:] = Camera(Court(down.corners()), (960, 540)).P
    got = cells.fill(r, [p], ("near", 9.0), s)[0]
    assert got["total"]["v"] == tall["total"]["v"] and all(got[f]["c"] != "高" for f in cells.SHOTS if f in got)
    assert "鏡頭很低" in got["total"]["why"] and "鏡頭很低" in got["net"]["why"]


def test_a_rally_that_is_already_at_the_net_when_it_comes_into_view():
    """切回現場的時候，打第一拍的那一隊兩個人都已經在網前：不知道前面打了幾拍，不猜。一個在底線、一個在網前，才是接發球。"""
    p, s = court([(6.0, 6.0), (2.0, 2.0), (2.0, 2.0)])
    p.shots, p.served = p.shots[1:], False  # 第一個看得到的是第二拍，遠端打的
    s.feet[3][:, 1], s.feet[4][:, 1] = -4.0, 13.0
    r = row("A", "A")
    got, shots = cells.fill(r, [p], ("near", 9.0), s)
    assert got["total"]["v"] == 9 and got["third"]["v"] != "" and len(shots) == 9
    s.feet[3][:, 1] = 13.0
    got, shots = cells.fill(r, [p], ("near", 9.0), s)
    assert all(got[f]["v"] == cells.UNSURE and "打到一半" in got[f]["why"] for f in cells.SHOTS) and all("打到一半" in q["why"] for q in shots)


def test_a_rally_that_opens_with_the_return_already_in_the_air():
    """重播一結束球就在飛：發球方兩個人都在底線、接發球方一個在網前一個還在後面 → 那是接發球，看到的第一拍就是第三拍。"""
    p, s = court([(6.0, 6.0), (2.0, 2.0), (2.0, 2.0)])
    s.cam[:88] = -1  # 第 88 張（2.93 秒）才切回現場
    p.shots, p.served = p.shots[2:], False  # 第一個看得到的是第三拍，發球方（近端）打的
    p.raw = RallyTrack(3.0, 10.0, [Event("start", 2.95, np.array([10.0, 12.0, 4.0])), Event("hit", 3.0, np.array([5.0, 46.0, 2.0]))], [], 0.5)
    s.feet[3][:, 1], s.feet[4][:, 1] = 12.0, 5.0  # 接發球方：一個在網前（離網 10 呎），一個還在後面（17 呎）
    assert cells._as_third(p, s)
    r = row("A", "A")
    got = cells.fill(r, [p], ("near", 9.0), s)[0]["total"]
    assert got["v"] == 9 and got["c"] != "低"
    s.feet[4][:, 1] = 12.0  # 兩個人都到網前了：可能已經是後面的拍數
    assert not cells._as_third(p, s) and cells.fill(r, [p], ("near", 9.0), s)[0]["total"]["c"] == "低"
    s.feet[4][:, 1], s.cam[:] = 5.0, 0  # 一直看得到球場，球卻現在才出現：中間可能打過好幾拍
    assert not cells._as_third(p, s)


def test_the_graphic_after_a_replay_still_hides_the_court():
    t, cam = np.arange(300) / 30.0, np.zeros(300, int)
    raw = SimpleNamespace(t=t, live=lambda: ~((np.arange(300) >= 60) & (np.arange(300) < 150)))
    cam[60:165] = -1  # 計分板先回來，過場的圖案還擋著半秒
    assert solve._replays(raw, cam) == [(pytest.approx(2.0), pytest.approx(164 / 30))]
    cam[60:290] = -1  # 一直找不到球場：那不是過場動畫
    assert solve._replays(raw, cam) == [(pytest.approx(2.0), pytest.approx(149 / 30))]
    assert solve._replays(SimpleNamespace(t=t, live=lambda: np.ones(300, bool)), cam) == []
