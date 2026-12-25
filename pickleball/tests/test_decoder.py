"""3D 解碼器：由模擬的 2D 軌跡（含雜訊、漏失、遮擋）還原整個回合，再和標準答案比對。"""
from types import SimpleNamespace

import numpy as np
import pytest

from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court
from pickleball_analyzer.decoder import _NV, _Refiner, _solve_chain
from pickleball_analyzer.evaluate import evaluate_tracks
from pickleball_analyzer.events import Event, noise_by_camera, settle
from pickleball_analyzer.pipeline import analyze_tracks
from pickleball_analyzer.players import Detection, orient, turned
from pickleball_analyzer import sync
from pickleball_analyzer.sync import estimate_delays, layout, recall, remember, same_end
from pickleball_analyzer.synthetic import SynthCamera, simulate_tracks
from test_sound import recording, strength

HIGH = SynthCamera(position=(10, 137, 30), target=(10, 21, 0.0), focal=3700.0)
SIDE = SynthCamera(position=(34, 22, 8), target=(10, 22, 1.5), focal=470.0)
CUTS = [4.1, 9.3, 13.2, 19.7, 24.1, 30.3, 36.9]


def check(r, hits=0.9, hitter=0.9, speed=1.5):
    assert r["hits"]["precision"] >= hits and r["hits"]["recall"] >= hits
    assert r["bounces"]["f1"] >= 0.85
    assert r["hitter_accuracy"] >= hitter and r["volley_accuracy"] >= 0.9
    assert r["speed_error_mph"]["median"] < speed
    assert r["contact_error_ft"]["median"] < 1.0
    assert r["landing_error_ft"]["median"] < 0.25


@pytest.mark.parametrize("seed", [1400, 1402])
def test_single_camera(seed):
    r = evaluate_tracks(seed, workers=2)
    check(r)
    won, total = map(int, r["rally_winner_accuracy"].split("/"))
    assert total == 3 and won >= 2


def test_two_cameras_with_a_delay():
    """轉播會切換機位，而且各機位慢的時間不同。"""
    check(evaluate_tracks(1401, workers=2, cams=[HIGH, SIDE], cuts=CUTS, delays=[0.0, 0.12]), hits=0.85, hitter=0.85, speed=2.0)


@pytest.mark.parametrize("seed, delay", [(1400, 0.12), (1403, 0.12), (2003, -0.10), (2015, 0.0)])
def test_camera_delay_is_recovered(seed, delay):
    d = simulate_tracks(seed, cams=[HIGH, SIDE], cuts=CUTS, delays=[0.0, delay])
    P = np.stack([Camera(Court(c.corners()), (c.width, c.height)).P for c in d["cams"]])
    found = estimate_delays(P, d["traj"], d["cam"], d["fps"], noise_by_camera(d["traj"], d["cam"], 2))
    assert found[0] == 0 and found[1] == pytest.approx(delay * d["fps"], abs=0.6)


@pytest.mark.parametrize("seed, delay", [(1400, 0.12), (1403, -0.10), (2015, 0.0)])
def test_camera_delay_is_heard(seed, delay):
    """每次切換鏡頭時球都剛好被擋住：看不出來，改用每台攝影機的擊球和錄音差多少來算。"""
    d = simulate_tracks(seed, cams=[HIGH, SIDE], cuts=CUTS, delays=[0.0, delay])
    P = np.stack([Camera(Court(c.corners()), (c.width, c.height)).P for c in d["cams"]])
    for c in np.where(np.diff(d["cam"]))[0]:
        d["traj"][max(0, c - 12):c + 14] = np.nan
    sigma, end = noise_by_camera(d["traj"], d["cam"], 2), len(d["cam"]) / d["fps"]
    ear = strength(recording(np.array([s["t"] for s in d["gt"]["shots"]]) + 0.1, end, tick=1.0))
    assert estimate_delays(P, d["traj"], d["cam"], d["fps"], sigma)[1] == 0
    assert estimate_delays(P, d["traj"], d["cam"], d["fps"], sigma, strength=ear)[1] == pytest.approx(delay * d["fps"], abs=0.7)


@pytest.mark.parametrize("seed, cut, delay", [(1501, 4.0614, 0.1782), (1502, 4.8013, -0.135), (1506, 4.3768, -0.173)])
def test_camera_delay_from_a_single_cut(seed, cut, delay):
    """一個回合只切換一次，而且前後剛好有人擊球：同一段飛行解釋不了，要連同擊球一起解。還是看不清楚就用最可能的值、說不確定，可以沿用別的片段量到的。"""
    d = simulate_tracks(seed, n_rallies=1, cams=[HIGH, SIDE], cuts=[cut], delays=[0.0, delay])
    cams = [Camera(Court(c.corners()), (c.width, c.height)) for c in d["cams"]]
    a = np.stack([c.P for c in cams]), d["traj"], d["cam"], d["fps"], noise_by_camera(d["traj"], d["cam"], 2)
    sure = []
    assert estimate_delays(*a, sure=sure)[1] == 0 and sure == [True, False]
    found = estimate_delays(*a, feet=d["feet"], sure=sure)[1]
    if seed == 1506:
        assert found == pytest.approx(delay * d["fps"], abs=1.5) and sure == [True, False]  # 猜得到大概，但不算量到了
        meta = {"cameras": [{"center_ft": (c.center + 0.4).tolist(), "delay_s": s, "synced": True} for c, s in zip(cams[::-1], (0.0, 0.17))]}  # 那一段的主機位是另一台
        known = recall([remember(meta), []], [c.center for c in cams], d["fps"])
        assert known == {(0, 1): pytest.approx(-0.17 * d["fps"])}
        found = estimate_delays(*a, known=known, sure=sure)[1]
    assert found == pytest.approx(delay * d["fps"], abs=0.8) and sure == [True, True]


def test_only_measured_delays_are_passed_on():
    cam = {"center_ft": [10.0, 130.0, 30.0], "delay_s": 0.0}
    assert remember({"cameras": [cam]}) == [] and remember({"cameras": [{**cam, "synced": True}, {**cam, "synced": False}]}) == []
    assert recall([[[[10, 130, 30], 0.0], [[34, 22, 8], 0.15]]], [[10, 130, 30], [60, 22, 8]], 30.0) == {}


def test_dead_ball_is_trimmed():
    """回合結束後，球被踢走、撿起來：對不上飛行模型的部分要收掉。"""
    class Flight:
        def __init__(self, t0, rmse):
            self.t0, self.rmse_px, self.n_obs = t0, rmse, 10

    kinds = ["hit", "bounce", "hit", "bounce", "bounce", "bounce", "bounce"]
    events = [Event(t=i * 0.5, kind=k, pos=np.zeros(3), dead=i >= 4) for i, k in enumerate(kinds)]
    kept, flights = settle(events, [Flight(e.t, 0.8 if i < 5 else 70.0) for i, e in enumerate(events[:-1])])
    assert len(flights) == 5 and len(kept) == 6
    alive, flights = settle(events[:4], [Flight(e.t, 0.8) for e in events[:3]])
    assert len(alive) == 4 and len(flights) == 3


def test_a_serve_struck_out_of_sight():
    """擊球前後半秒被擋住：發球一定在底線後、腰部以下，靠後面看得到的飛行推回去。"""
    d = simulate_tracks(7103, shots_range=(5, 9))
    serves = [min(d["gt"]["shots"], key=lambda s: abs(s["t"] - r["t0"])) for r in d["gt"]["rallies"]]
    for s in serves:
        d["traj"][int((s["t"] - 1.5) * d["fps"]):int((s["t"] + 0.2) * d["fps"])] = np.nan
    cams = [Camera(Court(c.corners()), (c.width, c.height)) for c in d["cams"]]
    r = analyze_tracks(cams, d["traj"], d["feet"], d["fps"], cam=d["cam"], workers=2)
    for s in serves:
        got = min((x["shots"][0] for x in r["rallies"]), key=lambda x: abs(x["t"] - s["t"]))
        x, y, z = got["contact"]
        assert got["type"] == "serve" and got["t"] == pytest.approx(s["t"], abs=0.06)
        assert abs(y - 22) > 21 and 0.2 < z < 4
        assert abs(got["speed_mph"] - s["speed_mph"]) < 3 * got["speed_sd_mph"]


def test_second_camera_is_not_placed_backwards():
    """兩隊都在網前、位置幾乎對稱時，球員位置分不出第二個機位該不該轉 180 度；球不會因為切換鏡頭就掉頭飛。"""
    d = simulate_tracks(1505, n_rallies=1, cams=[HIGH, SIDE], cuts=[4.6339], delays=[0.0, 0.1344])
    fps, cam, spots = d["fps"], d["cam"], np.array([[5.0, 30], [15, 30], [5, 14], [15, 14]])
    for wrong in (False, True):
        views = [Camera(Court(c.corners()), (c.width, c.height)) for c in d["cams"]]
        views[1] = Camera(turned(views[1].court), (d["cams"][1].width, d["cams"][1].height)) if wrong else views[1]
        people = {g: [Detection(u - 9, v - 60, u + 9, v, 0.9, (float(u), float(v))) for u, v in views[cam[g]].court.to_image(spots)] for g in range(0, len(cam), 3)}
        assert abs(orient(people, cam, [c.court for c in views], fps)[1][1]) < 1  # 只看球員：分不出來
        odds = same_end(np.stack([c.P for c in views]), d["traj"], cam, fps, noise_by_camera(d["traj"], cam, 2))
        flip, sure = orient(people, cam, [c.court for c in views], fps, odds)
        assert flip == [False, wrong] and sure[1] > 3.5  # 一次切換最多給 4


def test_earlier_rallies_tell_where_the_cameras_stand():
    main, side = [9.8, 135.2, 29.6], [33.0, 22.0, 6.8]
    seen = remember({"cameras": [{"center_ft": main, "delay_s": 0.0, "synced": True}, {"center_ft": side, "delay_s": 0.157, "synced": True}]})
    turn = lambda c: [20 - c[0], 44 - c[1], c[2]]
    assert layout([seen], [side, main]) == {(0, 1): 10.0} and layout([seen], [side, turn(main)]) == {(0, 1): -10.0}
    assert layout([seen], [turn(side), turn(main)]) == {(0, 1): 10.0}  # 整個回合轉了 180 度，兩台還是一致的
    assert recall([seen], [turn(side), turn(main)], 50.0) == {(0, 1): pytest.approx(-7.85)} and recall([seen], [side, turn(main)], 50.0) == {}


def test_a_camera_in_line_with_the_net():
    """場邊的相機常常就架在球網的延長線上，網面在畫面裡只是一條線：不能去解視線和網面的交點（以前會整個當掉）。"""
    guess = np.array([12.0, 20.0, 3.0])
    for y in (22.0, 22.003, 30.0):
        cam = SynthCamera(position=(34, y, 8), target=(10, y, 1.5), focal=470.0)
        dec = SimpleNamespace(Pf=cam.P[None], C=np.array([cam.position], float), traj=cam.project([[7.0, 22.0, 2.5]]))
        got = _Refiner._on_plane(SimpleNamespace(d=dec), 0, 1, 22.0, guess)
        assert np.allclose(got, [7, 22, 2.5] if y == 30 else [12, 22, 3], atol=0.01)


@pytest.mark.parametrize("truth", [-9, 0, 13, -40])
def test_the_timing_search_walks_all_the_way_down(monkeypatch, truth):
    """先用一半的幀粗找，再用全部的幀往更低的地方走；粗找的結果離得很遠時也要走到底（以前走三步就停，讀到還沒算過的鄰居而當掉）。"""
    monkeypatch.setattr(sync, "_play_cost", lambda job: abs(job[-1]) if job[5] < 50 else 5.0 + abs(job[-1] - truth))
    traj, cam, feet = np.zeros((200, 2)), np.repeat([0, 1], 100), {1: np.tile([10.0, 40.0], (200, 1))}
    got = sync.by_play(np.zeros((2, 3, 4)), traj, cam, feet, 50.0, np.ones(2), 0, 1, workers=1)
    assert got[0] == (truth if truth != -40 else 0)  # 超出合理範圍的不採用


def test_a_delay_that_is_certain_but_not_exact_is_still_used(monkeypatch):
    """換鏡頭的地方分不清慢 6 幀還是 9 幀，但一定不是 0：用最可能的，不能當成沒有（以前球路在那裡斷掉，一個回合變成兩個）。真的沒有延遲就是 0。"""
    traj, cam, feet = np.zeros((400, 2)), np.repeat([0, 1], 200), {1: np.tile([10.0, 40.0], (400, 1))}
    for good, low, high in (((6, 9), 5.5, 9.5), ((0,), 0, 0)):
        monkeypatch.setattr(sync, "_play_cost", lambda job: (0.0 if len(job[1]) * 50 / job[5] < 150 else 20.0 * (min(abs(abs(job[-1]) * 50 / job[5] - g) for g in good) > 1.2)) + 0.1 * (min(abs(job[-1] * 50 / job[5] - g) for g in good) > 1.2))
        at, clear, _, gain = sync.by_play(np.zeros((2, 3, 4)), traj, cam, feet, 50.0, np.ones(2), 0, 1, workers=1, guess=True)
        assert low <= at <= high and clear < sync.SURE and (gain > sync.SURE) == (at > 0), (good, at, clear, gain)
    monkeypatch.setattr(sync, "by_play", lambda *a, **k: (-4.4, 0.1, 45.0, 21.5))
    sure = [True, True]
    late = sync.estimate_delays(np.zeros((2, 3, 4)), np.full((400, 2), np.nan), cam, 50.0, np.ones(2), feet=feet, sure=sure, workers=1)
    assert late.tolist() == [0, -4.4] and sure == [True, False]  # 用在這個回合，但不給別的回合沿用


@pytest.mark.parametrize("n", [2, 4, 5, 9, 44])
def test_the_chain_solver_gives_the_same_answer(n):
    """每個事件只和前後兩個有關：逐塊消去要和整個矩陣一起解的答案一樣。"""
    rng, H = np.random.default_rng(n), np.zeros((n * _NV, n * _NV))
    for i in range(n):
        q = slice(max(0, i - 1) * _NV, min(n, i + 2) * _NV)
        J = rng.normal(size=(30, q.stop - q.start))
        H[q, q] += J.T @ J
    H[3, 3] += 1e8  # 起點的時刻固定
    g = rng.normal(size=n * _NV)
    assert np.allclose(_solve_chain(H, g), np.linalg.solve(H, g), atol=1e-9)
