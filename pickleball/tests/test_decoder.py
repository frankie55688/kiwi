"""3D 解碼器：由模擬的 2D 軌跡（含雜訊、漏失、遮擋）還原整個回合，再和標準答案比對。"""
import numpy as np
import pytest

from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court
from pickleball_analyzer.evaluate import evaluate_tracks
from pickleball_analyzer.events import Event, noise_by_camera, settle
from pickleball_analyzer.pipeline import analyze_tracks
from pickleball_analyzer.sync import estimate_delays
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
