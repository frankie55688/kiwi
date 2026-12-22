import numpy as np
import pytest

from pickleball_analyzer import analytics
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court, in_kitchen, service_box, zone_of
from pickleball_analyzer.events import reconstruct
from pickleball_analyzer.physics import G_FTPS2, fit_ballistic
from pickleball_analyzer.synthetic import SynthCamera, render_video, simulate_match


@pytest.fixture(scope="module")
def synth_cam():
    return SynthCamera()


def test_court_geometry():
    assert in_kitchen(10, 20) and not in_kitchen(10, 14)
    assert zone_of(5, 40) == "near_backcourt" and zone_of(5, 25) == "near_kitchen" and zone_of(-1, 5) == "out"
    # 近端右半場發球 → 對角線是遠端左半場、廚房線之後
    assert service_box("far", 15.0) == (0.0, 10.0, 0.0, 15.0)


def test_camera_recovered_from_homography(synth_cam):
    court = Court(synth_cam.corners())
    cam = Camera(court, (synth_cam.width, synth_cam.height))
    assert cam.focal == pytest.approx(synth_cam.focal, rel=1e-3)
    np.testing.assert_allclose(cam.center, synth_cam.position, atol=0.05)
    pts = np.array([[3, 30, 4.0], [12, 8, 1.0], [18, 40, 9.0]])
    np.testing.assert_allclose(cam.project(pts), synth_cam.project(pts), atol=0.05)


def test_ballistic_fit_recovers_3d(synth_cam):
    p0, v0 = np.array([5.0, 40.0, 2.5]), np.array([3.0, -35.0, 12.0])
    t = np.arange(25) / 30
    X = p0 + v0 * t[:, None] + 0.5 * np.array([0, 0, -G_FTPS2]) * t[:, None] ** 2
    uv = synth_cam.project(X)
    p, v, a, rmse = fit_ballistic(synth_cam.P, uv, t, drag=False)
    np.testing.assert_allclose(p, p0, atol=0.05)
    np.testing.assert_allclose(v, v0, atol=0.1)
    assert rmse < 0.01


def test_event_detection_on_synthetic_track(tmp_path, synth_cam):
    tl = simulate_match(n_rallies=2, seed=3)
    gt = render_video(tl, str(tmp_path / "s.mp4"), cam=synth_cam, noise=0)
    traj = np.full((gt["frames"], 2), np.nan)
    for f, u, v, *_ in gt["ball"]:
        traj[int(f)] = (u, v)
    traj += np.random.default_rng(0).normal(0, 0.5, traj.shape)
    cam = Camera(Court(np.array(gt["corners"])), tuple(gt["image_size"]))
    rallies = reconstruct(cam.P, traj, gt["fps"])
    assert len(rallies) == 2
    hits = [e.frame for r in rallies for e in r.events if e.kind in ("hit", "start")]
    bounces = [e for r in rallies for e in r.events if e.kind == "bounce"]
    found = sum(any(abs(h - g["frame"]) <= 3 for h in hits) for g in gt["hits"])
    assert found / len(gt["hits"]) >= 0.8
    gb = sum(any(abs(b.frame - g["frame"]) <= 3 for b in bounces) for g in gt["bounces"])
    assert gb / len(gt["bounces"]) >= 0.7
    # 落地位置誤差（英尺）
    errs = [min(np.hypot(*(b.pos[:2] - np.array(g["xy"]))) for g in gt["bounces"]) for b in bounces]
    assert np.median(errs) < 0.6


def _shot(n, side, volley=False, kd=2.0, landing=None, frame=0):
    return {"n": n, "side": side, "volley": volley, "off_kitchen_ft": kd, "landing": landing,
            "in_air_min_ft": 3.0 if volley else 0.0,
            "contact": [15.0, 44.0 if side == "near" else 0.0, 2.0], "frame": frame}


def test_rules_kitchen_and_two_bounce():
    serve = _shot(1, "near", landing=[5.0, 10.0], frame=0)
    ret = _shot(2, "far", landing=[10.0, 38.0], frame=30)
    third_volley = _shot(3, "near", volley=True, frame=60)
    r = analytics.judge({"shots": [serve, ret, third_volley], "bounces": []}, {})
    assert r["reason"] == "two_bounce_fault" and r["winner"] == "far"
    kv = _shot(4, "far", volley=True, kd=-1.0, frame=90)
    r = analytics.judge({"shots": [serve, ret, _shot(3, "near", frame=60), kv], "bounces": []}, {})
    assert r["reason"] == "kitchen_fault" and r["winner"] == "near"


def test_rules_serve_fault_and_winner():
    bad = _shot(1, "near", landing=[5.0, 18.0])  # 落在廚房區
    assert analytics.judge({"shots": [bad], "bounces": []}, {})["reason"] == "serve_fault"
    good = _shot(1, "near", landing=[5.0, 8.0])
    r = analytics.judge({"shots": [good], "bounces": [{"frame": 10, "pos": [5.0, 8.0], "in": True}]}, {})
    assert r["winner"] == "near" and r["reason"] == "winner"
