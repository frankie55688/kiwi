"""球場座標、相機、鏡頭變形、自動校正。"""
import numpy as np
import pytest

from pickleball_analyzer.finder import detect
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court, Lens, in_bounds, in_kitchen, service_box, zone_of
from pickleball_analyzer.synthetic import SynthCamera, _draw_net, _draw_static
from scenes import CLOSE, attempt

CAMERAS = {
    "看台": SynthCamera(),
    "圍欄": SynthCamera(position=(10, 57, 8.5), target=(10, 21, 1.0), focal=800.0),
    "角落": SynthCamera(position=(-5, 60, 11), target=(11, 20, 0.0), focal=850.0),
    "長鏡頭": SynthCamera(position=(10, 137, 30), target=(10, 21, 0.0), focal=3700.0),
}


def test_court_geometry():
    assert in_kitchen(10, 20) and not in_kitchen(10, 14)
    assert in_bounds(0, 0) and not in_bounds(-0.5, 10)
    assert zone_of(5, 40) == "near_backcourt" and zone_of(5, 25) == "near_kitchen" and zone_of(-1, 5) == "out"
    assert service_box("far", 15.0) == (0.0, 10.0, 0.0, 15.0)  # 近端右半場發球 → 對角線、廚房線之後


@pytest.mark.parametrize("name", CAMERAS)
def test_camera_recovered_from_four_corners(name):
    truth = CAMERAS[name]
    cam = Camera(Court(truth.corners()), (truth.width, truth.height))
    assert cam.focal == pytest.approx(truth.focal, rel=1e-3)
    np.testing.assert_allclose(cam.center, truth.position, atol=0.05)
    points = np.array([[3, 30, 4.0], [12, 8, 1.0], [18, 40, 9.0]])
    np.testing.assert_allclose(cam.project(points), truth.project(points), atol=0.05)


def test_lens_round_trip():
    lens = Lens(900.0, 640.0, 360.0, -0.12)
    uv = np.array([[20.0, 30.0], [640.0, 360.0], [1250.0, 700.0]])
    np.testing.assert_allclose(lens.undistort(lens.distort(uv)), uv, atol=0.01)


@pytest.mark.parametrize("name", CAMERAS)
def test_court_is_found_without_corners(name):
    """不給角點，也要自己找到球場，誤差在幾個像素內。"""
    truth = CAMERAS[name]
    image = _draw_static(truth)
    _draw_net(image, truth)
    image = np.clip(image + np.random.default_rng(0).normal(0, 3, image.shape), 0, 255).astype(np.uint8)
    found = detect(image)
    assert found.reliable
    inside = np.array([[4, 8], [16, 8], [10, 22], [4, 36], [16, 36]], float)
    error = np.linalg.norm(found.court.to_image(inside) - truth.project(np.c_[inside, np.zeros(5)]), axis=1)
    assert error.max() < 3.0


def test_court_is_found_in_random_scenes():
    """隨機的鏡位、顏色、隔壁球場、網球線、圍網……（完整的成功率用 tests/scenes.py 量）"""
    rows = [attempt(seed) for seed in range(5000, 5012)]
    assert sum(r["error"] is not None and r["error"] < CLOSE for r in rows) >= 11
