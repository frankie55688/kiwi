"""球場座標、相機、鏡頭變形、自動校正。"""
import numpy as np
import pytest

from pickleball_analyzer.finder import Hint, NoCourt, detect
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import COURT_CORNERS, Court, Lens, in_bounds, in_kitchen, service_box, zone_of
from pickleball_analyzer.synthetic import SynthCamera, _draw_net, _draw_static
from pickleball_analyzer.view import find_views
from scenes import CLOSE, attempt, error, scene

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


def test_corners_pointed_at_by_hand_snap_to_the_lines():
    """使用者指的四個角：順序不拘、手指會歪一點（畫面寬度的 0.6%）。"""
    right = 0
    for seed in range(6000, 6010):
        image, camera, _ = scene(seed)
        rng = np.random.default_rng(seed)
        corners = camera.project(np.c_[COURT_CORNERS, np.zeros(4)]) + rng.normal(0, 0.006 * image.shape[1], (4, 2))
        found = Hint(image).seat(corners[rng.permutation(4)])
        right += found.reliable and error(camera, found.court) < CLOSE
    assert right >= 9


def test_corners_without_lines_are_used_as_they_are():
    hint = Hint(np.full((720, 1280, 3), (90, 140, 75), np.uint8))
    truth = CAMERAS["看台"].corners()
    found = hint.seat(truth[[2, 0, 3, 1]])
    assert not found.reliable and np.abs(found.court.to_image(COURT_CORNERS) - truth).max() < 0.01
    assert np.abs(found.camera.center - CAMERAS["看台"].position).max() < 1  # 相機的位置也要對：在近端底線後面
    assert hint.seat([[100, 100], [500, 500], [500, 100], [300, 290]]) is None  # 凹進去的不是球場


def test_a_court_pointed_at_by_hand_is_used():
    """自動找不到時會說是哪張畫面；使用者在那張畫面上指好之後就用他的。"""
    rng = np.random.default_rng(0)
    blank = np.full((720, 1280, 3), (90, 140, 75), np.uint8)
    blank[300:420, 500:760] = (60, 60, 160)
    samples = [np.clip(blank + rng.normal(0, 3, blank.shape), 0, 255).astype(np.uint8) for _ in range(6)]
    with pytest.raises(NoCourt) as problem:
        find_views(samples)
    clean = problem.value.clean
    assert clean.shape == blank.shape
    mine = Hint(clean).seat(CAMERAS["看台"].corners())
    views = find_views(samples, fixed=(clean, mine)).views
    assert len(views) == 1 and views[0].cal is mine
