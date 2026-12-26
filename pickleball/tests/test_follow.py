"""鏡頭會轉、會拉近的轉播：每一張畫面的球場都要對，換算到「朝向固定的虛擬相機」之後球的位置也要對。"""
import cv2
import numpy as np
import pytest

from scenes import GRID, Cam, lines, net, rect

from pickleball_analyzer import follow

SIZE = (960, 540)


def shot(cam: Cam, k: int, r) -> np.ndarray:
    img = np.full((SIZE[1], SIZE[0], 3), (70, 90, 60), np.uint8)
    img[:120] = (90, 80, 80)
    rect(img, cam, -9, -12, 29, 56, (120, 80, 50), sub=30)
    rect(img, cam, 0, 0, 20, 44, (150, 95, 40), sub=30)
    lines(img, cam, 0, 0, (245, 245, 245))
    net(img, cam, 0, 0, np.random.default_rng(0))
    for i, (x, y) in enumerate(((5, 41), (15, 40), (6, 3), (14, 5))):  # 走動的人，會擋住線
        a, b = cam.project([[x + 2 * np.sin(k / 15 + i), y, 0], [x + 2 * np.sin(k / 15 + i), y, 5.7]])
        if np.isfinite([*a, *b]).all():
            t = abs(a[1] - b[1])
            cv2.ellipse(img, (int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2)), (max(2, int(t * .16)), max(2, int(t * .5))), 0, 0, 360, (40 + 40 * i, 60, 200 - 40 * i), -1)
    return np.clip(img + r.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def main(k):
    return Cam(SIZE, 625, (10.1, 57.5, 10.6), (10, 18, 0))


def side(k):  # 一邊轉、一邊拉近、一邊慢慢往左移
    s = np.sin(k / 28)
    return Cam(SIZE, 520 + 90 * s, (40 - k / 45, 18 + k / 30, 9.5), (9 + s, 22 + 5 * s, 0))


@pytest.fixture(scope="module")
def seen():
    """固定鏡頭 → 觀眾 → 會動的鏡頭 → 切回固定鏡頭。"""
    r = np.random.default_rng(3)
    crowd = cv2.resize(r.integers(0, 255, (27, 48, 3), np.uint8), SIZE, interpolation=cv2.INTER_CUBIC)
    plan = [(main, 30), (None, 12), (side, 96), (main, 24)]
    f, cams, truth = follow.Follower(), [], []
    for n, (cam, count) in enumerate(plan):
        for k in range(count):
            c = cam(k) if cam else None
            f.feed(shot(c, k, r) if c else crowd, len(cams) % 3 == 0)
            cams.append(c)
            truth.append(n)
    return f.result(), cams, np.array(truth)


def flipped(th: np.ndarray, cam: Cam) -> bool:
    """球場轉 180 度長得一樣，校正可能選到另一種。"""
    return np.linalg.norm(follow.center(th) - cam.pos) > 5


def test_every_picture_gets_its_own_court(seen):
    (th, support, take), cams, truth = seen
    assert [int(q) for q in np.unique(take)] == [0, 1, 2, 3] and (take == truth).all()  # 切鏡頭的那一張就換號碼
    assert not np.isfinite(th[truth == 1]).any()  # 觀眾：不可以硬湊出球場
    for n, least in ((0, 1.0), (2, 0.95), (3, 1.0)):
        at = np.where(truth == n)[0]
        ok = [i for i in at if np.isfinite(th[i, 0])]
        assert len(ok) >= least * len(at)
        off = []
        for i in ok:
            g = np.array([20, 44, 0]) - GRID * [1, 1, 0] if flipped(th[i], cams[i]) else GRID
            a, b = follow._project(th[i], g, SIZE), cams[i].project(GRID)
            on = (b > 0).all(1) & (b < SIZE).all(1)
            off.append(np.linalg.norm(a - b, axis=1)[on].max())
        assert np.median(off) < 1.0 and np.quantile(off, 0.95) < 2.0  # 像素（寬 960）；15 個點裡最差的那個


def test_the_ball_stays_on_a_smooth_path_when_the_camera_turns(seen):
    """把每一張的球換到虛擬相機：和「真的球用那一張的投影矩陣算出來的位置」一樣；腳換到球場座標也對。"""
    (th, _, _), cams, truth = seen
    at = [i for i in np.where(truth == 2)[0] if np.isfinite(th[i, 0])]
    out, jitter = follow.steady([th[i] for i in at], SIZE, 30.0)
    P, _, move = follow.virtual(out, SIZE)
    assert jitter < 0.2
    turn = flipped(out[0], cams[at[0]])
    ball = np.column_stack([np.linspace(4, 16, len(at)), np.linspace(40, 6, len(at)), 3 + 6 * np.sin(np.linspace(0, np.pi, len(at)))])
    feet = np.array([[6, 36, 0], [15, 30, 0], [5, 8, 0], [13, 14, 0.0]])
    miss, far = [], []
    for k, i in enumerate(at):
        X = ball[k] if not turn else np.array([20, 44, 0]) + ball[k] * [-1, -1, 1]
        q = P[k] @ np.r_[X, 1]
        miss.append(np.linalg.norm(move(k, cams[i].project([ball[k]]))[0] - q[:2] / q[2]))
        g = follow.ground(out[k], cams[i].project(feet), SIZE)
        far.append(np.linalg.norm((np.array([20, 44]) - g if turn else g) - feet[:, :2], axis=1).max())
    assert np.median(miss) < 1.2 and max(miss) < 4.0  # 像素（寬 960）
    assert np.median(far) < 0.25 and max(far) < 0.8  # 呎


def test_a_camera_seen_before_is_found_at_once(seen):
    """第二次切回同一個鏡頭：第一張就有球場，不用重新找。"""
    (th, support, _), _, truth = seen
    first = np.where(truth == 3)[0][0]
    assert np.isfinite(th[first, 0]) and support[first] > 0.6
