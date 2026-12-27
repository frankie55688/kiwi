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


def test_a_close_up_that_slowly_becomes_the_whole_court(monkeypatch):
    """同一顆鏡頭先拍特寫，好幾秒之後才慢慢拉開：中間沒有切換，拉開以後也要找得到球場；而且不能每一張都從頭找（很慢）。"""
    r, real, tried = np.random.default_rng(5), follow.detect, []
    monkeypatch.setattr(follow, "detect", lambda f: (tried.append(1), real(f))[1])
    f = follow.Follower()
    for k in range(220):
        f.feed(shot(Cam(SIZE, 625 * 8 ** (1 - np.clip((k - 120) / 50, 0, 1)), (10.1, 57.5, 10.6), (10, 30, 3)), k, r), k % 3 == 0)
    th, support, take = f.result()
    assert (take == 0).all() and not np.isfinite(th[:100, 0]).any()
    assert np.isfinite(th[185:, 0]).all() and np.linalg.norm(follow.center(th[200]) - [10.1, 57.5, 10.6]) < 1.0
    assert len(tried) <= 9


@pytest.mark.parametrize("hidden", [None, 2])
def test_a_court_that_only_matches_lengthwise_is_noticed_and_put_right(monkeypatch, hidden):
    """切鏡頭那一刻對歪了：場地前後差了一截，直的線還是對得上，橫的線全都沒對上。之後要自己發現，前面那幾張也要改回來。
    hidden：中間有一張完全看不到線（被人擋住），那一張和它前面的也都要改。"""
    r, cams = np.random.default_rng(5), [side(k) for k in range(24)]
    pictures = [shot(c, k, r) for k, c in enumerate(cams)]
    f = follow.Follower()
    for p in pictures[:2]:
        f.feed(p)
    right = f.th[1]
    turned = flipped(right, cams[1])
    wrong = right.copy()
    wrong[4:7] = -(cv2.Rodrigues(right[1:4])[0] * follow._FLIP) @ (follow.center(right) + [0, 2.1, 0])
    monkeypatch.setattr(follow.Follower, "_find", lambda self, frame, soft, t: follow.lock(soft, wrong, (), 1.0))

    def off(th, k):
        g = np.array([20, 44, 0]) - GRID * [1, 1, 0] if turned else GRID
        a, b = follow._project(th, g, SIZE), cams[k].project(GRID)
        on = (b > 0).all(1) & (b < SIZE).all(1)
        return float(np.linalg.norm(a - b, axis=1)[on].max())

    white = follow.line_image
    f = follow.Follower()
    for k in range(4):
        monkeypatch.setattr(follow, "line_image", (lambda q: white(q) * 0) if k == hidden else white)
        f.feed(pictures[k])
    assert min(off(f.th[k], k) for k in range(4)) > 30 and max(f.support) < 0.5  # 一開始真的卡住了，而且自己知道不可靠
    for k in range(4, 24):
        f.feed(pictures[k])
    th, support, _ = f.result()
    clear = [k for k in range(24) if k != hidden]
    assert max(off(th[k], k) for k in clear) < 2.5 and support[clear].min() > 0.7
    assert hidden is None or off(th[hidden], hidden) < 12 and support[hidden] == 0  # 沿用隔壁那一張的，而且記著不可靠


def test_a_new_answer_is_not_mistaken_for_a_moving_camera(monkeypatch):
    """追到一半換成另一個校正（鏡頭變形不一樣）：那是答案變了，不是鏡頭在動。下一張從新的答案接著追，不可以照這個差距一直往前猜，越猜越歪。"""
    r, cams = np.random.default_rng(5), [side(k) for k in range(30)]
    monkeypatch.setattr(follow, "SURE", 1.01)  # 每 5 張都去找更好的答案

    def better(self, soft, t, now):
        if self._age != 10:
            return now
        th = now.th.copy()
        th[7] += 0.04
        return follow.lock(soft, th, follow.WIDE, 1.0)

    monkeypatch.setattr(follow.Follower, "_better", better)
    f = follow.Follower()
    for k, c in enumerate(cams):
        f.feed(shot(c, k, r))
    bend = np.array([q[7] for q in f.th[8:]])
    assert bend[2] == pytest.approx(bend[1] + 0.04) and np.ptp(bend[2:]) < 1e-9
