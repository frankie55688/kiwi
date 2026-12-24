"""疊在原影片上要用的兩份資料：每一段是哪個機位、相機晃動時畫面怎麼搬回來。"""
import numpy as np
import pytest

from pickleball_analyzer.pipeline import moves, shown

W, H = 1920, 1080


def shake(n, seed=0, size=25.0, fps=60.0, fast=4.0):
    """手持的晃動：每一幀的 3×3 矩陣（這一幀的像素 → 參考畫面的像素）。fast：最快每秒晃幾次。"""
    rng, t = np.random.default_rng(seed), np.arange(n) / fps
    wave = lambda a: sum(a * rng.uniform(0.2, 1) * np.sin(2 * np.pi * rng.uniform(0.3 * fast / 4, fast) * t + rng.uniform(0, 7)) for _ in range(4)) / 2
    dx, dy, turn, zoom, px, py = wave(size), wave(size), wave(0.008), 1 + wave(0.006), wave(2e-6), wave(2e-6)
    out = {}
    for g in range(n):
        c, s = zoom[g] * np.cos(turn[g]), zoom[g] * np.sin(turn[g])
        out[g] = np.array([[c, -s, dx[g]], [s, c, dy[g]], [px[g], py[g], 1]])
    return out


def back(keys, g):
    """檢視器的做法：兩筆之間直線內插四個角的位移，再由四個角決定整張畫面的搬法。"""
    k = np.array(keys, float)
    d = np.array([np.interp(g, k[:, 0], k[:, 1 + j]) for j in range(8)]).reshape(4, 2) / 10
    a, b, rows, rhs = np.array([[0, 0], [W, 0], [W, H], [0, H]], float), None, [], []
    b = a + d
    for (x, y), (u, v) in zip(a, b):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return np.append(np.linalg.solve(np.array(rows), np.array(rhs)), 1).reshape(3, 3)


def warp(m, p):
    q = np.c_[p, np.ones(len(p))] @ m.T
    return q[:, :2] / q[:, 2:]


def test_cut_boundaries_fall_between_frames():
    cam = np.r_[np.zeros(100), np.ones(50), np.full(20, -1), np.zeros(30)].astype(int)
    fps, table = 50.0, None
    table = shown(cam, fps)
    assert [c for _, c in table] == [0, 1, -1, 0]
    when = np.array([t for t, _ in table])
    for g in range(len(cam)):  # 用影片時間去查，每一幀都要查到自己的機位；時間差半幀以內都不能錯
        for off in (-0.4, 0.0, 0.4):
            t = max(0.0, (g + off) / fps)
            assert table[int(np.searchsorted(when, t, side="right")) - 1][1] == cam[g]


def test_still_camera_needs_no_moves():
    assert moves({}, np.zeros(10, int), (W, H)) is None


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("fast", [4.0, 0.5])
def test_shaking_camera_is_put_back(seed, fast):
    raw, n = shake(300, seed, fast=fast), 300
    keys = moves(raw, np.zeros(n, int), (W, H))
    rng = np.random.default_rng(seed)
    p = rng.uniform([0, 0], [W, H], (60, 2))
    err = [np.abs(warp(back(keys, g), p) - warp(raw[g], p)).max() for g in range(n)]
    assert max(err) < 0.6 and np.median(err) < 0.3  # 像素
    if fast < 1:  # 慢慢移動的時候，能用直線帶過的就不必每一幀都記
        assert len(keys) < 0.35 * n


def test_moves_skip_replays_and_missing_frames():
    raw = {g: m for g, m in shake(120).items() if g < 60}
    cam = np.r_[np.zeros(60), np.full(30, -1), np.zeros(30)].astype(int)
    keys = moves(raw, cam, (W, H))
    frames = [k[0] for k in keys]
    assert frames == sorted(set(frames)) and not any(60 <= g < 90 for g in frames)
    assert all(k[1:] == [0] * 8 for k in keys if k[0] >= 90)  # 沒有動的那一段
