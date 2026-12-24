"""球的連線、機位判斷：被播放器的按鈕、縮圖擋住時不能認錯。"""
import cv2
import numpy as np
import pytest

from pickleball_analyzer.ball import N_FEAT, link
from pickleball_analyzer.view import Badge, _gfx


def candidates(paths, n):
    """paths：[{幀: (x, y)}] → 每一幀的候選。"""
    out = []
    for f in range(n):
        c = np.zeros((sum(f in p for p in paths), N_FEAT), np.float32)
        c[:, :2] = [p[f] for p in paths if f in p] or np.zeros((0, 2))
        out.append(c)
    return out


def test_a_picture_the_ball_could_not_have_reached_is_not_the_ball():
    """發球那一刻球被擋住，畫面另一角的縮圖看起來像球：不能把它接進球的軌跡。"""
    drop = {f: (614.0, 400.0 + 0.2 * f * f) for f in range(10)}
    lure = {f: (881.0, 540.0) for f in range(10, 16)}
    away = {f: (505.0 - 7.0 * (f - 22), 231.0 - 6.0 * (f - 22) + 0.25 * (f - 22) ** 2) for f in range(22, 45)}
    cands = candidates([drop, lure, away], 45)
    score = [np.array([2.8 if f in lure else 3.7] * len(c)) for f, c in enumerate(cands)]
    got = {f for f, k in enumerate(link(cands, score, 50.0, 160.0)) if k >= 0}
    assert got == set(drop) | set(away)


def test_a_new_ball_somewhere_else_is_fine_after_a_pause():
    """一球打完，隔兩秒從別的地方發下一球：位置跳很遠是正常的。"""
    a = {f: (100.0 + 9 * f, 300.0) for f in range(20)}
    b = {f: (1200.0 - 9 * (f - 80), 700.0) for f in range(80, 100)}
    cands = candidates([a, b], 100)
    got = {f for f, k in enumerate(link(cands, [np.full(len(c), 3.5) for c in cands], 30.0, 160.0)) if k >= 0}
    assert got == set(a) | set(b)


@pytest.mark.parametrize("shade, live", [(0.55, True), (1.0, False)])
def test_player_controls_over_the_scoreboard_are_not_a_replay(shade, live):
    """記分板看不到了：旁邊的背景也跟著變暗 → 播放器的標題蓋在上面；背景沒變 → 是重播。"""
    rng = np.random.default_rng(1)
    clean = cv2.GaussianBlur(rng.integers(40, 230, (270, 480, 3), np.uint8), (0, 0), 6)
    clean = cv2.normalize(clean, None, 60, 220, cv2.NORM_MINMAX)
    board = rng.integers(0, 255, (30, 110, 3), np.uint8)
    shown = clean.copy()
    shown[10:40, 10:120] = board
    badge = Badge((10, 10, 120, 40), _gfx(shown)[10:40, 10:120].astype(np.float32))
    frame = np.clip(clean * np.linspace(shade, 1.0, 270)[:, None, None], 0, 255).astype(np.uint8)
    cv2.putText(frame, "A video title", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    assert badge.shown(_gfx(shown)) and not badge.shown(_gfx(frame))
    assert badge.veiled(_gfx(frame), _gfx(clean)) == live
