"""同一隊的兩個人，這一拍是誰打的：不量每個人的動作，也要認得對。"""
from types import SimpleNamespace

import numpy as np
import pytest

from pickleball_analyzer import hitter, pipeline, pose
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import FAR, NEAR, Court
from pickleball_analyzer.decoder import Event

FPS, G = 25.0, 40


@pytest.fixture
def scene():
    """遠端兩個人站在一起，球在 (7, 15) 的地方被打出去。"""
    c = Camera(Court(np.array([[440, 300], [840, 300], [1000, 620], [280, 620]], float)), (1280, 720))
    at = lambda *p: (q := c.P @ np.array([*p, 1.0]))[:2] / q[2]
    boxes = {}
    for p, x in ((3, 6.0), (4, 8.5), (1, 5.0), (2, 15.0)):
        y = 14.0 if p > 2 else 30.0
        lo, hi = at(x - 1.0, y, 5.8), at(x + 1.0, y, 0.0)
        boxes[p] = np.tile([lo[0], lo[1], hi[0], hi[1]], (100, 1))
    return SimpleNamespace(c=c, at=at, boxes=boxes, cam=np.zeros(100, int), sides={1: NEAR, 2: NEAR, 3: FAR, 4: FAR})


def rally(player, pos=(7.0, 15.0, 2.0)):
    return [SimpleNamespace(events=[Event("hit", G / FPS, np.array(pos), player=player, side=FAR)])]


def body(s, wrist, elbow, shoulder=(6.0, 14.0, 4.5)):
    q = np.tile(s.at(*shoulder), (33, 1)).astype(float)
    for w, e in ((pose.L_WRI, pose.L_ELB), (pose.R_WRI, pose.R_ELB)):
        q[w], q[e] = s.at(shoulder[0], shoulder[1], 2.6), s.at(shoulder[0], shoulder[1], 3.5)  # 垂著的手
    q[pose.R_WRI], q[pose.R_ELB] = s.at(*wrist), s.at(*elbow)
    return q


def ask(s, tracks, boxes=None):
    return hitter.beside(tracks, [s.c], s.cam, np.zeros(1), boxes or s.boxes, FPS, s.sides)


def test_the_only_player_beside_the_ball_hit_it(scene):
    """解碼器說是 4 號，可是球只在 3 號身邊：不用看手就知道是 3 號。"""
    far = {**scene.boxes, 4: scene.boxes[4] + [300, 0, 300, 0]}
    tracks = rally(4)
    assert ask(scene, tracks, far) == [] and tracks[0].events[0].player == 3


def test_an_undetected_player_is_not_ruled_out(scene):
    """解碼器說是 4 號，那一瞬間剛好沒偵測到 4 號：不能因為 3 號在旁邊就改成 3 號。"""
    tracks = rally(4)
    assert ask(scene, tracks, {**scene.boxes, 4: np.full((100, 4), np.nan)}) == [] and tracks[0].events[0].player == 4


@pytest.mark.parametrize("said", [3, 4])
def test_the_swinging_hand_at_the_ball_wins(scene, said):
    """兩個人的手都在球旁邊：4 號的比較近，但是沒有動；3 號正在揮。"""
    tracks = rally(said)
    doubts = ask(scene, tracks)
    assert [d.who for d in doubts] == [[3, 4]]
    looks = {}
    for g in range(G - 2, G + 3):
        x = 5.0 + 0.55 * (g - G)  # 每格 0.55 ft ≈ 14 ft/s
        looks[g, 3] = body(scene, (x + 1.0, 15.0, 2.2), (x, 15.0, 2.6))
        looks[g, 4] = body(scene, (8.0, 15.0, 2.0), (9.0, 15.0, 2.0), (8.5, 14.0, 4.5))
    hitter.settle(doubts, looks, FPS)
    assert tracks[0].events[0].player == 3


@pytest.mark.parametrize("said", [3, 4])
def test_without_a_look_the_decoder_decides(scene, said):
    tracks = rally(said)
    hitter.settle(ask(scene, tracks), {}, FPS)
    assert tracks[0].events[0].player == said


def test_only_a_few_moments_are_looked_at(scene):
    """只看擊球前後的幾格、只看那兩個人；鏡頭切走之後的不看。"""
    cam = scene.cam.copy()
    cam[G + 2:] = -1
    want = hitter.moments(hitter.beside(rally(3), [scene.c], cam, np.zeros(1), scene.boxes, FPS, scene.sides), cam)
    assert want == {g: [3, 4] for g in range(G - 2, G + 2)}
    trk = SimpleNamespace(n=100, fps=FPS, cam=cam, dup=np.zeros(100, bool), boxes=scene.boxes, kps={}, moves={}, ball=np.tile(scene.at(7, 15, 2), (100, 1)))
    trk.dup[G] = True
    todo = pose.Crops(trk, [], 0.6, want)
    looked = {g: [m[1] for m in todo.of(g, np.zeros((720, 1280, 3), np.uint8))[0]] for g in range(100) if todo.needs(g)}
    assert looked == {G - 2: [3, 4], G - 1: [3, 4], G + 1: [3, 4]} and todo.end == G + 1


def test_a_stopped_analysis_asks_and_goes_on():
    """手機上看畫面要等，所以分析會停下來問；電腦上直接給一個函式就好。"""
    def steps():
        got = yield {5: [1, 2]}
        return got

    assert pipeline._drive(steps(), lambda want: ("看過了", want)) == ("看過了", {5: [1, 2]}) and pipeline._drive(steps()) == {}
