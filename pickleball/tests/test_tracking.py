"""球的連線、機位判斷：被播放器的按鈕、縮圖擋住時不能認錯。"""
import cv2
import numpy as np
import pytest

from pickleball_analyzer.ball import N_FEAT, link
from pickleball_analyzer.court import COURT_CORNERS, Court
from pickleball_analyzer.events import visible_runs
from pickleball_analyzer.pipeline import analyze_tracks
from pickleball_analyzer.players import Detection, associate, fill
from pickleball_analyzer.synthetic import SynthCamera, simulate_tracks
from pickleball_analyzer.video import CELL
from pickleball_analyzer.view import Badge, _gfx
from pickleball_analyzer.vision import Raw, find_jumps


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


# ---------------------------------------------------------------- 同一個鏡位直接跳接到下一球
COURT = Court(np.array([[620, 300], [1300, 300], [1620, 900], [300, 900]], float))
BEFORE = np.array([[6.0, 37], [14, 37], [6, 7], [14, 7]])  # 跳接前後，四個人站的地方
AFTER = np.array([[3.0, 44], [15, 30], [5, 14], [13, 1]])


def footage(cut=100, n=200, after=AFTER, spike=9000.0, covered=1.0, cam=None):
    """一段 50 fps 的畫面：第 cut 幀突然大變，那時候的人從 BEFORE 換成 after。covered：每個人身上變了幾成。"""
    def people(spots):
        feet = COURT.to_image(spots)
        return [Detection(x - 40, y - 180, x + 40, y) for x, y in feet]

    rng = np.random.default_rng(0)
    raw = Raw(50.0, n, (1920, 1080), {}, {}, {}, [], {}, [], "test")
    for g in range(0, n, 5):
        raw.people[g] = people((BEFORE if g < cut else after) + rng.normal(0, 0.2, (4, 2)))
    raw.change = {g: float(rng.uniform(700, 1300)) for g in range(1, n)}
    raw.change[cut] = spike
    h, w = 360 // CELL, 640 // CELL
    where = np.zeros((h, w), np.uint8)
    for k, d in enumerate(people(BEFORE) + people(after)):
        if k < 8 * covered:
            where[int(d.y1 / 3 / CELL):int(d.y2 / 3 / CELL) + 1, int(d.x1 / 3 / CELL):int(d.x2 / 3 / CELL) + 1] = 0.6 * CELL ** 2
    raw.where = {cut: where}
    return raw, np.zeros(n, int) if cam is None else cam, [COURT, COURT]


def test_a_jump_to_another_moment_is_found():
    assert find_jumps(*footage()) == [100]


def test_one_frame_too_many_at_the_end():
    """影片尾端多解到一格、而且那一格剛好突變：以前整個分析會當掉。"""
    raw, cam, courts = footage()
    raw.change[len(cam)] = 9000.0
    assert find_jumps(raw, cam, courts) == [100]


def test_what_is_not_a_jump():
    assert find_jumps(*footage(after=BEFORE)) == []  # 閃光燈：大家還站在原地
    assert find_jumps(*footage(spike=1500.0)) == []  # 畫面沒有突變：只是認錯人
    assert find_jumps(*footage(covered=0.4)) == []  # 跳出一大塊字幕：只蓋到一部分的人


def test_another_camera_is_a_jump_only_when_everybody_moved():
    two, fade = np.repeat([0, 1], 100), np.where(np.arange(200) // 10 == 9, -1, 0)
    assert find_jumps(*footage(cam=two)) == [100]
    assert find_jumps(*footage(cam=two, after=BEFORE + 1.5)) == []  # 現場切換：兩台的延遲不同，人會差一點
    assert find_jumps(*footage(cam=two, after=np.array([20, 44]) - BEFORE)) == []  # 第二台架在對面
    assert find_jumps(*footage(cam=fade)) == [100]  # 中間夾著 0.2 秒的轉場
    assert find_jumps(*footage(cam=fade, after=BEFORE)) == []
    wipe = np.where((np.arange(200) >= 62) & (np.arange(200) < 100), -1, 0)  # 0.8 秒的轉場，這段時間大家本來就會跑
    assert find_jumps(*footage(cam=wipe, after=BEFORE - [0, 5.5])) == [] and find_jumps(*footage(cam=wipe, after=np.array([[2.0, 26], [18, 53], [3, 18], [17, -4]]))) == [100]


def test_nothing_is_joined_across_a_jump():
    raw, cam, courts = footage()
    n = raw.n
    ball = np.column_stack([np.linspace(500, 900, n), np.full(n, 400.0)])
    assert visible_runs(ball, 20, 30) == [(0, 199)]
    assert visible_runs(ball, 20, 30, jumps=[100]) == [(0, 99), (100, 199)]
    found = associate(raw.people, {g: COURT for g in raw.people}, raw.fps, jumps=[100])
    assert sorted(found) == [1, 2, 3, 4]
    for track in found.values():
        feet, box = fill(track, n, raw.fps, cam, [100])
        before, after = min(BEFORE, key=lambda q: np.linalg.norm(q - feet[60])), min(AFTER, key=lambda q: np.linalg.norm(q - feet[140]))
        assert np.abs(feet[60:96] - before).max() < 0.6 and np.abs(feet[103:140] - after).max() < 0.6  # 沒有滑過去的中間位置


SIDE = [SynthCamera(position=(10, 137, 30), target=(10, 21, 0.0), focal=3700.0), SynthCamera(position=(34, 22, 8), target=(10, 22, 1.5), focal=470.0)]


@pytest.mark.parametrize("options", [{}, {"cams": SIDE, "delays": [0.0, 0.12]}])
def test_rallies_cut_together_are_analysed_one_by_one(options):
    """把沒在打的時間剪掉、直接接到下一球（第二種：同時換了另一台比較慢的相機）：每一拍都要和剪之前一樣，沒有一個回合跨過剪接點。"""
    d = simulate_tracks(seed=7000, n_rallies=3)
    rallies = d["gt"]["rallies"]
    if options:
        within = [r["t0"] + 0.6 * (r["t1"] - r["t0"]) for r in rallies]  # 回合中間也切換一次，才量得到兩台差多少
        d = simulate_tracks(seed=7000, n_rallies=3, **options, cuts=sorted([(a["t1"] + b["t0"]) / 2 for a, b in zip(rallies, rallies[1:])] + within))
    fps, keep, jumps, truth, at = d["fps"], [], [], [], 0
    for r in rallies:
        a, b = max(0, int((r["t0"] - 0.3) * fps)), min(len(d["traj"]), int((r["t1"] + 0.3) * fps) + 1)
        jumps += [at] if at else []
        truth.append([(at - a) / fps + h["t"] for h in d["gt"]["hits"] if r["t0"] - 1e-6 <= h["t"] <= r["t1"] + 1e-6])
        keep.append(np.arange(a, b))
        at += b - a
    k = np.concatenate(keep)
    out = analyze_tracks(d["cams"], d["traj"][k], {p: q[k] for p, q in d["feet"].items()}, fps, workers=2, cam=d["cam"][k], jumps=jumps)
    assert [len(r["shots"]) for r in out["rallies"]] == [len(t) for t in truth]
    for r, t in zip(out["rallies"], truth):
        assert np.abs(np.array([s["t"] for s in r["shots"]]) - t).max() < 0.1
