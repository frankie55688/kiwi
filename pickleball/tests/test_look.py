"""細看畫面：讀影片、逐張對齊、球員和鏡頭 → 整場一起決定方向和聲音差 → 填表；中斷之後接著做。畫面、球、人都是模擬的，模型用假的。"""
import ast
import copy
import glob
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pickleball_analyzer import ahead, cells, fast, learn, look, marks, solve, stamp, study
from pickleball_analyzer.calibrate import _theta
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court
from pickleball_analyzer.marks import UNSURE
from pickleball_analyzer.synthetic import SynthCamera, simulate_tracks

SIZE, LAG = (960, 540), 0.17
MAIN = SynthCamera(960, 540, 640.0, (10, 57.5, 10.6), (10, 18, 0.0))
LEFT = SynthCamera(960, 540, 520.0, (-19, 24, 9.5), (10, 22, 0.0))  # 架在左邊；校正分不出左右
BACK = SynthCamera(960, 540, 640.0, (10, -19.0, 13.0), (10, 26, 0.0))  # 架在另一頭的底線後面；校正也分不出是哪一頭


def theta(cam: SynthCamera, turn=False) -> np.ndarray:
    c = np.array(cam.corners())
    return _theta(Camera(Court(c[[2, 3, 0, 1]] if turn else c), SIZE))


def rally(seed, at, cuts=(), turn=False, start=0.0, cams=(MAIN, LEFT)):
    """模擬的一分 → (Raw, 標準答案)。at：在影片的第幾秒；cuts：第幾秒切到左邊的鏡頭、再切回來；turn：校正選到轉了 180 度的那一種。"""
    d = simulate_tracks(seed, n_rallies=1, cams=list(cams), cuts=list(cuts), foot_noise=0.15)
    n, r = len(d["traj"]), np.random.default_rng(seed)
    th = np.stack([theta(c, turn and k > 0) for k, c in enumerate(cams)])[d["cam"]]
    ball = [(i, *uv, 0.6) for i, uv in enumerate(d["traj"]) if np.isfinite(uv[0]) and i / d["fps"] >= start]
    ball += [(i, 700.0, 300.0, 0.7) for i in range(n)]  # 一直在那裡的鞋子
    people = []
    for i in range(0, n, 3):
        cam = d["cams"][d["cam"][i]]
        for x, y in [*(d["feet"][p][i] for p in d["feet"]), (-4.5, 22.0)]:  # 最後一個是裁判
            foot, head = cam.project([[x, y, 0], [x, y, 5.9]])
            if not np.isfinite([*foot, *head]).all() or not (0 < foot[0] < 960 and 0 < foot[1] < 540):
                continue
            h, k = foot[1] - head[1], np.zeros((17, 3))
            k[15:17] = [[foot[0] - 2, foot[1] - 0.055 * h, 0.9], [foot[0] + 2, foot[1] - 0.055 * h, 0.9]]
            people.append(np.r_[i, foot[0] - 0.2 * h, head[1], foot[0] + 0.2 * h, foot[1], 0.8 + 0.1 * r.random(), k.ravel()])
    take = np.r_[0, np.cumsum(np.diff(d["cam"]) != 0)]
    return look.Raw(at + np.arange(n) / d["fps"], SIZE, th, np.ones(n), take, np.array(ball, np.float32), np.array(people, np.float32)), d["gt"]


def sides(gt):
    return ["近端" if h["pid"] < 3 else "遠端" for h in gt["hits"]]


# ---------------------------------------------------------------- 讀影片
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="沒有 ffmpeg")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """每一張的亮度就是它的號碼（隔四階）。"""
    path = str(tmp_path_factory.mktemp("clip") / "a.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180", "-r", "60000/1001", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-qp", "4", "-pix_fmt", "yuv420p", path]
    subprocess.run(cmd, input=b"".join(np.full((180, 320), 4 * (k % 60) + 8, np.uint8).tobytes() for k in range(240)), check=True)
    return path


def number(f) -> int:
    return int(round((float(f[60:120, 100:220].mean()) - 8) / 4))


@needs_ffmpeg
def test_each_picture_knows_its_time(clip):
    got = [(t, number(f), f.shape) for t, f in look.frames(clip, 1.0, 2.0, 2, (320, 180))]
    assert 29 <= len(got) <= 31 and {s for _, _, s in got} == {(180, 320, 3)}
    assert all(abs(t - (round(t * 59.94) / 59.94)) < 2e-3 and k == round(t * 59.94) % 60 for t, k, _ in got)


@needs_ffmpeg
def test_candidates_belong_to_the_middle_picture(clip, monkeypatch):
    """找球的網路一次看三張：答案要算在中間那一張，頭尾兩張也不能漏。"""
    from pickleball_analyzer import eye, follow

    class Eye:
        quick = True
        def __init__(self, path=None, dev=None): pass
        def __call__(self, hold): return [np.array([[number(b), number(a) + 100 * number(c), 0.9]]) for a, b, c in zip(hold, hold[1:], hold[2:])]

    class People:
        quick = True
        def __init__(self, dev): pass
        def __call__(self, big, th, size): return np.full((1, 56), number(big), np.float32)

    class Follower:
        """dark：這幾張看不到球場。later：到第幾張才往回補上。"""
        dark, later = set(), {}
        def __init__(self, lib): self.th, self.keys, self._soft = [], [], []
        def feed(self, f, full):
            i = len(self.th)
            self.th.append(None if not full or i in self.dark or i in self.later else np.zeros(8))
            for k in [k for k, n in self.later.items() if n == i]:
                self.th[k] = np.zeros(8)
            if full: self.keys.append(i)
        def settled(self, i): return self.th[i] is not None or i not in self.later
        def result(self): return np.zeros((len(self.th), 8)), np.ones(len(self.th)), np.zeros(len(self.th), int)

    monkeypatch.setattr(eye, "Eye", Eye)
    monkeypatch.setattr(eye, "device", lambda: "cpu")
    monkeypatch.setattr(eye, "named", lambda dev, quick: "")
    monkeypatch.setattr(look, "People", People)
    monkeypatch.setattr(follow, "Library", lambda: None)
    monkeypatch.setattr(follow, "Follower", Follower)
    raw = look.Looker()(clip, 0.0, 0.9, 59.94, (320, 180))
    n = len(raw.t)
    assert n == 27 and raw.fps == pytest.approx(29.97, abs=0.1)
    assert [tuple(q[:2].astype(int)) for q in raw.ball] == [(i, 2 * i) for i in range(n)]
    assert [int(v) for v in raw.ball[1:-1, 2]] == [2 * i - 2 + 100 * (2 * i + 2) for i in range(1, n - 1)]
    assert [tuple(q[:2].astype(int)) for q in raw.people] == [(i, 2 * i) for i in range(0, n, 3)]
    Follower.dark, Follower.later = {9, 12}, {0: 18, 3: 18}  # 9–14 沒有球場，不用找球；0–5 到第 18 張才知道有
    for quick in (True, False):  # 一個網路一個執行緒也一樣
        Eye.quick = quick
        part = look.Looker()(clip, 0.0, 0.9, 59.94, (320, 180))
        assert np.array_equal(part.ball, raw.ball[(raw.ball[:, 0] < 9) | (raw.ball[:, 0] > 14)])
        assert part.people[:, 0].tolist() == [6, 15, 18, 21, 24]


@needs_ffmpeg
def test_an_error_in_a_helper_stops_the_looking(clip, monkeypatch):
    from pickleball_analyzer import eye, follow

    class Net:
        quick = True
        def __init__(self, *a): pass
        def __call__(self, *a): raise RuntimeError("CUDA out of memory")

    class Follower:
        def __init__(self, lib): self.th, self.keys, self._soft = [], [], []
        def feed(self, f, full):
            self.th.append(np.zeros(8))
            self.keys.append(len(self.th) - 1)
        def settled(self, i): return True

    for where, name, new in ((eye, "Eye", Net), (eye, "device", lambda: "cpu"), (eye, "named", lambda dev, quick: ""), (look, "People", Net), (follow, "Library", lambda: None), (follow, "Follower", Follower)):
        monkeypatch.setattr(where, name, new)
    with pytest.raises(RuntimeError, match="out of memory"):
        look.Looker()(clip, 0.0, 3.0, 59.94, (320, 180))


def test_the_far_half_is_shown_larger():
    a, b = look.halves(theta(MAIN), SIZE, 2.0)
    assert 1.5 < a[1] <= 2.0 and b[1] < 0.8 * a[1] and a[0][3] < b[0][3]  # 遠端的人小，放大來看
    for box, _ in (a, b):
        assert 0 <= box[0] < box[2] <= 960 and 0 <= box[1] < box[3] <= 540


def test_stored_and_read_back(tmp_path):
    raw, _ = rally(1400, 5.0)
    raw.save(str(tmp_path / "a.npz"))
    back = look.Raw.load(str(tmp_path / "a.npz"))
    assert back.by == raw.by == "" and look.Raw(**{**raw.__dict__, "by": "顯卡 X"}).save(str(tmp_path / "b.npz")) is None and look.Raw.load(str(tmp_path / "b.npz")).by == "顯卡 X"
    assert back.size == SIZE and all(np.array_equal(getattr(raw, k), getattr(back, k)) for k in ("t", "th", "ball", "people", "take"))


@needs_ffmpeg
def test_it_notes_when_the_scoreboard_is_away(tmp_path, monkeypatch):
    """計分板 1.0–1.6 秒不在畫面上：每一張都要記對。"""
    from pickleball_analyzer import eye, follow
    from pickleball_analyzer.board import Face

    rng, path, face = np.random.default_rng(1), str(tmp_path / "a.mp4"), str(tmp_path / "face.npz")
    card, crop = rng.integers(0, 255, (5, 12, 3), np.uint8).repeat(6, 0).repeat(6, 1), lambda f: f[6:48, 12:102]
    scene = lambda k: np.roll(cv2.resize(rng.integers(0, 255, (9, 16, 3), np.uint8), (320, 180), interpolation=cv2.INTER_CUBIC), k, 1)  # noqa: E731
    pictures = [scene(k) for k in range(60)]
    for k, f in enumerate(pictures):
        if not 30 <= k < 48:
            f[12:42, 20:92] = card
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x180", "-r", "30", "-i", "-", "-c:v", "libx264", "-qp", "10", "-pix_fmt", "yuv420p", path], input=b"".join(f.tobytes() for f in pictures), check=True)
    g = np.stack([cv2.resize(cv2.cvtColor(crop(f), cv2.COLOR_BGR2GRAY), (45, 21), interpolation=cv2.INTER_AREA) for f in pictures]).astype(np.float32)
    Face.of(g, (12 / 320, 6 / 180, 102 / 320, 48 / 180)).save(face)

    class Blind:
        quick = True
        def __init__(self, *a): pass
        def __call__(self, *a): return np.zeros((0, 56), np.float32) if len(a) == 3 else [np.zeros((0, 3))] * (len(a[0]) - 2)

    class Follower:
        def __init__(self, lib): self.th, self.keys, self._soft = [], [], []
        def feed(self, f, full):
            self.th.append(np.zeros(8))
            self.keys += [len(self.th) - 1] * full
        def settled(self, i): return True
        def result(self): return np.zeros((len(self.th), 8)), np.ones(len(self.th)), np.zeros(len(self.th), int)

    for where, name, new in ((eye, "Eye", Blind), (eye, "device", lambda: "cpu"), (eye, "named", lambda dev, quick: ""), (look, "People", Blind), (follow, "Library", lambda: None), (follow, "Follower", Follower)):
        monkeypatch.setattr(where, name, new)
    raw = look.Looker()(path, 0.0, 2.0, 30.0, (320, 180), board=face)
    assert raw.off.tolist() == [30 <= k < 48 for k in range(60)]
    assert look.Looker()(path, 0.0, 0.5, 30.0, (320, 180)).off is None  # 這一場沒有計分板


# ---------------------------------------------------------------- 重播：計分板不在畫面上
def join(*parts):
    """幾段 Raw 接成一段；每一段是一個（或好幾個）新的鏡頭。"""
    out = parts[0]
    for q in parts[1:]:
        n, k = len(out.t), out.take[-1] + 1
        shift = lambda v, m: v + np.r_[m, np.zeros(v.shape[1] - 1)].astype(np.float32)  # noqa: E731
        out = look.Raw(np.r_[out.t, out.t[-1] + 1 / out.fps + q.t - q.t[0]], out.size, np.vstack([out.th, q.th]), np.r_[out.support, q.support], np.r_[out.take, q.take + k],
                       np.vstack([out.ball, shift(q.ball, n)]), np.vstack([out.people, shift(q.people, n)]), "", np.r_[out.off, q.off])
    return out


def cut_out(raw, a, b, off=False):
    """第 a–b 張。off：計分板不在。"""
    pick = lambda v: (v[(v[:, 0] >= a) & (v[:, 0] < b)] - np.r_[a, np.zeros(v.shape[1] - 1)]).astype(np.float32)  # noqa: E731
    b = min(b, len(raw.t))
    return look.Raw(raw.t[a:b], raw.size, raw.th[a:b], raw.support[a:b], raw.take[a:b] - raw.take[a], pick(raw.ball), pick(raw.people), "", np.full(b - a, off))


def answers(raw, gt):
    """這一段 → (填好的格子, 每一拍)。計分板和發球那一邊都照標準答案。"""
    team = {"near": "A", "far": "B"}
    s = solve.scene(raw)
    solve.decode(s)
    side = "near" if gt["hits"][0]["pid"] < 3 else "far"
    r = {"auto": {"serve": cells.cell(team[side], "高"), "winner": cells.cell(team[gt["rallies"][0]["winner"]], "高")}}
    return cells.fill(r, [cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies], ("near", 9.0), s)


def test_what_counts_as_a_replay():
    raw, _ = rally(1400, 0.0)
    n, mark = len(raw.t), lambda take, off: look.Raw(**{**raw.__dict__, "take": take, "off": off})
    at = np.arange(n) / raw.fps
    one, two = np.zeros(n, int), (at >= 2.0).astype(int)
    assert raw.live().all() and mark(two, np.ones(n, bool)).live().all()  # 沒有記錄；從頭到尾都沒有計分板
    assert mark(one, at < 2.0).live().all() and mark(one, (at > 2.0) & (at < 4.0)).live().all()  # 沒有切鏡頭，只是計分板晚一點出現、或暫時不見
    for off in (at < 2.0, at < 1.8):  # 整個鏡頭都沒有；快切走的時候計分板先回來了
        assert (mark(two, off).live() == (at >= 2.0)).all()


def test_a_replay_is_not_part_of_the_rally():
    """現場之前、之後都插播重播：同樣的鏡頭、同樣在打球，只有計分板不在。"""
    (raw, gt), (other, _) = rally(1400, 20.0), rally(1403, 0.0)
    n, m = len(raw.t), len(other.t)
    got, shots = answers(cut_out(raw, 0, n), gt)
    want = [s["side"] for s in shots]
    assert want == sides(gt) and got["total"]["v"] == len(want) and "note" not in got
    long = join(cut_out(other, 0, m, off=True), cut_out(raw, 0, n), cut_out(other, 0, m, off=True))
    got, shots = answers(long, gt)
    assert [s["side"] for s in shots] == want and got["total"]["v"] == len(want) and "note" not in got
    long.off = None  # 不知道那是重播，就會看錯：真的要靠計分板
    assert len(solve.scene(long).shots) == 3


def test_a_replay_over_the_first_shots_is_not_guessed(monkeypatch):
    raw, gt = rally(1403, 20.0)
    n, hit = len(raw.t), [h["t"] for h in gt["hits"]]
    until = lambda k: int(raw.fps * (hit[k - 1] + hit[k]) / 2)  # noqa: E731 — 第 k 拍打完之後才回到現場
    got, shots = answers(join(cut_out(raw, 0, until(3), off=True), cut_out(raw, until(3), n)), gt)
    assert got["note"]["v"] == "重播遮住" and all(got[f]["v"] == marks.UNSURE and "重播遮住" in got[f]["why"] for f in cells.SHOTS), got
    assert [s["side"] for s in shots] == sides(gt)[3:] and {s["c"] for s in shots} == {"低"}
    got, shots = answers(join(cut_out(raw, 0, until(1), off=True), cut_out(raw, until(1), n)), gt)  # 只遮住發球：後面都看得到
    assert got["note"]["v"] == "重播遮住" and got["total"]["v"] == len(hit) and shots[0]["c"] == "低", got["total"]


def test_the_note_says_when_the_camera_was_elsewhere():
    raw, gt = rally(1403, 20.0)
    k = int(raw.fps * (gt["hits"][0]["t"] + gt["hits"][1]["t"]) / 2)
    away = cut_out(raw, 0, len(raw.t))
    away.th[:k], away.off = np.nan, None  # 還在拍別的地方
    away.ball, away.people = (v[v[:, 0] >= k] for v in (away.ball, away.people))
    got, _ = answers(away, gt)
    assert got["note"]["v"] == "切鏡頭，沒拍到發球" and got["total"]["v"] == len(gt["hits"])
    away.th[:k] = away.th[k]  # 拍到了，只是軟體沒看到球：那是軟體的問題，不寫進備註
    got, _ = answers(away, gt)
    assert "note" not in got and "沒看到發球" in got["total"]["why"]


# ---------------------------------------------------------------- 鏡頭的方向、球員
@pytest.mark.parametrize("turn", [False, True])
def test_a_camera_at_the_side_is_turned_the_right_way(turn):
    raw, gt = rally(1401, 0.0, cuts=(2.6, 5.0), turn=turn)
    cut = solve.shots(raw)
    where = solve.stand([(s.spot, len(s.rows)) for s in cut], solve.evidence(raw, cut))
    assert len(where.spots) == 2 and where.turn == [False, True] and where.sure(1) > 3
    s = solve.scene(raw, where)
    assert np.unique(s.cam).tolist() == [0, 1, 2]
    seen = [p for p in s.feet if len(s.tracks[p]) > 20]
    assert sorted(seen) == [1, 2, 3, 4]  # 裁判不算
    solve.decode(s)
    hits = [e for q in s.rallies for e in q.events if e.kind == "hit"]
    assert [{"near": "近端", "far": "遠端"}[e.side] for e in hits] == sides(gt)


def test_the_ball_and_the_serve_tell_which_way_a_camera_points():
    """球員都站在網前、左右對稱的時候，看站的位置分不出方向：要看切過去的那一下球路說不說得通，或發球的是不是計分板說的那一隊。"""
    raw, gt = rally(1401, 0.0, cuts=(2.6, 5.0))
    cut, t = solve.shots(raw), raw.t
    right = solve.stand([(s.spot, len(s.rows)) for s in cut], solve.evidence(raw, cut))
    at = (t[cut[0].rows[-1]] + t[cut[1].rows[0]]) / 2
    more = solve.rival(raw, right, 1, at)
    assert right.turn == [False, True] and more > 4 and solve.rival(raw, replace(right, turn=[False, False]), 1, at) == pytest.approx(-more)

    seen, rows = {}, []
    for k, (q, truth) in enumerate(((raw, gt), rally(1400, 20.0, cams=(BACK,)))):  # 第二分從頭到尾都從球場的另一頭拍：畫面裡近的其實是遠端
        seen[f"r{k}"] = study.Seen(q, solve.shots(q), [])  # 沒有「站的位置」這個證據
        rows.append({"id": f"r{k}", "auto": {"serve": cells.cell({"近端": "A", "遠端": "B"}[sides(truth)[0]], "高")}})

    def again(more=()):
        where, _ = study._together(list(seen.values()), np.zeros(0), more)
        for w in seen.values():
            study._solve(w, where, None, np.zeros(0))
        return where

    where, both = again(), lambda: max(seen["r0"].plays, key=lambda p: len(p.shots))
    main, side, back = (where.of(c.spot) for c in (cut[0], cut[1], seen["r1"].cut[0]))
    assert len({main, side, back}) == 3 and where.sure(main, side) == where.sure(main, back) == 0 and cells.turned_over(both(), seen["r0"].scene)
    where = study._aim(rows, seen, where, again)
    assert where.turn[main] != where.turn[side] and where.sure(main, side) >= cells.AIMED and not cells.turned_over(both(), seen["r0"].scene)
    assert where.turn[main] != where.turn[back] and where.sure(main, back) >= 2
    ends = {"近端": "near", "遠端": "far"} if not where.turn[main] else {"近端": "far", "遠端": "near"}
    assert [q["side"] for q in both().shots] == [ends[q] for q in sides(gt)]


# ---------------------------------------------------------------- 整場
FAKE = '''
"""假的 Looker：在另一個行程執行。plan.json 說看到第幾秒開始的那一分時會怎麼樣。"""
import json, os
import numpy as np
from pickleball_analyzer.look import Raw

HERE = os.path.dirname(os.path.abspath(__file__))
plan = lambda: json.load(open(os.path.join(HERE, "plan.json")))


class Looker:
    def __init__(self, dev=None, own=None):
        self.dev, self.own = dev or ("cuda" if "顯卡出錯" in plan().values() else "cpu"), own

    def again(self, old, path, a, b, fps, shape, tell):
        with open(os.path.join(HERE, "again.txt"), "a") as f:
            print(round(a), os.path.basename(self.own), file=f)
        return old

    def __call__(self, path, a, b, fps, shape, tell, board):
        tell(0.5)
        with open(os.path.join(HERE, "boards.txt"), "a") as f:
            print(board, file=f)
        what = plan().get(str(round(a))) or plan().get("*")
        if what == "當掉":
            os._exit(7)
        if what == "出錯" or what == "顯卡出錯" and self.dev == "cuda":
            raise RuntimeError("CUDA out of memory")
        with open(os.path.join(HERE, "looked.txt"), "a") as f:
            print(round(a), file=f)
        raw = Raw.load(os.path.join(HERE, f"{round(a / 20)}.npz"))
        i = np.where((raw.t > a - 0.02) & (raw.t < b + 0.02))[0]  # 只看得到交代的那一段
        only = lambda v: (v[(v[:, 0] >= i[0]) & (v[:, 0] <= i[-1])] - np.r_[i[0], np.zeros(v.shape[1] - 1)]).astype(np.float32)
        return Raw(raw.t[i], raw.size, raw.th[i], raw.support[i], raw.take[i], only(raw.ball), only(raw.people), {"cuda": "顯卡 X", "cpu": "處理器"}[self.dev])
'''


@pytest.fixture
def match(tmp_path, monkeypatch):
    """三分的比賽：第一分只有主鏡頭；聲音晚 0.17 秒。模型是假的，看過哪幾段都記下來。"""
    seeds = {0: (1400, {}), 1: (1401, {"cuts": (2.6, 5.0), "turn": True}), 2: (1403, {})}
    made = {k: rally(s, 20.0 * k, **kw) for k, (s, kw) in seeds.items()}
    team = lambda side: "A" if side == "近端" else "B"
    rows, clicks = [], [3.3, 27.7, 55.5]
    for k, (raw, gt) in made.items():
        hits = [20.0 * k + h["t"] for h in gt["hits"]]
        clicks += [h + LAG for h in hits]
        won = team({"near": "近端", "far": "遠端"}[gt["rallies"][0]["winner"]])
        auto = {"start": {"v": hits[0] + 1, "c": "中"}, "end": {"v": hits[-1] + 1, "c": "中"}, "serve": {"v": team(sides(gt)[0]), "c": "高"}, "winner": {"v": won, "c": "高"}, "new_game": {"v": False, "c": "高"}}
        rows.append({"id": f"r{k}", "auto": auto, "shots": [], "play": [float(raw.t[0]), float(raw.t[-1])], "heard": []})
    video = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    [w.write(np.zeros((540, 960, 3), np.uint8)) for _ in range(3)]
    w.release()
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "fake_looker.py").write_text(FAKE, encoding="utf-8")
    (fake / "plan.json").write_text("{}")
    [raw.save(str(fake / f"{k}.npz")) for k, (raw, _) in made.items()]
    looked = lambda: [int(q) for q in (fake / "looked.txt").read_text().split()] if (fake / "looked.txt").exists() else []
    looked.plan = lambda **kw: (fake / "plan.json").write_text(json.dumps({k.strip("_").replace("all", "*"): v for k, v in kw.items()}))
    monkeypatch.setattr(ahead, "LOOKER", "fake_looker:Looker")
    monkeypatch.setenv("PYTHONPATH", str(fake))
    monkeypatch.setattr(study, "cut", lambda path, tell=None, face=None: json.loads(json.dumps({"rallies": rows, "length": 70.0, "note": [], "board": {"box": [0, 0, 1, 1], "dots": True}, "changes": [], "clicks": sorted(clicks)})))
    monkeypatch.setattr(study, "_models", lambda: {"找球": "假的"})
    return video, str(tmp_path / "out"), looked, {k: gt for k, (_, gt) in made.items()}


def test_a_match_from_start_to_finish(match):
    video, out, looked, truth = match
    told = []
    found = study.study(video, out, told.append)
    assert looked() == [0, 20, 40] and found["about"]["stages"] == ["cut", "look"]
    assert len(found["note"]) == 1 and f"{SIZE[1]}p" in found["note"][0]  # 畫質低：要提醒
    f = [d["f"] for d in told if d.get("stage") == "look"]
    assert sum("found" in d for d in told) == 5 and f == sorted(f) and f[-1] < 1  # 每看完一分就更新
    for k, r in enumerate(found["rallies"]):
        gt = truth[k]["hits"]
        assert r["looked"] and r["auto"]["total"]["v"] == len(gt), k
        assert [s["side"] for s in r["shots"]] == sides(truth[k])
        assert r["window"][0] <= r["play"][0] <= r["auto"]["start"]["v"] <= r["auto"]["end"]["v"] <= r["play"][1] <= r["window"][1]
    assert found["about"]["measured"]["聲音比畫面晚"] in ("0.16 秒", "0.17 秒", "0.18 秒")
    sheet = marks.refresh(marks.fresh(), found["rallies"], found["about"], found["teams"])
    assert [r["final"]["total"] for r in marks.shown(sheet)["rallies"]] == [len(truth[k]["hits"]) for k in truth]


SOLVED = {}


@pytest.fixture
def swift(monkeypatch):
    """同一分、同樣的條件只算一次球路：試的是流程。"""
    real = study._plays

    def plays(s, *sound):
        k = (round(float(s.t[0])), len(s.t), repr(s.where.turn), *(round(v, 2) for v in sound[1:]))
        if k not in SOLVED:
            SOLVED[k] = copy.deepcopy((real(s, *sound), {q: v for q, v in vars(s).items() if q != "where"}))
        got, now = copy.deepcopy(SOLVED[k])
        vars(s).update(now)
        return got

    monkeypatch.setattr(study, "_plays", plays)


@pytest.mark.parametrize("good", [True, False])
def test_a_long_match_first_practises_on_itself(match, swift, monkeypatch, good):
    """整場比賽：先看幾分，用自己的畫面練過認球再看全部。看過的只重新找球；沒有練得比較好就用原來的，不用重看；做過一次就不再練。"""
    video, out, looked, truth = match
    asked, told, again = [], [], os.path.join(os.path.dirname(video), "fake", "again.txt")

    def fake(seen, held, path, shape, fps, file, tell):
        asked.append((sorted(seen), held, path))
        tell(1.0)
        if good:
            for f in (file, file[:-4] + ".onnx"):
                open(f, "wb").close()
        return {"better": good, "say": "練過了"}

    monkeypatch.setattr(learn, "learn", fake)
    monkeypatch.setattr(learn, "possible", lambda: True)
    monkeypatch.setattr(fast, "ready", lambda f: os.path.isfile(f))
    [monkeypatch.setattr(study, k, v) for k, v in (("PLENTY", 3), ("FIRST", 2), ("HELD", 2))]
    found = study.study(video, out, told.append)
    assert asked == [([0, 1], [1], video)] and looked() == [0, 40, 20]  # 先看第一、三分，再看剩下的
    assert (open(again).read().split("\n")[:-1] if os.path.exists(again) else []) == (["0 ball_eye.npz", "40 ball_eye.npz"] if good else [])
    assert found["about"]["measured"]["認球先練習"] == "練過了" and [r["auto"]["total"]["v"] for r in found["rallies"]] == [len(truth[k]["hits"]) for k in truth]
    steps = [d["f"] for d in told if d.get("stage") == "learn"]
    assert steps == sorted(steps) and steps[-1] == 1.0 and [d["stage"] for d in told if "stage" in d][-1] == "look"
    monkeypatch.setattr(study, "code", lambda: "新的")  # 只改了判斷的方法：不用再看、再練
    study.study(video, out)
    assert len(asked) == 1 and looked() == [0, 40, 20]
    monkeypatch.setattr(study, "_models", lambda: {"找球": "新的"})
    study.study(video, out)
    assert len(asked) == 2 and looked() == [0, 40, 20] * 2


def test_practice_that_breaks_does_not_stop_the_match(match, swift, monkeypatch):
    video, out, looked, truth = match
    monkeypatch.setattr(learn, "learn", lambda *a: 1 / 0)
    monkeypatch.setattr(learn, "possible", lambda: True)
    monkeypatch.setattr(study, "PLENTY", 3)
    found = study.study(video, out)
    assert "出錯" in found["about"]["measured"]["認球先練習"] and [r["auto"]["total"]["v"] for r in found["rallies"]] == [len(truth[k]["hits"]) for k in truth]


def test_one_rally_that_fails_does_not_spoil_the_others(match, monkeypatch):
    """第二分算到一半出錯：只有那一分填「無法判斷」，後面的照樣做完，整場也不會停在最後一步。"""
    video, out, looked, truth = match
    fill, solved = study.cells.fill, study._solve
    for name, broken in (("fill", lambda r, *a: 1 / 0 if r["id"] == "r1" else fill(r, *a)), ("_solve", None)):
        with monkeypatch.context() as m:
            if name == "fill":
                m.setattr(study.cells, "fill", broken)
            else:  # 最後一起重算的時候才出錯
                m.setattr(study, "_solve", lambda w, *a: 1 / 0 if len(w.plays) and abs(w.raw.t[0] - 20) < 1 else solved(w, *a))
            shutil.rmtree(out, ignore_errors=True)
            found = study.study(video, out)
        bad = found["rallies"][1]["auto"]
        assert bad["total"]["v"] == UNSURE and "出錯" in bad["total"]["why"] and bad["serve"]["v"] in ("A", "B") and found["rallies"][1]["shots"] == []
        assert [found["rallies"][k]["auto"]["total"]["v"] for k in (0, 2)] == [len(truth[k]["hits"]) for k in (0, 2)] and all(r["looked"] for r in found["rallies"])


def test_a_match_analyzed_on_another_computer_only_needs_the_video(match, monkeypatch):
    """別台電腦算好的一場只差影片：下載到同一部就直接用；換了程式、或下載到的不一樣長，就要重算。"""
    video, out, looked, _ = match
    link, store, told = "https://youtu.be/abcdefghijk?t=3", os.path.join(out, "found.json"), []
    found = study.study(video, out)
    done = json.loads(json.dumps({**found, "length": 0.1, "about": {**found["about"], "video": {"link": "abcdefghijk"}}}))
    monkeypatch.setattr(study, "fetch", lambda *a, **k: SimpleNamespace(path=video, title="一場比賽"))

    def again(**about):
        told.clear()
        with open(store, "w") as f:
            json.dump({**done, "length": about.pop("length", 0.1), "about": {**done["about"], **about}}, f)
        return study.study(link, out, told.append)

    assert again() == done and {"found": 1} in told and any(d.get("title") == "一場比賽" for d in told) and not any(d.get("stage") in ("cut", "look") for d in told)
    for other in ({"length": 9.0}, {"code": "舊版"}, {"video": {"link": "kjihgfedcba"}}):
        assert again(**other)["about"]["video"]["bytes"] == os.path.getsize(video) and any(d.get("stage") == "cut" for d in told)


def test_the_viewer_is_told_what_the_scoreboard_looks_like(match, monkeypatch):
    """切分的時候存下計分板的樣子，細看的時候要用；重新切分又找不到計分板，就不能用舊的。"""
    video, out, looked, _ = match
    monkeypatch.setattr(study, "_solve", lambda *a: None)
    cut, told = study.cut, os.path.join(os.path.dirname(video), "fake", "boards.txt")

    def with_board(path, tell=None, face=None):
        with open(face, "wb") as f:
            f.write(b"x")
        return cut(path)

    monkeypatch.setattr(study, "cut", with_board)
    study.study(video, out)
    where = os.path.join(out, study.BOARD)
    assert open(told).read().split("\n")[:-1] == [os.path.abspath(where)] * 3
    monkeypatch.setattr(study, "cut", cut)
    monkeypatch.setattr(study, "_models", lambda: {"找球": "新的"})
    study.study(video, out)
    assert open(told).read().split("\n")[3:-1] == ["None"] * 3 and not os.path.exists(where)


@pytest.mark.parametrize("stop", [False, True])
def test_a_rally_the_window_cuts_off_is_looked_at_again(match, monkeypatch, stop):
    """聲音只聽到一半，要看的那一段前後都太短：看完發現被切斷了，就放大範圍再看一次。stop：再看之前程式被關掉，下次接著做。"""
    video, out, looked, truth = match
    cut, h = study.cut, [20 + q["t"] for q in truth[1]["hits"]]

    def narrow(path, tell=None, face=None):
        d = cut(path)
        r = d["rallies"][1]
        r["room"], r["play"] = r["play"], [round((h[1] + h[2]) / 2, 2), round((h[-3] + h[-2]) / 2, 2)]
        return d

    monkeypatch.setattr(study, "cut", narrow)
    if stop:
        real = study._wider
        monkeypatch.setattr(study, "_wider", lambda r, *a: real(r, *a) and (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            study.study(video, out)
        monkeypatch.setattr(study, "_wider", real)
    found = study.study(video, out)
    assert sorted(looked()) == sorted([0, round((h[1] + h[2]) / 2), 40, 20]) and [r["auto"]["total"]["v"] for r in found["rallies"]] == [len(truth[k]["hits"]) for k in truth]
    r = found["rallies"][1]
    assert r["again"] == 1 and r["window"] == r["room"] and all(q["looked"] for q in found["rallies"])


def test_looking_wider_comes_to_an_end():
    r = {"window": [100.0, 120.0], "room": [70.5, 300.0]}
    assert not study._wider(r, (False, False), 600.0) and study._wider(r, (True, False), 600.0) and r["window"] == [80.0, 120.0]
    assert study._wider(r, (True, True), 600.0) and r["window"] == [70.5, 160.0] and not study._wider(r, (True, True), 600.0)
    assert not study._wider({"window": [71.0, 299.5], "room": [70.5, 300.0]}, (True, True), 300.0)  # 已經沒有地方可以多看


def test_an_interrupted_analysis_goes_on(match, monkeypatch):
    video, out, looked, truth = match
    part = study.study(video, out, only=[1])
    assert looked() == [0] and [bool(r.get("looked")) for r in part["rallies"]] == [True, False, False] and "total" not in part["rallies"][1]["auto"]
    whole = study.study(video, out)
    assert looked() == [0, 20, 40]  # 看過的不重看
    again = study.study(video, out)
    assert looked() == [0, 20, 40] and again == whole
    monkeypatch.setattr(study, "_models", lambda: {"找球": "新的"})  # 換了模型：全部重看
    study.study(video, out)
    assert looked() == [0, 20, 40] * 2


def test_one_bad_rally_does_not_stop_the_rest(match, monkeypatch):
    video, out, looked, truth = match
    real = solve.scene
    monkeypatch.setattr(solve, "scene", lambda raw, where=None: (_ for _ in ()).throw(RuntimeError("壞掉")) if 19 < raw.t[0] < 21 else real(raw, where))
    found = study.study(video, out)
    got = [r["auto"]["total"] for r in found["rallies"]]
    assert got[1]["v"] == marks.UNSURE and got[1]["why"] and [got[k]["v"] for k in (0, 2)] == [len(truth[k]["hits"]) for k in (0, 2)]


def wrong(found) -> list[bool]:
    return ["程式出錯" in r["auto"]["total"].get("why", "") for r in found["rallies"]]


@pytest.mark.parametrize("what", ["出錯", "當掉"])
def test_a_rally_that_cannot_be_viewed_does_not_stop_the_rest(match, monkeypatch, what):
    video, out, looked, _ = match
    monkeypatch.setattr(study, "_solve", lambda *a: None)  # 這裡只看有沒有接著做，不用推算球路
    looked.plan(_20=what)
    found = study.study(video, out)  # 當掉：整個行程不見了，重開一個接著看
    assert looked() == [0, 40] and wrong(found) == [False, True, False] and found["rallies"][1]["auto"]["total"]["v"] == marks.UNSURE


def test_a_computer_that_cannot_run_it_says_so(match, monkeypatch):
    """每一分都一開就當掉：是電腦的問題。不能把每一分都填成「無法判斷」就說分析好了。"""
    video, out, looked, _ = match
    monkeypatch.setattr(study, "_solve", lambda *a: None)
    looked.plan(all="當掉")
    with pytest.raises(RuntimeError, match="代碼 7"):
        study.study(video, out)
    looked.plan()
    assert not any(wrong(study.study(video, out))[2:]) and looked()[-1] == 40  # 修好之後再試一次


def test_the_viewer_stops_when_the_program_is_gone(match):
    p = subprocess.Popen([sys.executable, "-m", "pickleball_analyzer.ahead", ahead.LOOKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert p.poll() is None
    p.stdin.close()
    assert p.wait(20) == 0
    p.stdout.close()


def test_every_module_that_decides_an_answer_is_in_the_record():
    """study 用到的每一個程式檔都要算進識別碼，不然改了判斷、舊的答案不會重算。"""
    here = os.path.dirname(study.__file__)
    names = {os.path.basename(f)[:-3] for f in glob.glob(os.path.join(here, "*.py"))}

    def uses(name):
        with open(os.path.join(here, name + ".py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        return {q for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level for q in ([n.module.split(".")[0]] if n.module else [a.name for a in n.names])} & names

    seen, todo = set(), {"study", "look"}
    while todo:
        name = todo.pop()
        seen.add(name)
        todo |= uses(name) - seen
    assert seen - {"ahead", "fetch", "marks", "stamp"} == set(stamp.JUDGES)  # 這幾個只負責開行程、下載、存檔、算識別碼


def test_a_graphics_card_that_gives_up_is_replaced_by_the_processor(match):
    video, out, looked, truth = match
    looked.plan(_20="顯卡出錯")
    found = study.study(video, out)
    assert looked() == [0, 20, 40] and [r["auto"]["total"]["v"] for r in found["rallies"]] == [len(truth[k]["hits"]) for k in truth]
    assert found["about"]["measured"]["看畫面用"] == "處理器、顯卡 X"  # 第一分用顯卡，之後用處理器


def test_a_graphics_card_is_only_used_when_it_can_really_compute(monkeypatch):
    torch = pytest.importorskip("torch")
    from pickleball_analyzer import eye

    real, ones = eye.device(), torch.ones
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "ones", lambda *a, device=None, **k: ones(*a, **k))
    assert eye.device() == "cuda"
    monkeypatch.setattr(torch, "ones", lambda *a, device=None, **k: (_ for _ in ()).throw(RuntimeError("no kernel image is available")) if device == "cuda" else ones(*a, **k))
    assert eye.device() == ("cpu" if real != "mps" else "mps") and eye.named("cpu").startswith("處理器（PyTorch")


def test_without_the_models_only_the_cutting_is_done(match, monkeypatch):
    video, out, looked, _ = match
    monkeypatch.setattr(study, "_models", dict)
    found = study.study(video, out)
    assert looked() == [] and found["about"]["stages"] == ["cut"] and any("模型檔" in q for q in found["note"])
