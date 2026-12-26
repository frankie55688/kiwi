"""細看畫面：讀影片、逐張對齊、球員和鏡頭 → 整場一起決定方向和聲音差 → 填表；中斷之後接著做。畫面、球、人都是模擬的，模型用假的。"""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from pickleball_analyzer import look, marks, solve, study
from pickleball_analyzer.calibrate import _theta
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court
from pickleball_analyzer.synthetic import SynthCamera, simulate_tracks

SIZE, LAG = (960, 540), 0.17
MAIN = SynthCamera(960, 540, 640.0, (10, 57.5, 10.6), (10, 18, 0.0))
LEFT = SynthCamera(960, 540, 520.0, (-19, 24, 9.5), (10, 22, 0.0))  # 架在左邊；校正分不出左右


def theta(cam: SynthCamera, turn=False) -> np.ndarray:
    c = np.array(cam.corners())
    return _theta(Camera(Court(c[[2, 3, 0, 1]] if turn else c), SIZE))


def rally(seed, at, cuts=(), turn=False, start=0.0):
    """模擬的一分 → (Raw, 標準答案)。at：在影片的第幾秒；cuts：第幾秒切到左邊的鏡頭、再切回來；turn：校正選到轉了 180 度的那一種。"""
    d = simulate_tracks(seed, n_rallies=1, cams=[MAIN, LEFT], cuts=list(cuts), foot_noise=0.15)
    n, r = len(d["traj"]), np.random.default_rng(seed)
    th = np.stack([theta(MAIN), theta(LEFT, turn)])[d["cam"]]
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
        def __init__(self, dev=None): pass
        def __call__(self, hold): return [np.array([[number(b), number(a) + 100 * number(c), 0.9]]) for a, b, c in zip(hold, hold[1:], hold[2:])]

    class Follower:
        def __init__(self, lib): self.th = []
        def feed(self, f, full): self.th.append(np.zeros(8))
        def result(self): return np.zeros((len(self.th), 8)), np.ones(len(self.th)), np.zeros(len(self.th), int)

    monkeypatch.setattr(eye, "Eye", Eye)
    monkeypatch.setattr(eye, "device", lambda: "cpu")
    monkeypatch.setattr(look, "People", lambda dev: lambda big, th, size: np.full((1, 56), number(big), np.float32))
    monkeypatch.setattr(follow, "Library", lambda: None)
    monkeypatch.setattr(follow, "Follower", Follower)
    raw = look.Looker()(clip, 0.0, 0.9, 59.94, (320, 180))
    n = len(raw.t)
    assert n == 27 and raw.fps == pytest.approx(29.97, abs=0.1)
    assert [tuple(q[:2].astype(int)) for q in raw.ball] == [(i, 2 * i) for i in range(n)]
    assert [int(v) for v in raw.ball[1:-1, 2]] == [2 * i - 2 + 100 * (2 * i + 2) for i in range(1, n - 1)]
    assert [tuple(q[:2].astype(int)) for q in raw.people] == [(i, 2 * i) for i in range(0, n, 3)]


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


# ---------------------------------------------------------------- 鏡頭的方向、球員
@pytest.mark.parametrize("turn", [False, True])
def test_a_camera_at_the_side_is_turned_the_right_way(turn):
    raw, gt = rally(1401, 0.0, cuts=(2.6, 5.0), turn=turn)
    cut = solve.shots(raw)
    where = solve.stand([(s.spot, len(s.rows)) for s in cut], solve.evidence(raw, cut))
    assert len(where.spots) == 2 and where.turn == [False, True] and where.sure[1] > 3
    s = solve.scene(raw, where)
    assert np.unique(s.cam).tolist() == [0, 1, 2]
    seen = [p for p in s.feet if len(s.tracks[p]) > 20]
    assert sorted(seen) == [1, 2, 3, 4]  # 裁判不算
    solve.decode(s)
    hits = [e for q in s.rallies for e in q.events if e.kind == "hit"]
    assert [{"near": "近端", "far": "遠端"}[e.side] for e in hits] == sides(gt)


# ---------------------------------------------------------------- 整場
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
    looked = []

    class Looker:
        breaks = ()  # 顯卡看到第幾秒會出錯

        def __init__(self, dev=None):
            self.dev = dev or ("cuda" if self.breaks else "cpu")

        def __call__(self, path, a, b, fps, shape, tell=None):
            if self.dev == "cuda" and round(a) in self.breaks:
                raise RuntimeError("CUDA out of memory")
            looked.append(round(a))
            tell(0.5)
            return look.Raw(**{**made[round(a / 20)][0].__dict__, "by": {"cuda": "顯卡 X", "cpu": "處理器"}[self.dev]})

    monkeypatch.setattr(study, "cut", lambda path, tell=None: json.loads(json.dumps({"rallies": rows, "length": 70.0, "note": [], "board": {"box": [0, 0, 1, 1], "dots": True}, "changes": [], "clicks": sorted(clicks)})))
    monkeypatch.setattr(look, "Looker", Looker)
    monkeypatch.setattr(study, "_models", lambda: {"找球": "假的"})
    return video, str(tmp_path / "out"), looked, {k: gt for k, (_, gt) in made.items()}


def test_a_match_from_start_to_finish(match):
    video, out, looked, truth = match
    told = []
    found = study.study(video, out, told.append)
    assert looked == [0, 20, 40] and found["about"]["stages"] == ["cut", "look"]
    assert sum("found" in d for d in told) == 5 and max(d["f"] for d in told if d.get("stage") == "look") < 1  # 每看完一分就更新
    for k, r in enumerate(found["rallies"]):
        gt = truth[k]["hits"]
        assert r["looked"] and r["auto"]["total"]["v"] == len(gt), k
        assert [s["side"] for s in r["shots"]] == sides(truth[k])
        assert r["window"][0] <= r["play"][0] <= r["auto"]["start"]["v"] <= r["auto"]["end"]["v"] <= r["play"][1] <= r["window"][1]
    assert found["about"]["measured"]["聲音比畫面晚"] in ("0.16 秒", "0.17 秒", "0.18 秒")
    sheet = marks.refresh(marks.fresh(), found["rallies"], found["about"], found["teams"])
    assert [r["final"]["total"] for r in marks.shown(sheet)["rallies"]] == [len(truth[k]["hits"]) for k in truth]


def test_an_interrupted_analysis_goes_on(match, monkeypatch):
    video, out, looked, truth = match
    part = study.study(video, out, only=[1])
    assert looked == [0] and [bool(r.get("looked")) for r in part["rallies"]] == [True, False, False] and "total" not in part["rallies"][1]["auto"]
    whole = study.study(video, out)
    assert looked == [0, 20, 40]  # 看過的不重看
    again = study.study(video, out)
    assert looked == [0, 20, 40] and again == whole
    monkeypatch.setattr(study, "_models", lambda: {"找球": "新的"})  # 換了模型：全部重看
    study.study(video, out)
    assert looked == [0, 20, 40] * 2


def test_one_bad_rally_does_not_stop_the_rest(match, monkeypatch):
    video, out, looked, truth = match
    real = solve.scene
    monkeypatch.setattr(solve, "scene", lambda raw, where=None: (_ for _ in ()).throw(RuntimeError("壞掉")) if 19 < raw.t[0] < 21 else real(raw, where))
    found = study.study(video, out)
    got = [r["auto"]["total"] for r in found["rallies"]]
    assert got[1]["v"] == marks.UNSURE and got[1]["why"] and [got[k]["v"] for k in (0, 2)] == [len(truth[k]["hits"]) for k in (0, 2)]


def test_a_graphics_card_that_gives_up_is_replaced_by_the_processor(match, monkeypatch):
    video, out, looked, truth = match
    monkeypatch.setattr(look.Looker, "breaks", (20,))
    found = study.study(video, out)
    assert looked == [0, 20, 40] and [r["auto"]["total"]["v"] for r in found["rallies"]] == [len(truth[k]["hits"]) for k in truth]
    assert found["about"]["measured"]["看畫面用"] == "處理器、顯卡 X"  # 第一分用顯卡，之後用處理器
    assert found["about"]["packages"]["python"]


def test_a_graphics_card_is_only_used_when_it_can_really_compute(monkeypatch):
    torch = pytest.importorskip("torch")
    from pickleball_analyzer import eye

    real, ones = eye.device(), torch.ones
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "ones", lambda *a, device=None, **k: ones(*a, **k))
    assert eye.device() == "cuda"
    monkeypatch.setattr(torch, "ones", lambda *a, device=None, **k: (_ for _ in ()).throw(RuntimeError("no kernel image is available")) if device == "cuda" else ones(*a, **k))
    assert eye.device() == ("cpu" if real != "mps" else "mps") and eye.named("cpu") == "處理器"


def test_without_the_models_only_the_cutting_is_done(match, monkeypatch):
    video, out, looked, _ = match
    monkeypatch.setattr(study, "_models", dict)
    found = study.study(video, out)
    assert looked == [] and found["about"]["stages"] == ["cut"] and any("找球的模型檔" in q for q in found["note"])
