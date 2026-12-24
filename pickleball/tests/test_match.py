"""各自分析的回合合併成一場：時間、球員編號、換過場地的方向都要對得回來。"""
import copy
import json

import numpy as np
import pytest

from pickleball_analyzer import match, pose
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import COURT_CORNERS, Court
from pickleball_analyzer.pipeline import analyze_tracks
from pickleball_analyzer.synthetic import simulate_tracks

LOOKS = {1: [[85, 1, 6], [70, 4, 3], [20, 4, 0], [25, 2, -5]], 2: [[42, 6, 5], [35, 40, 25], [15, 2, -3], [72, 3, -3]],
         3: [[25, 11, 11], [75, 6, 0], [30, 5, -30], [77, 2, -5]], 4: [[60, 5, 25], [45, -30, 20], [80, 5, 1], [85, 4, -3]]}  # 帽子、上衣、褲子、鞋子
SPIN = np.array([[-1, 0, 0, 20], [0, -1, 0, 44], [0, 0, 1, 0], [0, 0, 0, 1.0]])
HZ = 25.0


def view(cam, turned):
    """這台攝影機。turned：從另一邊看（等於兩隊換了場地）。"""
    corners = np.asarray(cam.corners(), float)
    return Camera(Court(corners[[2, 3, 0, 1]] if turned else corners), (cam.width, cam.height))


def analysis(d, a, b, name, turned=False, rng=None, looks=LOOKS, light=0.0):
    """第 a–b 幀單獨分析。name：真正的球員 → 這一段的編號。"""
    fps, cams = d["fps"], [view(c, turned) for c in d["cams"]]
    feet = {name[p]: np.array([20.0, 44.0]) - xy[a:b] if turned else xy[a:b] for p, xy in d["feet"].items()}
    r = analyze_tracks(cams, d["traj"][a:b], {p: feet[p] for p in sorted(feet)}, fps, cam=d["cam"][a:b], workers=2)
    del r["sync"]
    rng = rng or np.random.default_rng(0)
    r["wear"] = {str(name[p]): [[*np.round(np.array(q) + [light, 0, 0] + rng.normal(0, 1.5, 3), 1).tolist(), 5.0, 30] for q in looks[p]] for p in LOOKS}
    n, t = int((b - a) / fps * HZ), np.arange(int((b - a) / fps * HZ)) / HZ
    bodies = {p: pose.Body(HZ, np.stack([np.interp(t * fps, np.arange(b - a), xy[:, k]) for k in (0, 1)] + [np.full(n, 3.0)], 1)[:, None].repeat(21, 1), 0.95 + 0.03 * p) for p, xy in feet.items()}
    r["poses"] = pose.pack(bodies, dict.fromkeys(bodies, "r"))
    size = [d["cams"][0].width, d["cams"][0].height]
    r["meta"] = {"title": "", "video": "x.mp4", "fps": fps, "frames": b - a, "image_size": size, "source": {"size": size, "crop": None, "start_s": round(a / fps, 3)},
                 "cameras": [{"focal_px": 1.0, "center_ft": np.round(c.center, 2).tolist(), "P": (c.P / np.linalg.norm(c.P[2, :3])).tolist(), "k1": 0.0, "delay_s": 0.0, "share": 1.0, "lines_matched": 1.0} for c in cams],
                 "cuts": [[0.0, 0]], "shown": [[0.0, 0]], "moves": None, "ball_visible": 0.5, "live_view": 1.0, "camera_moves": False,
                 "calibration": {"lines_matched": 1.0, "error_px": 0.3}, "sound": None, "processing_s": 1.0}
    return json.loads(json.dumps(r))


@pytest.fixture(scope="module")
def game():
    d = simulate_tracks(4021, n_rallies=4, foot_noise=0.0)  # 真的分析會先把腳的位置抹平
    fps, n = d["fps"], len(d["traj"])
    spans = [(max(0, int((r["t0"] - 1.2) * fps)), min(n, int((r["t1"] + 1.0) * fps))) for r in d["gt"]["rallies"]]
    same, rng = {1: 1, 2: 2, 3: 3, 4: 4}, np.random.default_rng(5)
    how = [(same, False), ({1: 2, 2: 1, 3: 3, 4: 4}, False), ({1: 4, 2: 3, 3: 1, 4: 2}, True), ({1: 3, 2: 4, 3: 2, 4: 1}, True)]  # 編號亂掉、後兩回合換了場地
    parts = [analysis(d, a, b, name, turned, rng, light=3 * k) for k, ((a, b), (name, turned)) in enumerate(zip(spans, how))]
    return d, parts, analysis(d, 0, n, same)


def test_same_as_one_long_analysis(game):
    d, parts, whole = game
    before = copy.deepcopy(parts)
    r = match.merge(parts, order=[0, 1, 2, 3], found=6)
    assert parts == before  # 不改動原來的
    assert [p["turned"] for p in r["meta"]["match"]["parts"]] == [False, False, True, True] and not any(p["unsure"] for p in r["meta"]["match"]["parts"])
    assert len(r["rallies"]) == len(whole["rallies"]) == 4 and r["meta"]["match"]["found"] == 6
    for a, b in zip(r["rallies"], whole["rallies"]):
        assert len(a["shots"]) == len(b["shots"]) and (a["winner"], a["reason"], a["serving"], a["server"]) == (b["winner"], b["reason"], b["serving"], b["server"])
        for p, q in zip(a["shots"], b["shots"]):
            assert p["player"] == q["player"] and p["side"] == q["side"] and p["type"] == q["type"]
            assert p["t"] == pytest.approx(q["t"], abs=0.02) and abs(p["frame"] - q["frame"]) <= 1 and np.allclose(p["contact"], q["contact"], atol=0.6)
            assert (p["landing"] is None) == (q["landing"] is None) and (not p["landing"] or np.allclose(p["landing"], q["landing"], atol=0.3))
    for p, s in whole["player_stats"].items():
        got = r["player_stats"][p]
        assert got["team"] == s["team"] and got["shots"] == s["shots"] and got["errors"] == s["errors"] and got["distance_ft"] == pytest.approx(s["distance_ft"], rel=0.06, abs=4)
    assert r["summary"]["rally_wins"] == whole["summary"]["rally_wins"]


def test_everything_uses_the_time_of_the_whole_film(game):
    d, parts, _ = game
    r = match.merge(parts)
    m, cams = r["meta"], r["meta"]["cameras"]
    assert m["source"]["start_s"] == 0 and len(cams) == 1  # 都是同一台固定的攝影機
    ball = lambda t: next(np.array(b["c"]).T @ (t - b["t0"]) ** np.arange(4) for b in r["ball"] if b["t0"] <= t <= b["t1"])
    seen = 0
    for g in np.where(np.isfinite(d["traj"][:, 0]))[0]:  # 每一刻把 3D 的球投影回影片，要落在影片裡那顆球上
        t = g / d["fps"]
        if any(b["t0"] <= t <= b["t1"] for b in r["ball"]):
            k = [c for s, c in m["cuts"] if s <= t][-1]
            x, y, z = np.array(cams[k]["P"]) @ [*ball(t), 1]
            assert np.hypot(x / z - d["traj"][g, 0], y / z - d["traj"][g, 1]) < 14
            seen += 1
    assert seen > 200
    for i, q in r["poses"]["players"].items():
        assert len(q["parts"]) == 4 and all(a["t0"] + a["n"] / HZ < b["t0"] for a, b in zip(q["parts"], q["parts"][1:]))
        for s in q["parts"]:  # 骨架和腳的位置是同一個人、同一個時刻
            v, t = match._joints(s["data"])[10, 0, :2] / 100, s["t0"] + 10 / HZ
            f, x, y = min(r["player_tracks"][i], key=lambda q: abs(q[0] - t * m["fps"]))
            assert np.hypot(v[0] - x, v[1] - y) < 2.5
    for t in r["player_tracks"].values():
        assert all(a[0] < b[0] for a, b in zip(t, t[1:]))
    assert all(p["t0"] <= q["start_t"] for p, q in zip(r["poses"]["players"]["1"]["parts"], r["rallies"]))


def test_a_short_rally_uses_the_lag_of_the_same_camera(game):
    """錄音晚多少要看是哪個機位：兩個機位差 150 毫秒，第一段只看得到慢的那個。"""
    _, parts, _ = game
    parts, slow = copy.deepcopy(parts[:3]), 0.15
    for k, r in enumerate(parts):
        a, b = copy.deepcopy(r["meta"]["cameras"][0]), copy.deepcopy(r["meta"]["cameras"][0])
        b["center_ft"], b["delay_s"] = [30.0, 22.0, 7.0], slow
        r["meta"]["cameras"], q = ([a, b] if k else [{**b, "delay_s": 0.0}]), r["rallies"][0]
        lag, at = (0.12 if k else 0.12 - slow), q["start_t"] - (0.3 if k else 0.9)
        v = np.zeros(int(100 * (q["end_t"] - q["start_t"])) + (60 if k else 180), int)
        for s in q["shots"]:
            v[int(100 * (s["t"] - at + (0 if k else lag)))] = 30
            s["sound_ms"] = 0 if k else None
        q["sound" if k else "echo"] = {"t0": round(at, 2), "v": "".join("0123456789abcdefghijklmnopqrstuvwxyz"[i] for i in v)}
        r["meta"]["sound"] = {"heard": len(q["shots"]), "of": len(q["shots"]), "chance": 0.05, "spread_ms": 3.0, "lag_ms": 120, "loud": 1.5} if k else None
    r = match.merge(parts)
    n = sum(len(q["shots"]) for q in r["rallies"])
    assert r["meta"]["sound"]["heard"] == r["meta"]["sound"]["of"] == n and r["meta"]["sound"]["rest"] == 0
    assert abs(r["rallies"][0]["sound"]["lag_ms"] + 30) <= 10 and [q["sound"]["lag_ms"] for q in r["rallies"][1:]] == [120, 120]
    for q in parts[0]["rallies"][0]["shots"]:  # 根本沒有那些聲音的話，要說沒辦法核對
        q["t"] += 0.4
    r = match.merge(parts)
    assert "sound" not in r["rallies"][0] and r["meta"]["sound"]["rest"] == len(r["rallies"][0]["shots"]) and r["meta"]["sound"]["of"] == n - r["meta"]["sound"]["rest"]
    assert all("echo" not in q for q in r["rallies"])


def test_turning_twice_changes_nothing(game):
    _, parts, _ = game
    r = match.turn(copy.deepcopy(parts[1]))
    assert r["rallies"][0]["winner"] != parts[1]["rallies"][0]["winner"] and r["rallies"][0]["shots"][0]["side"] == "far"
    X = np.array([3.0, 40.0, 2.0, 1.0])
    assert np.allclose(np.array(r["meta"]["cameras"][0]["P"]) @ SPIN @ X, np.array(parts[1]["meta"]["cameras"][0]["P"]) @ X, atol=1e-2)
    r = match.turn(r)
    a, b = (json.loads(json.dumps(v), parse_float=lambda s: round(float(s), 3)) for v in (r, parts[1]))
    for k in ("rallies", "players", "player_tracks", "poses", "ball"):
        assert a[k] == b[k]


def test_only_solved_motion_is_marked_as_solved(game):
    parts = copy.deepcopy(game[1])
    assert "fit" not in match.merge(parts)["poses"]
    for p in parts:
        p["poses"]["fit"] = 1
    assert match.merge(parts)["poses"]["fit"] == 1 and match.turn(copy.deepcopy(parts[0]))["poses"]["fit"] == 1
    del parts[2]["poses"]["fit"]  # 有一段是以前分析的
    assert "fit" not in match.merge(parts)["poses"]
    for p in parts:
        p["poses"] = None
    assert match.merge(parts)["poses"] is None


def test_partners_in_the_same_clothes_are_reported(game):
    d, *_ = game
    twins = {**LOOKS, 4: LOOKS[3]}
    fps, n, same = d["fps"], len(d["traj"]), {1: 1, 2: 2, 3: 3, 4: 4}
    parts = [analysis(d, max(0, int((r["t0"] - 1.2) * fps)), min(n, int((r["t1"] + 1) * fps)), same, rng=np.random.default_rng(k), looks=twins) for k, r in enumerate(d["gt"]["rallies"][:3])]
    for p in parts:
        for q in p["poses"]["players"].values():
            q["scale"] = 1.0
    got = match.merge(parts)["meta"]["match"]["parts"]
    assert all("near" not in p["unsure"] and not p["turned"] for p in got) and sum("far" in p["unsure"] for p in got) >= 2


def test_overlapping_parts_keep_each_rally_once(game):
    d, parts, _ = game
    r = match.merge([parts[0], parts[1], copy.deepcopy(parts[1])])
    assert len(r["rallies"]) == 2 and {b["rally"] for b in r["ball"]} == {0, 1}
    assert [p["rallies"] for p in r["meta"]["match"]["parts"]] == [[0, 1], [1, 1]]
    assert match.merge([parts[0]])["summary"] == {**match.merge([parts[0]])["summary"], "rallies": 1}


def test_no_guessing_across_a_missing_rally(game):
    """中間有沒分析的回合：不能用「下一球是誰發」推上一球的勝負。"""
    _, parts, _ = game
    a, b = copy.deepcopy(parts[0]), copy.deepcopy(parts[1])
    a["rallies"][0].update(winner=None, reason="unknown", decided_by=None)
    joined, apart = match.merge([a, b], order=[4, 5]), match.merge([a, b], order=[4, 7])
    assert joined["rallies"][0]["winner"] and joined["rallies"][0]["inferred"]
    assert apart["rallies"][0]["winner"] is None and "inferred" not in apart["rallies"][0]


def test_command_line_does_every_rally_and_resumes(game, tmp_path, monkeypatch, capsys):
    """analyze --rally all：每個回合一份，再合併；失敗的跳過；再執行一次只做還沒做好的。"""
    from pickleball_analyzer import __main__ as cli
    from pickleball_analyzer import intake, pipeline
    from pickleball_analyzer.fetch import Clip

    _, parts, _ = game
    film = tmp_path / "game.mp4"
    film.write_bytes(b"0123456789")
    spans = [(p["meta"]["source"]["start_s"], p["meta"]["source"]["start_s"] + p["meta"]["frames"] / p["meta"]["fps"]) for p in parts]
    found = intake.Found(Clip(str(film), "", str(film), 0.0), spans[-1][1], [{"start": a, "end": b, "first": a + 1, "last": b - 1, "hits": 6} for a, b in spans])
    monkeypatch.setattr(intake, "survey", lambda *a, **k: (found.clip, found))
    made, broken = [], {2}

    def fake(path, out_dir, start, end, title, **_):
        k = min(range(4), key=lambda i: abs(spans[i][0] - start))
        made.append(k)
        if k in broken:
            raise RuntimeError("找不到球場")
        (tmp_path / "out" / "rallies" / f"{k + 1:03d}").mkdir(parents=True, exist_ok=True)
        with open(f"{out_dir}/replay.json", "w") as f:
            json.dump(parts[k], f)

    monkeypatch.setattr(pipeline, "analyze", fake)
    run = lambda: (made.clear(), cli.main(["analyze", str(film), "--rally", "all", "-o", str(tmp_path / "out")]), json.loads((tmp_path / "out" / "replay.json").read_text()))[-1]
    r = run()
    assert made == [0, 1, 2, 3] and "找不到球場" in capsys.readouterr().out
    assert len(r["rallies"]) == 3 and [p["order"] for p in r["meta"]["match"]["parts"]] == [0, 1, 3] and r["meta"]["match"]["found"] == 4 and r["meta"]["title"] == "game"
    broken.clear()
    r = run()
    assert made == [2] and len(r["rallies"]) == 4 and (tmp_path / "out" / "viewer.html").stat().st_size > 500_000
    film.write_bytes(b"another film")
    assert run() and made == [0, 1, 2, 3]  # 換了影片：全部重做
