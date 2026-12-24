"""剪輯過的影片：把模擬比賽裡沒在打的時間剪掉，每個回合直接接到下一個，看每一拍還對不對。

    python tests/splices.py 7000 24          # 同一個鏡位直接跳接
    python tests/splices.py 7100 24 --cameras  # 接到下一個回合的同時換了另一台（延遲不同的）相機，回合中間也有正常的切換

頭尾留多少是隨機的，有的只留幾格畫面。「不知道」是假裝沒有發現剪接點，拿來比較。
同一個鏡位的剪接點要看畫面的像素才找得到（vision.find_jumps），這裡沒有畫面，直接給答案；換相機的那種只看人的位置，由程式自己找。
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pickleball_analyzer.court import Court
from pickleball_analyzer.pipeline import analyze_tracks
from pickleball_analyzer.players import Detection
from pickleball_analyzer.synthetic import SynthCamera, simulate_tracks
from pickleball_analyzer.vision import Raw, find_jumps

CAMERAS = [SynthCamera(position=(10, 137, 30), target=(10, 21, 0.0), focal=3700.0), SynthCamera(position=(34, 22, 8), target=(10, 22, 1.5), focal=470.0)]
NEAR = 0.15  # 差幾秒以內算同一拍


def splice(seed: int, cameras: bool) -> dict:
    """一場四個回合、剪掉中間的比賽。cuts：剪接點（剪完之後的第幾幀）；hits：每個回合每一拍的時刻。"""
    rng, d = np.random.default_rng(seed), simulate_tracks(seed=seed, n_rallies=4)
    fps, rallies = d["fps"], d["gt"]["rallies"]
    if cameras:
        at = [(a["t1"] + b["t0"]) / 2 for a, b in zip(rallies, rallies[1:])]
        at += [rng.uniform(r["t0"] + 1.5, r["t1"] - 1.5) for r in rallies if r["t1"] - r["t0"] > 5 and rng.random() < 0.6]
        d = simulate_tracks(seed=seed, n_rallies=4, cams=CAMERAS, cuts=sorted(at), delays=[0.0, float(rng.uniform(-0.12, 0.16))])
    keep, cuts, hits, n = [], [], [], 0
    for r in rallies:
        a = max(0, int((r["t0"] - rng.uniform(0.05, 0.8)) * fps))
        b = min(len(d["traj"]), int((r["t1"] + rng.uniform(0.0, 0.7)) * fps) + 1)
        cuts += [n] if n else []
        hits.append([(n - a) / fps + h["t"] for h in d["gt"]["hits"] if r["t0"] - 1e-6 <= h["t"] <= r["t1"] + 1e-6])
        keep.append(np.arange(a, b))
        n += b - a
    k = np.concatenate(keep)
    return {"cams": d["cams"], "fps": fps, "traj": d["traj"][k], "feet": {p: xy[k] for p, xy in d["feet"].items()}, "cam": d["cam"][k], "cuts": cuts, "hits": hits}


def look(m: dict, rng) -> list[int]:
    """每 0.1 秒看一次人站在哪裡（有誤差），自己找剪接點。"""
    courts, people = [Court(np.asarray(c.corners(), float)) for c in m["cams"]], {}
    for g in range(0, len(m["cam"]), 3):
        feet = courts[m["cam"][g]].to_image(np.array([xy[g] + rng.normal(0, 0.5, 2) for xy in m["feet"].values()]))
        people[g] = [Detection(x - 20, y - 90, x + 20, y) for x, y in feet]
    return find_jumps(Raw(m["fps"], len(m["cam"]), (1280, 720), {}, people, {}, [], {}, [], "test"), m["cam"], courts)


def one(job) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed, cameras = job
    m = splice(seed, cameras)
    found = look(m, np.random.default_rng(seed)) if cameras else m["cuts"]
    right = sum(any(abs(f - c) <= 2 for f in found) for c in m["cuts"])
    out = [np.array([right, len(m["cuts"]), len(found) - right, int((np.diff(m["cam"]) != 0).sum()) - len(m["cuts"]) if cameras else 0])]
    for jumps in (found, []):
        r = analyze_tracks(m["cams"], m["traj"], m["feet"], m["fps"], workers=1, cam=m["cam"], jumps=jumps)
        got, used = [[s["t"] for s in q["shots"]] for q in r["rallies"]], set()
        for t in sum(m["hits"], []):
            gap, who = min(((abs(t - q), (i, k)) for i, g in enumerate(got) for k, q in enumerate(g) if (i, k) not in used), default=(9.0, None))
            if gap < NEAR:
                used.add(who)
        same = sum(any(len(g) == len(h) and np.abs(np.subtract(g, h)).max() < NEAR for g in got) for h in m["hits"])
        out.append(np.array([len(used), len(sum(m["hits"], [])), len(sum(got, [])) - len(used), same, len(m["hits"])]))
    return tuple(out)


if __name__ == "__main__":
    first, matches, cameras = int(sys.argv[1]), int(sys.argv[2]), "--cameras" in sys.argv
    with ProcessPoolExecutor() as pool:
        cuts, know, blind = (sum(q) for q in zip(*pool.map(one, [(first + i, cameras) for i in range(matches)])))
    if cameras:
        print(f"剪接點：找到 {cuts[0]}/{cuts[1]}，誤報 {cuts[2]}（另外有 {cuts[3]} 次正常的切換）")
    for name, q in (("認得剪接點", know), ("不知道", blind)):
        print(f"{name}：擊球 {q[0]}/{q[1]}，多報 {q[2]}；每一拍都對的回合 {q[3]}/{q[4]}")
