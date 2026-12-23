"""把分析結果和合成比賽的標準答案做比對。"""
from __future__ import annotations

import os

import numpy as np

# 合成器的球種 → 可以接受的分類
SAME_TYPE = {"serve": {"serve"}, "return": {"return"}, "drop": {"drop", "reset"}, "drive": {"drive", "counter"},
             "dink": {"dink", "reset", "drop"}, "speedup": {"speed-up", "counter", "drive", "smash"}, "lob": {"lob"}, "smash": {"smash"}}


def _match(det: list, gt: list, tol) -> list[tuple]:
    """一對一配對（先配最接近的）。"""
    pairs = sorted((abs(d - g), i, j) for i, g in enumerate(gt) for j, d in enumerate(det) if abs(d - g) <= tol)
    ug, ud, out = set(), set(), []
    for _, i, j in pairs:
        if i not in ug and j not in ud:
            ug.add(i), ud.add(j)
            out.append((gt[i], det[j]))
    return sorted(out)


def _prf(n_tp, n_det, n_gt):
    p, r = n_tp / n_det if n_det else 0.0, n_tp / n_gt if n_gt else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def _err(v, nd=2):
    v = np.abs(np.asarray(v, float))
    return {"median": round(float(np.median(v)), nd), "p90": round(float(np.quantile(v, 0.9)), nd), "n": len(v)} if len(v) else None


def map_players(result: dict, gt: dict) -> dict:
    """依平均距離把追蹤 ID 對應到標準答案的球員 ID。"""
    mapping = {}
    for pid, tr in result["player_tracks"].items():
        best, bd = None, np.inf
        for gp, gtr in gt["players"].items():
            g = {int(f): (x, y) for f, x, y in gtr}
            ds = [np.hypot(x - g[f][0], y - g[f][1]) for f, x, y in tr if f in g]
            if ds and np.mean(ds) < bd:
                best, bd = int(gp), float(np.mean(ds))
        mapping[int(pid)] = best
    return mapping


def evaluate(result: dict, gt: dict, tol_s: float = 0.1) -> dict:
    """result: analyze() 的輸出；gt: 標準答案（render_video 或 simulate_tracks 的輸出）。"""
    shots = {s["t"]: s for r in result["rallies"] for s in r["shots"]}
    bounces = {b["t"]: b for r in result["rallies"] for b in r["bounces"]}
    nets = [b["t"] for r in result["rallies"] for b in r["nets"]]
    G = {h["t"]: h for h in gt["shots"] if h.get("vis", True)}
    unseen = [h["t"] for h in gt["shots"] if not h.get("vis", True)]
    GB = {b["t"]: b for b in gt["bounces"] if b.get("vis", True)}
    hp, bp = _match(list(shots), list(G), tol_s), _match(list(bounces), list(GB), tol_s)
    # 死球後的彈跳、球不在畫面裡的擊球與落地：偵測到不算錯，也不算漏
    free = [b["t"] for b in gt.get("dead_bounces", [])] + [b["t"] for b in gt["bounces"] if not b.get("vis", True)]
    taken = {d for _, d in bp}
    n_free = len(_match([t for t in bounces if t not in taken], free, tol_s))
    n_shots = len(shots) - len(_match([t for t in shots if t not in {d for _, d in hp}], unseen, 0.25))
    mapping = map_players(result, gt)
    pairs = [(G[g], shots[d]) for g, d in hp]
    n_g = max(1, len(hp))
    rows, serves = [], []
    for gr in gt["rallies"]:
        c = [r for r in result["rallies"] if r["start_t"] <= gr["t1"] and r["end_t"] >= gr["t0"]]
        c = max(c, key=lambda r: min(r["end_t"], gr["t1"]) - max(r["start_t"], gr["t0"])) if c else None
        same = {"winner": {"winner", "ace"}}.get(gr["reason"], {gr["reason"]})
        rows.append((c is not None and c["winner"] == gr["winner"], c is not None and c["reason"] in same))
        if not any(gr["t0"] - 0.1 <= t <= gr["t0"] + 0.6 for t in unseen):  # 看得到發球的回合
            serves.append(c is not None and c["serving"] == gr["serving"])
    mis = [(g["kind"], s["type"]) for g, s in pairs if g["kind"] in SAME_TYPE and s["type"] not in SAME_TYPE[g["kind"]]]
    kinds = sum(g["kind"] in SAME_TYPE for g, _ in pairs)
    return {
        "hits": {**_prf(len(hp), n_shots, len(G)), "detected": n_shots, "truth": len(G)},
        "bounces": {**_prf(len(bp), len(bounces) - n_free, len(GB)), "detected": len(bounces) - n_free, "truth": len(GB)},
        "nets": {"detected": len(nets), "truth": len(gt["nets"]), "matched": len(_match(nets, [n["t"] for n in gt["nets"]], tol_s))},
        "rallies": {"detected": len(result["rallies"]), "truth": len(gt["rallies"])},
        "hitter_accuracy": round(sum(mapping.get(s["player"]) == g["pid"] for g, s in pairs) / n_g, 3),
        "volley_accuracy": round(sum(bool(s["volley"]) == g["volley"] for g, s in pairs) / n_g, 3),
        "shot_type_accuracy": round(1 - len(mis) / max(1, kinds), 3),
        "shot_type_confusions": {f"{a}→{b}": mis.count((a, b)) for a, b in sorted(set(mis))},
        "speed_error_mph": _err([s["speed_mph"] - g["speed_mph"] for g, s in pairs if g["speed_mph"] and s["speed_mph"] is not None]),
        "speed_hidden": sum(s["speed_mph"] is None for _, s in pairs),
        "contact_error_ft": _err([np.linalg.norm(np.array(s["contact"]) - g["contact"]) for g, s in pairs]),
        "net_clearance_error_in": _err([s["net_clearance_in"] - g["clearance_in"] for g, s in pairs
                                        if g["clearance_in"] is not None and s["net_clearance_in"] is not None], 1),
        "landing_error_ft": _err([np.hypot(*(np.array(bounces[d]["pos"]) - GB[g]["xy"])) for g, d in bp]),
        "event_time_error_ms": _err([(g - d) * 1000 for g, d in hp + bp], 1),
        "rally_winner_accuracy": f"{sum(a for a, _ in rows)}/{len(rows)}",
        "rally_reason_accuracy": f"{sum(b for _, b in rows)}/{len(rows)}",
        "serving_side_accuracy": f"{sum(serves)}/{len(serves)}",
        "player_id_mapping": mapping,
    }


def merge(reports: list[dict]) -> dict:
    """把多場評估合併成一份（中位數以各場樣本數加權近似）。"""
    out = {"matches": len(reports)}
    for k in ("hits", "bounces"):
        det, gt = sum(r[k]["detected"] for r in reports), sum(r[k]["truth"] for r in reports)
        tp = sum(round(r[k]["recall"] * r[k]["truth"]) for r in reports)
        out[k] = {**_prf(tp, det, gt), "detected": det, "truth": gt}
    for k in ("hitter_accuracy", "volley_accuracy", "shot_type_accuracy"):
        w = [max(1, r["hits"]["truth"]) for r in reports]
        out[k] = round(float(np.average([r[k] for r in reports], weights=w)), 3)
    for k in ("speed_error_mph", "contact_error_ft", "net_clearance_error_in", "landing_error_ft", "event_time_error_ms"):
        v = [r[k] for r in reports if r[k]]
        out[k] = {q: round(float(np.average([x[q] for x in v], weights=[x["n"] for x in v])), 2) for q in ("median", "p90")} if v else None
    for k in ("rally_winner_accuracy", "rally_reason_accuracy", "serving_side_accuracy"):
        ab = np.array([list(map(int, r[k].split("/"))) for r in reports]).sum(0)
        out[k] = f"{ab[0]}/{ab[1]}"
    conf: dict[str, int] = {}
    for r in reports:
        for a, n in r["shot_type_confusions"].items():
            conf[a] = conf.get(a, 0) + n
    out["shot_type_confusions"] = conf
    return out


def evaluate_tracks(seed: int, long: bool = False, workers: int = 1, **options) -> dict:
    """不經影片，只評估 3D 解碼器與規則（一場約十秒）。options 會傳給 simulate_tracks。"""
    from .camera import Camera
    from .court import Court
    from .pipeline import analyze_tracks
    from .synthetic import simulate_tracks

    d = simulate_tracks(seed, shots_range=(14, 27) if long else (5, 9), **options)
    cams = [Camera(Court(c.corners()), (c.width, c.height)) for c in d["cams"]]
    res = analyze_tracks(cams, d["traj"], d["feet"], d["fps"], cam=d["cam"], workers=workers)
    res.pop("sync")
    return evaluate(res, d["gt"])


def _one(a) -> dict:
    seed, long, two = a
    options = {}
    if two:  # 轉播常見的組合：底線後方的長鏡頭＋場邊低機位，而且兩台的延遲不同
        from .synthetic import SynthCamera

        rng = np.random.default_rng(seed)
        options = {"cams": [SynthCamera(position=(10, 137, 30), target=(10, 21, 0.0), focal=3700.0), SynthCamera(position=(34, 22, 8), target=(10, 22, 1.5), focal=470.0)],
                   "cuts": np.cumsum(rng.uniform(3, 7, 40)).tolist(), "delays": [0.0, float(rng.uniform(-0.2, 0.2))]}
    return evaluate_tracks(seed, long, **options)


def evaluate_many(matches: int, seed: int = 0, long: bool = False, two_cameras: bool = False) -> dict:
    """平行跑很多場，合併成一份報告。"""
    from multiprocessing import Pool

    with Pool(min(matches, os.cpu_count() or 1)) as p:
        return merge(p.map(_one, [(seed + i, long, two_cameras) for i in range(matches)], chunksize=1))
