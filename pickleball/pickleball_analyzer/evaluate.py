"""把分析結果和合成影片的標準答案做比對。"""
from __future__ import annotations

import numpy as np


def _match(det: list[int], gt: list[int], tol: int):
    used, pairs = set(), []
    for g in gt:
        best = None
        for j, d in enumerate(det):
            if j not in used and abs(d - g) <= tol and (best is None or abs(d - g) < abs(det[best] - g)):
                best = j
        if best is not None:
            used.add(best)
            pairs.append((g, det[best]))
    return pairs


def _prf(n_tp, n_det, n_gt):
    p = n_tp / n_det if n_det else 0.0
    r = n_tp / n_gt if n_gt else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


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


def evaluate(result: dict, gt: dict, tol: int = 3) -> dict:
    shots = [s for r in result["rallies"] for s in r["shots"]]
    bounces = [b for r in result["rallies"] for b in r["bounces"]]
    hp = _match([s["frame"] for s in shots], [h["frame"] for h in gt["hits"]], tol)
    bp = _match([b["frame"] for b in bounces], [b["frame"] for b in gt["bounces"]], tol)
    mapping = map_players(result, gt)
    gt_hit = {h["frame"]: h for h in gt["hits"]}
    det_hit = {s["frame"]: s for s in shots}
    hitter_ok = sum(mapping.get(det_hit[d]["player"]) == gt_hit[g]["pid"] for g, d in hp)
    gt_b = {b["frame"]: b for b in gt["bounces"]}
    det_b = {b["frame"]: b for b in bounces}
    berr = [float(np.hypot(*(np.array(det_b[d]["pos"]) - np.array(gt_b[g]["xy"])))) for g, d in bp]
    # 回合勝負
    rally_ok = 0
    for gr in gt["rallies"]:
        cand = [r for r in result["rallies"] if r["start_frame"] <= gr["f1"] and r["end_frame"] >= gr["f0"]]
        if cand and cand[0]["winner"] == gr["winner"]:
            rally_ok += 1
    fault_gt = sum(r["reason"] == "kitchen_fault" for r in gt["rallies"])
    fault_det = sum(r["reason"] == "kitchen_fault" for r in result["rallies"])
    return {
        "hits": {**_prf(len(hp), len(shots), len(gt["hits"])), "detected": len(shots), "truth": len(gt["hits"])},
        "bounces": {**_prf(len(bp), len(bounces), len(gt["bounces"])), "detected": len(bounces),
                    "truth": len(gt["bounces"])},
        "hitter_accuracy": round(hitter_ok / max(1, len(hp)), 3),
        "bounce_position_error_ft": {"mean": round(float(np.mean(berr)), 2) if berr else None,
                                     "max": round(float(np.max(berr)), 2) if berr else None},
        "rally_winner_accuracy": f"{rally_ok}/{len(gt['rallies'])}",
        "kitchen_faults": {"truth": fault_gt, "detected": fault_det},
        "player_id_mapping": mapping,
    }
