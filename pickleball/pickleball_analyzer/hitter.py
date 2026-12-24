"""同一隊的兩個人，這一拍是誰打的。

3D 解碼只知道每個人的腳大概在哪裡。兩個人站得近、從側面拍前後重疊、或腳被網子擋住時，就可能認錯人。
所以回到擊球那一瞬間的畫面：球在誰的身邊？兩個人都在旁邊的話，看誰的手在球那裡、而且正在揮。
真實轉播裡大約每六拍才有一拍需要看，所以不做動畫（不量每個人的動作）的時候也很快。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pose import L_ELB, L_SHO, L_WRI, R_ELB, R_SHO, R_WRI

BESIDE = 1.5  # ft：球離一個人的外框多近，才算在他身邊
SPAN = 2  # 前後各看幾幀
HIT, IDLE = (2.8, 0.55), (0.6, 0.9)  # 離球最近的那隻手多快 (ft/s)，取對數的中位數與標準差：正在打的人、沒在打的人
STAY = 0.7  # 解碼器原本說是誰，稍微偏好他
BLIND = 2.0  # 看不到這個人的手


@dataclass
class Doubt:
    """球在兩個人身邊的一拍。"""

    event: object
    frame: int  # 影片的第幾格
    uv: np.ndarray  # 擊球點在畫面上的位置（沒有鏡頭變形）
    foot: float  # 在那個地方，1 ft 是幾個像素
    court: object
    who: list[int]


def beside(tracks: list, cams: list, cam: np.ndarray, delays: np.ndarray, boxes: dict[int, np.ndarray], fps: float, sides: dict[int, str]) -> list[Doubt]:
    """每一拍，球在哪幾個人身邊。只有一個人的話就是他，直接改好；有兩個人的，回傳出來等著看手。
    cam：影片每一格的機位；delays：各機位比主機位慢幾格。"""
    out = []
    for e in (e for t in tracks for e in t.events if e.kind == "hit" and e.player is not None):
        for k, c in enumerate(cams):
            g = int(round(e.t * fps + delays[k]))
            if 0 <= g < len(cam) and cam[g] == k:
                break
        else:
            continue
        a, b = (c.P @ np.array([*e.pos[:2], e.pos[2] + up, 1.0]) for up in (0.0, 1.0))
        uv, foot = a[:2] / a[2], float(np.hypot(*(a[:2] / a[2] - b[:2] / b[2])))
        far = {}
        for p, box in boxes.items():
            if sides.get(p) == sides.get(e.player) and np.isfinite(box[g, 0]):
                lo, hi = c.court.undistort(box[g].reshape(2, 2))
                far[p] = float(np.hypot(*np.maximum(np.maximum(lo - uv, uv - hi), 0.0))) / foot
        near = [p for p, d in far.items() if d < BESIDE]
        if len(near) > 1:
            out.append(Doubt(e, g, uv, foot, c.court, near))
        elif near and e.player in far:
            e.player = near[0]
    return out


def moments(doubts: list[Doubt], cam: np.ndarray) -> dict[int, list[int]]:
    """要看哪幾格、看誰：{幀: [球員, …]}"""
    out = {}
    for d in doubts:
        for g in range(max(0, d.frame - SPAN), min(len(cam), d.frame + SPAN + 1)):
            if cam[g] == cam[d.frame]:
                out[g] = sorted({*out.get(g, []), *d.who})
    return out


def known(doubts: list[Doubt], skeletons: dict) -> dict[tuple[int, int], np.ndarray]:
    """每一刻的動作都量過了（pose.detect 的結果）：直接拿來用。"""
    want = {(g, p) for d in doubts for p in d.who for g in range(d.frame - SPAN, d.frame + SPAN + 1)}
    return {(int(g), p): lm for p, r in skeletons.items() for g, lm, s in zip(r.frame, r.lm, r.score) if s > 0.5 and (int(g), p) in want}


def settle(doubts: list[Doubt], looks: dict[tuple[int, int], np.ndarray], fps: float):
    """看完手，決定是誰。looks：{(幀, 球員): 骨架在畫面上的位置 (33, 2 以上)}；看不清楚的就沒有。"""
    for d in doubts:
        cost = {p: min(_hand(d, p, looks, fps, e, w) for e, w in ((L_ELB, L_WRI), (R_ELB, R_WRI))) + STAY * (p != d.event.player) for p in d.who}
        d.event.player = min(cost, key=cost.get)


def _hand(d: Doubt, p: int, looks: dict, fps: float, elbow: int, wrist: int) -> float:
    """這隻手有多不像正在打這一球。"""
    seen = {g: d.court.undistort(np.asarray(looks[g, p])[:, :2]) for g in range(d.frame - SPAN, d.frame + SPAN + 1) if (g, p) in looks}
    if not any(abs(g - d.frame) <= 1 for g in seen):
        return BLIND
    away = min(np.hypot(*(2 * q[wrist] - q[elbow] - d.uv)) for g, q in seen.items() if abs(g - d.frame) <= 1) / d.foot  # 球拍在手腕再過去一個前臂的地方
    t, arm = sorted(seen), {g: q[wrist] - (q[L_SHO] + q[R_SHO]) / 2 for g, q in seen.items()}
    speed = [np.hypot(*(arm[b] - arm[a])) / d.foot / (b - a) * fps for a, b in zip(t, t[1:])]
    v = np.log(max(0.5, *speed)) if speed else (HIT[0] + IDLE[0]) / 2
    odds = 2.5 if v >= HIT[0] else 0.5 * ((v - IDLE[0]) / IDLE[1]) ** 2 - 0.5 * ((v - HIT[0]) / HIT[1]) ** 2
    return 0.5 * (max(0.0, away - 0.3) / 0.8) ** 2 - float(np.clip(odds, -2.5, 2.5))
