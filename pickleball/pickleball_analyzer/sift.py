"""每一張畫面有好幾個像球的東西，哪一個才是球：認球的網路給的分數，再加上它動起來像不像球。

換了場地，網路會把鞋子、地上的標誌、網子上的東西看成球，分數有時候比真的球還高。可是球不會停在同一個地方、不會慢慢走、不會黏在誰的腳上；
飛行中的球，前後幾張連起來一定是順的。這些和場地長什麼樣子無關。每個候選算出「是球的勝算」（對數），接球（ball.link）用它挑。

係數是用「認球的網路沒看過的場地」學來的：三個網路各看同一段影片的 15 分，和人工確認過的球路比（邏輯迴歸）。
"""
from __future__ import annotations

import warnings

import numpy as np

TOP = 4  # 每一張最多看幾個候選
NEAR, FAR = (2, 4, 6, 8, 10, 12), (20, 30, 40, 55, 75)  # 前後第幾張（每秒 30 張）還在同一個地方：停著不動；過了很久還在：那裡本來就有東西
SLOW, PASTED = (3, 5, 7, 9, 11), (3, 6, 9, 12, 20, 30, 45)  # 每張只移動不到一個像素；鏡頭在動，它在畫面上卻一直在同一個位置：貼上去的圖
DULL = {"near": 0.4, "far": 0.25, "slow": 0.6, "foot": 0.6, "pasted": 0.5}  # 超過就是「不像球的東西」
# 對數勝算 = 常數 + 網路的分數 + 那一張裡還有更像的 + 停著（很久） + 慢慢動 + 連起來是順的
ODDS = (-0.2, 1.6, -4.9, -4.8, -2.6, 1.2)


def grid(cands: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """[(m, 3)] → 位置 (n, TOP, 2)、分數 (n, TOP)，沒有的是 NaN。"""
    xy, p = np.full((len(cands), TOP, 2), np.nan), np.full((len(cands), TOP), np.nan)
    for i, q in enumerate(cands):
        q = np.asarray(q, float).reshape(-1, 3)[:TOP]
        xy[i, :len(q)], p[i, :len(q)] = q[:, :2], q[:, 2]
    return xy, p


def _later(a: np.ndarray, d: int) -> np.ndarray:
    """第 i 格放第 i + d 張的東西。"""
    out = np.full_like(a, np.nan)
    if abs(d) < len(a):
        out[max(-d, 0):len(a) - max(d, 0)] = a[max(d, 0):len(a) + min(d, 0)]
    return out


def _least(d: np.ndarray, axis) -> np.ndarray:
    return np.where(np.isnan(d), 1e9, d).min(axis)


def _stays(xy: np.ndarray, steps, fps: float, room) -> np.ndarray:
    """前後各 steps 張，有幾成的時候旁邊 room(張數) 個像素以內有東西。→ (n, TOP)"""
    u = fps / 30.0
    return np.mean([_least(np.hypot(*np.moveaxis(xy[:, :, None] - _later(xy, int(round(s * d * u)))[:, None], -1, 0)), 2) < room(d) for d in steps for s in (-1, 1)], axis=0)


def _smooth(xy: np.ndarray) -> np.ndarray:
    """和前後各一張（各兩張）連起來，是不是一直線、速度差不多。→ 0、0.5、1"""
    out = np.zeros(xy.shape[:2])
    for d, bend, slow in ((1, 2.5, 2.5), (2, 4.5, 5.0)):
        v1, v2 = xy[:, :, None] - _later(xy, -d)[:, None], _later(xy, d)[:, None] - xy[:, :, None]
        with np.errstate(invalid="ignore"):
            turn = np.hypot(*np.moveaxis(v1[:, :, :, None] - v2[:, :, None], -1, 0))
            v = np.minimum(np.hypot(*np.moveaxis(v1, -1, 0))[:, :, :, None], np.hypot(*np.moveaxis(v2, -1, 0))[:, :, None])
            out += ((turn < bend) & (v > slow) & (v < 45 * d)).any((2, 3)) / 2
    return out


def _on_foot(xy: np.ndarray, people: list[np.ndarray]) -> np.ndarray:
    """有多靠近誰的腳踝（以身高為單位）。people：每一張的關節 (人, 17, 3)。→ (n, TOP)"""
    out = np.zeros(xy.shape[:2])
    for i, kp in enumerate(people):
        if not len(kp) or np.isnan(xy[i, 0, 0]):
            continue
        ok = kp[..., 2] > 0.3
        y = np.where(ok, kp[..., 1], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 整個人都看不清楚
            tall = np.maximum(np.nanmax(y, 1) - np.nanmin(y, 1), 25.0)
        feet = np.where(ok[:, 15:17, None], kp[:, 15:17, :2], np.nan)
        d = np.hypot(*np.moveaxis(xy[i, :, None, None] - feet[None], -1, 0)) / tall[None, :, None]
        out[i] = np.exp(-(_least(d, (1, 2)) / 0.12) ** 2)
    return out


def odds(cands: list[np.ndarray], fps: float, people: list[np.ndarray] | None = None, screen: list[np.ndarray] | None = None) -> np.ndarray:
    """每個候選是球的對數勝算 (n, TOP)，沒有候選的是 NaN。cands：去掉鏡頭轉動之後的位置和分數；screen：同樣的候選，在畫面上原來的位置。"""
    xy, p = grid(cands)
    q = np.clip(p, 1e-3, 0.98)
    score = np.log(q / (1 - q))
    near, far, slow = _stays(xy, NEAR, fps, lambda d: 2.5), _stays(xy, FAR, fps, lambda d: 2.5), _stays(xy, SLOW, fps, lambda d: 2 + 0.7 * d)
    dull = (near > DULL["near"]) | (far > DULL["far"]) | (slow > DULL["slow"])
    if people is not None:
        dull |= _on_foot(xy, people) > DULL["foot"]
    if screen is not None:
        dull |= _stays(grid(screen)[0], PASTED, fps, lambda d: 1.5) > DULL["pasted"]
    best = np.where(np.isnan(score) | dull, -99.0, score).max(1, keepdims=True)  # 像球的東西裡，分數最高的
    behind = np.where(dull, 1.0, np.clip(best - score, 0, 3) / 3)
    b = ODDS
    return b[0] + b[1] * score + b[2] * behind + b[3] * far + b[4] * slow + b[5] * _smooth(xy)
