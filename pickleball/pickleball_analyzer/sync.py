"""機位之間的時間同步。

轉播的每台攝影機傳輸延遲不同（場邊的小型攝影機常慢好幾幀），切換鏡頭的瞬間時間其實會跳一下：
明明球已經飛出去了，切過去卻又看到擊球的瞬間。球速 40 mph 時差 5 幀就是 6 英尺，不處理的話
同一拍會變成兩拍，或整個回合從中間斷開。

作法：在每個切換點附近取一小段，用完整的解碼器（物理 + 球員位置 + 規則）試不同的延遲，
看哪一個能讓前後兩個機位合成一段說得通的球路；整支影片的切換一起投票。
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .decoder import DecoderConfig, RallyDecoder


class _At:
    """幀 → 球員位置（可以被 pickle，供多行程使用）。"""

    def __init__(self, xy):
        self.xy = xy

    def __call__(self, f):
        p = self.xy[min(max(int(f), 0), len(self.xy) - 1)]
        return p if np.isfinite(p[0]) else None


def to_world_time(delays: np.ndarray, cam: np.ndarray, traj: np.ndarray, feet: dict[int, np.ndarray]):
    """把每個機位的畫面移到真正發生的時間格。

    回傳 (cam, 不到一幀的剩餘延遲, traj, feet, 每一格取自原本的哪一幀)。
    兩個機位拍到同一瞬間時，用看得到球的那一個。
    """
    n, whole = len(cam), np.round(delays).astype(int)
    src, vis = np.full(n, -1), np.isfinite(traj[:, 0])
    for want in (False, True):
        g = np.where((cam >= 0) & (vis == want))[0]
        w = g - whole[cam[g]]
        ok = (w >= 0) & (w < n)
        src[w[ok]] = g[ok]
    has = src >= 0
    cam2, late, traj2 = np.full(n, -1), np.zeros(n), np.full((n, 2), np.nan)
    cam2[has] = cam[src[has]]
    late[has] = (delays - whole)[cam2[has]]
    traj2[has] = traj[src[has]]
    feet2 = {}
    for p, xy in feet.items():
        q = np.full((n, 2), np.nan)
        q[has] = np.asarray(xy, float)[src[has]]
        feet2[p] = q
    # 從慢的機位切回快的機位時，中間會空幾格：球員位置用前後內插
    gap = np.where(~has & (np.r_[False, has[:-1]] | np.r_[False, False, has[:-2]]))[0]
    for a in gap:
        if has[a] or a == 0 or not has[a - 1]:
            continue
        b = a
        while b < n and not has[b]:
            b += 1
        if b < n and b - a <= np.ptp(whole) + 1:
            cam2[a:b] = cam2[a - 1]
            u = (np.arange(a, b) - a + 1)[:, None] / (b - a + 1)
            for q in feet2.values():
                q[a:b] = q[a - 1] * (1 - u) + q[b] * u
    return cam2, late, traj2, feet2, src


def _window_cost(args) -> float:
    """這一小段用這組延遲解出來的代價。"""
    P, traj, cam, fps, sigma, feet, sides, delays = args
    cam2, late, traj2, feet2, src = to_world_time(delays, cam, traj, feet)
    vis = np.where(np.isfinite(traj2[:, 0]))[0]
    players = {p: {"pos": _At(feet2[p]), "side": sides[p]} for p in sides}
    dec = RallyDecoder(P, traj2, fps, players, sigma, DecoderConfig(), cam2, late)
    dec._set_span(int(vis[0]), int(vis[-1]))
    cost = dec._search(int(vis[0]), int(vis[-1]))[1]
    return float(cost + (np.isfinite(traj[:, 0]).sum() - len(vis)))  # 重疊而沒用到的觀測：補上正常的代價


def estimate_delays(P: np.ndarray, traj: np.ndarray, cam: np.ndarray, fps: float, sigma: np.ndarray, feet: dict[int, np.ndarray],
                    sides: dict[int, str], reach: float = 0.24, limit: int = 8, workers: int | None = None, verbose: bool = False) -> np.ndarray:
    """各機位比 0 號機位慢幾幀（可以是小數）。traj：去除鏡頭變形的影像座標。看不出來的機位回傳 0。"""
    count = len(P)
    vis = np.isfinite(traj[:, 0])
    span, half = int(round(reach * fps)), int(1.3 * fps)
    pairs: dict[tuple[int, int], list] = {}
    for c in np.where((cam[1:] != cam[:-1]) & (cam[1:] >= 0) & (cam[:-1] >= 0))[0] + 1:
        i, j = int(cam[c - 1]), int(cam[c])
        a, b = c, c
        while a > max(0, c - half) and cam[a - 1] == i:
            a -= 1
        while b < min(len(cam), c + half) and cam[b] == j:
            b += 1
        near = int(0.5 * fps)
        if min(vis[a:c].sum(), vis[c:b].sum()) < 0.3 * fps or min(vis[max(a, c - near):c].sum(), vis[c:min(b, c + near)].sum()) < 0.1 * fps:
            continue  # 切換時球不在畫面上
        key, sign = ((i, j), 1) if i < j else ((j, i), -1)
        pairs.setdefault(key, []).append((a, b, i, j, sign))
    if not pairs:
        return np.zeros(count)
    step = max(1, int(round(0.04 * fps)))
    coarse = np.arange(-(span // step), span // step + 1) * step

    def job(w, d):
        a, b, i, j, sign = w
        delays = np.zeros(count)
        delays[j] = d * sign  # d：編號大的機位比編號小的慢多少；窗內以前一個機位為準
        return (P, traj[a:b], cam[a:b], fps, sigma, {p: np.asarray(xy, float)[a:b] for p, xy in feet.items()}, sides, delays)

    def solve(run):
        rel = {}
        for key, ws in pairs.items():
            ws = sorted(ws, key=lambda w: -(vis[w[0]:w[1]].mean()))[:limit]
            table = {}

            def add(ds):
                ds = [d for d in ds if d not in table and abs(d) <= span + step]
                out = list(run([job(w, d) for d in ds for w in ws]))
                for q, d in enumerate(ds):
                    table[d] = np.array(out[q * len(ws):(q + 1) * len(ws)])

            def total():
                ds = sorted(table)
                m = np.array([table[d] for d in ds])
                return ds, np.minimum(m - m.min(0), 30.0).sum(1)  # 每個切換點最多投 30 分：有的切換點本來就解不好

            add([int(d) for d in coarse])
            for _ in range(2):  # 在最好的附近補滿每一幀
                ds, t = total()
                best = ds[int(np.argmin(t))]
                add(range(best - step - 1, best + step + 2))
            ds, t = total()
            k = int(np.argmin(t))
            if verbose:
                print(f"   機位 {key}：{len(ws)} 個切換點，延遲 {ds[k]:+d} 幀；代價", {int(d): round(float(v), 1) for d, v in zip(ds, t)})
            zero = t[ds.index(0)]
            if zero - t[k] < 6 or abs(ds[k]) > span:
                rel[key] = (0.0, 0.0)
                continue
            f = float(ds[k])
            if 0 < k < len(ds) - 1 and ds[k + 1] - ds[k] == ds[k] - ds[k - 1] == 1:  # 拋物線內插出不到一幀的部分
                l, m, r = t[k - 1:k + 2]
                f += float(np.clip(0.5 * (l - r) / max(l - 2 * m + r, 1e-6), -0.5, 0.5))
            rel[key] = (f, float(zero - t[k]))
        return rel

    workers = workers or os.cpu_count() or 1
    try:
        if workers < 2:
            raise OSError
        with ProcessPoolExecutor(workers) as pool:
            rel = solve(lambda jobs: pool.map(_window_cost, jobs))
    except (OSError, RuntimeError, ImportError, AssertionError):  # 不允許開子行程的環境（例如瀏覽器）
        rel = solve(lambda jobs: map(_window_cost, jobs))
    out, known = np.zeros(count), {0}
    while True:  # 沒有直接切換過的機位，經由其他機位推算
        todo = [(w, k) for k, (_, w) in rel.items() if (k[0] in known) != (k[1] in known)]
        if not todo:
            return out
        i, j = max(todo)[1]
        if i in known:
            out[j] = out[i] + rel[i, j][0]
        else:
            out[i] = out[j] - rel[i, j][0]
        known |= {i, j}
