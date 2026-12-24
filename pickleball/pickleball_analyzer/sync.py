"""機位之間的時間同步。

轉播的每台攝影機傳輸延遲不同（場邊的小型攝影機常慢好幾幀），切換鏡頭的瞬間時間其實會跳一下：
明明球已經飛出去了，切過去卻又看到擊球的瞬間。球速 40 mph 時差 5 幀就是 6 英尺，不處理的話
同一拍會變成兩拍，或整個回合從中間斷開。

作法：切換的前後，球多半還在同一段飛行裡。把兩個機位的觀測放進同一條符合物理的軌跡，試不同的延遲，
看哪一個合得起來；延遲正確時，重疊的那幾幀等於短暫的立體視覺，錯了就對不上。整支影片的切換一起投票。

切換的瞬間球剛好被擋住，就投不出結果。這時改用聲音：轉播的錄音只有一份，每台攝影機拍到的擊球各自和「啪」聲
差多少，相減就是兩台攝影機的時間差。
"""
from __future__ import annotations

import numpy as np

from . import sound
from .decoder import DecoderConfig, RallyDecoder, _Refiner, kink_score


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


def _joint_cost(P, uv, cam, when, sigma, fps) -> float:
    """這些觀測（可以來自不同機位、任意時刻）用同一段飛行來解釋的代價。when：以幀為單位的時刻。"""
    o = np.argsort(when, kind="stable")
    n, t = len(o), when[o]
    traj = np.vstack([np.full((1, 2), np.nan), uv[o], np.full((1, 2), np.nan)])
    slot = np.r_[t[0] - 1, t, t[-1] + 1]
    dec = RallyDecoder(P, traj, fps, {}, sigma, DecoderConfig(), np.r_[cam[o][0], cam[o], cam[o][-1]], np.arange(n + 2) - slot)
    dec._set_span(0, n + 1)
    fit = _Refiner(dec, [(0, dec.START)], n + 1)
    fit.t0 = slot[[0, -1]] / fps
    fit.X[:, 3] = fit.t0
    return float(fit.run(14).cost)


def _one_flight(traj, cam, sig, c, fps):
    """切換點 c 前後、看起來屬於同一段飛行的幀：往外走到第一個明顯的折點或空檔為止。"""
    n, i, j = len(cam), cam[c - 1], cam[c]
    lo, hi = max(0, c - int(0.6 * fps)), min(n - 1, c + int(0.7 * fps))
    score = kink_score(traj, lo, hi, fps, sig, cam)
    vis, gap = np.isfinite(traj[:, 0]), max(3, int(0.09 * fps))
    sides = []
    for way, k in ((-1, i), (1, j)):
        out, f, last = [], c - 1 if way < 0 else c, None
        while lo <= f <= hi and cam[f] == k:
            if vis[f]:
                if last is not None and abs(f - last) > gap:
                    break
                if score[f] > 30 and score[f] >= score[max(lo, f - 3):f + 4].max():
                    break
                out.append(f)
                last = f
            f += way
        sides.append(np.sort(out).astype(int))
    return sides


def _vote(cost: np.ndarray, n: int, usual: float = 0.75) -> np.ndarray:
    """一次切換對「延遲幾幀」的看法（負對數概似）。切換前後剛好有彈跳或擊球時，任何延遲都解釋不好：當成離群值，不影響結果。

    usual：每個觀測的代價超過這麼多，就不像是同一段飛行。"""
    good, bad = -cost, -usual * n
    return -np.logaddexp(good, bad)


def _by_ear(traj, cam, fps, sigma, strength, count, reach) -> dict[tuple[int, int], float]:
    """(i, j) → 機位 j 比 i 慢幾毫秒；聽不出來的不列。strength：錄音每一毫秒突然變大聲的程度。

    球路的轉折（擊球、落地）配上錄音裡的聲響。兩個機位一起找：錄音比 i 晚多少、j 又比 i 慢多少，合起來最吻合。
    分數是比「隨便挑時刻」高出幾個標準差：真的錄音在 8 以上，無關的聲音找遍所有組合也很少超過 5。"""
    n, w, lag, reach = len(cam), max(1, int(0.08 * fps)), sound.LAG, int(reach)
    score = kink_score(traj, 0, n - 1, fps, np.broadcast_to(sigma, count)[np.maximum(cam, 0)], cam)
    turns = np.where((score > 30) & (score >= np.lib.stride_tricks.sliding_window_view(np.pad(score, w), 2 * w + 1).max(-1)))[0]
    near = sound.peaks(strength, max(12, int(500 / fps)))
    near = np.pad((near - near.mean()) / max(near.std(), 1e-6), lag)
    L, D, g, out = np.arange(2 * lag + 1), np.arange(-reach, reach + 1), {}, {}
    for k in range(count):
        t = np.round(1000 * turns[cam[turns] == k] / fps).astype(int)
        if len(t) >= 6:
            g[k] = len(t), near[np.clip(t, 0, len(strength) - 1)[:, None] + L].sum(0)
    for i, j in [(i, j) for j in g for i in g if i < j]:
        both = (g[i][1][:, None] + np.pad(g[j][1], reach, constant_values=-1e9)[L[:, None] + reach - D]) / np.sqrt(g[i][0] + g[j][0])
        a, d = np.unravel_index(int(np.argmax(both)), both.shape)
        rest = both[(np.abs(L - a)[:, None] > 60) | (np.abs(D - D[d]) > 60)].max()
        if both[a, d] > max(6.5, 1.02 * rest):  # 猜「沒有延遲」也可能錯，所以只要比次好的明顯一點就採用
            out[i, j] = float(D[d])
    return out


def estimate_delays(P: np.ndarray, traj: np.ndarray, cam: np.ndarray, fps: float, sigma: np.ndarray, reach: float = 0.3,
                    strength: np.ndarray | None = None, verbose: bool = False) -> np.ndarray:
    """各機位比 0 號機位慢幾幀（可以是小數）。traj：去除鏡頭變形的影像座標。看不出來的機位回傳 0。
    strength：錄音每一毫秒突然變大聲的程度（sound.listen() 的結果）；看不出來的時候用聽的。"""
    count = len(P)
    sigma = np.broadcast_to(np.asarray(sigma, float), count)
    grid = np.arange(-round(reach * fps), round(reach * fps) + 0.1, 0.5)
    zero = len(grid) // 2
    votes: dict[tuple[int, int], np.ndarray] = {}
    for c in np.where((cam[1:] != cam[:-1]) & (cam[1:] >= 0) & (cam[:-1] >= 0))[0] + 1:
        a, b = _one_flight(traj, cam, sigma[np.maximum(cam, 0)], c, fps)
        if min(len(a), len(b)) < 2 or len(a) + len(b) < 12:
            continue
        i, j, fr = int(cam[c - 1]), int(cam[c]), np.r_[a, b]
        # d：切換後的機位比切換前的慢多少；它的第 g 幀其實是在 g − d 拍的
        cost = np.array([_joint_cost(P, traj[fr], cam[fr], np.r_[a, b - d].astype(float), sigma, fps) for d in grid])
        if verbose:
            k = int(np.argmin(cost))
            print(f"   切換 {c / fps:.2f}s 機位 {i}→{j}，{len(a)}+{len(b)} 個觀測：延遲 {grid[k]:+.1f} 幀，每個觀測的代價 {cost[k] / len(fr):.2f}（不修正 {cost[zero] / len(fr):.2f}）")
        v = _vote(cost, len(fr))
        key, v = ((i, j), v) if i < j else ((j, i), v[::-1])
        votes[key] = votes.get(key, 0.0) + v
    rel = {}
    for key, v in votes.items():
        k = int(np.argmin(v))
        f, gain = float(grid[k]), float(v[zero] - v[k])
        if gain < 5 or not 0 < k < len(grid) - 1:  # 和「沒有延遲」分不出來，或超出合理範圍
            f = 0.0
        else:  # 拋物線內插
            l, m, r = v[k - 1:k + 2]
            f += float(np.clip(0.5 * (l - r) / max(l - 2 * m + r, 1e-6), -0.5, 0.5)) * (grid[1] - grid[0])
        rel[key] = (f, float(np.ptp(v)) if 0 < k < len(grid) - 1 else 0.0)
    if strength is not None and count > 1:
        heard = _by_ear(traj, cam, fps, sigma, strength, count, 1000 * reach)
        for key, d in heard.items():
            if rel.get(key, (0, 0))[1] < 5:  # 用看的看不出來
                rel[key] = (d * fps / 1000, 5.0)
        if verbose:
            print("   用聽的：", heard)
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
