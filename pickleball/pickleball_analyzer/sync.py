"""機位之間的時間同步，以及各機位看的是不是同一個方向。

轉播的每台攝影機傳輸延遲不同（場邊的小型攝影機常慢好幾幀），切換鏡頭的瞬間時間其實會跳一下：
明明球已經飛出去了，切過去卻又看到擊球的瞬間。球速 40 mph 時差 5 幀就是 6 英尺，不處理的話
同一拍會變成兩拍，或整個回合從中間斷開。

作法：切換的前後，球多半還在同一段飛行裡。把兩個機位的觀測放進同一條符合物理的軌跡，試不同的延遲，
看哪一個合得起來；延遲正確時，重疊的那幾幀等於短暫的立體視覺，錯了就對不上。整支影片的切換一起投票。

切換的前後剛好有人擊球、球剛好落地或被擋住，就投不出結果。這時依序改用：
1. 聲音：轉播的錄音只有一份，每台攝影機拍到的擊球各自和「啪」聲差多少，相減就是兩台攝影機的時間差。
2. 完整解碼：切換前後各一秒多，連同擊球、落地一起解，看延遲多少的時候整段最合理。慢很多，但是只看一次切換也很準。

同一支影片的其他片段量過同樣兩個機位的話（known），那個答案會當成先驗。

方向：球場轉 180 度長得一模一樣，單看一個機位分不出哪邊是哪邊。同一段飛行也能回答這個問題：放反的話，球等於突然掉頭飛。
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import sound
from .court import COURT_LENGTH, COURT_WIDTH
from .decoder import DecoderConfig, RallyDecoder, _Refiner, drop_outliers, kink_score

SURE = 5.0  # 負對數概似差多少以上才算數
TURN = np.array([[-1.0, 0, 0, COURT_WIDTH], [0, -1, 0, COURT_LENGTH], [0, 0, 1, 0], [0, 0, 0, 1]])  # 球場轉 180 度：P @ TURN


def apart(cam: np.ndarray, jumps) -> np.ndarray:
    """剪接點的前一格當作不是現場畫面，這樣就不會拿跳到別的時間的切換來對時、認方向。jumps：跳過去之後的第一幀們。"""
    cam = cam.copy()
    cam[np.array(jumps, int) - 1] = -1
    return cam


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


def same_end(P: np.ndarray, traj: np.ndarray, cam: np.ndarray, fps: float, sigma: np.ndarray, reach: float = 0.3) -> dict[tuple[int, int], float]:
    """球的飛行支不支持各機位現在的方向？{(i, j): 對數勝算}，正 = 現在這樣就對，負 = 其中一台要轉 180 度。

    每次切換都用兩種方向、各種延遲去試，比較最合理的那一個。切換的瞬間剛好落地或擊球時，放反的方向也可能碰巧說得通
    （模擬的比賽裡 50 次大約 1 次），所以一次切換最多只給 4，要有別的線索一起支持才算有把握。"""
    out, step, far = {}, max(1.0, round(fps / 30)), round(reach * fps)
    for c in np.where((cam[1:] != cam[:-1]) & (cam[1:] >= 0) & (cam[:-1] >= 0))[0] + 1:
        a, b = _one_flight(traj, cam, sigma[np.maximum(cam, 0)], c, fps)
        if min(len(a), len(b)) < 2 or len(a) + len(b) < 8:
            continue
        i, j, fr = int(cam[c - 1]), int(cam[c]), np.r_[a, b]
        other = P.copy()
        other[j] = P[j] @ TURN
        low = []
        for cams in (P, other):
            cost = {d: _joint_cost(cams, traj[fr], cam[fr], np.r_[a, b - d].astype(float), sigma, fps) for d in np.arange(-far, far + 0.1, step)}
            for h in (step / 2, step / 4):
                d = min(cost, key=cost.get)
                cost.update({q: _joint_cost(cams, traj[fr], cam[fr], np.r_[a, b - q].astype(float), sigma, fps) for q in (d - h, d + h)})
            low.append(_vote(np.float64(min(cost.values())), len(fr), 3.0))
        key = min(i, j), max(i, j)
        out[key] = out.get(key, 0.0) + float(np.clip(low[1] - low[0], -4, 4))
    return out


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


class _At:
    """幀 → 球員位置。"""

    def __init__(self, xy):
        self.xy = xy

    def __call__(self, f):
        p = self.xy[min(max(int(f), 0), len(self.xy) - 1)]
        return p if np.isfinite(p[0]) else None


def _play_cost(job) -> float:
    """一小段有一次切換的畫面（cam：0 = 切換前、1 = 切換後、−1 = 沒有）：假設切換後的機位慢 d 幀，完整解碼的代價。"""
    P, traj, cam, feet, sides, fps, sigma, d = job
    more = int(np.ceil(max(0.0, -d))) + 1  # 切換後的機位如果比較快，它的觀測要往後移
    cam, traj = np.r_[cam, np.full(more, -1)], np.vstack([traj, np.full((more, 2), np.nan)])
    feet = {p: np.vstack([xy, np.repeat(xy[-1:], more, 0)]) for p, xy in feet.items()}
    count = np.isfinite(traj[:, 0]).sum()
    cam, late, traj, feet, _ = to_world_time(np.array([0.0, float(d)]), cam, traj, feet)
    vis = np.where(np.isfinite(traj[:, 0]))[0]
    if len(vis) < 8:
        return np.inf
    players = {p: {"pos": _At(feet[p]), "side": s, "swing": None} for p, s in sides.items()}
    dec = RallyDecoder(P, drop_outliers(traj, sigma[np.maximum(cam, 0)], cam), fps, players, sigma, None, cam, late)
    s, e = int(vis[0]), int(vis[-1])
    dec._set_span(s, e)
    return float(dec._search(s, e)[1]) + float(count - len(vis))  # 兩邊重疊而沒用到的觀測，也算它一般的代價，不同的延遲才能比


def by_play(P, traj, cam, feet, fps, sigma, i, j, reach: float = 0.3, workers=None, around: float = 1.15, most: int = 3, guess: bool = False):
    """機位 j 比 i 慢幾幀？→ (延遲, 比別的可能好多少, 代價, 比「沒有延遲」好多少)，沒有可以用的切換時回傳 None。

    先隔 60 幾毫秒試一次，再往最好的兩個附近細找；幀率高的影片這一步只用一半的幀。最後用全部的幀比較前三名。
    guess：說不準是幾幀時，切換前後多看一點，只比較前三名和「沒有延遲」，回傳最可能的（最後一個數字只有這時候才有）。"""
    vis, sides = np.isfinite(traj[:, 0]), {}
    for p, xy in feet.items():
        if np.isfinite(xy[:, 1]).any():
            sides[p] = "near" if np.nanmedian(xy[:, 1]) > 22 else "far"

    def windows(w):  # 每次切換的前後各看 w 幀
        out = []
        for c in np.where(((cam[1:] == j) & (cam[:-1] == i)) | ((cam[1:] == i) & (cam[:-1] == j)))[0] + 1:
            a, b = c - 1, c
            while a > max(0, c - w) and cam[a - 1] == cam[c - 1]:
                a -= 1
            while b < min(len(cam), c + w) and cam[b] == cam[c]:
                b += 1
            if min(vis[a:c].sum(), vis[c:b].sum()) >= max(5, 0.12 * fps):
                out.append((int(vis[max(a, c - w // 2):c].sum() + vis[c:c + w // 2].sum()), a, c, b))
        return sorted(out, reverse=True)[:most]

    cuts = windows(int(around * fps))
    if not cuts:
        return None

    def look(run, into, ds, skip, cuts=cuts):
        ds, todo = sorted({d for d in ds if d not in into and abs(d) <= far}), []
        for d in ds:
            for _, a, c, b in cuts:
                k = [cam[c - 1], cam[c]]
                todo.append((P[k], traj[a:b:skip], (np.arange(a, b, skip) >= c).astype(int), {p: feet[p][a:b:skip] for p in sides}, sides, fps / skip, sigma[k], (d if cam[c] == j else -d) / skip))
        into.update(zip(ds, np.array(list(run(_play_cost, todo))).reshape(len(ds), len(cuts)).sum(1).tolist()))

    skip, step, far, apart = 2 if fps > 40 else 1, max(1, int(round(0.065 * fps))), int(round(reach * fps)), max(1.0, 0.045 * fps)

    def search(run):
        rough, full, best = {}, {}, []
        look(run, rough, [*range(0, far + 1, step), *range(0, -far - 1, -step)], skip)
        for d in sorted(rough, key=rough.get)[:2]:
            look(run, rough, range(d - step + 1, d + step), skip)
        for d in sorted(rough, key=rough.get):
            if len(best) < 3 and all(abs(d - q) > apart for q in best):
                best.append(d)
        if skip == 1:
            full = rough
        look(run, full, best, 1)
        while True:  # 往更低的地方走，兩邊的鄰居都算過才停
            d = min(full, key=full.get)
            if abs(d) >= far or {d - 1, d + 1} <= full.keys():
                break
            look(run, full, (d - 1, d + 1), 1)
        at, clear, m = 0.0, 0.0, full[d]
        if abs(d) < far and np.isfinite([full[d - 1], m, full[d + 1]]).all():
            l, r = full[d - 1], full[d + 1]
            at, clear = d + float(np.clip(0.5 * (l - r) / max(l - 2 * m + r, 1e-6), -0.5, 0.5)), min((c for q, c in full.items() if abs(q - d) > apart), default=m) - m
        if clear >= SURE or not guess:
            return at, clear, m, 0.0
        long = {}
        look(run, long, [0, *best], skip, windows(int(2.6 * fps))[:1])
        q, v = np.array(list(long), float), np.array(list(long.values())) + 0.5 * (np.array(list(long)) / fps / 0.12) ** 2  # 轉播的機位很少差到 0.2 秒以上
        k = int(np.argmin(v))
        if not np.isfinite(v[k]):
            return at, clear, m, 0.0
        near = np.where(q * q[k] > 0, np.exp(np.clip(v[k] - v, -50, 0)), 0.0)  # 差不多好的幾個取平均
        return (float((near * q).sum() / near.sum()) if q[k] else 0.0), clear, m, float(np.nan_to_num(long[0] - v[k], posinf=2 * SURE))

    workers = min(len(cuts) * 9, workers or os.cpu_count() or 1)
    try:
        if workers < 2:
            raise OSError
        with ProcessPoolExecutor(workers) as pool:
            return search(pool.map)
    except (OSError, RuntimeError, ImportError, AssertionError):  # 不允許開子行程的環境（例如瀏覽器）
        return search(map)


def _settle(grid, v, apart: float):
    """→ (延遲, 有多確定)。確定的程度：最低點比距離 apart 以外的都低多少；最低點在邊緣的不算。"""
    k = int(np.argmin(v))
    if not 0 < k < len(v) - 1:
        return 0.0, 0.0
    l, m, r = v[k - 1:k + 2]
    f = float(np.clip(0.5 * (l - r) / max(l - 2 * m + r, 1e-6), -0.5, 0.5)) * (grid[1] - grid[0])  # 拋物線內插
    return float(grid[k]) + f, float(v[np.abs(grid - grid[k]) > apart].min() - m)


def remember(meta: dict) -> list[list]:
    """一次分析量到的機位時間差：[[機位在哪裡 (ft), 慢幾秒], …]，給同一支影片的其他片段用。沒有真的量到的不列。"""
    out = [[c["center_ft"], c["delay_s"]] for c in meta.get("cameras") or [] if c.get("synced")]
    return out if len(out) > 1 else []


def same_spot(a, b, tol: float = 3.0) -> int:
    """兩次分析裡的機位是不是同一台：1 = 是，−1 = 是，但球場轉了 180 度，0 = 不是（或分不出來）。單位 ft。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int(np.linalg.norm(a - b) < tol) - int(np.linalg.norm([COURT_WIDTH - a[0] - b[0], COURT_LENGTH - a[1] - b[1], a[2] - b[2]]) < tol)


def _pairs(late, centers):
    """remember() 的結果裡，哪些是現在這幾個機位 → (i, j, i 有沒有轉, j 有沒有轉, j 比 i 慢幾秒)。"""
    for cams in late or []:
        near = [next(((s, d) for c, d in cams if (s := same_spot(c, at))), None) for at in centers]
        for j, b in enumerate(near):
            for i, a in enumerate(near[:j]):
                if a and b:
                    yield i, j, a[0], b[0], b[1] - a[1]


def recall(late: list[list[list]] | None, centers, fps: float) -> dict[tuple[int, int], float]:
    """remember() 的結果（可以好幾份）→ {(i, j): 機位 j 比 i 慢幾幀}。"""
    seen: dict[tuple[int, int], list[float]] = {}
    for i, j, a, b, d in _pairs(late, centers):
        if a == b:
            seen.setdefault((i, j), []).append(d * fps)
    return {k: float(np.median(v)) for k, v in seen.items()}


def layout(late: list[list[list]] | None, centers) -> dict[tuple[int, int], float]:
    """remember() 的結果 → {(i, j): 對數勝算}：這兩台的方向和以前一致嗎？轉播的機位整場都架在同一個地方。"""
    seen: dict[tuple[int, int], float] = {}
    for i, j, a, b, _ in _pairs(late, centers):
        seen[i, j] = seen.get((i, j), 0.0) + 10.0 * a * b
    return seen


def estimate_delays(P: np.ndarray, traj: np.ndarray, cam: np.ndarray, fps: float, sigma: np.ndarray, reach: float = 0.3, strength: np.ndarray | None = None,
                    verbose: bool = False, feet: dict | None = None, known: dict | None = None, sure: list | None = None, workers: int | None = None) -> np.ndarray:
    """各機位比 0 號機位慢幾幀（可以是小數）。traj：去除鏡頭變形的影像座標。看不出來的機位回傳 0。

    strength：錄音每一毫秒突然變大聲的程度（sound.listen() 的結果）；用看的看不出來就用聽的。
    feet：球員 id → 每一幀的球場座標；還是不知道的時候，連同擊球、落地完整解碼來比較。
    known：{(i, j): j 比 i 慢幾幀}，同一支影片的其他片段量到的。sure：給一個清單的話，會放進每個機位是不是真的量到了。"""
    count, known = len(P), known or {}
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
    pairs = {(int(min(a, b)), int(max(a, b))) for a, b in zip(cam[:-1], cam[1:]) if a != b and min(a, b) >= 0}
    apart, rel = max(1.0, 0.045 * fps), {}
    for key in pairs:
        v = votes.get(key, np.zeros(len(grid)))
        if key in known:
            v = v + np.minimum(8.0, 5.0 * ((grid - known[key]) / apart) ** 2)
        f, w = _settle(grid, v, apart)
        rel[key] = (f, w) if w >= SURE or v[zero] - v.min() >= SURE else (0.0, 0.0)  # 至少要明顯比「沒有延遲」好；還有別的可能時 w 不到 SURE，下面再確認
    if strength is not None and count > 1 and any(w < SURE for _, w in rel.values()):
        heard = _by_ear(traj, cam, fps, sigma, strength, count, 1000 * reach)
        for key, d in heard.items():
            if rel.get(key, (0, 0))[1] < SURE:
                rel[key] = (d * fps / 1000, SURE)
        if verbose:
            print("   用聽的：", heard)
    for key, (_, w) in list(rel.items()):
        if w < SURE and feet:
            got = by_play(P, traj, cam, feet, fps, sigma, *key, reach, workers, guess=True)
            if verbose:
                print(f"   完整解碼 {key}：{got and f'延遲 {got[0]:+.1f} 幀，比其他的好 {got[1]:.1f}，比沒有延遲好 {got[3]:.1f}'}")
            if got and max(got[1], got[3]) >= SURE:  # 確定有延遲、只是說不準是幾幀：用最可能的，但不給別的片段沿用。當成沒有的話，球路會在切換的地方斷掉，一個回合變成兩個
                rel[key] = got[:2]
    out, done, true = np.zeros(count), {0}, {0}
    while todo := [(w, k) for k, (_, w) in rel.items() if (k[0] in done) != (k[1] in done)]:  # 沒有直接切換過的機位，經由其他機位推算
        w, (i, j) = max(todo)
        a, b = (i, j) if i in done else (j, i)
        out[b] = out[a] + rel[i, j][0] * (1 if a == i else -1)
        done.add(b)
        if w >= SURE and a in true:
            true.add(b)
    if sure is not None:
        sure[:] = [k in true for k in range(count)]
    return out
