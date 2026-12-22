"""從球的 2D 軌跡辨識事件（擊球 hit / 落地 bounce），並重建 3D 球路。

步驟：
 1. 依「可見區段」切開（球消失太久 = 回合結束）。
 2. 用速度突變 |v_after - v_before| 找出候選事件（刻意多抓）。
 3. 每兩個候選事件之間擬合 3D 拋物線；若「一條拋物線」就能解釋相鄰兩段
    （重投影誤差 < merge_px），代表是假事件 → 合併，直到剩下真正的事件。
 4. 交界處的 3D 狀態決定事件種類：
      高度≈0、垂直速度由下轉上、沿球場方向不變 → bounce
      沿球場長軸 (y) 的方向反轉 → hit
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .physics import Ballistic, fit_chain, fit_segment


@dataclass
class BallEvent:
    frame: int
    kind: str  # "hit" | "bounce" | "start" | "end"
    pos: np.ndarray  # 3D (ft)
    v_in: np.ndarray | None = None
    v_out: np.ndarray | None = None
    strength: float = 0.0


@dataclass
class RallyTrack:
    start: int
    end: int
    segments: list[Ballistic] = field(default_factory=list)
    events: list[BallEvent] = field(default_factory=list)

    def segment_at(self, frame: int) -> Ballistic | None:
        for s in self.segments:
            if s.start <= frame <= s.end:
                return s
        return None


def visible_runs(traj: np.ndarray, min_len: int, max_gap: int = 0) -> list[tuple[int, int]]:
    """連續可見的區段；間隔 <= max_gap 幀的區段視為同一回合。"""
    runs = _raw_runs(traj, 1)
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] - 1 <= max_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a + 1 >= min_len]


def _raw_runs(traj: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    ok = ~np.isnan(traj[:, 0])
    runs, s = [], None
    for i, v in enumerate(ok):
        if v and s is None:
            s = i
        if not v and s is not None:
            if i - s >= min_len:
                runs.append((s, i - 1))
            s = None
    if s is not None and len(ok) - s >= min_len:
        runs.append((s, len(ok) - 1))
    return runs


def candidate_events(traj, s, e, k=3, abs_thr=2.0, rel_thr=0.35) -> list[int]:
    idx = np.arange(s + k, e - k + 1)
    if len(idx) == 0:
        return []
    vb = (traj[idx] - traj[idx - k]) / k
    va = (traj[idx + k] - traj[idx]) / k
    dv = np.linalg.norm(va - vb, axis=1)
    spd = 0.5 * (np.linalg.norm(va, axis=1) + np.linalg.norm(vb, axis=1))
    score = dv / np.maximum(abs_thr, rel_thr * spd)
    out = []
    for j in range(len(idx)):
        lo, hi = max(0, j - k), min(len(idx), j + k + 1)
        if score[j] >= 1.0 and score[j] == score[lo:hi].max():
            if not out or idx[j] - out[-1] >= k:
                out.append(int(idx[j]))
    return out


def _fit_all(P, traj, fps, bounds):
    return [fit_segment(P, traj, fps, a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def reconstruct_rally(P, traj, fps, s, e, min_seg=4, merge_px=2.5, drag_c=0.3,
                     noise_px=1.0, bounce_tol=1.25, bounce_abs=2.0, anchor_fn=None, anchor_w=1.5) -> RallyTrack:

    cands = candidate_events(traj, s, e, abs_thr=2.0 * 30 / fps)
    # 遮擋造成的空白中間可能藏著事件：把空白中點也當候選（多餘的會被合併掉）
    nan = np.isnan(traj[s:e + 1, 0])
    for a, b in _raw_runs(np.where(nan[:, None], 0.0, np.nan), 3):
        cands.append(s + (a + b) // 2)
    cands = sorted(set(cands))
    # 太靠近端點或彼此太近的候選事件先去掉
    bounds = [s]
    for c in cands:
        if c - bounds[-1] >= min_seg and e - c >= min_seg:
            bounds.append(c)
    bounds.append(e)
    segs = _fit_all(P, traj, fps, bounds)
    # 貪婪合併：若一條拋物線就能解釋相鄰兩段（重投影誤差小），交界就是假事件
    while len(bounds) > 2:
        merged = [fit_segment(P, traj, fps, bounds[i - 1], bounds[i + 1]) for i in range(1, len(bounds) - 1)]
        cost = [m.rmse_px for m in merged]
        j = int(np.argmin(cost))
        if cost[j] > merge_px:
            break
        del bounds[j + 1]
        segs[j:j + 2] = [merged[j]]
    # 位置微調：在 ±2 幀內找讓兩段擬合誤差最小的交界
    for i in range(1, len(bounds) - 1):
        best = (segs[i - 1].rmse_px + segs[i].rmse_px, bounds[i], segs[i - 1], segs[i])
        for d in (-2, -1, 1, 2):
            b = bounds[i] + d
            if b - bounds[i - 1] < min_seg or bounds[i + 1] - b < min_seg:
                continue
            A = fit_segment(P, traj, fps, bounds[i - 1], b)
            B = fit_segment(P, traj, fps, b, bounds[i + 1])
            if A.rmse_px + B.rmse_px < best[0]:
                best = (A.rmse_px + B.rmse_px, b, A, B)
        _, bounds[i], segs[i - 1], segs[i] = best

    # 整段回合聯合擬合（事件點位置連續）。每個交界做假設檢定：
    # 強制該點 z=0（落地）後若誤差幾乎不變、且速度型態像反彈 → 落地。
    segs = fit_chain(P, traj, fps, bounds, drag_c=drag_c)
    ground: set[int] = set()
    for i in range(1, len(bounds) - 1):
        free_cost = segs[i - 1].rmse_px + segs[i].rmse_px
        test = fit_chain(P, traj, fps, bounds, drag_c=drag_c, ground_knots={i})
        g_cost = test[i - 1].rmse_px + test[i].rmse_px
        t = bounds[i] / fps
        vin, vout = test[i - 1].vel(t), test[i].vel(t)
        fin, fout = segs[i - 1].vel(t), segs[i].vel(t)
        z_free = segs[i].p0[2]
        forced_like = vin[2] < 0 < vout[2] and not _reversed(vin, vout)
        free_like = not _reversed(fin, fout)
        cost_ok = g_cost <= bounce_tol * free_cost + bounce_abs * noise_px
        # 自由擬合高度已接近地面（或在地面下，物理上不可能）→ 很可能是落地
        if forced_like and ((cost_ok and free_like) or z_free < 0.6):
            ground.add(i)
    if ground:
        segs = fit_chain(P, traj, fps, bounds, drag_c=drag_c, ground_knots=ground)
    bounds, segs, ground = _repair_missing_hits(P, traj, fps, bounds, segs, ground, drag_c, min_seg)
    if anchor_fn is not None:
        # 以球員位置錨定擊球點深度（長焦轉播鏡頭沿視線方向的深度很不確定）
        kp = {}
        for i in range(1, len(bounds) - 1):
            if i in ground:
                continue
            a = anchor_fn(bounds[i], segs[i].p0)
            if a is not None:
                kp[i] = (a, anchor_w)
        a0 = anchor_fn(bounds[0], segs[0].p0)
        if a0 is not None:
            kp[0] = (a0, anchor_w)
        if kp:
            segs = fit_chain(P, traj, fps, bounds, drag_c=drag_c, ground_knots=ground, knot_priors=kp)
    kinds = {i: ("bounce" if i in ground else "hit") for i in range(1, len(bounds) - 1)}

    rt = RallyTrack(start=s, end=e, segments=segs)
    t0 = s / fps
    rt.events.append(BallEvent(s, "start", segs[0].pos(t0), None, segs[0].vel(t0)))
    for i in range(1, len(bounds) - 1):
        f = bounds[i]
        t = f / fps
        A, B = segs[i - 1], segs[i]
        pos = B.p0.copy()
        vin, vout = A.vel(t), B.vel(t)
        rt.events.append(BallEvent(f, kinds[i], pos, vin, vout, float(np.linalg.norm(vout - vin))))
    t1 = e / fps
    rt.events.append(BallEvent(e, "end", segs[-1].pos(t1), segs[-1].vel(t1), None))
    for ev in rt.events:
        if ev.kind == "bounce":
            ev.pos = ev.pos.copy()
            ev.pos[2] = 0.0
    return rt


def _repair_missing_hits(P, traj, fps, bounds, segs, ground, drag_c, min_seg):
    """回合結構修補：用比賽規則找出「一定漏了一拍」的地方，搜尋並補上。

    1. 球在 S 側落地後，下一個事件必須是 S 側的擊球。
    2. 兩個相鄰的擊球不能在同一側（每一拍都要過網），中間一定漏了對面那一拍。
    3. 球在空中飛很久才結束（> 0.6 s 且之前剛落地）也代表漏拍。
    在兩事件之間搜尋最佳的新交界，若它在該有的那一側、方向反轉且誤差明顯下降，就補上。
    """
    from .court import other_side, side_of

    def side_at(i):
        return side_of(segs[i].p0[1])

    i = 1
    guard = 0
    while i < len(bounds) - 1 and guard < 60:
        guard += 1
        j = i + 1
        last = len(bounds) - 1
        need = None
        if i in ground:
            S = side_at(i)
            nxt_ok = j < last and j not in ground and side_at(j) == S
            long_end = j == last and (bounds[j] - bounds[i]) > 0.6 * fps
            if not nxt_ok and (j < last or long_end):
                need = S
        elif j < last and j not in ground and side_at(j) == side_at(i):
            need = other_side(side_at(i))
        if need is None or bounds[j] - bounds[i] < 2 * min_seg:
            i += 1
            continue
        base = segs[i].rmse_px
        best = None
        step = 1 if bounds[j] - bounds[i] < 40 else 2
        for f in range(bounds[i] + min_seg, bounds[j] - min_seg + 1, step):
            nb = bounds[:i + 1] + [f] + bounds[i + 1:]
            ng = {k if k <= i else k + 1 for k in ground}
            trial = fit_chain(P, traj, fps, nb, drag_c=drag_c, ground_knots=ng)
            cost = trial[i].rmse_px + trial[i + 1].rmse_px
            if best is None or cost < best[0]:
                best = (cost, f, nb, ng, trial)
        accepted = False
        if best is not None:
            cost, f, nb, ng, trial = best
            t = f / fps
            vin, vout = trial[i].vel(t), trial[i + 1].vel(t)
            kp = trial[i + 1].p0
            if (cost < 0.7 * base and _reversed(vin, vout) and side_of(kp[1]) == need and 0.3 < kp[2] < 10):
                bounds, ground, segs = nb, ng, trial
                accepted = True
        if not accepted:
            i += 1
    return bounds, segs, ground


def _reversed(vin, vout) -> bool:
    return bool(np.sign(vin[1]) != np.sign(vout[1]) and abs(vin[1]) > 2 and abs(vout[1]) > 2)


def classify(pos, vin, vout, ground_ft: float = 1.0) -> str:
    reversed_y = _reversed(vin, vout)
    if pos[2] < ground_ft and vin[2] < 0 < vout[2] and not reversed_y:
        return "bounce"
    if reversed_y:
        return "hit"
    # 同方向但速度/高度大幅改變：低處 = 落地，高處 = 觸拍（例如擦網、追身球）
    return "bounce" if pos[2] < 1.5 * ground_ft and vout[2] > 0 else "hit"


def estimate_noise_px(traj: np.ndarray) -> float:
    """用二階差分的 MAD 估計球座標的量測雜訊（像素）。"""
    d2 = traj[2:] - 2 * traj[1:-1] + traj[:-2]
    d2 = d2[~np.isnan(d2[:, 0])]
    if len(d2) < 10:
        return 1.0
    mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0).mean()
    return float(1.4826 * mad / np.sqrt(6))


def ray_anchor(P, players_at, max_horiz_ft: float = 4.0, z_range=(0.4, 8.5)):
    """建立錨點函式：沿著「相機 → 目前估計點」的視線，找最靠近某位球員的位置。

    players_at(frame) -> [(x, y), ...]。回傳 anchor(frame, est_xyz) -> xyz 或 None。
    """
    Pn = P / np.linalg.norm(P[2, :3])
    M = Pn[:, :3]
    C = -np.linalg.solve(M, Pn[:, 3])

    def anchor(frame, est):
        d = np.asarray(est, float) - C
        if np.linalg.norm(d[:2]) < 1e-6:
            return None
        best, bd = None, np.inf
        for px, py in players_at(frame):
            # 視線在水平面上離球員 (px, py) 最近的參數 s
            s = ((px - C[0]) * d[0] + (py - C[1]) * d[1]) / (d[0] ** 2 + d[1] ** 2)
            q = C + s * d
            hd = float(np.hypot(q[0] - px, q[1] - py))
            if s > 0 and z_range[0] <= q[2] <= z_range[1] and hd < bd:
                best, bd = q, hd
        return best if best is not None and bd <= max_horiz_ft else None

    return anchor


def reconstruct(P, traj, fps, min_rally_s: float = 1.0, drag_c: float = 0.3, players_at=None) -> list[RallyTrack]:
    noise = estimate_noise_px(traj)
    merge_px = max(2.5, 1.6 + 2.2 * noise)
    anchor = ray_anchor(P, players_at) if players_at is not None else None
    return [reconstruct_rally(P, traj, fps, s, e, merge_px=merge_px, drag_c=drag_c, noise_px=noise, anchor_fn=anchor)
            for s, e in visible_runs(traj, int(min_rally_s * fps), max_gap=int(0.5 * fps))]
