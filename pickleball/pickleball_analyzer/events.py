"""球的 2D 軌跡 + 球員位置 → 每個回合的 3D 球路與事件。

真正的解題在 decoder.py；這裡負責：估計量測雜訊、把整支影片切成「球看得到」的區段、
分配到多個 CPU 核心，最後把結果整理成一個個回合 (RallyTrack)。
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .court import FAR, NEAR, NET_Y
from .decoder import DecoderConfig, Event, Flight, RallyDecoder, drop_outliers


@dataclass
class RallyTrack:
    start: float  # 秒：第一個事件
    end: float  # 秒：最後一個事件
    events: list[Event] = field(default_factory=list)
    flights: list[Flight] = field(default_factory=list)
    rmse_px: float = 0.0
    extra: float = 0.0  # 見 decoder.Decoded.extra
    rushed: int = 0  # 見 decoder.Decoded.rushed
    whole: float = 0.0  # 見 decoder.Decoded.whole
    joined: bool = False  # 從別的地方（計分板）知道看到的第一拍不是發球
    forced: bool = False  # 本來看不出有人在打球，是因為這段時間裡一定有一分，才勉強找出來的

    @property
    def partial(self) -> bool:
        """影片開始時（或球進入畫面時）回合已經在進行，沒看到發球。"""
        return bool(self.events) and (self.joined or self.events[0].kind == "start")

    def pos(self, t: float) -> np.ndarray | None:
        for f in self.flights:
            if f.t0 <= t <= f.t1:
                return f.pos(t)
        return None


def settle(events: list[Event], flights: list[Flight], after: float = 1.6) -> tuple[list[Event], list[Flight]]:
    """回合結束後，球會被踢、被撿、被拍回去，飛行模型不再適用：最多多留 after 秒，一發現對不上畫面就收掉。"""
    last = max((i for i, e in enumerate(events) if e.kind == "hit"), default=None)
    over = None if last is None else next((i for i in range(last + 1, len(events)) if events[i].dead or events[i].kind == "net"), None)
    if over is None:
        return events, flights
    usual = float(np.median([f.rmse_px for f in flights[:over] if f.n_obs] or [1.0]))
    n = over
    while n < len(flights) and flights[n].t0 < events[over].t + after and flights[n].rmse_px <= 3.0 * max(1.0, usual):
        n += 1
    return events[:n + 1], flights[:n]


def visible_runs(traj: np.ndarray, min_len: int, max_gap: int = 0, sky_gap: int = 0, cam: np.ndarray | None = None, jumps=()) -> list[tuple[int, int]]:
    """連續看得到球的區段；中間消失不超過 max_gap 幀的視為同一段。

    sky_gap：高吊球從畫面上緣飛出去再掉回來時，允許消失更久。jumps：跳接後的第一幀，前後一定不是同一段。
    """
    vis = np.where(~np.isnan(traj[:, 0]))[0]
    if len(vis) == 0:
        return []
    gap = np.diff(vis) - 1
    cut = gap > max_gap
    if cam is not None:  # 中間插播特寫或重播：不是同一段
        off = np.r_[0, np.cumsum(cam < 0)]
        cut |= off[vis[1:]] - off[vis[:-1]] > 0.6 * max_gap
    if sky_gap > max_gap and len(vis) > 3:
        y, dy = traj[vis, 1], np.r_[0.0, np.diff(traj[vis, 1]) / np.maximum(np.diff(vis), 1)]
        up, down = y[:-1] + 3 * dy[:-1] < 0, y[1:] - 3 * np.r_[dy[2:], 0.0] < 0
        cut &= ~(up & down & (gap <= sky_gap))
    if len(jumps):
        cut |= np.diff(np.searchsorted(np.sort(jumps), vis, "right")) > 0
    cut = np.where(cut)[0]
    starts, ends = np.r_[vis[0], vis[cut + 1]], np.r_[vis[cut], vis[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a + 1 >= min_len]


def estimate_noise_px(traj: np.ndarray) -> float:
    """用二階差分的 MAD 估計球座標的量測雜訊（像素）。"""
    d2 = traj[2:] - 2 * traj[1:-1] + traj[:-2]
    d2 = d2[~np.isnan(d2[:, 0])]
    if len(d2) < 10:
        return 1.0
    mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0).mean()
    return float(1.4826 * mad / np.sqrt(6))


def player_sides(feet: dict[int, np.ndarray]) -> dict[int, str]:
    out = {}
    for pid, xy in feet.items():
        y = xy[:, 1][np.isfinite(xy[:, 1])]
        if len(y):
            out[pid] = NEAR if np.median(y) > NET_Y else FAR
    return out


class _At:
    """幀 → 球員位置（可以被 pickle，供多行程使用）。"""

    def __init__(self, xy):
        self.xy = xy

    def __call__(self, f):
        p = self.xy[min(max(int(f), 0), len(self.xy) - 1)]
        return p if np.isfinite(p[0]) else None


def _track(d) -> RallyTrack:
    ev, fl = settle(d.events, d.flights)
    seen = np.array([f.n_obs for f in fl], float)
    rmse = float(np.sqrt((seen * np.square([f.rmse_px for f in fl])).sum() / max(1.0, seen.sum())))
    return RallyTrack(ev[0].t, ev[-1].t, ev, fl, rmse, d.extra, d.rushed, d.whole)


def _decode_span(args):
    P, traj, fps, feet, sides, sigma, cfg, cam, late, swings, view, heard, judge, s, e = args
    players = {p: {"pos": _At(feet[p]), "side": sides[p], "swing": swings.get(p)} for p in sides}
    return RallyDecoder(P, traj, fps, players, sigma, cfg, cam, late, view, heard).decode(s, e, None if judge is None else lambda out: judge([_track(d) for d in out]))


def noise_by_camera(traj: np.ndarray, cam: np.ndarray, count: int) -> np.ndarray:
    """各機位的量測誤差（像素）。"""
    return np.array([max(0.7, 1.2 * estimate_noise_px(np.where((cam == c)[:, None], traj, np.nan))) for c in range(count)])


def reconstruct(P, traj: np.ndarray, fps: float, feet: dict[int, np.ndarray], cfg: DecoderConfig | None = None,
                sigma=None, workers: int | None = None, progress=None, cam: np.ndarray | None = None,
                late: np.ndarray | None = None, swings: dict | None = None, jumps=(), view: np.ndarray | None = None, sides: dict | None = None,
                heard: np.ndarray | None = None, judge=None) -> list[RallyTrack]:
    """traj: (N, 2) 每幀球的影像座標（NaN = 看不到）；feet: 球員 id → (N, 2) 球場座標。

    P：(3, 4) 投影矩陣；多機位時是 (C, 3, 4)，cam 是每一幀的機位（-1 = 不是現場畫面），
    late 是每一幀比它的時間格晚多少（不到一幀的部分；見 sync.py）；swings 是各球員的球拍位置（見 pose.swing）。
    jumps：跳接後的第一幀：前後是不相干的兩段，解其中一段時，另一段當作不是現場畫面。
    view：鏡頭會動的時候，每一幀用 P 的第幾個；cam 是第幾個連續鏡頭。sides：每位球員在哪一側（沒給就看平均位置）。
    heard：每一幀如果有人擊球，錄音聽起來像不像（見 RallyDecoder）。judge([RallyTrack]) → 另外要付的代價，用來挑結尾（見 RallyDecoder.decode）。"""
    P = np.asarray(P, float).reshape(-1, 3, 4)
    own = np.zeros(len(traj), int) if cam is None else np.asarray(cam, int)
    take = np.searchsorted(np.sort(jumps), np.arange(len(traj)), "right") if len(jumps) else np.zeros(len(traj), int)
    traj = np.where((own >= 0)[:, None], traj, np.nan)
    count = len(P) if view is None else int(max(own.max(), 0)) + 1
    sigma = noise_by_camera(traj, own, count) if sigma is None else np.broadcast_to(np.asarray(sigma, float), count)
    traj = drop_outliers(traj, sigma[np.maximum(own, 0)], own + count * take)
    feet = {p: np.asarray(xy, float) for p, xy in feet.items()}
    sides = sides or player_sides(feet)
    spans = visible_runs(traj, max(8, int(0.5 * fps)), max_gap=int(1.2 * fps), sky_gap=int(3.2 * fps), cam=own, jumps=jumps)
    only = lambda s: (traj, own) if not take[-1] else (np.where((take == take[s])[:, None], traj, np.nan), np.where(take == take[s], own, -1))
    jobs = [(P, q, fps, feet, sides, sigma, cfg, c, late, swings or {}, view, heard, judge, s, e) for s, e in spans for q, c in [only(s)]]
    workers = min(len(jobs), workers or os.cpu_count() or 1)
    decoded = []

    def collect(results):
        for k, r in enumerate(results, 1):
            decoded.extend(r)
            if progress:
                progress(k / len(jobs))

    if workers > 1:
        # 長的區段先做，核心比較不會閒置
        order = sorted(range(len(jobs)), key=lambda k: jobs[k][-2] - jobs[k][-1])
        try:
            with ProcessPoolExecutor(workers) as pool:
                collect(pool.map(_decode_span, [jobs[k] for k in order]))
        except (OSError, RuntimeError, ImportError, AssertionError):  # 不允許開子行程的環境（例如瀏覽器）
            decoded.clear()
            collect(map(_decode_span, jobs))
    else:
        collect(map(_decode_span, jobs))
    return sorted(map(_track, decoded), key=lambda r: r.start)
