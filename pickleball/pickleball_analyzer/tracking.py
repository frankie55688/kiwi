"""球員與球的追蹤。"""
from __future__ import annotations

import numpy as np

from .court import NET_Y, Court


class PlayerTracker:
    """最多 4 名球員的穩定 ID 追蹤（在球場座標中做貪婪配對）。

    暫時消失的軌跡會保留，之後以同側、距離最近的偵測接回，
    因此整場比賽的 ID 保持 1..4 不變。
    """

    def __init__(self, court: Court, max_players: int = 4, gate_ft: float = 5.0):
        self.court = court
        self.max_players = max_players
        self.gate = gate_ft
        self.tracks: dict[int, dict] = {}  # id -> {"pos": xy, "last": frame}
        self.history: dict[int, dict[int, tuple]] = {}  # id -> {frame: (cx, cy, bbox)}

    def update(self, frame_idx: int, dets) -> dict[int, tuple]:
        if not dets:
            return {}
        feet = self.court.to_court([d.foot for d in dets])
        pairs = []
        for tid, tr in self.tracks.items():
            lost = frame_idx - tr["last"]
            gate = self.gate + 0.6 * lost
            for j, f in enumerate(feet):
                dist = float(np.linalg.norm(f - tr["pos"]))
                same_side = (f[1] < NET_Y) == (tr["pos"][1] < NET_Y)
                if dist < gate or (lost > 3 and same_side and len(self.tracks) >= self.max_players):
                    pairs.append((dist + (0 if same_side else 100), tid, j))
        pairs.sort()
        used_t, used_d, out = set(), set(), {}
        for _, tid, j in pairs:
            if tid in used_t or j in used_d:
                continue
            used_t.add(tid)
            used_d.add(j)
            self._assign(tid, frame_idx, feet[j], dets[j], out)
        for j, d in enumerate(dets):
            if j in used_d or len(self.tracks) >= self.max_players:
                continue
            tid = len(self.tracks) + 1
            self._assign(tid, frame_idx, feet[j], d, out)
        return out

    def _assign(self, tid, frame_idx, foot, det, out):
        self.tracks[tid] = {"pos": np.asarray(foot, float), "last": frame_idx}
        rec = (float(foot[0]), float(foot[1]), det.as_list())
        self.history.setdefault(tid, {})[frame_idx] = rec
        out[tid] = rec

    def position(self, tid: int, frame_idx: int, max_gap: int = 30):
        """取得某幀的位置（附近幀線性內插）。"""
        h = self.history.get(tid, {})
        if frame_idx in h:
            return np.array(h[frame_idx][:2])
        keys = np.array(sorted(h))
        if len(keys) == 0:
            return None
        i = np.searchsorted(keys, frame_idx)
        lo = keys[i - 1] if i > 0 else None
        hi = keys[i] if i < len(keys) else None
        if lo is not None and hi is not None and hi - lo <= max_gap:
            w = (frame_idx - lo) / (hi - lo)
            return (1 - w) * np.array(h[lo][:2]) + w * np.array(h[hi][:2])
        near = lo if hi is None or (lo is not None and frame_idx - lo < hi - frame_idx) else hi
        if abs(near - frame_idx) <= max_gap:
            return np.array(h[near][:2])
        return None


class BallTracker:
    """等速度預測 + 閘門的球追蹤，輸出每幀影像座標（找不到為 NaN）。"""

    def __init__(self, gate_px: float = 45.0, max_missing: int = 8, reacquire_px: float = 60.0):
        self.gate = gate_px
        self.reacquire_px = reacquire_px
        self.max_missing = max_missing
        self.pos = None
        self.vel = np.zeros(2)
        self.missing = 0
        self.track: dict[int, tuple[float, float]] = {}

    def update(self, frame_idx: int, cands) -> tuple | None:
        if self.pos is not None:
            pred = self.pos + self.vel * (self.missing + 1)
            gate = self.gate + 0.5 * np.linalg.norm(self.vel) + 10 * self.missing
        else:
            pred, gate = None, np.inf
        best, best_d = None, np.inf
        for x, y, area in cands:
            p = np.array([x, y])
            d = np.linalg.norm(p - pred) if pred is not None else -area
            if d < best_d and (pred is None or d < gate):
                best, best_d = p, d
        if best is None and self.pos is not None and cands:
            # 擊球後球反向，等速度預測會失準：改在上一個位置附近重新捕捉並重設速度
            radius = self.reacquire_px + 25 * self.missing
            d = [np.linalg.norm(np.array([x, y]) - self.pos) for x, y, _ in cands]
            j = int(np.argmin(d))
            if d[j] < radius:
                best = np.array(cands[j][:2])
                self.vel = (best - self.pos) / (self.missing + 1)
                self.pos, self.missing = best, 0
                self.track[frame_idx] = (float(best[0]), float(best[1]))
                return self.track[frame_idx]
        if best is None:
            self.missing += 1
            if self.missing > self.max_missing:
                self.pos, self.vel, self.missing = None, np.zeros(2), 0
            return None
        if self.pos is not None:
            new_v = (best - self.pos) / (self.missing + 1)
            self.vel = 0.6 * new_v + 0.4 * self.vel
        self.pos, self.missing = best, 0
        self.track[frame_idx] = (float(best[0]), float(best[1]))
        return self.track[frame_idx]

    def trajectory(self, n_frames: int, max_interp: int = 6) -> np.ndarray:
        traj = np.full((n_frames, 2), np.nan)
        for f, p in self.track.items():
            if f < n_frames:
                traj[f] = p
        return interpolate_gaps(traj, max_interp)


def interpolate_gaps(traj: np.ndarray, max_gap: int) -> np.ndarray:
    traj = traj.copy()
    ok = ~np.isnan(traj[:, 0])
    idx = np.where(ok)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for k in range(1, b - a):
                w = k / (b - a)
                traj[a + k] = (1 - w) * traj[a] + w * traj[b]
    return traj
