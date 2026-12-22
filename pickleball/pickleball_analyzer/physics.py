"""球的 3D 拋物線擬合。

兩個事件（擊球/落地）之間，球的軌跡是 X(t) = p0 + v0 t + ½ a t²，
其中 a = (ax, ay, -g)。g 已知，因此單一視角就能決定球的深度與高度：
把投影方程式交叉相乘後，每一幀提供 2 條對 (p0, v0[, ax, ay]) 線性的方程式，
用最小平方法即可解出。可選的水平加速度用來吸收匹克球明顯的空氣阻力。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G_FTPS2 = 32.174  # 重力加速度 (ft/s²)


@dataclass
class Ballistic:
    t0: float  # 參考時間（秒）
    p0: np.ndarray  # (3,)
    v0: np.ndarray  # (3,)
    a: np.ndarray  # (3,)
    rmse_px: float
    start: int  # 幀索引（含）
    end: int  # 幀索引（含）

    def pos(self, t) -> np.ndarray:
        dt = np.asarray(t, dtype=np.float64)[..., None] - self.t0
        return self.p0 + self.v0 * dt + 0.5 * self.a * dt**2

    def vel(self, t) -> np.ndarray:
        dt = np.asarray(t, dtype=np.float64)[..., None] - self.t0
        return self.v0 + self.a * dt

    fps: float = 30.0

    def apex(self) -> float:
        ts = np.linspace(self.start, self.end, 25) / self.fps
        return float(self.pos(ts)[:, 2].max())


def fit_ballistic(
    P: np.ndarray,
    uv: np.ndarray,
    times: np.ndarray,
    drag: bool | None = None,
    g: float = G_FTPS2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """擬合一段拋物線。回傳 (p0, v0, a, rmse_px)，時間以 times[0] 為原點。"""
    uv = np.asarray(uv, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64) - times[0]
    n = len(t)
    if drag is None:
        drag = n >= 12
    nparam = 8 if drag else 6
    rows, rhs = [], []
    for (u, v), ti in zip(uv, t):
        for coord, row_idx in ((u, 0), (v, 1)):
            c = P[row_idx] - coord * P[2]  # c · [X,Y,Z,1] = 0
            # X = p0 + v0 t + 0.5 a t², 其中 a_z = -g 已知
            r = [c[0], c[1], c[2], c[0] * ti, c[1] * ti, c[2] * ti]
            if drag:
                r += [0.5 * c[0] * ti**2, 0.5 * c[1] * ti**2]
            rows.append(r)
            rhs.append(-(c[3] + c[2] * (-0.5 * g * ti**2)))
    A = np.asarray(rows)
    b = np.asarray(rhs)
    w = np.ones(n)
    for _ in range(3):  # 以深度重新加權，使殘差等於像素誤差
        W = np.repeat(1.0 / w, 2)
        sol, *_ = np.linalg.lstsq(A * W[:, None], b * W, rcond=None)
        p0, v0 = sol[:3], sol[3:6]
        a = np.array([sol[6], sol[7], -g]) if drag else np.array([0.0, 0.0, -g])
        pts = p0 + v0 * t[:, None] + 0.5 * a * t[:, None] ** 2
        Xh = np.hstack([pts, np.ones((n, 1))]) @ P.T
        w = np.clip(np.abs(Xh[:, 2]), 1e-6, None)
    proj = Xh[:, :2] / Xh[:, 2:3]
    rmse = float(np.sqrt(np.mean(np.sum((proj - uv) ** 2, axis=1))))
    return p0, v0, a, rmse


def fit_segment(P, traj_uv, fps, start, end, drag=None) -> Ballistic:
    idx = np.arange(start, end + 1)
    uv = traj_uv[idx]
    ok = ~np.isnan(uv[:, 0])
    idx, uv = idx[ok], uv[ok]
    times = idx / fps
    p0, v0, a, rmse = fit_ballistic(P, uv, times, drag=drag)
    return Ballistic(t0=times[0], p0=p0, v0=v0, a=a, rmse_px=rmse, start=start, end=end, fps=fps)
