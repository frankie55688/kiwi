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
    prior_w: float = 0.15,
    prior_z: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """擬合一段拋物線。回傳 (p0, v0, a, rmse_px)，時間以 times[0] 為原點。"""
    P = P / np.linalg.norm(P[2, :3])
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
    # 先驗（避免相機中心的退化解）：起點在第一幀視線與 z=prior_z 平面的交點附近
    H3 = np.column_stack([P[:, 0], P[:, 1], prior_z * P[:, 2] + P[:, 3]])
    q = np.linalg.solve(H3, np.array([uv[0, 0], uv[0, 1], 1.0]))
    prior = np.array([q[0] / q[2], q[1] / q[2], prior_z])
    Ap = np.zeros((3, nparam))
    Ap[:, :3] = np.eye(3) * prior_w
    bp = prior * prior_w
    depth0 = abs(P[2] @ np.append(prior, 1))
    w = np.full(n, depth0)
    for _ in range(3):  # 以深度重新加權，使殘差等於像素誤差
        W = np.repeat(1.0 / w, 2)
        sol, *_ = np.linalg.lstsq(np.vstack([A * W[:, None], Ap]), np.concatenate([b * W, bp]), rcond=None)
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


def _basis(dt: np.ndarray, drag_c: float):
    """位置 = K + v * B(dt) + gravity_term；xy 帶固定比例空氣阻力。"""
    bxy = dt - 0.5 * drag_c * dt**2
    return bxy, dt


def fit_chain(
    P: np.ndarray,
    traj_uv: np.ndarray,
    fps: float,
    bounds: list[int],
    drag_c: float = 0.3,
    w_cont: float = 60.0,
    ground_knots: set[int] | None = None,
    g: float = G_FTPS2,
    prior_w: float = 0.15,
    prior_z: float = 3.0,
    knot_priors: dict | None = None,
) -> list[Ballistic]:
    """整個回合一起擬合：每段 (K_i, v_i)，並強制事件點位置連續。

    事件點連續性讓很短的片段（例如落地後幾幀就被擊回）也有穩定的深度解。
    ground_knots：已知是落地的交界索引 i（bounds[i]），強制 z=0。

    代數誤差在「相機中心」有退化解（P·C = 0），遠距離長焦的轉播鏡頭特別明顯。
    因此每個交界加上一個很弱的先驗：位置接近「視線與 z=prior_z 平面的交點」
    （prior_w 像素/英尺），並以先驗深度作為第一輪的權重。
    """
    P = P / np.linalg.norm(P[2, :3])  # 讓 P[2]·X = 深度（英尺）
    nseg = len(bounds) - 1
    ground_knots = ground_knots or set()
    obs = []  # (seg, dt, u, v)
    for i in range(nseg):
        a, b = bounds[i], bounds[i + 1]
        last = i == nseg - 1
        for f in range(a, b + 1 if last else b):
            if not np.isnan(traj_uv[f, 0]):
                obs.append((i, (f - a) / fps, traj_uv[f, 0], traj_uv[f, 1]))
    npar = 6 * nseg
    # 先驗：每個交界在視線上、高度 prior_z 的點
    H3 = np.column_stack([P[:, 0], P[:, 1], prior_z * P[:, 2] + P[:, 3]])
    priors = []
    valid = np.where(~np.isnan(traj_uv[:, 0]))[0]
    for i in range(nseg):
        f = bounds[i]
        near = valid[np.argmin(np.abs(valid - f))]
        q = np.linalg.solve(H3, np.array([traj_uv[near, 0], traj_uv[near, 1], 1.0]))
        priors.append(np.array([q[0] / q[2], q[1] / q[2], prior_z]))
    pw = np.full(nseg, prior_w)
    for i, (xyz, wt) in (knot_priors or {}).items():  # 外部錨點（例如擊球者位置）
        if 0 <= i < nseg:
            priors[i] = np.asarray(xyz, float)
            pw[i] = wt
    w0 = np.array([max(1e-6, abs(P[2] @ np.append(priors[i], 1))) for i, *_ in obs])
    for _outer in range(4):
        sol = _solve_chain(P, obs, w0.copy(), pw, priors, bounds, fps, drag_c, w_cont, ground_knots, g, nseg)
        # 物理上不可能的交界（地面下、太高、球場外很遠）→ 加重該點先驗後重解
        bad = False
        for i in range(nseg):
            K = sol[6 * i:6 * i + 3]
            if -3.0 < K[2] < -0.3 and (-12 <= K[1] <= 56) and (-12 <= K[0] <= 32):
                # 略低於地面：多半是落地點，把先驗改成貼地
                if priors[i][2] != 0.0:
                    priors[i] = _ray_at_height(P, priors[i], 0.0)
                    pw[i] = max(pw[i], 1.0)
                    bad = True
            elif K[2] < -0.3 or K[2] > 15 or not (-12 <= K[1] <= 56) or not (-12 <= K[0] <= 32):
                pw[i] *= 10
                bad = True
        if not bad:
            break
    segs = []
    for i in range(nseg):
        K, vv = sol[6 * i:6 * i + 3], sol[6 * i + 3:6 * i + 6]
        a = np.array([-drag_c * vv[0], -drag_c * vv[1], -g])
        errs = []
        for (j, dt, u, v) in obs:
            if j == i:
                X = _chain_pos(sol, i, dt, drag_c, g)
                pr = P @ np.append(X, 1)
                errs.append((pr[0] / pr[2] - u) ** 2 + (pr[1] / pr[2] - v) ** 2)
        rmse = float(np.sqrt(np.mean(errs))) if errs else 0.0
        segs.append(Ballistic(t0=bounds[i] / fps, p0=K.copy(), v0=vv.copy(), a=a, rmse_px=rmse,
                              start=bounds[i], end=bounds[i + 1], fps=fps))
    return segs


def _ray_at_height(P, pt, z):
    """沿著「相機 → pt」的視線，找高度為 z 的點。"""
    u = P @ np.append(pt, 1)
    u = u[:2] / u[2]
    Hz = np.column_stack([P[:, 0], P[:, 1], z * P[:, 2] + P[:, 3]])
    q = np.linalg.solve(Hz, np.array([u[0], u[1], 1.0]))
    return np.array([q[0] / q[2], q[1] / q[2], z])


def _solve_chain(P, obs, w, pw, priors, bounds, fps, drag_c, w_cont, ground_knots, g, nseg):
    npar = 6 * nseg
    sol = np.zeros(npar)
    for _ in range(3):
        rows, rhs = [], []
        for (i, dt, u, v), wi in zip(obs, w):
            bxy, bz = _basis(dt, drag_c)
            for coord, r in ((u, 0), (v, 1)):
                c = (P[r] - coord * P[2]) / wi
                row = np.zeros(npar)
                row[6 * i:6 * i + 3] = c[:3]
                row[6 * i + 3:6 * i + 6] = [c[0] * bxy, c[1] * bxy, c[2] * bz]
                rows.append(row)
                rhs.append(-(c[3] + c[2] * (-0.5 * g * dt**2)))
        for i in range(nseg - 1):
            T = (bounds[i + 1] - bounds[i]) / fps
            bxy, bz = _basis(T, drag_c)
            for k, bk in ((0, bxy), (1, bxy), (2, bz)):
                row = np.zeros(npar)
                row[6 * i + k] = w_cont
                row[6 * i + 3 + k] = w_cont * bk
                row[6 * (i + 1) + k] = -w_cont
                rows.append(row)
                rhs.append(w_cont * (0.5 * g * T**2 if k == 2 else 0.0))
        for i in range(nseg):
            for k in range(3):
                if k == 2 and i in ground_knots:
                    continue
                row = np.zeros(npar)
                row[6 * i + k] = pw[i]
                rows.append(row)
                rhs.append(pw[i] * priors[i][k])
        for i in ground_knots:
            row = np.zeros(npar)
            row[6 * i + 2] = w_cont
            rows.append(row)
            rhs.append(0.0)
        sol, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
        w = np.array([max(1e-6, abs(P[2] @ np.append(_chain_pos(sol, i, dt, drag_c, g), 1))) for i, dt, u, v in obs])
    return sol


def _chain_pos(sol, i, dt, drag_c, g):
    K, v = sol[6 * i:6 * i + 3], sol[6 * i + 3:6 * i + 6]
    bxy, bz = _basis(dt, drag_c)
    return np.array([K[0] + v[0] * bxy, K[1] + v[1] * bxy, K[2] + v[2] * bz - 0.5 * g * dt**2])
