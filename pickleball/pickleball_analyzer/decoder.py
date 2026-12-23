"""規則約束的 3D 事件解碼器：由球的 2D 軌跡 + 球員位置，解出「誰在何時何地擊球、球落在哪裡」。

單一視角下，一小段拋物線的深度很不確定，「擊球」和「落地」常常可以互換；但整個回合的
事件必須同時符合物理與比賽規則，把它們放在一起解，歧義就消失了。作法分兩步：

1. 離散搜尋（Viterbi + beam）
   狀態 = 事件點的 3D 位置與速度（高斯分布），事件之間是帶空氣阻力與旋轉升力的拋物線。
     落地：z = 0，彈起速度由反彈係數決定
     擊球：球在某位球員伸手可及的範圍內，之後飛向對面
     觸網：球在網子平面上失去速度
   規則：同一側不能連續擊球；落地後只能由那一側的人回擊；連續落地兩次就是死球；球必須從網子上方通過。
   回合開始前與死球之後，球可能被拿在手上或在地上滾，不符合拋物線 → 用「閒置」狀態略過。

2. 連續精修（Levenberg–Marquardt）
   同時調整所有事件點的 3D 位置與「幀與幀之間」的真實事件時刻。
   30 fps 下事件若被迫落在整數幀，快球的位置會憑空跳動超過 1 ft，因此事件時刻必須是連續變數。
   最後由資訊矩陣算出每個量的不確定度，讓後續統計知道哪些數字可信。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .court import COURT_LENGTH, COURT_WIDTH, FAR, NEAR, NET_HEIGHT_CENTER, NET_HEIGHT_POST, NET_Y, side_of
from .physics import G_FTPS2

DRAG_K = 0.0125  # ½ρCdA/m（1/ft）。匹克球：直徑約 74 mm、26 g、Cd≈0.42
E_Z, E_XY = 0.64, 0.76  # 落地：垂直恢復係數（官方規格：78 吋落下彈起 30–34 吋）、水平速度保留比例


@dataclass
class DecoderConfig:
    drag_k: float = DRAG_K
    beam: int = 3
    prune: float = 45.0  # 比同一時刻最佳解差這麼多就放棄
    max_flight_s: float = 2.8
    min_flight_s: float = 0.07
    # 代價 = 負對數機率
    cost_hit: float = 9.0
    cost_bounce: float = 5.0
    cost_net: float = 7.0
    cost_own_side: float = 9.0  # 沒過網、直接落在自己這側
    cost_unknown_hitter: float = 7.0
    cost_unknown_start: float = 3.0
    cost_odd_server: float = 4.0  # 回合由不在底線附近的人開始
    skip_obs: float = 3.0  # 閒置時，每個觀測點的代價（好的擬合約 1）
    robust_c: float = 3.0  # 離群值：殘差超過幾個 σ 之後影響力遞減
    reach_xy: tuple = (2.2, 1.8)  # 擊球點相對腳的標準差 (ft)
    contact_z: tuple = (2.9, 1.6)
    lift_sd: float = 0.12  # 旋轉造成的垂直升力（占重力的比例）的標準差


@dataclass
class Event:
    kind: str  # "hit" | "bounce" | "net" | "start" | "end"
    t: float  # 秒（連續值，不限於整數幀）
    pos: np.ndarray
    v_in: np.ndarray | None = None
    v_out: np.ndarray | None = None
    player: int | None = None
    side: str | None = None
    dead: bool = False  # 死球後的落地（回合已經結束）
    pos_sd: np.ndarray | None = None
    speed_sd: float | None = None  # 擊出球速的標準差 (ft/s)
    net_z: float | None = None  # 過網瞬間的球高 (ft)
    net_x: float | None = None
    net_z_sd: float | None = None


@dataclass
class Flight:
    t0: float
    t1: float
    p0: np.ndarray
    v0: np.ndarray
    kappa: float
    lift: float = 0.0  # 升力 / 重力（正 = 下旋，負 = 上旋）
    dx: np.ndarray | None = None  # 二次阻力的修正（13 個等分時刻）
    dv: np.ndarray | None = None
    rmse_px: float = 0.0
    n_obs: int = 0

    def _defect(self, d, dt):
        if d is None:
            return 0.0
        u = np.atleast_1d(dt / max(self.t1 - self.t0, 1e-3))[None]
        return interp_defect(d[None], u)[0].reshape(np.shape(dt) + (3,))

    def pos(self, t):
        dt = np.asarray(t, float) - self.t0
        b, g, _ = drag_basis(dt, self.kappa)
        out = self.p0 + b[..., None] * self.v0
        out[..., 2] -= g * (1 - self.lift)
        return out + self._defect(self.dx, dt)

    def vel(self, t):
        dt = np.asarray(t, float) - self.t0
        b, _, e = drag_basis(dt, self.kappa)
        out = e[..., None] * self.v0
        out[..., 2] -= G_FTPS2 * b * (1 - self.lift)
        return out + self._defect(self.dv, dt)


@dataclass
class Decoded:
    events: list[Event] = field(default_factory=list)
    flights: list[Flight] = field(default_factory=list)
    cost: float = np.inf
    rmse_px: float = 0.0


def drag_basis(dt, kappa):
    """線性阻力 dv/dt = -κv - g 的解：位移係數 b、重力落差 G、速度衰減 e。"""
    dt = np.asarray(dt, float)
    kd = kappa * dt
    e = np.exp(-kd)
    small = np.abs(kd) < 1e-3
    kk = np.where(small, 1.0, kappa)
    b = np.where(small, dt * (1 - kd / 2), (1 - e) / kk)
    G = G_FTPS2 * np.where(small, 0.5 * dt**2 * (1 - kd / 3), (kd - 1 + e) / kk**2)
    return b, G, e


_U = np.linspace(0.0, 1.0, 13)


def drag_defect(v0, lift, kappa, T, k):
    """真實阻力 -k|v|v 與線性近似 -κv 之間的軌跡差（兩端點固定）。

    回傳 13 個等分時刻的位置修正 δ (N, 13, 3) 與速度修正 δ' (N, 13, 3)。
    """
    t = _U[None] * T[:, None]
    b, _, e = drag_basis(t, kappa[:, None])
    v = e[..., None] * v0[:, None]
    v[..., 2] -= G_FTPS2 * b * (1 - lift[:, None])
    dt = (T / (len(_U) - 1))[:, None, None]
    dv = np.zeros_like(v)
    for _ in range(3):
        u = v + dv
        acc = kappa[:, None, None] * v - k * np.linalg.norm(u, axis=2, keepdims=True) * u
        w = np.zeros_like(v)
        w[:, 1:] = np.cumsum(0.5 * (acc[:, 1:] + acc[:, :-1]), axis=1) * dt
        p = np.zeros_like(v)
        p[:, 1:] = np.cumsum(0.5 * (w[:, 1:] + w[:, :-1]), axis=1) * dt
        dv = w - p[:, -1:] / T[:, None, None]
    return p - p[:, -1:] * _U[None, :, None], dv


def interp_defect(delta, u):
    """delta: (N, 13, 3)；u: (N, W) 介於 0~1 → (N, W, 3)。"""
    q = np.clip(u, 0.0, 1.0) * (len(_U) - 1)
    i = np.minimum(q.astype(int), len(_U) - 2)
    f = (q - i)[..., None]
    n = np.arange(len(delta))[:, None]
    return delta[n, i] * (1 - f) + delta[n, i + 1] * f


def net_height(x):
    return NET_HEIGHT_CENTER + (NET_HEIGHT_POST - NET_HEIGHT_CENTER) * np.minimum(
        1.0, np.abs(np.asarray(x) - COURT_WIDTH / 2) / (COURT_WIDTH / 2 + 1))


# ---------------------------------------------------------------- 候選事件時刻
def knot_candidates(traj: np.ndarray, s: int, e: int, fps: float, sigma: float) -> np.ndarray:
    """可能發生事件的幀：折點檢定。

    在前後各 w 幀的視窗內比較兩個模型：平滑曲線（三次式，足以吸收重力與透視）
    與「在這一幀有折點」的曲線。折點模型明顯較好的地方就是候選。
    看不到球的空檔裡任何一幀都可能藏著事件，全部列為候選（高幀率時隔幀取樣）。
    """
    w = max(5, int(round(0.17 * fps)))
    vis = ~np.isnan(traj[:, 0])
    score = np.zeros(e + 3)
    for f in range(s + 2, e - 1):
        lo, hi = max(s, f - w), min(e, f + w)
        idx = np.arange(lo, hi + 1)[vis[lo:hi + 1]]
        t = (idx - f).astype(float) / w
        L, R = t < 0, t > 0
        if L.sum() < 2 or R.sum() < 2 or len(idx) < 6:
            continue
        smooth = np.column_stack([np.ones_like(t), t, t**2, t**3])
        cols = [np.ones_like(t), np.minimum(t, 0), np.maximum(t, 0)]
        cols += [t**2 * L] if L.sum() >= 3 else []
        cols += [t**2 * R] if R.sum() >= 3 else []
        chi = []
        for A in (smooth, np.column_stack(cols)):
            coef, *_ = np.linalg.lstsq(A, traj[idx], rcond=None)
            chi.append(float(((A @ coef - traj[idx]) ** 2).sum()) / sigma**2)
        score[f] = chi[0] - chi[1]
    cand = set()
    for f in range(s + 2, e - 1):
        if score[f] > 5 and score[f] >= 0.7 * score[max(s, f - 2):f + 3].max():
            cand.update((f - 1, f, f + 1) if score[f] > 9 else (f,))
    # 有些擊球在影像上幾乎沒有折點（例如遠端球員在球的最高點回擊，前後的影像速度剛好相近），
    # 局部看不出來，只能靠整個回合的一致性判斷 → 另外撒一層均勻的候選
    cand.update(range(s + 2, e - 1, max(2, int(round(0.1 * fps)))))
    step = max(1, int(round(fps / 40)))
    f = s
    while f <= e:  # 看不到球的空檔（含邊緣）
        if vis[f]:
            f += 1
            continue
        g = f
        while g <= e and not vis[g]:
            g += 1
        if g - f >= 2:
            cand.update(range(f - 1, g + 1, step if g - f < 0.5 * fps else 2 * step))
        f = g
    return np.array(sorted(c for c in cand if s + 1 <= c <= e - 1), dtype=int)


def drop_outliers(traj: np.ndarray, sigma: float) -> np.ndarray:
    """剔除孤立的錯誤偵測：和前後鄰居都對不上、但拿掉它之後前後很平滑的點。"""
    out = traj.copy()
    vis = np.where(~np.isnan(traj[:, 0]))[0]
    for j in range(2, len(vis) - 2):
        a, b, f, c, d = vis[j - 2:j + 3]
        if d - a > 8:
            continue
        idx = np.array([a, b, c, d])
        V = np.vander((idx - f).astype(float), 3, increasing=True)
        coef, *_ = np.linalg.lstsq(V, traj[idx], rcond=None)
        if np.linalg.norm(traj[f] - coef[0]) > 12 * sigma + 6 and np.abs(V @ coef - traj[idx]).max() < 3 * sigma + 1:
            out[f] = np.nan
    return out


# ---------------------------------------------------------------- 高斯狀態的運算（平均值 m、資訊矩陣 J、最小代價 c）
def _solve(A, b):
    return np.linalg.solve(A, b[..., None])[..., 0]


def _observe(m, J, c, mu, W):
    """乘上先驗 N(mu, W⁻¹)。"""
    d = mu - m
    Wd = np.einsum("...ij,...j->...i", W, d)
    J2 = J + W
    y = _solve(J2, Wd)
    return m + y, J2, c + 0.5 * np.einsum("ni,ni->n", d, Wd) - 0.5 * np.einsum("ni,ni->n", Wd, y)


def _add_slack(J, S):
    """位置允許一點不連續（共變異數 S）。"""
    JE = J[:, :, :3]
    return J - JE @ np.linalg.solve(J[:, :3, :3] + np.linalg.inv(S), np.swapaxes(JE, 1, 2))


def _forget_velocity(J):
    """擊球／觸網：離開的速度與來球無關，把來球速度消去。"""
    B = J[:, :3, 3:]
    out = np.zeros_like(J)
    out[:, :3, :3] = J[:, :3, :3] - B @ np.linalg.solve(J[:, 3:, 3:], np.swapaxes(B, 1, 2))
    return out


_BE = np.array([E_XY, E_XY, -E_Z])
_BW = 1.0 / np.array([5.5, 5.5, 3.0]) ** 2


def _bounce(m, J):
    """落地：v_out = E·v_in + 雜訊，把 v_in 消去換成 v_out。"""
    EWE, EW = np.diag(_BE * _BW * _BE), np.diag(_BE * _BW)
    M = np.linalg.inv(J[:, 3:, 3:] + EWE)
    B = J[:, :3, 3:]
    BM = B @ M
    J2 = np.zeros_like(J)
    J2[:, :3, :3] = J[:, :3, :3] - BM @ np.swapaxes(B, 1, 2)
    J2[:, :3, 3:] = BM @ EW
    J2[:, 3:, :3] = np.swapaxes(J2[:, :3, 3:], 1, 2)
    J2[:, 3:, 3:] = np.diag(_BW) - EW @ M @ EW
    m2 = m.copy()
    m2[:, 3:] *= _BE
    return m2, J2


def _propagate(x, J, kap, T):
    """狀態 (K, v_out, 升力) → 飛行 T 秒後的 (K', v_in)；升力只屬於這一段，順便消去。"""
    b, G, ex = drag_basis(T, kap)
    n = len(T)
    Fi = np.zeros((n, 7, 7))
    I = np.eye(3)
    Fi[:, :3, :3] = I
    Fi[:, :3, 3:6] = -(b / ex)[:, None, None] * I
    Fi[:, 3:6, 3:6] = (1 / ex)[:, None, None] * I
    Fi[:, 6, 6] = 1.0
    Fi[:, 2, 6] = -(G - b / ex * G_FTPS2 * b)
    Fi[:, 5, 6] = -G_FTPS2 * b / ex
    J2 = np.swapaxes(Fi, 1, 2) @ (J @ Fi)
    m = np.empty((n, 6))
    m[:, :3] = x[:, :3] + b[:, None] * x[:, 3:6]
    m[:, 3:] = ex[:, None] * x[:, 3:6]
    m[:, 2] -= G * (1 - x[:, 6])
    m[:, 5] -= G_FTPS2 * b * (1 - x[:, 6])
    B = J2[:, :6, 6]
    return m, J2[:, :6, :6] - B[:, :, None] * B[:, None, :] / J2[:, 6, 6][:, None, None]


# ---------------------------------------------------------------- 解碼
class RallyDecoder:
    """players: id -> {"pos": callable(frame) -> (x, y) | None, "side": near/far}"""

    def __init__(self, P, traj, fps, players: dict, sigma: float, cfg: DecoderConfig | None = None):
        self.P = P / np.linalg.norm(P[2, :3])  # 讓 P[2]·X = 深度 (ft)
        self.traj, self.fps, self.players = traj, float(fps), players
        self.sigma = max(0.5, float(sigma))
        self.cfg = cfg or DecoderConfig()
        self.pids = list(players)
        n = len(self.pids)
        # 標籤：0..n-1 = 球員擊球；其後依序為未知擊球者（近/遠）、落地（近/遠）、死球落地、觸網、未知起點
        self.UN, self.UF, self.BN, self.BF, self.DEAD, self.NET, self.START = range(n, n + 7)
        self.lab_side = np.array([0 if self.players[p]["side"] == NEAR else 1 for p in self.pids] + [0, 1, 0, 1, 2, 2, 2])
        self.lab_hit = np.arange(n + 7) < n + 2
        self.end_cost = np.where(self.lab_hit, 6.0, 0.0)  # 在這個事件之後就看不到球的代價
        self.end_cost[[self.BN, self.BF]] = 3.0
        self.end_cost[self.START] = 6.0
        self._prior_cache = {}
        self._rays()

    def _rays(self):
        """每幀視線上的參考點：視線與 z = 3.5 ft 平面的交點（看不到地面時取球場上空的中段）。"""
        P, traj = self.P, self.traj
        M = P[:, :3]
        C = self.C = -np.linalg.solve(M, P[:, 3])
        d = np.linalg.solve(M, np.column_stack([traj, np.ones(len(traj))]).T).T  # 以深度為參數的方向
        lo, hi = np.array([-12.0, -14.0, 0.0]), np.array([32.0, 58.0, 24.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lo - C) / d, (hi - C) / d
            t0 = np.maximum(np.max(np.minimum(a, b), axis=1), 1.0)
            t1 = np.min(np.maximum(a, b), axis=1)
            tz = (3.5 - C[2]) / d[:, 2]
            inside = (tz > t0) & (tz < t1)
            mid = np.where(inside, tz, np.where(d[:, 2] < 0, np.clip(tz, t0, np.maximum(t0, t1)), 0.5 * (t0 + t1)))
            miss = ~(t1 > t0)  # 視線沒有穿過球場上空
        ctr = np.array([10.0, 22.0, 4.0]) - C
        mid = np.where(miss, np.maximum(1.0, (d @ ctr) / (d**2).sum(1)), mid)
        self.ref = C + mid[:, None] * d

    def _set_span(self, s, e):
        self._vis = np.arange(s, e + 1)[~np.isnan(self.traj[s:e + 1, 0])]
        if len(self._vis):
            f = np.arange(e + 1)
            r = np.clip(np.searchsorted(self._vis, f), 0, len(self._vis) - 1)
            l = np.clip(r - 1, 0, None)
            self._nv = np.where(np.abs(self._vis[l] - f) < np.abs(self._vis[r] - f), self._vis[l], self._vis[r])

    # ---- 片段：兩個事件之間的所有觀測
    def _segments(self, i, ks, knots, last, K0):
        """回傳每個終點 k 的 (參考狀態 x, 資訊矩陣 S, 梯度 g, 代價 c, κ, T)。

        以重投影誤差做 Gauss–Newton：在片段自己的最佳解附近線性化，之後才能和各種前置狀態合併。
        （若直接用齊次方程式，「球停在相機中心」會是一個殘差為零的假解。）
        事件所在的那一幀可能屬於任一側，不使用。K0：目前最可能的起點。
        """
        fps, cfg, P = self.fps, self.cfg, self.P
        fi, fk = knots[i], knots[ks]
        T = (fk - fi) / fps
        vh = (self.ref[self._nv[fk]] - K0) / T[:, None]
        kap = cfg.drag_k * np.clip(np.sqrt((vh[:, :2] ** 2).sum(1) + (8 * T) ** 2), 8.0, 80.0)
        fr = self._vis[(self._vis > fi) & (self._vis <= fk[-1])]
        K, W = len(ks), len(fr)
        x = np.zeros((K, 7))
        x[:, :3] = K0
        x[:, 3:5] = np.clip(vh[:, :2], -90, 90)
        x[:, 5] = 0.5 * G_FTPS2 * T
        if W == 0:
            return x, np.zeros((K, 7, 7)), np.zeros((K, 7)), np.zeros(K), kap, T
        b, G, _ = drag_basis((fr - fi)[None] / fps, kap[:, None])
        uv, ub = self.traj[fr], (fr - fi)[None] / (fk - fi)[:, None]
        mask = (fr[None] < (fk + last)[:, None]).astype(float)
        lam = 1.0 / np.array([6.0, 9.0, 4.0, 30.0, 40.0, 25.0, cfg.lift_sd]) ** 2
        x0, C2 = x, cfg.robust_c**2
        A = np.empty((K, W, 2, 7))
        for it in range(5):
            X = x[:, None, :3] + b[..., None] * x[:, None, 3:6]
            X[..., 2] -= G * (1 - x[:, 6:7])
            if it:
                X += interp_defect(drag_defect(np.clip(x[:, 3:6], -120, 120), x[:, 6], kap, T, cfg.drag_k)[0], ub)
            h = X @ P[:, :3].T + P[:, 3]
            dep = np.maximum(h[..., 2], 2.0)
            hat = h[..., :2] / dep[..., None]
            Rq = (P[None, None, :2, :3] - hat[..., None] * P[2, :3]) / (dep[..., None, None] * self.sigma)
            A[..., :3], A[..., 3:6], A[..., 6] = Rq, Rq * b[..., None, None], Rq[..., 2] * G[..., None]
            r = (hat - uv) / self.sigma
            r2 = (r**2).sum(-1)
            w = mask / (1 + r2 / C2) if it > 1 else mask
            A2 = A.reshape(K, 2 * W, 7)
            At = np.swapaxes(A2 * np.repeat(w, 2, axis=1)[..., None], 1, 2)
            S, g = At @ A2, (At @ r.reshape(K, 2 * W, 1))[..., 0]
            if it < 4:
                x = x - _solve(S + np.diag(lam), g + lam * (x - x0))
        return x, S, g, (0.5 * C2 * np.log1p(r2 / C2) * mask).sum(1), kap, T

    def _hit_prior(self, lab, f):
        """擊球先驗：狀態 (K, v_out) 的平均值與資訊矩陣對角線。"""
        key = (int(lab), int(f))
        if key in self._prior_cache:
            return self._prior_cache[key]
        cfg, out = self.cfg, None
        fwd = -1.0 if self.lab_side[lab] == 0 else 1.0
        if lab < len(self.pids):
            xy = self.players[self.pids[lab]]["pos"](int(f))
            mu = None if xy is None or not np.all(np.isfinite(xy)) else [xy[0], xy[1] + 0.9 * fwd, cfg.contact_z[0]]
            sd = [*cfg.reach_xy, cfg.contact_z[1]]
        else:
            mu, sd = [10.0, 33.0 if fwd < 0 else 11.0, 3.0], [7.0, 9.0, 2.0]
        if mu is not None:
            out = np.array([*mu, 0.0, 32.0 * fwd, 8.0]), 1.0 / np.array([*sd, 16.0, 26.0, 13.0]) ** 2
        self._prior_cache[key] = out
        return out

    def _hit_cost(self, lab, first_frame=None):
        c = self.cfg.cost_hit + (self.cfg.cost_unknown_hitter if lab in (self.UN, self.UF) else 0.0)
        if first_frame is not None and lab < len(self.pids):
            y = self.players[self.pids[lab]]["pos"](int(first_frame))[1]
            if (y < COURT_LENGTH - 2.0) if self.lab_side[lab] == 0 else (y > 2.0):
                c += self.cfg.cost_odd_server
        return c

    def decode(self, s: int, e: int) -> list[Decoded]:
        """解出 s..e 幀之間的所有回合。"""
        self._set_span(s, e)
        if len(self._vis) < 6:
            return []
        rallies, self.dp_cost = self._search(s, e)
        out = [_Refiner(self, path, end).run() for path, end in rallies if len(path) + (end is not None) >= 2]
        return [r for r in out if r.flights]

    def _search(self, s, e):
        cfg, fps = self.cfg, self.fps
        knots = np.concatenate([[s], knot_candidates(self.traj, s, e, fps, self.sigma), [e]]).astype(int)
        nk, nh = len(knots), len(self.pids) + 2
        nvis = np.searchsorted(self._vis, knots)
        # 每個候選時刻、每位球員的擊球先驗
        mu, wt, ok = np.zeros((nh, nk, 6)), np.ones((nh, nk, 6)), np.zeros((nh, nk), bool)
        for L in range(nh):
            for i, f in enumerate(knots):
                pr = self._hit_prior(L, f)
                if pr is not None:
                    mu[L, i], wt[L, i], ok[L, i] = pr[0], pr[1], True
        priors = (mu, wt, ok)
        inbox: list[list] = [[] for _ in range(nk)]
        store = {k: [] for k in ("cost", "lab", "par", "knot", "new")}
        n_store, best_pre = 0, np.full(nk, np.inf)
        idle_c, idle_n = 0.0, -1  # 目前沒有在打回合的最小代價，以及它接在哪個事件之後
        best_end = (np.inf, -1)
        start_J = np.diag(1.0 / np.array([8.0, 16.0, 3.5, 16.0, 45.0, 16.0]) ** 2)[None]
        for i in range(nk):
            if i:
                idle_c += cfg.skip_obs * (nvis[i] - nvis[i - 1])
            if i == nk - 1:
                break
            # ---- 新回合從這裡開始
            if idle_c + cfg.cost_hit < best_pre[i] + cfg.prune:
                for lab in np.where(ok[:, i])[0]:
                    inbox[i].append((mu[lab, i][None], np.diag(wt[lab, i])[None],
                                     np.array([idle_c + self._hit_cost(lab, knots[i])]),
                                     np.array([lab]), np.array([idle_n]), np.array([True])))
                inbox[i].append((np.array([[10.0, 22.0, 4.5, 0, 0, 0]]), start_J,
                                 np.array([idle_c + cfg.cost_hit + cfg.cost_unknown_start + (0.0 if knots[i] <= 3 else 6.0)]),
                                 np.array([self.START]), np.array([idle_n]), np.array([True])))
            if not inbox[i]:
                continue
            m, J, c, lab, par, new = (np.concatenate([a[q] for a in inbox[i]]) for q in range(6))
            inbox[i] = []
            limit = min(c.min(), best_pre[i] + 12) + cfg.prune
            order = np.lexsort((c, lab))
            rank = np.arange(len(order)) - np.searchsorted(lab[order], lab[order])  # 同標籤內的名次
            keep = order[(rank < cfg.beam) & (c[order] < limit)]
            if len(keep) == 0:
                continue
            m, J, c, lab = m[keep], J[keep], c[keep], lab[keep]
            ids = np.arange(n_store, n_store + len(keep))
            n_store += len(keep)
            for k, v in zip(store, (c, lab, par[keep], np.full(len(keep), i), new[keep])):
                store[k].append(v)
            # ---- 回合到此結束
            stop = c + self.end_cost[lab]
            if stop.min() < idle_c:
                idle_c, idle_n = float(stop.min()), int(ids[np.argmin(stop)])
            # ---- 飛往之後的每個候選時刻
            Tall = (knots - knots[i]) / fps
            sel = (Tall >= cfg.min_flight_s) & (Tall <= cfg.max_flight_s)
            sel[-1] = cfg.min_flight_s <= Tall[-1] <= cfg.max_flight_s + 0.6
            ks = np.where(sel)[0]
            if len(ks) == 0:
                continue
            x, S, g, sc, kap, T = self._segments(i, ks, knots, ks == nk - 1, m[int(np.argmin(c)), :3])
            m7 = np.concatenate([m, np.zeros((len(m), 1))], 1)
            J7 = np.zeros((len(m), 7, 7))
            J7[:, :6, :6], J7[:, 6, 6] = J, 1.0 / cfg.lift_sd**2
            d = x[None] - m7[:, None]
            Jd = d @ np.swapaxes(J7, 1, 2)
            Jt = J7[:, None] + S[None]
            y = -_solve(Jt, Jd + g[None])
            xm = x[None] + y
            cost = c[:, None] + sc[None] + 0.5 * (d * Jd).sum(-1) + 0.5 * ((Jd + g[None]) * y).sum(-1)
            common, crossing = self._flight_penalty(xm, kap, T, lab)
            cost = cost + common
            if ks[-1] == nk - 1:  # 一路飛到影片（或片段）結尾
                tot = cost[:, -1] + crossing[:, -1]
                n = int(np.argmin(tot))
                if tot[n] < best_end[0]:
                    best_end = (float(tot[n]), int(ids[n]))
                xm, Jt, cost, crossing, kap, T, ks = xm[:, :-1], Jt[:, :-1], cost[:, :-1], crossing[:, :-1], kap[:-1], T[:-1], ks[:-1]
                if len(ks) == 0:
                    continue
            best_pre[ks] = np.minimum(best_pre[ks], cost.min(0))
            self._advance(xm, Jt, cost, crossing, kap, T, ks, lab, ids, best_pre, inbox, priors)
        store = {k: np.concatenate(v) for k, v in store.items()}
        self._nodes = {**store, "knots": knots}
        open_end = best_end[0] < idle_c
        node, cost = (best_end[1], best_end[0]) if open_end else (idle_n, idle_c)
        rallies, path = [], []
        while node >= 0:
            path.append((int(knots[store["knot"][node]]), int(store["lab"][node])))
            if store["new"][node]:
                rallies.append((path[::-1], e if open_end else None))
                path, open_end = [], False
            node = int(store["par"][node])
        return rallies[::-1], cost

    def _flight_penalty(self, x, kap, T, lab):
        """由平均軌跡檢查。回傳 (一般, 過網) 兩種代價；後者不適用於打在網子上的球。"""
        hit, side = self.lab_hit[lab], self.lab_side[lab]
        vy = x[..., 4] * np.where(side == 0, -1.0, 1.0)[:, None]
        common = np.where(hit[:, None] & (vy < 3.0), np.minimum(14.0, 0.5 * (3.0 - vy) ** 2 / 9 + 2.0), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = (NET_Y - x[..., 1]) / x[..., 4]
            arg = 1 - kap[None] * b
            tc = np.where(arg > 1e-6, -np.log(np.maximum(arg, 1e-6)) / kap[None], np.inf)
        cross = (b > 0) & (tc < T[None]) & (lab != self.NET)[:, None]
        tc, b = np.where(cross, tc, 0.0), np.where(cross, b, 0.0)
        _, G, _ = drag_basis(tc, kap[None])
        z = x[..., 2] + b * x[..., 5] - G * (1 - x[..., 6])
        lack = net_height(x[..., 0] + b * x[..., 3]) + 0.1 - z
        crossing = np.where(cross & (lack > 0), np.minimum(12.0, 0.5 * (lack / 0.3) ** 2), 0.0)
        crossing = crossing + np.where(cross & ((lab == self.BN) | (lab == self.BF))[:, None], 10.0, 0.0)  # 彈起後不會自己過網
        return common, crossing

    def _advance(self, xm, Jt, cost, crossing, kap, T, ks, lab, ids, best_pre, inbox, priors):
        """在每個候選時刻放上落地 / 擊球 / 觸網。"""
        cfg = self.cfg
        n_i, k_i = np.where(cost < best_pre[ks][None] + cfg.prune)
        if len(n_i) == 0:
            return
        m, J = _propagate(xm[n_i, k_i], Jt[n_i, k_i], kap[k_i], T[k_i])
        c0, cx, kk, par = cost[n_i, k_i], cost[n_i, k_i] + crossing[n_i, k_i], ks[k_i], ids[n_i]
        src, side = lab[n_i], self.lab_side[lab[n_i]]
        after_hit, after_bounce = self.lab_hit[src], (src == self.BN) | (src == self.BF)
        # 真實事件時刻落在兩幀之間：時刻誤差 δ 會讓「來球」與「去球」在整數幀上差 δ·(v_in − v_out)
        st = 0.29 / self.fps
        vin = np.clip(m[:, 3:], -120, 120)

        def slack(d, spread=0.0):
            return st**2 * (d[:, :, None] * d[:, None, :] + np.eye(3) * np.asarray(spread) ** 2) + 0.06**2 * np.eye(3)

        # ---- 落地
        W = np.zeros((len(m), 6, 6))
        W[:, 2, 2] = 1.0 / (0.06**2 + (st * E_Z * vin[:, 2]) ** 2)
        ground = m.copy()
        ground[:, 2] = 0.0
        mb, Jb, cb = _observe(m, _add_slack(J, slack(vin * (1 - _BE))), cx, ground, W)
        mb, Jb = _bounce(mb, Jb)
        landed = np.where(mb[:, 1] > NET_Y, 0, 1)
        own = after_hit & (landed == side)
        dead = own | after_bounce | (src == self.DEAD) | (src == self.NET)
        new = np.where(dead, self.DEAD, np.where(landed == 0, self.BN, self.BF))
        self._push(inbox, kk, mb, Jb, cb + cfg.cost_bounce + np.where(own, cfg.cost_own_side, 0.0), new, par)
        # ---- 擊球
        fwd = np.where(vin[:, 1] > 0, -1.0, 1.0)
        d = vin - np.column_stack([np.zeros_like(fwd), 32.0 * fwd, np.full_like(fwd, 8.0)])
        Jh = _forget_velocity(_add_slack(J, slack(d, [16.0, 26.0, 13.0])))
        mu, wt, ok = priors
        for L in range(len(self.pids) + 2):
            sc = self.lab_side[L]
            q = np.where(((after_hit & (side != sc)) | (after_bounce & (side == sc)) | (src == self.START)) & ok[L, kk])[0]
            if len(q):
                W = np.zeros((len(q), 6, 6))
                W[:, np.arange(6), np.arange(6)] = wt[L, kk[q]]
                mh, Jq, ch = _observe(m[q], Jh[q], cx[q], mu[L, kk[q]], W)
                self._push(inbox, kk[q], mh, Jq, ch + self._hit_cost(L), np.full(len(q), L), par[q])
        # ---- 觸網
        q = np.where((after_hit | (src == self.START)) & (np.abs(m[:, 1] - NET_Y) < 4) & (m[:, 2] < 6))[0]
        if len(q):
            Jn = _forget_velocity(_add_slack(J[q], slack(vin[q])))
            W = np.zeros((len(q), 6, 6))
            W[:] = np.diag(1.0 / np.array([12.0, 1.0, 1.1, 5.0, 5.0, 5.0]) ** 2)
            W[:, 1, 1] = 1.0 / (0.2**2 + (st * vin[q, 1]) ** 2)
            mn, Jn, cn = _observe(m[q], Jn, c0[q], np.array([[10.0, NET_Y, 1.6, 0.0, 0.0, -1.0]]), W)
            self._push(inbox, kk[q], mn, Jn, cn + cfg.cost_net, np.full(len(q), self.NET), par[q])

    @staticmethod
    def _push(inbox, k, m, J, c, lab, par):
        order = np.argsort(k, kind="stable")
        cut = np.where(np.diff(k[order]))[0] + 1
        for q in np.split(order, cut):
            inbox[k[q[0]]].append((m[q], J[q], c[q], lab[q], par[q], np.zeros(len(q), bool)))


# ---------------------------------------------------------------- 精修
_EPS = np.array([1e-3, 1e-3, 1e-3, 1e-4, 1e-4])  # 數值微分步長 (x, y, z, t, ℓ)


class _Refiner:
    """以事件點 (x, y, z, t, ℓ) 為參數的非線性最小平方；ℓ 是「從這一點出發的那一段」的旋轉升力。

    每段的初速度由兩端點決定，因此球的位置天生連續，不會憑空跳動。
    """

    def __init__(self, dec: RallyDecoder, path, end):
        """path: [(frame, label)]；end: 最後一段飛到第幾幀（None = 結束在最後一個事件）。"""
        self.d, self.fps, self.sigma = dec, dec.fps, dec.sigma
        self.ev = []  # (frame, kind, label)
        for f, lab in path:
            kind = "hit" if dec.lab_hit[lab] else "start" if lab == dec.START else "net" if lab == dec.NET else "bounce"
            self.ev.append((f, kind, lab))
        if end is not None:
            self.ev.append((end, "end", -1))
        self.n = len(self.ev)
        fr = np.array([a[0] for a in self.ev])
        self.obs = dec._vis[(dec._vis >= fr[0]) & (dec._vis <= fr[-1])]
        self.uv, self.tobs = dec.traj[self.obs], self.obs / self.fps
        self.t0 = fr / self.fps
        self.X = np.zeros((self.n, 5))
        for i, (f, kind, lab) in enumerate(self.ev):
            nv = dec._nv[f]
            K = np.clip(dec.ref[nv], [-10, -14, 0], [30, 58, 20])
            if kind == "bounce":
                K = self._on_plane(nv, 2, 0.0, K)
            elif kind == "net":
                K = self._on_plane(nv, 1, NET_Y, K)
            elif kind == "hit":
                mu = dec._hit_prior(lab, f)[0][:3]
                K = np.array([*(0.5 * mu[:2] + 0.5 * np.clip(K[:2], mu[:2] - 3, mu[:2] + 3)), 3.0])
            self.X[i] = [*K, self.t0[i], 0.0]
        self.kap = np.full(self.n - 1, 0.35)
        self.dx = np.zeros((self.n - 1, len(_U), 3))  # 二次阻力的位置 / 速度修正
        self.dv = np.zeros((self.n - 1, len(_U), 3))

    def _on_plane(self, f, axis, value, fallback):
        P, keep = self.d.P, [a for a in range(3) if a != axis]
        q = np.linalg.solve(np.column_stack([P[:, keep], value * P[:, axis] + P[:, 3]]), np.array([*self.d.traj[f], 1.0]))
        out = np.empty(3)
        out[keep], out[axis] = q[:2] / q[2], value
        return out if np.all(np.abs(out - [10, 22, 3]) < [30, 45, 20]) else np.where(np.arange(3) == axis, value, fallback)

    def _v0(self, A, B, i):
        """線性阻力模型下、通過兩端點的初速度。"""
        b, G, _ = drag_basis(max(B[3] - A[3], 1e-3), self.kap[i])
        v = (B[:3] - A[:3]) / b
        v[2] += G * (1 - A[4]) / b
        return v

    def v_out(self, A, B, i):
        return self._v0(A, B, i) + self.dv[i, 0]

    def v_in(self, A, B, i):
        b, _, ex = drag_basis(max(B[3] - A[3], 1e-3), self.kap[i])
        v = self._v0(A, B, i) * ex
        v[2] -= G_FTPS2 * b * (1 - A[4])
        return v + self.dv[i, -1]

    def _pos(self, A, B, i, t):
        dt = np.asarray(t, float) - A[3]
        b, G, _ = drag_basis(dt, self.kap[i])
        X = A[:3] + b[:, None] * self._v0(A, B, i)
        X[:, 2] -= G * (1 - A[4])
        return X + interp_defect(self.dx[i:i + 1], (dt / max(B[3] - A[3], 1e-3))[None])[0]

    def _reproj(self, A, B, i, idx):
        X = self._pos(A, B, i, self.tobs[idx])
        h = X @ self.d.P[:, :3].T + self.d.P[:, 3]
        return ((h[:, :2] / np.maximum(h[:, 2:3], 1.0) - self.uv[idx]) / self.sigma).ravel()

    def _net(self, A, B, i):
        """過網瞬間的 (z, x)。"""
        v, k, T = self._v0(A, B, i), self.kap[i], max(B[3] - A[3], 1e-3)
        dy = 0.0
        for _ in range(2):  # 第二輪把二次阻力的修正算進去
            tc = -np.log(max(1 - k * (NET_Y - dy - A[1]) / v[1], 1e-6)) / k
            d = interp_defect(self.dx[i:i + 1], np.array([[tc / T]]))[0, 0]
            dy = d[1]
        b, G, _ = drag_basis(tc, k)
        return float(A[2] + b * v[2] - G * (1 - A[4]) + d[2]), float(A[0] + b * v[0] + d[0])

    def _knot_res(self, i, A, B, C):
        """事件點 i 的先驗殘差（A、C 是前後事件點，可能為 None）。"""
        _, kind, lab = self.ev[i]
        r = [(B[3] - self.t0[i]) * self.fps / 1.2, B[4] / self.d.cfg.lift_sd]
        if kind == "bounce":
            r.append(B[2] / 0.05)
            if A is not None and C is not None:
                r += list((self.v_out(B, C, i) - _BE * self.v_in(A, B, i - 1)) * np.sqrt(_BW))
        elif kind == "hit":
            mu, w = self.d._hit_prior(lab, self.ev[i][0])
            w = np.sqrt(w)
            r += list((B[:3] - mu[:3]) * w[:3])
            if C is not None:
                r += list((self.v_out(B, C, i) - mu[3:]) * w[3:])
        elif kind == "net":
            r += [(B[0] - 10) / 12, (B[1] - NET_Y) / 0.2, (B[2] - 1.6) / 1.1]
            if C is not None:
                r += list((self.v_out(B, C, i) - [0, 0, -1]) / 5.0)
        else:
            r += list((B[:3] - [10, 22, 4.5]) / [12.0, 20.0, 4.5])
            r.append(min(0.0, B[2]) / 0.2)
        if C is not None and kind in ("hit", "start") and self.ev[i + 1][1] != "net":  # 過網必須在網子上方
            lack = 0.0
            if (B[1] - NET_Y) * (C[1] - NET_Y) < 0:
                z, x = self._net(B, C, i)
                lack = max(0.0, float(net_height(x)) + 0.12 - z)
            r.append(lack / 0.15)
        return np.array(r)

    def _system(self, X, build=True):
        """回傳 (代價, JᵀJ, Jᵀr)。"""
        nv, C2 = 5 * self.n, self.d.cfg.robust_c ** 2
        H, g, cost = np.zeros((nv, nv)), np.zeros(nv), 0.0
        for i in range(self.n - 1):
            idx = np.where(self._seg == i)[0]
            if len(idx) == 0:
                continue
            A, B = X[i], X[i + 1]
            r = self._reproj(A, B, i, idx)
            r2 = (r.reshape(-1, 2) ** 2).sum(1)
            cost += 0.5 * C2 * float(np.log1p(r2 / C2).sum())
            if build:
                w = np.repeat(1.0 / (1.0 + r2 / C2), 2)
                Jm = np.zeros((len(r), 10))
                for j in range(9):  # 第 10 個（終點的升力）不影響這一段
                    A2, B2 = A.copy(), B.copy()
                    (A2 if j < 5 else B2)[j % 5] += _EPS[j % 5]
                    Jm[:, j] = (self._reproj(A2, B2, i, idx) - r) / _EPS[j % 5]
                sl = slice(5 * i, 5 * i + 10)
                H[sl, sl] += Jm.T @ (w[:, None] * Jm)
                g[sl] += Jm.T @ (w * r)
        for i in range(self.n):
            tri = [X[i - 1] if i > 0 else None, X[i], X[i + 1] if i < self.n - 1 else None]
            r = self._knot_res(i, *tri)
            cost += 0.5 * float(r @ r)
            if build:
                cols, Jm = [], []
                for m in range(3):
                    if tri[m] is None:
                        continue
                    for j in range(5):
                        t2 = [None if a is None else a.copy() for a in tri]
                        t2[m][j] += _EPS[j]
                        Jm.append((self._knot_res(i, *t2) - r) / _EPS[j])
                        cols.append(5 * (i - 1 + m) + j)
                Jm = np.array(Jm).T
                H[np.ix_(cols, cols)] += Jm.T @ Jm
                g[cols] += Jm.T @ r
        for i, (_, kind, _) in enumerate(self.ev):  # 片段起訖不是真正的事件，時刻固定
            if kind in ("start", "end"):
                H[5 * i + 3, 5 * i + 3] += 1e8
        return cost, H, g

    def _linearize(self):
        k = self.d.cfg.drag_k
        pairs = [(self.X[i], self.X[i + 1]) for i in range(self.n - 1)]
        sp = [0.5 * (np.linalg.norm(self.v_out(A, B, i)) + np.linalg.norm(self.v_in(A, B, i))) for i, (A, B) in enumerate(pairs)]
        self.kap = k * np.clip(sp, 6.0, 110.0)
        v0 = np.clip([self._v0(A, B, i) for i, (A, B) in enumerate(pairs)], -140, 140)
        T = np.maximum(np.diff(self.X[:, 3]), 1e-3)
        self.dx, self.dv = drag_defect(v0, self.X[:-1, 4], self.kap, T, k)
        self._seg = np.clip(np.searchsorted(self.X[:, 3], self.tobs, side="right") - 1, 0, self.n - 2)

    def run(self, iters: int = 16) -> Decoded:
        lam = 1e-2
        for it in range(iters):
            self._linearize()
            cost, H, g = self._system(self.X)
            for _ in range(5):
                step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-6), g).reshape(self.n, 5)
                step[:, 3] = np.clip(step[:, 3], -0.4 / self.fps, 0.4 / self.fps)
                step[:, :3] = np.clip(step[:, :3], -6, 6)
                X2 = self.X + step
                c2 = self._system(X2, build=False)[0] if np.all(np.diff(X2[:, 3]) > 0.012) else np.inf
                if c2 < cost:
                    break
                lam *= 6
            else:
                break
            self.X, lam = X2, max(lam / 6, 1e-6)
            if cost - c2 < 1e-3 and it > 3:
                break
        self._linearize()
        cost, H, _ = self._system(self.X)
        return self._result(cost, np.linalg.pinv(H + 1e-9 * np.eye(len(H)), hermitian=True))

    def _result(self, cost, cov) -> Decoded:
        dec, X = self.d, self.X
        out, res_all = Decoded(cost=cost), []
        for i in range(self.n - 1):
            A, B = X[i], X[i + 1]
            idx = np.where(self._seg == i)[0]
            r = self._reproj(A, B, i, idx).reshape(-1, 2) * self.sigma if len(idx) else np.zeros((0, 2))
            res_all.append(r)
            out.flights.append(Flight(A[3], B[3], A[:3].copy(), self._v0(A, B, i), self.kap[i], float(A[4]), self.dx[i], self.dv[i],
                                      float(np.sqrt((r**2).sum(1).mean())) if len(r) else 0.0, len(idx)))
        ra = np.concatenate(res_all)
        out.rmse_px = float(np.sqrt((ra**2).sum(1).mean())) if len(ra) else 0.0
        # 觀測與模型不符時（未建模的誤差）等比例放大不確定度
        cov = cov * max(1.0, float(np.minimum((ra / self.sigma) ** 2, 9.0).sum()) / max(1, 2 * len(ra) - 5 * self.n))
        for i, (_, kind, lab) in enumerate(self.ev):
            known = kind == "hit" and lab < len(dec.pids)
            ev = Event(kind, float(X[i, 3]), X[i, :3].copy(), player=dec.pids[lab] if known else None)
            if kind == "hit":
                ev.side = NEAR if dec.lab_side[lab] == 0 else FAR
            ev.pos_sd = np.sqrt(np.maximum(np.diag(cov)[5 * i:5 * i + 3], 0))
            if i > 0:
                ev.v_in = self.v_in(X[i - 1], X[i], i - 1)
            if i < self.n - 1:
                ev.v_out = self.v_out(X[i], X[i + 1], i)
                C = cov[5 * i:5 * i + 10, 5 * i:5 * i + 10]
                ev.speed_sd = self._sd(lambda a, b: float(np.linalg.norm(self.v_out(a, b, i))), i, C)
                if (X[i, 1] - NET_Y) * (X[i + 1, 1] - NET_Y) < 0:
                    ev.net_z, ev.net_x = self._net(X[i], X[i + 1], i)
                    ev.net_z_sd = self._sd(lambda a, b: self._net(a, b, i)[0], i, C)
            if kind == "bounce":
                ev.pos[2] = 0.0
                ev.side, ev.dead = side_of(ev.pos[1]), lab == dec.DEAD
            out.events.append(ev)
        return out

    def _sd(self, fn, i, C):
        A, B = self.X[i], self.X[i + 1]
        f0, gr = fn(A, B), np.zeros(10)
        for j in range(10):
            A2, B2 = A.copy(), B.copy()
            (A2 if j < 5 else B2)[j % 5] += _EPS[j % 5]
            gr[j] = (fn(A2, B2) - f0) / _EPS[j % 5]
        return float(np.sqrt(max(gr @ C @ gr, 0.0)))
