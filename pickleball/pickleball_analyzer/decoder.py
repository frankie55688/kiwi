"""規則約束的 3D 事件解碼器：由球的 2D 軌跡 + 球員位置，解出「誰在何時何地擊球、球落在哪裡」。

單一視角下，一小段拋物線的深度很不確定，「擊球」和「落地」常常可以互換；但整個回合的
事件必須同時符合物理與比賽規則，把它們放在一起解，歧義就消失了。作法分兩步：

1. 離散搜尋（Viterbi + beam）
   狀態 = 事件點的 3D 位置與速度（高斯分布），事件之間是帶空氣阻力與旋轉力（上下、左右）的拋物線。
     落地：z = 0，彈起速度由反彈係數決定
     擊球：球在某位球員伸手可及的範圍內，之後飛向對面
     觸網：球在網子平面上失去速度；或只是擦到網帶，減速、彈高之後繼續飛過去（比賽繼續）
   規則：同一側不能連續擊球；落地後只能由那一側的人回擊；連續落地兩次就是死球；球必須從網子上方通過；
         發球與接發球都必須先落地才能打（雙彈跳規則）；發球前可以放手讓球落下（落地發球）。
   死球之後常有人隨手把球打回去：允許任何人、任何方向的「隨手一拍」，不算進比賽。
   回合開始前與死球之後，球可能被拿在手上、拍球或在地上滾，不符合拋物線 → 用「閒置」狀態略過。

2. 連續精修（Levenberg–Marquardt）
   同時調整所有事件點的 3D 位置與「幀與幀之間」的真實事件時刻。
   30 fps 下事件若被迫落在整數幀，快球的位置會憑空跳動超過 1 ft，因此事件時刻必須是連續變數。
   最後由資訊矩陣算出每個量的不確定度，讓後續統計知道哪些數字可信。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .court import COURT_LENGTH, COURT_WIDTH, FAR, NEAR, NET_HEIGHT_CENTER, NET_HEIGHT_POST, NET_Y, NVZ_DEPTH, side_of
from .physics import G_FTPS2

DRAG_K = 0.0125  # ½ρCdA/m（1/ft）。匹克球：直徑約 74 mm、26 g、Cd≈0.42
NEVER = 1000.0  # judge 用：這樣結尾是不可能的
E_Z = 0.71  # 落地的垂直恢復係數：真實轉播 50 個落地點平均 0.72（官方規格 78 吋落下彈起 30–34 吋 → 較快的 20 ft/s 約 0.64）


@dataclass
class DecoderConfig:
    drag_k: float = DRAG_K
    beam: int = 3
    prune: float = 45.0  # 比同一時刻最佳解差這麼多就放棄
    ways: int = 4  # 最多精算幾種不同的結尾
    tie: float = 12.0  # 粗略搜尋的代價差在這以內，就要精算才知道哪一種對
    max_flight_s: float = 2.8
    min_flight_s: float = 0.06
    quickest: float = 0.0  # 秒：對面打過來的球，再快也要這麼久才打得回去；更快的兩拍是看錯，拿掉（0：不管）
    cost_quick: float = 15.0
    # 代價 = 負對數機率
    cost_hit: float = 9.0
    cost_bounce: float = 5.0
    cost_dead: float = 3.0  # 死球之後又落地：沒有人碰的話一定會再彈，不是新的事件
    cost_net: float = 7.0
    cost_cord: float = 7.0  # 擦到網帶上緣、繼續飛過去
    cost_tap: float = 12.0  # 死球之後隨手把球打回去（比一般擊球貴，連打好幾拍時會改判成新的回合）
    cost_own_side: float = 9.0  # 沒過網、直接落在自己這側
    cost_unknown_hitter: float = 7.0
    cost_unknown_start: float = 3.0
    cost_odd_server: float = 4.0  # 回合由不在底線附近的人開始
    cost_release: float = 4.0  # 看得到發球者放手（拋球、落地發球）的過程
    cost_restart: float = 14.0  # 死球後不到 1 秒就又發球（2 秒以上不罰）
    cost_catch: float = 3.0  # 放手、彈地之後又接住（發球前拍球）
    cost_early_volley: float = 10.0  # 違反雙彈跳規則的截擊
    cost_kitchen_volley: float = 2.5  # 踩在廚房裡截擊是犯規，少見：多半是球先彈了一下（短彈跳）
    skip_obs: float = 3.0  # 閒置時，每個觀測點的代價（好的擬合約 1）
    skip_held: float = 1.25  # 閒置而且球就在某位球員身邊（持球、拍球）
    held_ft: float = 3.0
    after_s: float = 0.5  # 回合結束後這麼久以內，不算持球
    held_speed: tuple = (11.0, 7.0)  # 相對於球員 11 ft/s 以下算持球／拍球，18 ft/s 以上一定不是
    robust_c: float = 3.0  # 離群值：殘差超過幾個 σ 之後影響力遞減
    wrong_obs: float = 10.0  # 認錯的一個點（把鞋子當成球）最多罰這麼多；真的漏掉一個事件，會有一整串點對不上
    model_err_ft: float = 0.04  # 物理模型本身的誤差（側旋、風、球晃動），離鏡頭越近對應越多像素
    reach_xy: tuple = (2.2, 1.8)  # 擊球點相對腳的標準差 (ft)
    contact_z: tuple = (2.9, 1.6)
    serve_z: tuple = (2.5, 0.7)
    before_s: float = 0.35  # 第一次看到球的時候，可能已經打出去這麼久了（擊球那一刻被擋住）
    spin_sd: tuple = (0.13, 0.05)  # 旋轉造成的（垂直, 側向）力占重力比例的標準差


@dataclass
class Event:
    kind: str  # "release" | "catch" | "hit" | "bounce" | "net" | "cord"（擦網過網）| "tap"（死球後隨手一拍）| "start" | "end"
    t: float  # 秒（連續值，不限於整數幀）
    pos: np.ndarray
    v_in: np.ndarray | None = None
    v_out: np.ndarray | None = None
    player: int | None = None
    side: str | None = None
    dead: bool = False  # 死球後的落地（回合已經結束）
    role: str | None = None  # 擊球："serve" | "return"；落地："pre" = 發球前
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
    acc: np.ndarray  # 重力 + 旋轉力的加速度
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
        b, h, _ = drag_basis(dt, self.kappa)
        return self.p0 + b[..., None] * self.v0 + h[..., None] * self.acc + self._defect(self.dx, dt)

    def vel(self, t):
        dt = np.asarray(t, float) - self.t0
        b, _, e = drag_basis(dt, self.kappa)
        return e[..., None] * self.v0 + b[..., None] * self.acc + self._defect(self.dv, dt)


@dataclass
class Decoded:
    events: list[Event] = field(default_factory=list)
    flights: list[Flight] = field(default_factory=list)
    cost: float = np.inf
    rmse_px: float = 0.0
    extra: float = 0.0  # 照 judge 的說法挑了別的結尾，比最像的那一種多付多少代價
    rushed: int = 0  # 拿掉了幾組快到不可能的兩拍
    whole: float = 0.0  # 這一段（可能不只一個回合）最好的解，粗略搜尋時的總代價


def drag_basis(dt, kappa):
    """線性阻力 dv/dt = -κv + a 的解：x = b·v0 + h·a，v = e·v0 + b·a。"""
    dt = np.asarray(dt, float)
    kd = kappa * dt
    e = np.exp(-kd)
    small = np.abs(kd) < 1e-3
    kk = np.where(small, 1.0, kappa)
    b = np.where(small, dt * (1 - kd / 2), (1 - e) / kk)
    h = np.where(small, 0.5 * dt**2 * (1 - kd / 3), (kd - 1 + e) / kk**2)
    return b, h, e


def side_dir(d):
    """水平行進方向的右側單位向量 (..., 3)。"""
    h = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-3)
    return np.stack([d[..., 1] / h, -d[..., 0] / h, np.zeros_like(h)], -1)


def flight_acc(lift, side, d):
    """重力 + 旋轉力。lift > 0 為下旋（飄），side > 0 為往右彎；d 為行進方向。"""
    a = G_FTPS2 * np.asarray(side)[..., None] * side_dir(d)
    a[..., 2] -= G_FTPS2 * (1 - np.asarray(lift))
    return a


_U = np.linspace(0.0, 1.0, 13)
_DV4 = np.vstack([np.zeros(3), np.eye(3)])  # 差分用：不變、vx+1、vy+1、vz+1 ft/s


def drag_defect(v0, acc, kappa, T, k):
    """真實阻力 -k|v|v 與線性近似 -κv 之間的軌跡差（兩端點固定）。

    回傳 13 個等分時刻的位置修正 δ (N, 13, 3) 與速度修正 δ' (N, 13, 3)。
    """
    t = _U[None] * T[:, None]
    b, _, e = drag_basis(t, kappa[:, None])
    v = e[..., None] * v0[:, None] + b[..., None] * acc[:, None]
    dt = (T / (len(_U) - 1))[:, None, None]
    dv = np.zeros_like(v)
    for _ in range(3):
        u = v + dv
        q = kappa[:, None, None] * v - k * np.linalg.norm(u, axis=2, keepdims=True) * u
        w = np.zeros_like(v)
        w[:, 1:] = np.cumsum(0.5 * (q[:, 1:] + q[:, :-1]), axis=1) * dt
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
def kink_score(traj: np.ndarray, s: int, e: int, fps: float, sigma, cam: np.ndarray) -> np.ndarray:
    """每一幀「在這裡有折點」比「平滑曲線」好多少（卡方差）。只和同一個機位的鄰居比。"""
    w = max(5, int(round(0.17 * fps)))
    vis, sigma, score = ~np.isnan(traj[:, 0]), np.broadcast_to(sigma, len(traj)), np.zeros(e + 3)
    for f in range(s + 2, e - 1):
        lo, hi = max(s, f - w), min(e, f + w)
        idx = np.arange(lo, hi + 1)[vis[lo:hi + 1] & (cam[lo:hi + 1] == cam[f])]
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
            chi.append(float(((A @ coef - traj[idx]) ** 2).sum()) / sigma[f] ** 2)
        score[f] = chi[0] - chi[1]
    return score


def knot_candidates(traj: np.ndarray, s: int, e: int, fps: float, sigma, cam: np.ndarray | None = None) -> np.ndarray:
    """可能發生事件的幀：折點檢定。

    在前後各 w 幀的視窗內比較兩個模型：平滑曲線（三次式，足以吸收重力與透視）
    與「在這一幀有折點」的曲線。折點模型明顯較好的地方就是候選。
    看不到球的空檔裡任何一幀都可能藏著事件，全部列為候選（高幀率時隔幀取樣）。
    cam：每幀的機位；切換鏡頭時影像座標會跳，所以只和同一個機位的鄰居比，切換點附近另外全部列為候選。
    """
    vis = ~np.isnan(traj[:, 0])
    cam = np.zeros(len(traj), int) if cam is None else cam
    score = kink_score(traj, s, e, fps, sigma, cam)
    cand = set()
    for f in range(s + 2, e - 1):
        if score[f] > 5 and score[f] >= 0.7 * score[max(s, f - 2):f + 3].max():
            cand.update((f - 1, f, f + 1) if score[f] > 9 else (f,))
    # 有些擊球在影像上幾乎沒有折點（例如遠端球員在球的最高點回擊，前後的影像速度剛好相近），
    # 局部看不出來，只能靠整個回合的一致性判斷 → 另外撒一層均勻的候選
    cand.update(range(s + 2, e - 1, max(2, int(round(0.1 * fps)))))
    near = max(2, int(round(0.06 * fps)))
    for c in np.where(np.diff(cam[s:e + 1]))[0] + s:
        cand.update(range(c - near, c + near + 2))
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


def drop_outliers(traj: np.ndarray, sigma, cam: np.ndarray | None = None) -> np.ndarray:
    """剔除孤立的錯誤偵測：和前後鄰居都對不上、但拿掉它之後前後很平滑的點。"""
    out, sigma = traj.copy(), np.broadcast_to(sigma, len(traj))
    vis = np.where(~np.isnan(traj[:, 0]))[0]
    for j in range(2, len(vis) - 2):
        a, b, f, c, d = vis[j - 2:j + 3]
        if d - a > 8 or (cam is not None and np.ptp(cam[a:d + 1])):
            continue
        idx = np.array([a, b, c, d])
        V = np.vander((idx - f).astype(float), 3, increasing=True)
        coef, *_ = np.linalg.lstsq(V, traj[idx], rcond=None)
        if np.linalg.norm(traj[f] - coef[0]) > 12 * sigma[f] + 6 and np.abs(V @ coef - traj[idx]).max() < 3 * sigma[f] + 1:
            out[f] = np.nan
    return out


# ---------------------------------------------------------------- 高斯狀態的運算（平均值 m、共變異數 C、最小代價 c）
def _solve(A, b):
    return np.linalg.solve(A, b[..., None])[..., 0]


def _propagate(x, C, kap, T, right):
    """狀態 (K, v_out, 升力, 側力) → 飛行 T 秒後的 (K', v_in)。"""
    b, h, ex = drag_basis(T, kap)
    n, g = len(T), G_FTPS2
    F = np.zeros((n, 6, 8))
    F[:, :3, :3] = np.eye(3)
    F[:, :3, 3:6], F[:, 3:, 3:6] = b[:, None, None] * np.eye(3), ex[:, None, None] * np.eye(3)
    F[:, 2, 6], F[:, 5, 6] = g * h, g * b
    F[:, :3, 7], F[:, 3:, 7] = (g * h)[:, None] * right, (g * b)[:, None] * right
    m = (F @ x[..., None])[..., 0]
    m[:, 2] -= g * h
    m[:, 5] -= g * b
    return m, F @ C @ np.swapaxes(F, 1, 2)


def _firsts(c, kind) -> list[int]:
    """每一種（kind）裡代價最低的那一個。"""
    order = np.argsort(c, kind="stable")
    order = order[np.isfinite(c[order])]
    return [int(order[i]) for i in np.unique(kind[order], return_index=True)[1]]


def _meet(m, C, c, mu, var):
    """擊球／觸網：位置要符合先驗 N(mu, var)；離開的速度與來球無關，直接換成先驗。"""
    S = C[:, :3, :3].copy()
    S[:, [0, 1, 2], [0, 1, 2]] += var[:, :3]
    d = mu[:, :3] - m[:, :3]
    y = _solve(S, d)
    m2 = mu.copy()
    m2[:, :3] = m[:, :3] + (C[:, :3, :3] @ y[..., None])[..., 0]
    C2 = np.zeros_like(C)
    C2[:, :3, :3] = C[:, :3, :3] @ np.linalg.solve(S, np.eye(3) * var[:, None, :3])
    C2[:, [3, 4, 5], [3, 4, 5]] = var[:, 3:]
    return m2, 0.5 * (C2 + np.swapaxes(C2, 1, 2)), c + 0.5 * (d * y).sum(1)


_KEEP_SD, _SIDE_SD, _UP_SD = 0.15, 1.8, 2.0  # 反彈：沿飛行方向保留比例的誤差、側向與垂直速度的誤差 (ft/s)


def _rebound(v):
    """落地前後的速度比 (..., 3)。地面摩擦沿著飛行方向作用：球落得越陡，水平速度掉得越多（係數由真實轉播量得）。

    摩擦只會讓球沿原方向變慢，幾乎不會把球推向側邊；所以在畫面上看得準的那個分量，也決定了看不準的深度分量。
    """
    steep = (1 + E_Z) * np.abs(v[..., 2]) / np.maximum(np.hypot(v[..., 0], v[..., 1]), 1.0)
    keep = 1.0 - 0.38 * np.minimum(steep, 1.25)
    return np.stack([keep, keep, np.full_like(keep, -E_Z)], -1)


def _bounce(m, C, c, var_z, gain):
    """落地：z = 0；v_out = 速度比 · v_in + 雜訊（主要沿著飛行方向）。"""
    S = C[:, 2, 2] + var_z
    K = C[:, :, 2] / S[:, None]
    m2 = m - K * m[:, 2:3]
    C2 = C - K[:, :, None] * C[:, None, 2]
    B = np.concatenate([np.ones_like(gain), gain], 1)
    C2 = C2 * B[:, :, None] * B[:, None, :]
    h = np.clip(m[:, 3:5], -80, 80)
    C2[:, 3:5, 3:5] += _KEEP_SD**2 * h[:, :, None] * h[:, None, :]
    C2[:, [3, 4, 5], [3, 4, 5]] += np.square([_SIDE_SD, _SIDE_SD, _UP_SD])
    return m2 * B, C2, c + 0.5 * m[:, 2] ** 2 / S


_LOW = 0.2  # 擊球點最低 (ft)：球的半徑 0.12，球拍還要有空間
_CORD_Z = 0.12  # 擦網時球心比網帶高多少（球的半徑）
_CORD_KEEP, _CORD_ADD, _CORD_SD = np.array([0.75, 0.55, 0.0]), np.array([0.0, 0.0, 3.0]), np.array([6.0, 9.0, 7.0])  # 擦網後的速度
_TAP_V, _TAP_SD = np.array([0.0, 0.0, 6.0]), np.array([20.0, 30.0, 14.0])  # 死球後隨手一拍：哪個方向都可能
_RELEASE_SD = (1.8, 1.5, 1.2, 2.5, 2.5, 6.0)  # 放手時球的位置與速度
_XLIM = np.array([15.0, 30.0, 14.0, 100.0, 130.0, 70.0, 0.6, 0.3])
_BOX = np.array([[-45.0, -65.0, -3.0], [65.0, 110.0, 45.0]])  # 球可能出現的範圍 (ft)


# ---------------------------------------------------------------- 解碼
class RallyDecoder:
    """players: id -> {"pos": callable(frame) -> (x, y) | None, "side": near/far, "swing": {pos, sd, cost} | None}

    swing：由骨架得到的球拍位置與「正在揮拍嗎」的代價（見 pose.py），有的話比只看腳的位置準得多。

    P：(3, 4)，或多機位時 (C, 3, 4)；cam：每一幀屬於哪個機位。球的 3D 軌跡和攝影機無關，
    所以切換鏡頭只是換一個投影矩陣，同一段飛行可以前半在這台、後半在另一台。sigma：各機位的量測誤差（像素）。
    late：每一幀實際拍攝的時刻比時間格早多少幀（小數；攝影機的傳輸延遲不同）。
    view：每一幀用 P 的第幾個（會轉動、拉近的鏡頭，一幀一個；見 follow.py）。沒給就是 cam。這時候 cam 只用來分「是不是同一個連續鏡頭」。
    heard：每一幀如果有人擊球，錄音聽起來像不像（負的對數似然比，負的是像；見 solve.hearing）。
    """

    def __init__(self, P, traj, fps, players: dict, sigma, cfg: DecoderConfig | None = None, cam: np.ndarray | None = None,
                 late: np.ndarray | None = None, view: np.ndarray | None = None, heard: np.ndarray | None = None):
        P = np.asarray(P, float).reshape(-1, 3, 4)
        self.cams = P / np.linalg.norm(P[:, 2, :3], axis=1)[:, None, None]  # 讓 P[2]·X = 深度 (ft)
        self._live = None if cam is None else np.asarray(cam, int) >= 0
        self.cam = np.zeros(len(traj), int) if cam is None else np.maximum(np.asarray(cam, int), 0)
        self.view = self.cam if view is None else np.asarray(view, int)
        self.Pf = self.cams[self.view]
        self.traj, self.fps, self.players = traj, float(fps), players
        self.heard = np.zeros(len(traj)) if heard is None else np.asarray(heard, float)
        self.when = np.arange(len(traj)) - (0.0 if late is None else np.asarray(late, float))  # 每個觀測真正的時刻（以幀為單位）
        self.sigma = np.maximum(0.5, np.broadcast_to(np.asarray(sigma, float), len(P) if view is None else self.cam.max() + 1))[self.cam]  # 每一幀
        self.cfg = cfg or DecoderConfig()
        self.pids = list(players)
        H = self.H = len(self.pids) + 2  # 可能的擊球者：每位球員，以及近／遠端的未知球員
        hit_side = [0 if self.players[p]["side"] == NEAR else 1 for p in self.pids] + [0, 1]
        # 標籤：擊球 = 種類(0 發球, 1 接發, 2 一般) × 擊球者；落地 = 種類(在哪種擊球之後) × 側；擦網 = 種類 × 擊球側；
        #       其餘為死球落地、掛網 × 擊球側、死球後隨手一拍 × 球員、未知起點、發球前的落地 × 側、放手 × 發球者、接住 × 發球者
        self.CORD, self.DEAD, self.NET, self.TAP = (3 * H + k for k in (6, 12, 13, 15))
        self.START, self.PRE, self.DROP = (4 * H + k for k in (15, 16, 18))
        self.CATCH = self.DROP + H
        n = 6 * H + 18
        self.lab_hit = np.arange(n) < 3 * H
        self.lab_bounce = (np.arange(n) >= 3 * H) & (np.arange(n) < self.CORD)
        self.lab_cord = (np.arange(n) >= self.CORD) & (np.arange(n) < self.DEAD)
        self.lab_dead = (np.arange(n) >= self.DEAD) & (np.arange(n) < self.START)
        self.lab_net = (np.arange(n) >= self.NET) & (np.arange(n) < self.TAP)
        self.lab_side = np.array(hit_side * 3 + [0, 1] * 6 + [2, 0, 1] + [2] * (H + 1) + [0, 1] + hit_side * 2)
        self.lab_type = np.array([t for t in range(3) for _ in range(H)] + [0, 0, 1, 1, 2, 2] * 2 + [2] * (H + 4) + [-1] * (2 + 2 * H))
        self.lab_pre = (np.arange(n) >= self.PRE) & (np.arange(n) < self.CATCH)
        self.end_cost = np.where(self.lab_hit, 6.0, np.where(self.lab_bounce, 3.0, 0.0))  # 在這個事件之後就看不到球的代價
        self.end_cost[self.START] = self.end_cost[self.lab_cord] = 6.0
        self.end_cost[self.lab_pre] = np.inf  # 放手之後一定要有發球（或接住）
        self._prior_cache = {}
        self._rays()

    def _rays(self):
        """每幀視線上的參考點：視線與 z = 3.5 ft 平面的交點（看不到地面時取球場上空的中段）。"""
        M = self.cams[:, :, :3]
        C = self.C = -np.linalg.solve(M, self.cams[:, :, 3:])[self.view, :, 0]  # 每一幀的相機位置
        uv1 = np.column_stack([self.traj, np.ones(len(self.traj))])
        d = (np.linalg.inv(M)[self.view] @ uv1[..., None])[..., 0]  # 以深度為參數的方向
        lo, hi = np.array([-12.0, -14.0, 0.0]), np.array([32.0, 58.0, 24.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lo - C) / d, (hi - C) / d
            t0 = np.maximum(np.max(np.minimum(a, b), axis=1), 1.0)
            t1 = np.min(np.maximum(a, b), axis=1)
            tz = (3.5 - C[:, 2]) / d[:, 2]
            inside = (tz > t0) & (tz < t1)
            mid = np.where(inside, tz, np.where(d[:, 2] < 0, np.clip(tz, t0, np.maximum(t0, t1)), 0.5 * (t0 + t1)))
            miss = ~(t1 > t0)  # 視線沒有穿過球場上空
        ctr = np.array([10.0, 22.0, 4.0]) - C
        mid = np.where(miss, np.maximum(1.0, (d * ctr).sum(1) / (d**2).sum(1)), mid)
        self.ref = C + mid[:, None] * d
        focal = np.array([np.sqrt(abs(np.linalg.det(m[:2] @ m[:2].T - np.outer(m[:2] @ m[2], m[:2] @ m[2]))) ** 0.5) for m in M])
        self.sig = np.hypot(self.sigma, self.cfg.model_err_ft * focal[self.view] / np.maximum(mid, 1.0))  # 每幀的像素誤差尺度

    def _skip_costs(self):
        """每一幀「不解釋這個觀測」的代價。

        視線離某位球員的身體很近、而且球相對於他移動得很慢 → 多半是持球或拍球，代價低。
        （高速飛過球員身邊的球不算。）
        """
        d = self.ref - self.C
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out = np.full(len(d), self.cfg.skip_obs)
        w = max(2, int(round(0.07 * self.fps)))
        for f in self._vis:
            same = self._vis[self.cam[self._vis] == self.cam[f]]
            near = same[(same >= f - w) & (same <= f + w)]
            if len(near) < 3:
                near = np.sort(same[np.argsort(np.abs(same - f))[:3]])
            a, b = int(near[0]), int(near[-1])
            for p in self.pids:
                xy = self.players[p]["pos"](int(f))
                if xy is None or not np.all(np.isfinite(xy)):
                    continue
                body = np.column_stack([np.repeat([xy], 5, 0), [0.5, 1.7, 3.0, 4.2, 5.4]]) - self.C[f]
                off = body - (body @ d[f])[:, None] * d[f]
                k = int(np.argmin((off**2).sum(1)))
                if (off[k] ** 2).sum() >= self.cfg.held_ft**2:
                    continue
                # 視線在球員那個距離上移動的速度，扣掉球員自己的移動
                r = np.linalg.norm(body[k])
                pa, pb = self.players[p]["pos"](a), self.players[p]["pos"](b)
                move = np.zeros(3) if pa is None or pb is None else np.array([*(np.asarray(pb) - pa), 0.0])
                move -= (move @ d[f]) * d[f]
                v = np.linalg.norm((d[b] - d[a]) * r - move) * self.fps / max(b - a, 1)
                q = np.clip((v - self.cfg.held_speed[0]) / self.cfg.held_speed[1], 0.0, 1.0)
                out[f] = min(out[f], self.cfg.skip_held + (self.cfg.skip_obs - self.cfg.skip_held) * q)
        return out

    def _set_span(self, s, e):
        self._vis = np.arange(s, e + 1)[~np.isnan(self.traj[s:e + 1, 0])]
        if len(self._vis):
            f = np.arange(e + 1)
            r = np.clip(np.searchsorted(self._vis, f), 0, len(self._vis) - 1)
            l = np.clip(r - 1, 0, None)
            self._nv = np.where(np.abs(self._vis[l] - f) < np.abs(self._vis[r] - f), self._vis[l], self._vis[r])

    # ---- 片段：兩個事件之間的所有觀測
    def _segments(self, i, ks, knots, last, K0):
        """回傳每個終點 k 的 (參考狀態 x, 資訊矩陣 S, 梯度 g, 代價 c, κ, T, 側向)。

        以重投影誤差做 Gauss–Newton：在片段自己的最佳解附近線性化，之後才能和各種前置狀態合併。
        （若直接用齊次方程式，「球停在相機中心」會是一個殘差為零的假解。）
        事件所在的那一幀可能屬於任一側，不使用。K0：目前最可能的起點。
        """
        fps, cfg = self.fps, self.cfg
        fi, fk = knots[i], knots[ks]
        T = (fk - fi) / fps
        vh = (self.ref[self._nv[fk]] - K0) / T[:, None]
        kap = cfg.drag_k * np.clip(np.sqrt((vh[:, :2] ** 2).sum(1) + (8 * T) ** 2), 8.0, 80.0)
        fr = self._vis[(self._vis > fi) & (self._vis <= fk[-1])]
        K, W = len(ks), len(fr)
        x = np.zeros((K, 8))
        x[:, :3] = K0
        x[:, 3:5] = np.clip(vh[:, :2], -90, 90)
        x[:, 5] = 0.5 * G_FTPS2 * T
        right = side_dir(x[:, 3:6])
        if W == 0:
            return x, np.zeros((K, 8, 8)), np.zeros((K, 8)), np.zeros(K), kap, T, right
        tf = np.maximum(self.when[fr] - fi, 0.02)
        b, h, _ = drag_basis(tf[None] / fps, kap[:, None])
        uv, ub, sig = self.traj[fr], tf[None] / (fk - fi)[:, None], self.sig[fr][None, :, None]
        mask = (fr[None] < (fk + last)[:, None]).astype(float)
        lam = 1.0 / np.array([6.0, 9.0, 4.0, 30.0, 40.0, 25.0, *cfg.spin_sd]) ** 2
        x0, C2 = x, cfg.robust_c**2
        A = np.empty((K, W, 2, 8))
        one = np.ptp(self.view[fr]) == 0  # 片段裡沒有切換鏡頭，鏡頭也沒有在動（絕大多數）
        P = self.Pf[fr[0]] if one else self.Pf[fr]
        P2, P3 = (P[None, None, :2, :3], P[2, :3]) if one else (P[None, :, :2, :3], P[None, :, 2:3, :3])
        rounds = 4 if T.max() <= 0.5 else 6 if T.max() <= 1.0 else 8  # 飛得越久，弧線越彎，要多修正幾次才會收斂
        for it in range(rounds):
            acc = G_FTPS2 * (x[:, 7:8] * right + (x[:, 6:7] - 1) * np.array([0, 0, 1.0]))
            X = x[:, None, :3] + b[..., None] * x[:, None, 3:6] + h[..., None] * acc[:, None]
            if it:  # 二次阻力的修正，以及它對初速度的導數（少了導數，長飛行會收斂得很慢）
                v4 = (np.clip(x[:, 3:6], -120, 120)[None] + _DV4[:, None]).reshape(-1, 3)
                d4 = drag_defect(v4, np.tile(acc, (4, 1)), np.tile(kap, 4), np.tile(T, 4), cfg.drag_k)[0]
                d4 = interp_defect(d4, np.tile(ub, (4, 1))).reshape(4, K, W, 3)
                X += d4[0]
                dd = np.moveaxis(d4[1:] - d4[0], 0, -1)  # (K, W, xyz, v)
            q = X @ P[:, :3].T + P[:, 3] if one else np.einsum("wij,kwj->kwi", P[:, :, :3], X) + P[:, :, 3]
            dep = np.maximum(q[..., 2], 5.0)
            hat = np.clip(q[..., :2] / dep[..., None], -9e3, 9e3)
            Rq = (P2 - hat[..., None] * P3) / (dep[..., None] * sig)[..., None]
            A[..., :3], A[..., 3:6] = Rq, Rq * b[..., None, None] + (Rq @ dd if it else 0.0)
            gh = G_FTPS2 * h[..., None]
            A[..., 6], A[..., 7] = Rq[..., 2] * gh, (Rq @ right[:, None, :, None])[..., 0] * gh
            r = (hat - uv) / sig
            r2 = (r**2).sum(-1)
            w = mask / (1 + r2 / C2) if it > max(1, rounds - 5) else mask
            A2 = A.reshape(K, 2 * W, 8)
            At = np.swapaxes(A2 * np.repeat(w, 2, axis=1)[..., None], 1, 2)
            S, g = At @ A2, (At @ r.reshape(K, 2 * W, 1))[..., 0]
            if it < rounds - 1:
                x = x - _solve(S + np.diag(lam), g + lam * (x - x0))
                x = x0 + np.clip(x - x0, -_XLIM, _XLIM)  # 不可能的片段（中間其實有事件）會發散，限制在物理範圍內
        return x, S, g, (np.minimum(0.5 * C2 * np.log1p(r2 / C2), cfg.wrong_obs) * mask).sum(1), kap, T, right

    def _origin(self, f, m, c):
        """線性化時用的起點：目前的候選狀態中，代價低而且靠近當下視線的那一個。

        只看代價的話，發球瞬間常會選到對面底線的接發者，離真正的位置十幾公尺，片段就擬合不起來。
        """
        k = self._nv[f]
        d = self.ref[k] - self.C[k]
        off = m[:, :3] - self.C[k]
        off = off - (off @ d)[:, None] * d / (d @ d)
        near = 4.0 + 50.0 * abs(int(k) - int(f)) / self.fps  # 看不到球的時間越久，離視線越遠都有可能 (ft)
        return m[int(np.argmin(c + 0.5 * (off**2).sum(1) / near**2)), :3]

    def _hit_prior(self, h, f, serve=False):
        """擊球先驗：擊球者 h 的狀態 (K, v_out) 的平均值與資訊矩陣對角線。serve：回合的第一拍。"""
        serve = bool(serve and (h >= len(self.pids) or self._at_baseline(h, f)))  # 看不到發球者時，只知道他一定在底線附近
        key = (int(h), int(f), serve)
        if key in self._prior_cache:
            return self._prior_cache[key]
        cfg, out = self.cfg, None
        fwd = -1.0 if self.lab_side[h] == 0 else 1.0
        swing = self.players[self.pids[h]].get("swing") if h < len(self.pids) else None
        q = None if swing is None else swing["pos"][min(int(f), len(swing["pos"]) - 1)]
        if q is not None and np.isfinite(q[0]):
            mu, sd = q, swing["sd"][min(int(f), len(swing["sd"]) - 1)]
        elif h < len(self.pids):
            xy = self.players[self.pids[h]]["pos"](int(f))
            mu = None if xy is None or not np.all(np.isfinite(xy)) else [xy[0], xy[1] + 0.9 * fwd, cfg.contact_z[0]]
            sd = [*cfg.reach_xy, cfg.contact_z[1]]
        else:
            mu, sd = [10.0, 33.0 if fwd < 0 else 11.0, 3.0], [7.0, 9.0, 2.0]
            if serve:
                mu, sd = [10.0, COURT_LENGTH + 1.0 if fwd < 0 else -1.0, 2.8], [6.0, 2.0, 1.0]
        if mu is not None:
            if serve and h < len(self.pids):  # 發球一定在腰部以下擊球
                w = np.array([1.0 / sd[2] ** 2, 1.0 / cfg.serve_z[1] ** 2])
                mu, sd = [*mu[:2], (w @ [mu[2], cfg.serve_z[0]]) / w.sum()], [*sd[:2], w.sum() ** -0.5]
            out = np.array([*mu, 0.0, 32.0 * fwd, 8.0]), 1.0 / np.array([*sd, 16.0, 26.0, 13.0]) ** 2
        self._prior_cache[key] = out
        return out

    def _idle_hand(self, h, f):
        """手沒在動的人不太可能是擊球者。"""
        swing = self.players[self.pids[h]].get("swing") if h < len(self.pids) else None
        c = 0.0 if swing is None else swing["cost"][min(int(f), len(swing["cost"]) - 1)]
        return float(c) if np.isfinite(c) else 0.0

    def _in_kitchen(self, h, f):
        """腳踩進廚房多深：0 = 沒有，1 = 明顯在裡面（有骨架時用腳尖，否則用兩腳中點）。"""
        if h >= len(self.pids):
            return 0.0
        swing, xy = self.players[self.pids[h]].get("swing"), self.players[self.pids[h]]["pos"](int(f))
        y, sd = np.nan, 0.0
        if swing is not None and "toe" in swing:
            y, sd = (swing[k][min(int(f), len(swing[k]) - 1)] for k in ("toe", "toe_sd"))
        if not np.isfinite(y):
            y = np.nan if xy is None else xy[1]
        depth = NET_Y + NVZ_DEPTH - y if self.lab_side[h] == 0 else y - (NET_Y - NVZ_DEPTH)
        return float(np.clip((depth - 0.3 - sd) / 0.7, 0.0, 1.0)) if np.isfinite(depth) else 0.0

    def _hit_cost(self, h, first_frame=None):
        c = self.cfg.cost_hit + (self.cfg.cost_unknown_hitter if h >= len(self.pids) else 0.0)
        if first_frame is not None and h < len(self.pids) and not self._at_baseline(h, first_frame):
            c += self.cfg.cost_odd_server
        return c

    def _at_baseline(self, h, f):
        xy = self.players[self.pids[h]]["pos"](int(f))
        return xy is not None and bool(xy[1] > COURT_LENGTH - 2.0 if self.lab_side[h] == 0 else xy[1] < 2.0)

    def decode(self, s: int, e: int, judge=None) -> list[Decoded]:
        """解出 s..e 幀之間的所有回合。judge(回合們) → 另外要付的代價：從別的地方知道這一分誰贏的話，多看幾種結尾，用它來挑。"""
        self._set_span(s, e)
        if len(self._vis) < 6:
            return []
        rallies, self.dp_cost = self._search(s, e)
        done: dict = {}

        def refine(path, end):
            key = (tuple(path), end)
            if key not in done:
                r, n = _Refiner(self, path, end).run(), 0
                while (i := self._rushed(r, path, end)) is not None:  # 粗略搜尋的時候看起來還夠久，精算之後才發現不可能
                    path, n = path[:i] + path[i + 2:], n + 1
                    r = _Refiner(self, path, end).run()
                r.rushed, done[key] = n, r
            return done[key]

        def real(way):
            out = [refine(path, end) for path, end in way if len(path) + (end is not None) >= 2]
            return [r for r in out if r.flights and any(ev.kind == "hit" for ev in r.events)]

        ways, best, likely = self._ways(3 if judge else 1), (np.inf, rallies), np.inf
        for total, way in ways if len(ways) > 1 or judge else ():  # 粗略搜尋分不出高下的幾種結尾：精算之後再比
            for path, end, rough in way:
                if len(path) + (end is not None) >= 2:
                    total += refine(path, end).cost - rough
            likely, way = min(likely, total), [(path, end) for path, end, _ in way]
            total += judge(real(way)) if judge else 0.0
            if total < best[0]:
                best = total, way
        out = real(best[1])
        for r in out:
            r.extra, r.whole = max(0.0, best[0] - likely) if judge else 0.0, float(self.dp_cost)
        return out

    def _rushed(self, r: Decoded, path: list, end: int | None) -> int | None:
        """哪一拍和下一拍隔得太近，近到不可能（前三拍不算：少了發球或接發球，後面的規則就不對了）。"""
        if len(path) + (end is not None) < 4:
            return None
        rally = [self.lab_hit[lab] and self.lab_type[lab] == 2 for _, lab in path]
        return next((i for i in range(len(path) - 1) if rally[i] and rally[i + 1] and r.events[i + 1].t - r.events[i].t < self.cfg.quickest - 0.02), None)

    def _ways(self, more: int = 1) -> list[tuple[float, list]]:
        """粗略搜尋裡代價最低的幾種結尾：[(總代價, [(事件, 結束的那一幀, 這個回合球路本身的代價), …])]。最後一拍是誰打的、怎麼結束的，至少要有一樣不同。"""
        cfg, node, out, seen = self.cfg, self._nodes, [], set()
        for total, n, end in sorted(self._finals, key=lambda q: q[0]):
            if out and total > out[0][0] + more * cfg.tie or len(out) == more * cfg.ways:
                break
            way = self._trace(n, end)
            last = [lab for _, lab in way[-1][0] if not self.lab_dead[lab] and not self.TAP <= lab < self.DROP][-3:] if way else []
            key = (len(way), sum(bool(self.lab_hit[lab]) for _, lab in way[-1][0]) if way else 0, *last)
            if key not in seen:
                seen.add(key)
                out.append((total, way))
        return out

    def _trace(self, n: int, end: tuple[int, float] | None) -> list[tuple[list, int | None, float]]:
        """從最後一個節點往回走 → [(事件, 結束的那一幀, 球路本身的代價)]，一個回合一個。end：一路飛到片段結尾的話，(哪一幀, 那時候的總代價)。"""
        node, rallies, path = self._nodes, [], []
        frame, rough = (end[0], end[1] - float(node["cost"][n])) if end else (None, 0.0)
        while n >= 0:
            path.append((int(node["knots"][node["knot"][n]]), int(node["lab"][n])))
            up = int(node["par"][n])
            if node["new"][n]:
                rallies.append((path[::-1], frame, rough))
                path, frame, rough = [], None, 0.0
            else:
                rough += float(node["cost"][n] - node["cost"][up] - node["fee"][n])
            n = up
        return rallies[::-1]

    def _begins(self, knots):
        """這個時刻是不是現場畫面剛開始（影片開頭、重播結束切回來）：這時候球很可能已經在飛了。"""
        live = np.ones(len(self.traj), bool) if self._live is None else self._live
        w = max(3, int(round(0.12 * self.fps)))
        return np.array([f <= w or not live[max(0, f - w):f + 1].all() for f in knots])

    def _search(self, s, e):
        cfg, fps = self.cfg, self.fps
        lead = s  # 第一次看到球之前的現場畫面
        while lead > max(0, s - cfg.before_s * fps) and (self._live is None or self._live[lead - 1]):
            lead -= 1
        early = np.arange(s, lead, -max(1, int(round(fps / 40))))[:0:-1]
        knots = np.concatenate([early, [s], knot_candidates(self.traj, s, e, fps, self.sigma, self.cam), [e]]).astype(int)
        nk, nh, self._knots = len(knots), self.H, knots
        each = self._skip_costs()[self._vis]
        skip = np.concatenate([[0.0], np.cumsum(each)])[np.searchsorted(self._vis, knots)]
        # 回合剛結束的那一下，球不會已經在誰的手上：直直飛向遠端球員的球，在畫面上也幾乎不動，不能當成持球而提早收掉回合
        free = np.concatenate([[0.0], np.cumsum(cfg.skip_obs - each)])
        just = free[np.searchsorted(self._vis, knots + cfg.after_s * fps)] - free[np.searchsorted(self._vis, knots)]
        # 每個候選時刻、每位球員的擊球先驗
        mu, wt, ok = np.zeros((nh, nk, 6)), np.ones((nh, nk, 6)), np.zeros((nh, nk), bool)
        for L in range(nh):
            for i, f in enumerate(knots):
                pr = self._hit_prior(L, f)
                if pr is not None:
                    mu[L, i], wt[L, i], ok[L, i] = pr[0], pr[1], True
        var = 1.0 / wt
        idle = np.array([[self._idle_hand(L, f) for f in knots] for L in range(nh)]) + self.heard[knots]
        for L in range(len(self.pids), nh):  # 那一側的兩位球員都看得到，就不會是別人打的
            same = [p for p in range(len(self.pids)) if self.lab_side[p] == self.lab_side[L]]
            idle[L] += np.where(ok[same].sum(0) >= 2, 12.0, 0.0) if len(same) >= 2 else 0.0
        deep = cfg.cost_kitchen_volley * np.array([[self._in_kitchen(L, f) for f in knots] for L in range(nh)])
        priors = (mu, var, ok, idle, deep)
        mu0, var0 = mu.copy(), var.copy()  # 回合的第一拍
        for L in range(nh):
            for i in np.where(ok[L])[0]:
                pr = self._hit_prior(L, knots[i], True)
                mu0[L, i], var0[L, i] = pr[0], 1.0 / pr[1]
        begins = self._begins(knots)
        inbox: list[list] = [[] for _ in range(nk)]
        store = {k: [] for k in ("cost", "lab", "par", "knot", "new", "fee")}  # fee：這個事件本身的代價（其餘是球路對不對得上）
        finals: list = []  # 可能的結尾：(總代價, 節點, 一路飛到片段結尾的話是 (哪一幀, 總代價))
        n_store, best_pre, who = 0, np.full(nk, np.inf), np.zeros(0, int)  # who：每個節點最後一拍是誰打的、死球後彈了幾下
        # 沒有在打回合的最小代價（扣掉累計的閒置代價），以及它接在哪個事件之後
        base_c, base_n = 0.0, -1
        ends_c, ends_n = np.full(nk, np.inf), np.full(nk, -1)  # 每個時刻結束的回合；要隔一陣子才會再發球
        best_end = (np.inf, -1)
        start_C = np.diag(np.array([8.0, 16.0, 3.5, 16.0, 45.0, 16.0]) ** 2)[None]
        for i in range(nk - 1):
            pause = np.clip((2.0 - (knots[i] - knots[:i]) / fps) / 1.2, 0.0, 1.0) * cfg.cost_restart
            q = ends_c[:i] + pause
            idle_c, idle_n = base_c, base_n
            if i and q.min() < idle_c:
                idle_c, idle_n = float(q.min()), int(ends_n[np.argmin(q)])
            idle_c += skip[i]
            # ---- 新回合從這裡開始
            if idle_c + cfg.cost_hit < best_pre[i] + cfg.prune:
                for lab in np.where(ok[:, i])[0]:
                    inbox[i].append((mu0[lab, i][None], np.diag(var0[lab, i])[None],
                                     np.array([idle_c + self._hit_cost(lab, knots[i]) + idle[lab, i]]),
                                     np.array([lab]), np.array([idle_n]), np.array([True]), np.zeros(1)))
                for h in range(len(self.pids)):
                    if ok[h, i] and self._at_baseline(h, knots[i]):
                        inbox[i].append((np.array([[*mu[h, i, :2], 3.3, 0, 0, 0]]), np.diag(np.array(_RELEASE_SD) ** 2)[None],
                                         np.array([idle_c + cfg.cost_release]), np.array([self.DROP + h]),
                                         np.array([idle_n]), np.array([True]), np.zeros(1)))
                if knots[i] >= s:
                    inbox[i].append((np.array([[10.0, 22.0, 4.5, 0, 0, 0]]), start_C,
                                     np.array([idle_c + cfg.cost_hit + (0.0 if begins[i] else cfg.cost_unknown_start + 6.0)]),
                                     np.array([self.START]), np.array([idle_n]), np.array([True]), np.zeros(1)))
            if not inbox[i]:
                continue
            m, C, c, lab, par, new, fee = (np.concatenate([a[q] for a in inbox[i]]) for q in range(7))
            inbox[i] = []
            limit = min(c.min(), best_pre[i] + 12) + cfg.prune
            # 死球之後，球常常被網子或人擋住，要等它再次出現才分得出最後一拍是誰打的、彈了幾下：這兩樣不同的分開排名，不要太早丟掉
            last = np.where(self.lab_hit[lab], lab % nh, np.where(new, nh, np.r_[who, nh][par]))
            last = np.where(self.lab_dead[lab] & (last < 3 * (nh + 1)), last + nh + 1, last)
            kin = np.where(self.lab_dead[lab], last, 0) + lab * 4 * (nh + 1)
            order = np.lexsort((c, kin))
            rank = np.arange(len(order)) - np.searchsorted(kin[order], kin[order])  # 同標籤內的名次
            keep = order[(rank < cfg.beam) & (c[order] < limit)]
            if len(keep) == 0:
                continue
            m, C, c, lab = m[keep], C[keep], c[keep], lab[keep]
            ids = np.arange(n_store, n_store + len(keep))
            n_store += len(keep)
            who = np.concatenate([who, last[keep]])
            for k, v in zip(store, (c, lab, par[keep], np.full(len(keep), i), new[keep], fee[keep])):
                store[k].append(v)
            # ---- 回合到此結束
            stop = c + self.end_cost[lab] - skip[i] + np.where(lab < self.CATCH, just[i], 0.0)
            go = lab < self.CATCH
            if go.any():
                n = int(np.argmin(np.where(go, stop, np.inf)))
                ends_c[i], ends_n[i] = stop[n], ids[n]
                finals += [(float(stop[n]) + skip[-1], int(ids[n]), None) for n in _firsts(np.where(go, stop, np.inf), last[keep])]
            if not go.all():  # 拍球後接住：隨時可以再發球
                n = int(np.argmin(np.where(go, np.inf, stop)))
                if stop[n] < base_c:
                    base_c, base_n = float(stop[n]), int(ids[n])
            if not go.any():
                continue
            m, C, c, lab, ids = m[go], C[go], c[go], lab[go], ids[go]
            # ---- 飛往之後的每個候選時刻
            Tall = (knots - knots[i]) / fps
            sel = (Tall >= cfg.min_flight_s) & (Tall <= cfg.max_flight_s)
            sel[-1] = cfg.min_flight_s <= Tall[-1] <= cfg.max_flight_s + 0.6
            ks = np.where(sel)[0]
            if len(ks) == 0:
                continue
            # 片段本身就擬合不好（中間其實有事件）→ 不用再和各種前置狀態合併。觀測越多只會越難擬合，
            # 所以從短的開始分批算，整批都不行就不用再往後看
            bound = np.minimum(best_pre[ks], min(base_c, ends_c[:i + 1].min()) + skip[ks] + 20.0) + cfg.prune
            parts, lo, K0 = [], 0, self._origin(knots[i], m, c)
            for limit_s in (0.5, 1.0, 1.7, np.inf):
                hi = int(np.searchsorted(Tall[ks], limit_s, side="right"))
                if hi == lo:
                    continue
                parts.append(self._segments(i, ks[lo:hi], knots, ks[lo:hi] == nk - 1, K0))
                tail = slice(max(lo, hi - 4), hi)
                lo = hi
                if (c.min() + parts[-1][3][-4:] > bound[tail]).all():
                    break
            x, S, g, sc, kap, T, right = (np.concatenate(a) for a in zip(*parts))
            ks, bound = ks[:lo], bound[:lo]
            q = np.where((c.min() + sc < bound) | (ks == nk - 1))[0]
            if len(q) == 0:
                continue
            ks, x, S, g, sc, kap, T, right = ks[q], x[q], S[q], g[q], sc[q], kap[q], T[q], right[q]
            m8 = np.concatenate([m, np.zeros((len(m), 2))], 1)
            J8 = np.zeros((len(m), 8, 8))
            J8[:, :6, :6], J8[:, 6, 6], J8[:, 7, 7] = np.linalg.inv(C), 1.0 / cfg.spin_sd[0] ** 2, 1.0 / cfg.spin_sd[1] ** 2
            d = x[None] - m8[:, None]
            Jd = d @ np.swapaxes(J8, 1, 2)
            Jt = J8[:, None] + S[None]
            y = -_solve(Jt, Jd + g[None])
            xm = x[None] + y
            cost = c[:, None] + sc[None] + 0.5 * (d * Jd).sum(-1) + 0.5 * ((Jd + g[None]) * y).sum(-1)
            common, crossing = self._flight_penalty(xm, kap, T, lab)
            cost = np.maximum(cost, c[:, None]) + common
            if ks[-1] == nk - 1:  # 一路飛到影片（或片段）結尾
                tot = cost[:, -1] + crossing[:, -1]
                n = int(np.argmin(tot))
                if tot[n] < best_end[0]:
                    best_end = (float(tot[n]), int(ids[n]))
                finals += [(float(tot[n]), int(ids[n]), (e, float(tot[n]))) for n in _firsts(tot, who[ids])]
                xm, Jt, cost, crossing = xm[:, :-1], Jt[:, :-1], cost[:, :-1], crossing[:, :-1]
                kap, T, ks, right = kap[:-1], T[:-1], ks[:-1], right[:-1]
                if len(ks) == 0:
                    continue
            best_pre[ks] = np.minimum(best_pre[ks], cost.min(0))
            self._advance(xm, Jt, cost, crossing, kap, T, right, ks, lab, ids, best_pre, inbox, priors)
        store = {k: np.concatenate(v) for k, v in store.items()}
        self._nodes = {**store, "knots": knots}
        self._finals = finals + [(base_c + skip[-1], base_n, None)]
        n = int(np.argmin(ends_c))
        idle_c, idle_n = (float(ends_c[n]), int(ends_n[n])) if ends_c[n] < base_c else (base_c, base_n)
        idle_c += skip[-1]
        open_end = best_end[0] < idle_c
        node, cost = (best_end[1], best_end[0]) if open_end else (idle_n, idle_c)
        return [(path, end) for path, end, _ in self._trace(node, (e, cost) if open_end else None)], cost

    def _flight_penalty(self, x, kap, T, lab):
        """由平均軌跡檢查。回傳 (一般, 過網) 兩種代價；後者不適用於打在網子上的球。"""
        hit, side = self.lab_hit[lab] | self.lab_cord[lab], self.lab_side[lab]
        vy = x[..., 4] * np.where(side == 0, -1.0, 1.0)[:, None]
        common = np.where(hit[:, None] & (vy < 3.0), np.minimum(14.0, 0.5 * (3.0 - vy) ** 2 / 9 + 2.0), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = (NET_Y - x[..., 1]) / x[..., 4]
            arg = 1 - kap[None] * b
            tc = np.where(arg > 1e-6, -np.log(np.maximum(arg, 1e-6)) / kap[None], np.inf)
        cross = (b > 0) & (tc < T[None]) & ~self.lab_net[lab][:, None]
        tc, b = np.where(cross, tc, 0.0), np.where(cross, b, 0.0)
        _, h, _ = drag_basis(tc, kap[None])
        z = x[..., 2] + b * x[..., 5] - G_FTPS2 * h * (1 - x[..., 6])
        lack = net_height(x[..., 0] + b * x[..., 3]) + 0.1 - z
        crossing = np.where(cross & (lack > 0), np.minimum(12.0, 0.5 * (lack / 0.3) ** 2), 0.0)
        crossing = crossing + np.where(cross & self.lab_bounce[lab][:, None], 10.0, 0.0)  # 彈起後不會自己過網
        return common, crossing

    def _advance(self, xm, Jt, cost, crossing, kap, T, right, ks, lab, ids, best_pre, inbox, priors):
        """在每個候選時刻放上落地 / 擊球 / 觸網。"""
        cfg = self.cfg
        n_i, k_i = np.where(cost < best_pre[ks][None] + cfg.prune)
        if len(n_i) == 0:
            return
        m, C = _propagate(xm[n_i, k_i], np.linalg.inv(Jt[n_i, k_i]), kap[k_i], T[k_i], right[k_i])
        good = np.all((m[:, :3] > _BOX[0]) & (m[:, :3] < _BOX[1]), axis=1)
        if not good.any():
            return
        n_i, k_i, m, C = n_i[good], k_i[good], m[good], C[good]
        c0, cx, kk, par = cost[n_i, k_i], cost[n_i, k_i] + crossing[n_i, k_i], ks[k_i], ids[n_i]
        src, side = lab[n_i], self.lab_side[lab[n_i]]
        after_hit, after_bounce, kind = self.lab_hit[src] | self.lab_cord[src], self.lab_bounce[src], self.lab_type[src]
        # 真實事件時刻落在兩幀之間：時刻誤差 δ 會讓「來球」與「去球」在整數幀上差 δ·(v_in − v_out)
        st = 0.29 / self.fps
        vin = np.clip(m[:, 3:], -120, 120)

        def loosen(q, d, spread=(0.0, 0.0, 0.0)):
            out = C[q].copy()
            out[:, :3, :3] += st**2 * (d[:, :, None] * d[:, None, :] + np.diag(np.square(spread))) + 0.06**2 * np.eye(3)
            return out

        every = np.arange(len(m))
        # ---- 落地
        gain = _rebound(vin)
        mb, Cb, cb = _bounce(m, loosen(every, vin * (1 - gain)), cx, 0.06**2 + (st * E_Z * vin[:, 2]) ** 2, gain)
        landed = np.where(mb[:, 1] > NET_Y, 0, 1)
        own = after_hit & (landed == side)
        dead = own | after_bounce | self.lab_dead[src]
        pre = self.lab_pre[src]
        new = np.where(pre, self.PRE + landed, np.where(dead, self.DEAD, 3 * self.H + 2 * kind + landed))
        q = np.where(~pre | (landed == side))[0]
        fee = np.where(self.lab_dead[src], cfg.cost_dead, cfg.cost_bounce) + np.where(own, cfg.cost_own_side, 0.0) + np.where(self.lab_net[src] & (landed != side), 15.0, 0.0)  # 掛網的球不會落在對面
        self._push(inbox, kk[q], mb[q], Cb[q], cb[q], new[q], par[q], fee[q])
        # ---- 擊球
        fwd = np.where(vin[:, 1] > 0, -1.0, 1.0)
        d = vin - np.column_stack([np.zeros_like(fwd), 32.0 * fwd, np.full_like(fwd, 8.0)])
        Ch = loosen(every, d, (16.0, 26.0, 13.0))
        mu, var, ok, idle, deep = priors
        early = np.where(after_hit & (kind < 2), cfg.cost_early_volley, 0.0) + np.where(self.lab_hit[src] & (T[k_i] < cfg.quickest), cfg.cost_quick, 0.0)
        shot = np.where(src == self.START, 2, np.minimum(kind + 1, 2)) * self.H
        for h in range(self.H):
            sc = self.lab_side[h]
            q = np.where(((after_hit & (side != sc)) | (after_bounce & (side == sc)) | (src == self.START)
                          | np.where(src >= self.DROP, src == self.DROP + h, pre & (side == sc) & (h < len(self.pids)))) & ok[h, kk])[0]
            if len(q):
                mh, Cq, ch = _meet(m[q], Ch[q], cx[q], mu[h, kk[q]], var[h, kk[q]])
                over = np.maximum((NET_Y - 1.0 - mh[:, 1]) * (1.0 if sc == 0 else -1.0) - (0.0 if sc == 0 else 2.0), 0.0)  # 手伸過網子
                deep_in = np.minimum(mh[:, 2] - _LOW, 0.0) / 0.25  # 打到地面以下
                self._push(inbox, kk[q], mh, Cq, ch + np.minimum(30.0, 0.8 * over**2 + 0.5 * deep_in**2), shot[q] + h, par[q],
                           self._hit_cost(h) + early[q] + idle[h, kk[q]] + np.where(after_hit[q], deep[h, kk[q]], 0.0))
            q = np.where(self.lab_dead[src] & (h < len(self.pids)) & ok[h, kk])[0]
            if len(q):  # 死球後隨手一拍
                free = np.broadcast_to(_TAP_V, (len(q), 3))
                mh, Cq, ch = _meet(m[q], Ch[q], cx[q], np.column_stack([mu[h, kk[q], :3], free]),
                                   np.column_stack([var[h, kk[q], :3], np.broadcast_to(_TAP_SD**2, (len(q), 3))]))
                gone = np.where(self.lab_net[src[q]] & (side[q] != sc), 15.0, 0.0)  # 掛網的球不會跑到對面去給人拍
                self._push(inbox, kk[q], mh, Cq, ch, np.full(len(q), self.TAP + h), par[q], cfg.cost_tap + gone + self.heard[self._knots[kk[q]]])
            q = np.where((src == self.PRE + sc) & (h < len(self.pids)) & ok[h, kk])[0]
            if len(q):  # 拍球後接住
                mh, Cq, ch = _meet(m[q], Ch[q], cx[q], mu[h, kk[q]], var[h, kk[q]])
                self._push(inbox, kk[q], mh, Cq, ch, np.full(len(q), self.CATCH + h), par[q], cfg.cost_catch)
        # ---- 觸網
        near_net = np.abs(m[:, 1] - NET_Y) < 3 + 2.5 * np.sqrt(np.maximum(C[:, 1, 1], 0))
        sz = np.sqrt(np.maximum(C[:, 2, 2], 0))
        q = np.where((self.lab_hit[src] | (src == self.START)) & near_net & (m[:, 2] < 5 + 2 * sz))[0]
        if len(q):
            vn = np.tile(np.array([12.0, 1.0, 1.1, 5.0, 5.0, 5.0]) ** 2, (len(q), 1))
            vn[:, 1] = 0.2**2 + (st * vin[q, 1]) ** 2
            mn, Cn, cn = _meet(m[q], loosen(q, vin[q]), c0[q], np.tile([10.0, NET_Y, 1.6, 0.0, 0.0, -1.0], (len(q), 1)), vn)
            over = np.maximum(0.0, mn[:, 2] - net_height(mn[:, 0]) - 2 * _CORD_Z) / (0.15 + 0.5 * np.sqrt(np.maximum(Cn[:, 2, 2], 0)))  # 比網子還高就碰不到
            self._push(inbox, kk[q], mn, Cn, cn + 0.5 * over**2, self.NET + np.where(vin[q, 1] < 0, 0, 1), par[q], cfg.cost_net)
        # ---- 擦到網帶、繼續飛過去
        q = np.where(self.lab_hit[src] & near_net & (np.abs(m[:, 2] - 3.0) < 1.0 + 2 * sz) & (vin[:, 1] * fwd < -4.0))[0]
        if len(q):
            mu_c = np.column_stack([np.full(len(q), 10.0), np.full(len(q), NET_Y), net_height(m[q, 0]) + _CORD_Z, vin[q] * _CORD_KEEP + _CORD_ADD])
            vc = np.tile(np.array([12.0, 1.0, 0.15, *_CORD_SD]) ** 2, (len(q), 1))
            vc[:, 1] = 0.15**2 + (st * vin[q, 1]) ** 2
            mn, Cn, cn = _meet(m[q], loosen(q, 0.4 * vin[q]), c0[q], mu_c, vc)
            self._push(inbox, kk[q], mn, Cn, cn, self.CORD + 2 * kind[q] + side[q], par[q], cfg.cost_cord)

    @staticmethod
    def _push(inbox, k, m, C, c, lab, par, fee):
        """c：到這裡為止的代價；fee：放上這個事件本身要付的。"""
        if len(k) == 0:
            return
        fee = np.broadcast_to(fee, len(k))
        order = np.argsort(k, kind="stable")
        cut = np.where(np.diff(k[order]))[0] + 1
        for q in np.split(order, cut):
            inbox[k[q[0]]].append((m[q], C[q], c[q] + fee[q], lab[q], par[q], np.zeros(len(q), bool), fee[q]))


# ---------------------------------------------------------------- 精修
_EPS = np.array([1e-3, 1e-3, 1e-3, 1e-4, 1e-4, 1e-4])  # 數值微分步長 (x, y, z, t, 升力, 側力)
_NV = len(_EPS)


def _solve_chain(H, g):
    """= np.linalg.solve(H, g)。每個事件只和前後兩個事件有關，所以 H 只有對角線附近有值：兩個事件一塊，逐塊消去就好，不必當成滿的矩陣解。"""
    m, n = 2 * _NV, len(g)
    if n <= 2 * m:
        return np.linalg.solve(H, g)
    at = [slice(q, min(q + m, n)) for q in range(0, n, m)]
    D, y, out = H[at[0], at[0]], g[at[0]], np.empty(n)
    keep = []  # 每一塊消去之後：D⁻¹ × 右邊那一塊、D⁻¹ y
    for a, b in zip(at, at[1:]):
        q = np.linalg.solve(D, np.column_stack([H[a, b], y]))
        keep.append((q[:, :-1], q[:, -1]))
        D, y = H[b, b] - H[b, a] @ q[:, :-1], g[b] - H[b, a] @ q[:, -1]
    x = out[at[-1]] = np.linalg.solve(D, y)
    for a, (U, z) in zip(at[-2::-1], keep[::-1]):
        x = out[a] = z - U @ x
    return out


class _Refiner:
    """以事件點 (x, y, z, t, 升力, 側力) 為參數的非線性最小平方；後兩個屬於「從這一點出發的那一段」。

    每段的初速度由兩端點決定，因此球的位置天生連續，不會憑空跳動。
    """

    def __init__(self, dec: RallyDecoder, path, end):
        """path: [(frame, label)]；end: 最後一段飛到第幾幀（None = 結束在最後一個事件）。"""
        self.d, self.fps = dec, dec.fps
        self.ev = []  # (frame, kind, label)
        for f, lab in path:
            kind = "hit" if dec.lab_hit[lab] else "start" if lab == dec.START else "net" if dec.lab_net[lab] else \
                "cord" if dec.lab_cord[lab] else "tap" if dec.TAP <= lab < dec.START else \
                "catch" if lab >= dec.CATCH else "release" if lab >= dec.DROP else "bounce"
            self.ev.append((f, kind, lab))
        if end is not None:
            self.ev.append((end, "end", -1))
        self.n = len(self.ev)
        f, kind, lab = self.ev[0]
        self.served = kind == "hit" and (lab % dec.H >= len(dec.pids) or dec._at_baseline(lab % dec.H, f))
        fr = np.array([a[0] for a in self.ev])
        self.obs = dec._vis[(dec._vis >= fr[0]) & (dec._vis <= fr[-1])]
        self.uv, self.tobs, self.sig, self.P = dec.traj[self.obs], dec.when[self.obs] / self.fps, dec.sig[self.obs], dec.Pf[self.obs]
        self.t0 = fr / self.fps
        r = np.searchsorted(dec._vis, fr)  # 事件的時刻有多不確定（幀）：看不到球的空檔裡，可能是其中任何一刻
        gap = np.where(r > 0, dec._vis[np.minimum(r, len(dec._vis) - 1)] - dec._vis[np.maximum(r - 1, 0)], 2 * (dec._vis[0] - fr))
        self.tsd = np.hypot(1.2, 0.29 * np.where(np.isin(fr, dec._vis), 0, gap))
        self.X = np.zeros((self.n, _NV))
        for i, (f, kind, lab) in enumerate(self.ev):
            nv = dec._nv[f]
            K = np.clip(dec.ref[nv], [-10, -14, 0], [30, 58, 20])
            if kind == "bounce":
                K = self._on_plane(nv, 2, 0.0, K)
            elif kind in ("net", "cord"):
                K = self._on_plane(nv, 1, NET_Y, K)
            elif kind in ("hit", "release", "catch", "tap"):
                mu = dec._hit_prior(self._who(lab), f, i == 0)[0][:3]
                K = np.array([*(0.5 * mu[:2] + 0.5 * np.clip(K[:2], mu[:2] - 3, mu[:2] + 3)), 3.0])
            self.X[i, :4] = [*K, self.t0[i]]
        self.kap = np.full(self.n - 1, 0.35)
        self.dx = np.zeros((self.n - 1, len(_U), 3))  # 二次阻力的位置 / 速度修正
        self.dv = np.zeros((self.n - 1, len(_U), 3))

    def _who(self, lab):
        d = self.d
        return (lab - d.DROP) % d.H if lab >= d.DROP else lab - d.TAP if lab >= d.TAP else lab % d.H

    def _on_plane(self, f, axis, value, fallback):
        P, keep, flat = self.d.Pf[f], [a for a in range(3) if a != axis], np.where(np.arange(3) == axis, value, fallback)
        if abs(self.d.C[f, axis] - value) < 0.5:  # 相機幾乎就在這個平面上（場邊那台常架在球網的延長線）：平面看起來只是一條線，沒有交點
            return flat
        q = np.linalg.solve(np.column_stack([P[:, keep], value * P[:, axis] + P[:, 3]]), np.array([*self.d.traj[f], 1.0]))
        out = np.empty(3)
        out[keep], out[axis] = q[:2] / q[2], value
        return out if np.all(np.abs(out - [10, 22, 3]) < [30, 45, 20]) else flat

    # 以下的 A、B、C 都是 (..., 6) 的事件點，可以一次算很多組（數值微分用）
    def _acc(self, A, B):
        return flight_acc(A[..., 4], A[..., 5], B[..., :3] - A[..., :3])

    def _v0(self, A, B, i):
        """線性阻力模型下、通過兩端點的初速度。"""
        b, h, _ = drag_basis(np.maximum(B[..., 3] - A[..., 3], 1e-3), self.kap[i])
        return (B[..., :3] - A[..., :3] - h[..., None] * self._acc(A, B)) / b[..., None]

    def v_out(self, A, B, i):
        return self._v0(A, B, i) + self.dv[i, 0]

    def v_in(self, A, B, i):
        b, _, ex = drag_basis(np.maximum(B[..., 3] - A[..., 3], 1e-3), self.kap[i])
        return self._v0(A, B, i) * ex[..., None] + b[..., None] * self._acc(A, B) + self.dv[i, -1]

    def _pos(self, A, B, i, t):
        """A、B：(..., 6)；t：(..., W) → (..., W, 3)。"""
        dt = t - A[..., 3:4]
        b, h, _ = drag_basis(dt, self.kap[i])
        q = np.clip(dt / np.maximum(B[..., 3:4] - A[..., 3:4], 1e-3), 0.0, 1.0) * (len(_U) - 1)
        k = np.minimum(q.astype(int), len(_U) - 2)
        f = (q - k)[..., None]
        fix = self.dx[i, k] * (1 - f) + self.dx[i, k + 1] * f
        return A[..., None, :3] + b[..., None] * self._v0(A, B, i)[..., None, :] + h[..., None] * self._acc(A, B)[..., None, :] + fix

    def _reproj(self, A, B, i, idx):
        """重投影殘差 (..., 2W)。"""
        X = self._pos(A, B, i, self.tobs[idx])
        P = self.P[idx]
        h = (P[:, :, :3] @ X[..., None])[..., 0] + P[:, :, 3]
        r = (h[..., :2] / np.maximum(h[..., 2:3], 1.0) - self.uv[idx]) / self.sig[idx, None]
        return r.reshape(r.shape[:-2] + (-1,))

    def _net(self, A, B, i):
        """過網瞬間的 (z, x)。"""
        v0, acc, up = self._v0(A, B, i), self._acc(A, B), (B[..., 1] > A[..., 1])[..., None]
        T = np.maximum(B[..., 3] - A[..., 3], 1e-3)[..., None]

        def at(dt, c):  # 只算第 c 個座標
            b, h, _ = drag_basis(dt, self.kap[i])
            q = np.clip(dt / T, 0.0, 1.0) * (len(_U) - 1)
            k = np.minimum(q.astype(int), len(_U) - 2)
            d = self.dx[i, :, c]
            return A[..., c, None] + b * v0[..., c, None] + h * acc[..., c, None] + d[k] + (d[k + 1] - d[k]) * (q - k)

        lo, step = np.zeros_like(T), T / 8
        for _ in range(3):  # 每輪取樣 9 點，找出穿越網子平面的那一格
            t = lo + step * np.arange(9)
            y = at(t, 1)
            j = np.clip(((y < NET_Y) == up).sum(-1) - 1, 0, 7)[..., None]
            lo, step = np.take_along_axis(t, j, -1), step / 8
        a, b = np.take_along_axis(y, j, -1), np.take_along_axis(y, j + 1, -1)
        t = lo + 8 * step * np.clip((NET_Y - a) / (b - a + 1e-12), 0, 1)
        return at(t, 2)[..., 0], at(t, 0)[..., 0]

    def _knot_res(self, i, A, B, C):
        """事件點 i 的先驗殘差 (..., R)（A、C 是前後事件點，可能為 None）。"""
        _, kind, lab = self.ev[i]
        r = [((B[..., 3] - self.t0[i]) * self.fps / self.tsd[i])[..., None], B[..., 4:6] / self.d.cfg.spin_sd]
        if kind == "bounce":
            r.append(B[..., 2:3] / 0.05)
            if A is not None and C is not None:
                vi = self.v_in(A, B, i - 1)
                v0 = vi.reshape(-1, 3)[0]  # 權重與速度比取自目前的估計，不隨微擾改變
                h = max(np.hypot(v0[0], v0[1]), 1e-6)
                u, d = v0[:2] / h, self.v_out(B, C, i) - _rebound(v0) * vi
                r.append(np.stack([(d[..., 0] * u[0] + d[..., 1] * u[1]) / np.hypot(_KEEP_SD * h, _SIDE_SD),
                                   (d[..., 1] * u[0] - d[..., 0] * u[1]) / _SIDE_SD, d[..., 2] / _UP_SD], -1))
        elif kind == "hit":
            mu, w = self.d._hit_prior(lab % self.d.H, self.ev[i][0], i == 0)
            w = np.sqrt(w)
            r.append((B[..., :3] - mu[:3]) * w[:3])
            over = NET_Y - 1.0 - B[..., 1:2] if self.d.lab_side[lab] == 0 else B[..., 1:2] - NET_Y - 1.0
            r.append(1.25 * np.maximum(over, 0.0))
            r.append(np.minimum(B[..., 2:3] - _LOW, 0.0) / 0.15)
            if i == 0 and self.served:  # 發球者站在底線後面
                r.append(np.maximum(COURT_LENGTH - 0.5 - B[..., 1:2] if self.d.lab_side[lab] == 0 else B[..., 1:2] - 0.5, 0.0) / 0.7)
            if C is not None:
                r.append((self.v_out(B, C, i) - mu[3:]) * w[3:])
        elif kind in ("catch", "tap"):
            mu, w = self.d._hit_prior(self._who(lab), self.ev[i][0])
            r.append((B[..., :3] - mu[:3]) * np.sqrt(w[:3]))
            if kind == "tap" and C is not None:
                r.append((self.v_out(B, C, i) - _TAP_V) / _TAP_SD)
        elif kind == "release":
            mu = self.d._hit_prior(self._who(lab), self.ev[i][0])[0]
            r.append((B[..., :3] - [mu[0], mu[1], 3.3]) / _RELEASE_SD[:3])
            if C is not None:
                r.append(self.v_out(B, C, i) / _RELEASE_SD[3:])
        elif kind == "net":
            r.append((B[..., :3] - [10, NET_Y, 1.6]) / [12, 0.2, 1.1])
            r.append(np.maximum(0.0, B[..., 2:3] - net_height(B[..., :1]) - _CORD_Z) / 0.15)  # 比網子還高就碰不到
            if C is not None:
                r.append((self.v_out(B, C, i) - [0, 0, -1]) / 5.0)
                r.append(np.maximum(0.0, (C[..., 1:2] - NET_Y) * (-1.0 if self.d.lab_side[lab] == 0 else 1.0) - 0.3) / 0.3)
        elif kind == "cord":
            r.append((B[..., :2] - [10, NET_Y]) / [12, 0.15])
            r.append((B[..., 2:3] - net_height(B[..., :1]) - _CORD_Z) / 0.15)
            if A is not None and C is not None:
                r.append((self.v_out(B, C, i) - _CORD_KEEP * self.v_in(A, B, i - 1) - _CORD_ADD) / _CORD_SD)
        else:
            r.append((B[..., :3] - [10, 22, 4.5]) / [12.0, 20.0, 4.5])
            r.append(np.minimum(0.0, B[..., 2:3]) / 0.2)
        if C is not None and kind in ("hit", "start") and self.ev[i + 1][1] not in ("net", "cord"):  # 過網必須在網子上方
            lack = np.zeros(B.shape[:-1])
            over = (B[..., 1] - NET_Y) * (C[..., 1] - NET_Y) < 0
            if over.any():
                z, x = self._net(B, C, i)
                lack = np.where(over, np.maximum(0.0, net_height(x) + 0.12 - z), 0.0)
            r.append(lack[..., None] / 0.15)
        return np.concatenate(r, axis=-1)

    @staticmethod
    def _nudge(pts):
        """每個參數各動一點點：[(6,)…] → [(1 + 6·點數, 6)…]，第 0 組是原本的值。"""
        n = _NV * len(pts)
        out = [np.tile(p, (n + 1, 1)) for p in pts]
        for m, q in enumerate(out):
            q[np.arange(_NV) + 1 + _NV * m, np.arange(_NV)] += _EPS
        return out, np.tile(_EPS, len(pts))[:, None]

    def _system(self, X, build=True):
        """回傳 (代價, JᵀJ, Jᵀr)。"""
        nv, C2 = _NV * self.n, self.d.cfg.robust_c ** 2
        H, g = np.zeros((nv, nv)), np.zeros(nv)
        cost = self.d.cfg.skip_obs * float((self._seg < 0).sum())
        for i in range(self.n - 1):
            idx = np.where(self._seg == i)[0]
            if len(idx) == 0:
                continue
            if build:
                (A, B), eps = self._nudge(X[i:i + 2])
                R = self._reproj(A, B, i, idx)
                r, Jm = R[0], ((R[1:] - R[0]) / eps).T
            else:
                r = self._reproj(X[i], X[i + 1], i, idx)
            r2 = (r.reshape(-1, 2) ** 2).sum(1)
            cost += 0.5 * C2 * float(np.log1p(r2 / C2).sum())
            if build:
                w = np.repeat(1.0 / (1.0 + r2 / C2), 2)
                sl = slice(_NV * i, _NV * (i + 2))
                H[sl, sl] += Jm.T @ (w[:, None] * Jm)
                g[sl] += Jm.T @ (w * r)
        for i in range(self.n):
            a, b = max(0, i - 1), min(self.n, i + 2)
            if build:
                pts, eps = self._nudge(X[a:b])
            else:
                pts = list(X[a:b])
            R = self._knot_res(i, pts[0] if i > 0 else None, pts[i - a], pts[-1] if i < self.n - 1 else None)
            r = R[0] if build else R
            cost += 0.5 * float(r @ r)
            if build:
                Jm = ((R[1:] - R[0]) / eps).T
                sl = slice(_NV * a, _NV * b)
                H[sl, sl] += Jm.T @ Jm
                g[sl] += Jm.T @ r
        for i, (_, kind, _) in enumerate(self.ev):  # 片段起訖不是真正的事件，時刻固定
            if kind in ("start", "end"):
                H[_NV * i + 3, _NV * i + 3] += 1e8
        return cost, H, g

    def _linearize(self):
        k = self.d.cfg.drag_k
        pairs = [(self.X[i], self.X[i + 1]) for i in range(self.n - 1)]
        sp = [0.5 * (np.linalg.norm(self.v_out(A, B, i)) + np.linalg.norm(self.v_in(A, B, i))) for i, (A, B) in enumerate(pairs)]
        self.kap = k * np.clip(sp, 6.0, 110.0)
        v0 = np.clip([self._v0(A, B, i) for i, (A, B) in enumerate(pairs)], -140, 140)
        T = np.maximum(np.diff(self.X[:, 3]), 1e-3)
        self.dx, self.dv = drag_defect(v0, np.array([self._acc(A, B) for A, B in pairs]), self.kap, T, k)
        seg = np.searchsorted(self.X[:, 3], self.tobs, side="right") - 1
        # 第一拍擊出之前，球還在發球者手上，不屬於這段飛行
        self._seg = np.clip(seg, -1 if self.ev[0][1] == "hit" else 0, self.n - 2)

    def run(self, iters: int = 16) -> Decoded:
        lam = 1e-2
        for it in range(iters):
            self._linearize()
            cost, H, g = self._system(self.X)
            for _ in range(5):
                step = -_solve_chain(H + lam * np.diag(np.diag(H) + 1e-6), g).reshape(self.n, _NV)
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
            r = self._reproj(A, B, i, idx).reshape(-1, 2) if len(idx) else np.zeros((0, 2))
            res_all.append(r)
            r = r * self.sig[idx, None]
            out.flights.append(Flight(A[3], B[3], A[:3].copy(), self._v0(A, B, i), self.kap[i], self._acc(A, B), self.dx[i], self.dv[i],
                                      float(np.sqrt((r**2).sum(1).mean())) if len(r) else 0.0, len(idx)))
        ra = np.concatenate(res_all)
        px = np.concatenate([r * self.sig[self._seg == i, None] for i, r in enumerate(res_all)])
        out.rmse_px = float(np.sqrt((px**2).sum(1).mean())) if len(px) else 0.0
        # 觀測與模型不符時（未建模的誤差）等比例放大不確定度
        cov = cov * max(1.0, float(np.minimum(ra**2, 9.0).sum()) / max(1, 2 * len(ra) - _NV * self.n))
        for i, (_, kind, lab) in enumerate(self.ev):
            ev = Event(kind, float(X[i, 3]), X[i, :3].copy())
            if kind == "hit":
                h = lab % dec.H
                ev.player = dec.pids[h] if h < len(dec.pids) else None
                ev.side = NEAR if dec.lab_side[lab] == 0 else FAR
                ev.role = ("serve", "return", None)[dec.lab_type[lab]]
            ev.pos_sd = np.sqrt(np.maximum(np.diag(cov)[_NV * i:_NV * i + 3], 0))
            if i > 0:
                ev.v_in = self.v_in(X[i - 1], X[i], i - 1)
            if i < self.n - 1:
                ev.v_out = self.v_out(X[i], X[i + 1], i)
                C = cov[_NV * i:_NV * (i + 2), _NV * i:_NV * (i + 2)]
                ev.speed_sd = self._sd(lambda a, b: np.linalg.norm(self.v_out(a, b, i), axis=-1), i, C)
                if self.ev[i + 1][1] == "cord":
                    ev.net_x, ev.net_z, ev.net_z_sd = float(X[i + 1, 0]), float(X[i + 1, 2]), 0.1
                elif kind not in ("cord", "tap") and (X[i, 1] - NET_Y) * (X[i + 1, 1] - NET_Y) < 0:
                    ev.net_z, ev.net_x = map(float, self._net(X[i], X[i + 1], i))
                    ev.net_z_sd = self._sd(lambda a, b: self._net(a, b, i)[0], i, C)
            if kind == "bounce":
                ev.pos[2] = 0.0
                ev.side, ev.dead, ev.role = side_of(ev.pos[1]), lab == dec.DEAD, "pre" if dec.lab_pre[lab] else None
            out.events.append(ev)
        return out

    def _sd(self, fn, i, C):
        (A, B), eps = self._nudge(self.X[i:i + 2])
        f = np.asarray(fn(A, B), float)
        gr = (f[1:] - f[0]) / eps[:, 0]
        return float(np.sqrt(max(gr @ C @ gr, 0.0)))
