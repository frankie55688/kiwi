"""合成匹克球比賽影片產生器（附標準答案），用於驗證整條分析管線。

模擬內容：
  球：二次空氣阻力、上/下旋升力、側旋偏移、每次不同的反彈、觸網、死球後的彈跳與滾動
  回合：持球或拍球準備 → 發球 → 接發 → 第三拍（放小球 / 抽球）→ 小球、快攻、高吊、殺球
  結束：致勝球、出底線、出邊線、掛網、廚房區截擊犯規；依雙打規則計分與換發球
  球員：4 人依照來球移動，擊球點在身體前方或側面
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np

from .court import (
    COURT_LENGTH,
    COURT_WIDTH,
    FAR,
    NEAR,
    NET_HEIGHT_POST,
    NET_Y,
    NVZ_DEPTH,
)
from .decoder import DRAG_K, net_height
from .physics import G_FTPS2

TEAM_OF = {1: NEAR, 2: NEAR, 3: FAR, 4: FAR}
TEAM_COLORS = {NEAR: (40, 40, 200), FAR: (140, 40, 120)}  # BGR：紅、紫
SKIN = (150, 175, 215)
BALL_COLOR = (20, 230, 250)  # 黃色


# ---------------------------------------------------------------- 相機
@dataclass
class SynthCamera:
    width: int = 1280
    height: int = 720
    focal: float = 1000.0
    position: tuple = (10.0, COURT_LENGTH + 22.0, 17.0)
    target: tuple = (10.0, 19.0, 0.0)

    def __post_init__(self):
        cam = np.array(self.position, float)
        fwd = np.array(self.target, float) - cam
        fwd /= np.linalg.norm(fwd)
        right = np.array([-fwd[1], fwd[0], 0.0])  # 水平：站在近端底線後面時是 +x，站在右邊線外時是朝遠端
        right /= np.linalg.norm(right)
        up = np.array([0, 0, 1.0]) - fwd[2] * fwd
        up -= right * (up @ right)
        up /= np.linalg.norm(up)
        R = np.stack([right, -up, fwd])
        t = -R @ cam
        K = np.array([[self.focal, 0, self.width / 2], [0, self.focal, self.height / 2], [0, 0, 1]])
        self.P = K @ np.column_stack([R, t])

    def project(self, pts):
        X = np.asarray(pts, float).reshape(-1, 3)
        Xh = np.hstack([X, np.ones((len(X), 1))]) @ self.P.T
        return Xh[:, :2] / Xh[:, 2:3]

    def depth(self, pts):
        X = np.asarray(pts, float).reshape(-1, 3)
        return (np.hstack([X, np.ones((len(X), 1))]) @ self.P.T)[:, 2]

    def corners(self):
        c = [[0, 0, 0], [COURT_WIDTH, 0, 0], [COURT_WIDTH, COURT_LENGTH, 0], [0, COURT_LENGTH, 0]]
        return self.project(c)


# ---------------------------------------------------------------- 球路
class Flight:
    """一段飛行：重力 + 平方空氣阻力 (-k|v|v) + 旋轉造成的垂直升力 (lift·g) 與側向力 (side·g)，數值積分。

    側向力、每顆球的阻力差異與反彈的隨機性都是分析端不知道的，評估才會包含真實世界一定有的模型誤差。
    """

    DT = 1 / 400

    def __init__(self, t0, t1, p0, v0, k: float = DRAG_K, lift: float = 0.0, side: float = 0.0, horizon: float = 3.0):
        self.t0, self.t1 = float(t0), float(t1)
        self.p0, self.v0 = np.asarray(p0, float).copy(), np.asarray(v0, float).copy()
        self.k, self.lift, self.side = float(k), float(lift), float(side)
        self._ts, self._ps, self._vs = _integrate(self.p0, self.v0, horizon, self.k, self.lift, self.side, self.DT)

    def _interp(self, arr, t):
        dt = np.clip(np.asarray(t, float) - self.t0, 0.0, self._ts[-1])
        return np.stack([np.interp(dt, self._ts, arr[:, i]) for i in range(3)], axis=-1)

    def pos(self, t):
        return self._interp(self._ps, t)

    def vel(self, t):
        return self._interp(self._vs, t)

    def time_to_ground(self) -> float:
        """從 t0 起多久落地（z 由正轉負的時刻）。"""
        return self.time_until(lambda p: p[:, 2])

    def time_until(self, f) -> float:
        """f(位置) 由正轉負的時刻（從 t0 起算）；沒有發生則回傳 inf。"""
        z = f(self._ps)
        j = np.where((z[1:] <= 0) & (z[:-1] > 0))[0]
        if len(j) == 0:
            return np.inf
        j = int(j[0])
        return float(self._ts[j] + (self._ts[j + 1] - self._ts[j]) * z[j] / max(z[j] - z[j + 1], 1e-9))


class Held:
    """發球前拿在手上的球（跟著手小幅晃動）。"""

    def __init__(self, t0, t1, p0, rng):
        self.t0, self.t1, self.p0 = float(t0), float(t1), np.asarray(p0, float)
        self.ph, self.w = rng.uniform(0, 6.28, 3), rng.uniform(1.5, 4.0, 3)

    def pos(self, t):
        dt = np.asarray(t, float) - self.t0
        fade = np.clip((self.t1 - np.asarray(t, float)) / 0.3, 0, 1)
        return self.p0 + np.stack([a * fade * np.sin(w * dt + ph) for a, w, ph in zip((0.12, 0.1, 0.18), self.w, self.ph)], -1)


class Roll:
    """死球後在地上滾動。"""

    def __init__(self, t0, t1, p0, v0, mu=1.1):
        self.t0, self.t1, self.mu = float(t0), float(t1), mu
        self.p0, self.v0 = np.array([p0[0], p0[1], 0.12]), np.array([v0[0], v0[1], 0.0])

    def pos(self, t):
        dt = np.asarray(t, float) - self.t0
        return self.p0 + ((1 - np.exp(-self.mu * dt)) / self.mu)[..., None] * self.v0


def _integrate(p0, v0, horizon, k, lift, side, dt):
    """中點法積分（純 Python 浮點數，比逐步 numpy 快得多）。"""
    x, y, z = map(float, p0)
    vx, vy, vz = map(float, v0)
    gz, gs = -G_FTPS2 * (1.0 - lift), G_FTPS2 * side
    n = int(np.ceil(horizon / dt)) + 1
    ps, vs = np.empty((n, 3)), np.empty((n, 3))
    for i in range(n):
        ps[i] = (x, y, z)
        vs[i] = (vx, vy, vz)
        h = max((vx * vx + vy * vy) ** 0.5, 1e-6)
        sx, sy = gs * vy / h, -gs * vx / h  # 側旋：垂直於水平行進方向
        sp = k * (h * h + vz * vz) ** 0.5
        mx = vx + 0.5 * dt * (sx - sp * vx)
        my = vy + 0.5 * dt * (sy - sp * vy)
        mz = vz + 0.5 * dt * (gz - sp * vz)
        sm = k * (mx * mx + my * my + mz * mz) ** 0.5
        x, y, z = x + dt * mx, y + dt * my, z + dt * mz
        vx, vy, vz = vx + dt * (sx - sm * mx), vy + dt * (sy - sm * my), vz + dt * (gz - sm * mz)
    return np.arange(n) * dt, ps, vs


def launch(p0, goal, T, k: float = DRAG_K, lift: float = 0.0, side: float = 0.0):
    """從 p0 出發、T 秒後到達 goal 的初速度（打靶法）。goal 可為 (x, y)（落地）或 (x, y, z)。"""
    p0 = np.asarray(p0, float)
    goal = np.array([goal[0], goal[1], goal[2] if len(goal) > 2 else 0.0])
    v = (goal - p0) / T + np.array([0, 0, 0.5 * G_FTPS2 * T])
    for _ in range(12):
        miss = goal - Flight(0.0, T, p0, v, k, lift, side, horizon=T).pos(T)
        v = v + 1.1 * miss / T
        if np.abs(miss).max() < 1e-3:
            break
    return v


def _launch_over_net(t, p0, target, T, k, lift, side, margin):
    """打到 target；若會掛網就把球打高一點（拉長飛行時間），直到過網餘裕 >= margin (ft)。"""
    for _ in range(40):
        fl = Flight(t, t + T, p0, launch(p0, target, T, k, lift, side), k, lift, side)
        ps = fl.pos(np.linspace(t, t + T, 200))
        j = int(np.argmin(np.abs(ps[:, 1] - NET_Y)))
        if (p0[1] - NET_Y) * (target[1] - NET_Y) >= 0 or ps[j, 2] >= NET_HEIGHT_POST + margin:
            break
        T *= 1.05
    return fl, T


def bounce_flight(f, t_bounce: float, rng=None) -> Flight:
    """落地反彈：薄殼球 + 庫侖摩擦。

    垂直恢復係數隨撞擊速度下降（官方規格 78 吋落下彈起 30–34 吋 → 20 ft/s 時約 0.64；真實轉播 15 ft/s 時約 0.72）。
    水平方向：抓地後的速度比是 0.6 + 0.4·(旋轉/速度)，但摩擦力最多只能改變 μ(1+e)|vz|，抓不住就一路滑。
    """
    p, v = f.pos(t_bounce), f.vel(t_bounce)
    p[2] = 0.0
    de, mu, top, cork = (0.0, 0.42, 0.0, 0.0) if rng is None else (rng.normal(0, 0.035), rng.uniform(0.32, 0.5), rng.normal(-0.1, 0.3), rng.normal(0, 0.12))
    e = float(np.clip(0.64 + 0.016 * (20.0 + v[2]) + de, 0.52, 0.84))
    h = max(float(np.hypot(v[0], v[1])), 1e-6)
    u, side = v[:2] / h, np.array([-v[1], v[0]]) / h
    grip, most = (1 + e) * -v[2] * mu, 0.6 + 0.4 * (top - 1.6 * f.lift)
    along = float(np.clip(most * h, h - grip, h + grip))
    across = float(np.clip(0.4 * cork * h, -0.4 * grip, 0.4 * grip))
    out = along * u + across * side
    return Flight(t_bounce, np.inf, p, np.array([out[0], out[1], -e * v[2]]), f.k)


# ---------------------------------------------------------------- 比賽模擬
@dataclass
class Timeline:
    flights: list = field(default_factory=list)
    visible: list = field(default_factory=list)  # (t0, t1)
    keys: dict = field(default_factory=lambda: {p: [] for p in (1, 2, 3, 4)})
    hits: list = field(default_factory=list)
    bounces: list = field(default_factory=list)
    dead_bounces: list = field(default_factory=list)  # 死球之後的彈跳：真的有發生，但不影響比賽
    nets: list = field(default_factory=list)
    taps: list = field(default_factory=list)  # 球已經出界，有人順手再碰一下
    rallies: list = field(default_factory=list)

    def key(self, pid, t, xy):
        ks = self.keys[pid]
        while ks and ks[-1][0] >= t - 1e-6:
            ks.pop()
        ks.append((t, float(xy[0]), float(xy[1])))

    def player_pos(self, pid, t):
        """兩個關鍵點之間平滑加減速。"""
        ks = self.keys[pid]
        ts = [k[0] for k in ks]
        j = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ks) - 1))
        a, b = ks[j], ks[min(j + 1, len(ks) - 1)]
        u = float(np.clip((t - a[0]) / max(b[0] - a[0], 1e-6), 0, 1))
        u = u * u * (3 - 2 * u)
        return np.array([a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u])

    def ball(self, t):
        if not any(a <= t < b for a, b in self.visible):
            return None
        for f in reversed(self.flights):
            if f.t0 <= t:
                return f.pos(t) if t < f.t1 else None
        return None


def _toward_net(side):
    return -1.0 if side == NEAR else 1.0


def _at(side, x, dn):
    """球場某一側、距網 dn ft 的位置。"""
    return np.array([x, NET_Y - _toward_net(side) * dn])


# 每種球：落點距網 (ft)、飛行時間 (s)、垂直升力、過網餘裕 (ft)
SHOTS = {
    "return": ((13, 20), (1.0, 1.5), (-0.1, 0.2), (0.5, 2.5)),
    "drop": ((2.5, 6.5), (1.0, 1.35), (-0.1, 0.1), (0.3, 1.2)),
    "drive": ((9, 19), (0.55, 0.8), (-0.3, -0.05), (0.15, 0.7)),
    "dink": ((2, 6), (0.75, 1.15), (-0.1, 0.15), (0.15, 0.7)),
    "speedup": ((10, 16), (0.36, 0.5), (-0.25, 0.0), (0.15, 0.5)),
    "lob": ((15, 20.5), (1.7, 2.3), (-0.1, 0.1), (3.0, 6.0)),
    "smash": ((9, 19), (0.32, 0.48), (-0.2, 0.0), (0.2, 1.5)),
}
ENDINGS = ["winner", "out", "kitchen_fault", "net", "winner", "out_wide", "net", "winner", "out"]


def simulate_match(n_rallies: int = 4, seed: int = 7, shots_range: tuple[int, int] = (5, 9), taps: float = 0.0, quick: float = 0.0) -> Timeline:
    """模擬一場雙打。發球權與站位依照正式規則（得分才換邊發球、輸球先換第二發球員再換隊）。"""
    rng = np.random.default_rng(seed)
    tl = Timeline()
    tl.k_ball = DRAG_K * rng.uniform(0.88, 1.12)  # 球、氣溫、風造成的阻力差異
    t = 0.5
    score = {NEAR: 0, FAR: 0}
    serving, server_no = (NEAR if rng.random() < 0.7 else FAR), 2
    right = {NEAR: 2, FAR: 3}  # 目前站在（自己的）右半場的球員
    server = right[serving]
    order = list(rng.permutation(len(ENDINGS)))
    if n_rallies >= 3:  # 前三回合一定有一次廚房犯規
        order.remove(ENDINGS.index("kitchen_fault"))
        order.insert(2, ENDINGS.index("kitchen_fault"))
    aside = np.random.default_rng(90_000 + seed) if taps else None  # 另外的亂數：加不加這一下，其他的都不變
    hurry = np.random.default_rng(70_000 + seed) if quick else None
    for r in range(n_rallies):
        sim = _Rally(tl, rng, serving, server, right, n_shots=int(rng.integers(*shots_range)),
                     ending=ENDINGS[order[r % len(order)]])
        sim.taps, sim.aside, sim.quick, sim.hurry = taps, aside, quick, hurry
        t = sim.play(t) + float(rng.uniform(1.6, 2.6))
        ra = tl.rallies[-1]
        ra["score"] = [score[serving], score[_opp(serving)], server_no]
        if ra["winner"] == serving:
            score[serving] += 1
            right[serving] = _partner(right[serving])
        elif server_no == 1:
            server_no, server = 2, _partner(server)
        else:
            serving, server_no = _opp(serving), 1
            server = right[serving]
    return tl


def _opp(side):
    return FAR if side == NEAR else NEAR


def _partner(p):
    return {1: 2, 2: 1, 3: 4, 4: 3}[p]


class _Rally:
    """一個回合：逐拍決定打什麼、打到哪、誰去接、何時接。"""

    def __init__(self, tl, rng, serving, server, right, n_shots, ending):
        self.tl, self.rng, self.serving, self.server, self.right = tl, rng, serving, server, right
        self.n = max(n_shots, 6) if ending == "kitchen_fault" else n_shots
        self.ending, self.k, self.taps, self.aside, self.quick, self.hurry = ending, tl.k_ball, 0.0, None, 0.0, None
        self.pos = {}
        for p, side in TEAM_OF.items():
            on_right = right[side] == p
            x = 15.0 if on_right == (side == NEAR) else 5.0
            back = side == serving
            self.pos[p] = _at(side, x, 22.0 + rng.uniform(0.4, 1.4) if back else 7.0 + rng.uniform(0.3, 1.2))
        # 接發者在對角線底線後方
        rx = COURT_WIDTH - self.pos[server][0]
        self.returner = min([p for p in TEAM_OF if TEAM_OF[p] != serving], key=lambda p: abs(self.pos[p][0] - rx))
        self.pos[self.returner] = _at(_opp(serving), rx, 22.0 + rng.uniform(1.0, 3.0))

    def u(self, a, b):
        return float(self.rng.uniform(a, b))

    # ---- 發球前：持球、拍球
    def _prepare(self, t):
        tl, side, foot = self.tl, self.serving, self.pos[self.server]
        for p in TEAM_OF:
            tl.key(p, t, self.pos[p])
        hand = np.array([foot[0] + self.u(0.5, 1.3) * (1 if self.rng.random() < 0.5 else -1),
                         foot[1] + 0.7 * _toward_net(side), self.u(2.6, 3.4)])
        self.visible_from = t if self.rng.random() < 0.6 else None  # 有時球被手或身體擋住，直到發球才看得到
        t1 = t + self.u(0.5, 1.6)
        tl.flights.append(Held(t, t1, hand, self.rng))
        t = t1
        for _ in range(int(self.rng.integers(0, 3))):  # 拍球
            fl = Flight(t, t + 9, hand, [0, 0, -self.u(4, 9)], self.k)
            tb = t + fl.time_to_ground()
            fl.t1 = tb
            up = Flight(tb, tb + 9, [*hand[:2], 0.0], [0, 0, np.sqrt(2 * G_FTPS2 * hand[2] * 1.12)], self.k)
            back = tb + up.time_until(lambda p, h=hand: np.where(np.cumsum(p[:, 2] >= h[2]) > 0, -1.0, 1.0))
            up.t1 = back
            hold = back + self.u(0.15, 0.5)
            tl.flights += [fl, up, Held(back, hold, hand, self.rng)]
            t = hold
        if self.rng.random() < 0.3:  # 落地發球 (drop serve)：放手讓球彈起再打
            fl = Flight(t, t + 9, hand, [0, 0, 0], self.k)
            tb = t + fl.time_to_ground()
            fl.t1 = tb
            up = bounce_flight(fl, tb, self.rng)
            up.t1 = tb + up.v0[2] / G_FTPS2 * self.u(0.8, 1.2)
            tl.flights += [fl, up]
            t = up.t1
            return t, up.pos(t)
        toss = Flight(t, t + 0.16, hand, [0, 3.0 * _toward_net(side), -4.0], self.k)
        tl.flights.append(toss)
        return t + 0.16, toss.pos(t + 0.16)

    # ---- 每一拍
    def _kind(self, i, contact, side):
        dn, z, r = abs(contact[1] - NET_Y), contact[2], self.rng.random()
        if i == 0:
            return "serve"
        if i == 1:
            return "return"
        if z > 5.8:
            return "smash"
        if dn > 13:
            return "drop" if r < 0.5 else "drive" if r < 0.92 else "lob"
        if z > 3.2:
            return "speedup" if r < 0.5 else "dink" if r < 0.9 else "lob"
        return "dink" if r < 0.7 else "speedup" if r < 0.9 else "lob"

    def _shoot(self, t, contact, kind, side, target=None):
        self.tl.hits[-1]["kind"] = kind
        opp, rng = _opp(side), self.rng
        spin = float(np.clip(rng.normal(0, 0.035), -0.09, 0.09))
        if kind == "serve":
            x0 = 0.0 if self.pos[self.server][0] > 10 else 10.0
            goal, T, lift, margin = _at(opp, x0 + self.u(1.2, 8.8), self.u(13, 20.5)), self.u(0.95, 1.25), self.u(-0.25, 0.05), self.u(0.5, 2.0)
        else:
            (d0, d1), (T0, T1), (l0, l1), (m0, m1) = SHOTS[kind]
            goal, T, lift, margin = _at(opp, self.u(2, 18), self.u(d0, d1)), self.u(T0, T1), self.u(l0, l1), self.u(m0, m1)
            dist = np.hypot(*(goal - contact[:2]))
            T = max(T, dist / 78.0)  # 平均不超過約 53 mph
        if target is not None:
            goal = np.asarray(target, float)
        return _launch_over_net(t, contact, goal, T, self.k, lift, spin, margin)

    def _reply(self, fl, T, kind, side, i):
        """對方怎麼接：回傳 (接球者, 接球時刻, 球的位置, 腳的位置, 反彈後的飛行 or None)，接不到則回傳 None。"""
        opp, rng = _opp(side), self.rng
        fault = self.ending == "kitchen_fault" and i == self.n - 2
        p_volley = 0.0 if i <= 1 else 1.0 if fault else {"lob": 0.5, "drop": 0.15, "dink": 0.2}.get(kind, 0.8)
        options = []
        if rng.random() < p_volley:
            ts = np.linspace(fl.t0 + 0.15 * T, fl.t0 + 0.97 * T, 80)
            ps = fl.pos(ts)
            dn = (ps[:, 1] - NET_Y) * -_toward_net(opp)
            lo, hi = (2.8, 6.2) if fault else (6.2, 21.0)
            ok = (dn > lo) & (dn < hi) & (ps[:, 2] > (6.0 if kind == "lob" else 1.2)) & (ps[:, 2] < 7.8)
            for j in rng.permutation(np.where(ok)[0])[:8]:
                options.append((float(ts[j]), None))
        if not options and not fault:
            fb = bounce_flight(fl, fl.t0 + T, rng)
            apex = fb.v0[2] / G_FTPS2
            half = self.hurry is not None and self.hurry.random() < self.quick  # 半截擊：剛彈起來就打
            for _ in range(6):
                options.append((fl.t0 + T + (self.hurry.uniform(0.02, 0.1) if half else max(0.1, apex * self.u(0.35, 1.45))), fb))
        best = None
        for tc, fb in options:
            c = (fb or fl).pos(tc)
            for p in [q for q in TEAM_OF if TEAM_OF[q] == opp]:
                side_reach = self.u(0.5, 2.4) * (1 if self.pos[p][0] > c[0] else -1)
                fwd = self.u(0.2, 1.7)
                foot = np.array([c[0] + side_reach, c[1] - fwd * _toward_net(opp)])
                dn = abs(foot[1] - NET_Y)
                if fb is None and not fault and dn < 7.25:
                    foot = _at(opp, foot[0], self.u(7.25, 7.9))
                    if abs(foot[1] - c[1]) > 2.6:
                        continue
                if fault:
                    foot = _at(opp, foot[0], min(dn, self.u(4.5, 6.6)))
                foot = np.array([np.clip(foot[0], -7, 27), np.clip(foot[1], -13, 57)])
                speed = np.linalg.norm(foot - self.pos[p]) / max(tc - fl.t0, 0.05)
                if best is None or speed < best[0]:
                    best = (speed, p, tc, c, foot, fb)
        return best if best is not None and best[0] < 14.0 else None

    def _move(self, t0, t1, fixed=None):
        """其他人往理想站位移動（限速），接球者準時到位。"""
        for p, side in TEAM_OF.items():
            if fixed is not None and p == fixed[0]:
                self.tl.key(p, max(t0 + 0.02, t1 - 0.06), fixed[1])
                self.tl.key(p, t1 + 0.06, fixed[1])
                self.pos[p] = fixed[1]
                continue
            q = self.pos[_partner(p)]
            x = 14.6 if self.pos[p][0] > q[0] or (self.pos[p][0] == q[0] and p % 2 == 0) else 5.4
            back = side == self.serving and self.shots < 3
            home = _at(side, x + self.u(-0.6, 0.6), 21.5 if back else 7.6)
            d, reach = home - self.pos[p], 11.0 * (t1 - t0)
            self.pos[p] = self.pos[p] + d * min(1.0, reach / max(np.linalg.norm(d), 1e-6))
            self.tl.key(p, t1, self.pos[p])

    def _bounce_event(self, fl, tb, dead=False):
        fl.t1 = tb
        fb = bounce_flight(fl, tb, self.rng)
        self.tl.flights.append(fb)
        (self.tl.dead_bounces if dead else self.tl.bounces).append({"t": tb, "xy": fb.p0[:2].tolist()})
        return fb

    def _roll_out(self, fb):
        """死球之後：再彈幾下，然後滾動、被撿走。"""
        for _ in range(int(self.rng.integers(1, 4))):
            tg = fb.time_to_ground()
            if not np.isfinite(tg) or fb.v0[2] < 3.0:
                break
            fb = self._bounce_event(fb, fb.t0 + tg, dead=True)
        tg = fb.time_to_ground()
        t1 = fb.t0 + (tg if np.isfinite(tg) else 0.2)
        fb.t1 = t1
        end = t1 + self.u(0.0, 1.2)
        self.tl.flights.append(Roll(t1, end, fb.pos(t1), fb.vel(t1) * 0.8))
        return end

    def _tap(self, fb, opp):
        """球已經出界，接球的人還是順手碰一下：把球擋下來，或打回對面給人撿。這一下不算比賽。"""
        r, tt = self.aside, fb.t0 + self.aside.uniform(0.25, 0.7) * fb.time_to_ground()
        p, pid = fb.pos(tt), min((q for q in TEAM_OF if TEAM_OF[q] == opp), key=lambda q: np.linalg.norm(self.pos[q] - fb.p0[:2]))
        self.pos[pid] = np.array([p[0] + r.uniform(-1.5, 1.5), p[1] - _toward_net(opp) * r.uniform(0.3, 2.0)])
        self.tl.key(pid, tt - 0.05, self.pos[pid])
        self.tl.key(pid, tt + 0.1, self.pos[pid])
        fb.t1 = tt
        if r.random() < 0.55:
            v = np.array([r.uniform(-4, 4), r.uniform(-4, 4), r.uniform(-3, 5)])
        else:
            v = launch(p, [*_at(_opp(opp), r.uniform(2, 18), r.uniform(4, 18)), 0.0], r.uniform(1.0, 1.5), self.k, 0.0)
        out = Flight(tt, np.inf, p, v, self.k)
        self.tl.flights.append(out)
        self.tl.taps.append({"t": tt, "pid": pid})
        return out

    def play(self, t):
        tl, rng = self.tl, self.rng
        t_ready = t
        t, contact = self._prepare(t)
        for p in TEAM_OF:
            tl.key(p, t, self.pos[p])
        t_serve, hitter, foot, side = t, self.server, self.pos[self.server].copy(), self.serving
        reason = winner = None
        i = 0
        while True:
            self.shots = i + 1
            last = i >= self.n - 1
            tl.hits.append({"t": t, "pid": hitter, "foot": foot.tolist(), "contact": np.asarray(contact).tolist(), "shot_index": i, "volley": bool(i) and not (tl.bounces and tl.bounces[-1]["t"] > tl.hits[-1]["t"])})
            opp = _opp(side)
            if last and self.ending == "kitchen_fault" and i:  # 這一拍就是犯規的截擊
                kind, reason, winner = "dink", "kitchen_fault", opp
                fl, T = self._shoot(t, contact, kind, side)
                tl.flights.append(fl)
                self._move(t, t + T)
                fb = self._bounce_event(fl, t + T)
                end = t + T
                roll = self._roll_out(fb)
                break
            kind = self._kind(i, contact, side)
            if last and self.ending == "net" and i:
                dn = abs(contact[1] - NET_Y)
                goal = [contact[0] + self.u(-3, 3), NET_Y, self.u(0.7, 2.75)]
                Tn = max(0.12, dn / self.u(26, 55))
                fl = Flight(t, t + Tn, contact, launch(contact, goal, Tn, self.k, 0.0), self.k)
                tl.flights.append(fl)
                tn = t + Tn
                v, p = fl.vel(tn), fl.pos(tn)
                tl.nets.append({"t": tn, "xyz": p.tolist()})
                drop = Flight(tn, tn + 9, p, [v[0] * self.u(0.05, 0.25), -v[1] * self.u(0.03, 0.14), min(v[2] * 0.3, 1.0)], self.k)
                tl.flights.append(drop)
                fb = self._bounce_event(drop, tn + drop.time_to_ground())
                self._move(t, fb.t0)
                reason, winner, end = "net", opp, fb.t0
                roll = self._roll_out(fb)
                break
            if last and self.ending in ("out", "out_wide") and i:
                over = self.u(0.35, 5.0) if self.ending == "out" else self.u(0.35, 3.0)
                target = _at(opp, self.u(2, 18), 22.0 + over) if self.ending == "out" else \
                    _at(opp, -over if rng.random() < 0.5 else COURT_WIDTH + over, self.u(6, 20))
                fl, T = self._shoot(t, contact, "drive" if abs(contact[1] - NET_Y) > 12 else "speedup", side, target)
                reason, winner = "out", opp
            elif last and i:
                kind = "smash" if contact[2] > 5.8 else "drive" if abs(contact[1] - NET_Y) > 12 else "speedup"
                foes = [self.pos[p] for p in TEAM_OF if TEAM_OF[p] == opp]
                spots = [_at(opp, self.u(0.5, 19.5), self.u(8, 21)) for _ in range(12)]
                fl, T = self._shoot(t, contact, kind, side, max(spots, key=lambda q: min(np.linalg.norm(q - f) for f in foes)))
                reason, winner = "winner", side
            else:
                for _ in range(12):
                    fl, T = self._shoot(t, contact, kind, side)
                    reply = self._reply(fl, T, kind, side, i)
                    if reply is not None:
                        break
                else:  # 怎麼打對方都接不到 → 就當作致勝球
                    reason, winner = "winner", side
            tl.flights.append(fl)
            if reason is not None:
                self._move(t, t + T)
                fb = self._bounce_event(fl, t + T)
                t2 = t + T + fb.time_to_ground()
                fb = self._tap(fb, opp) if reason == "out" and self.aside is not None and self.aside.random() < self.taps else self._bounce_event(fb, t2)
                end = t + T if reason == "out" else t2
                roll = self._roll_out(fb)
                break
            _, recv, tc, c, rfoot, fb = reply
            if fb is not None:
                fl.t1 = fb.t0
                tl.flights.append(fb)
                tl.bounces.append({"t": fb.t0, "xy": fb.p0[:2].tolist()})
                fb.t1 = tc
            else:
                fl.t1 = tc
            self._move(t, tc, (recv, rfoot))
            t, contact, hitter, foot, side, i = tc, c, recv, rfoot, opp, i + 1
        for p in TEAM_OF:
            tl.key(p, roll + 0.8, self.pos[p])
        tl.visible.append((t_serve if self.visible_from is None else self.visible_from, roll))
        tl.rallies.append({"t0": t_serve, "t1": end, "serving": self.serving, "server": self.server, "winner": winner, "reason": reason})
        return max(roll, t_ready)


# ---------------------------------------------------------------- 繪製
def _draw_static(cam: SynthCamera) -> np.ndarray:
    img = np.full((cam.height, cam.width, 3), (70, 120, 60), np.uint8)  # 外圍綠色
    out = cam.project([[-8, -8, 0], [28, -8, 0], [28, 52, 0], [-8, 52, 0]])
    cv2.fillPoly(img, [out.astype(np.int32)], (90, 140, 75))
    court = cam.corners()
    cv2.fillPoly(img, [court.astype(np.int32)], (150, 95, 40))  # 藍色場地
    w = 2 / 12  # 線寬 2 吋，外緣才是球場尺寸
    W, L, N, K = COURT_WIDTH, COURT_LENGTH, NET_Y, NVZ_DEPTH
    for x0, y0, x1, y1 in ((0, 0, w, L), (W - w, 0, W, L), (0, 0, W, w), (0, L - w, W, L), (0, N - K, W, N - K + w), (0, N + K - w, W, N + K),
                           (W / 2 - w / 2, 0, W / 2 + w / 2, N - K), (W / 2 - w / 2, N + K, W / 2 + w / 2, L)):
        q = cam.project([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]])
        cv2.fillPoly(img, [np.round(q * 16).astype(np.int32)], (245, 245, 245), cv2.LINE_AA, 4)
    return img


def _draw_net(img, cam):
    ext = 1.0
    bl, br = cam.project([[-ext, NET_Y, 0], [COURT_WIDTH + ext, NET_Y, 0]])
    tl_, tr = cam.project([[-ext, NET_Y, NET_HEIGHT_POST], [COURT_WIDTH + ext, NET_Y, NET_HEIGHT_POST]])
    overlay = img.copy()
    cv2.fillPoly(overlay, [np.array([bl, br, tr, tl_]).astype(np.int32)], (40, 40, 40))
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    cv2.line(img, tuple(tl_.astype(int)), tuple(tr.astype(int)), (240, 240, 240), 2, cv2.LINE_AA)


def _draw_player(img, cam, pid, xy):
    foot, head = cam.project([[xy[0], xy[1], 0], [xy[0], xy[1], 5.8]])
    h = foot[1] - head[1]
    w = 0.32 * h
    color = TEAM_COLORS[TEAM_OF[pid]]
    x0, x1 = int(foot[0] - w / 2), int(foot[0] + w / 2)
    cv2.rectangle(img, (x0, int(head[1] + 0.16 * h)), (x1, int(foot[1] - 0.45 * h)), color, -1)
    cv2.rectangle(img, (int(foot[0] - w * 0.4), int(foot[1] - 0.45 * h)),
                  (int(foot[0] + w * 0.4), int(foot[1])), (50, 50, 50), -1)
    cv2.circle(img, (int(foot[0]), int(head[1] + 0.08 * h)), max(2, int(0.08 * h)), SKIN, -1)


def gt_shots(tl: Timeline) -> list[dict]:
    """每一拍的標準答案（球速、過網高度、球種）。"""
    fl = {f.t0: f for f in tl.flights if hasattr(f, "lift")}
    out = []
    for h in tl.hits:
        f, d = fl.get(h["t"]), {"t": h["t"], "pid": h["pid"], "contact": h["contact"], "kind": h.get("kind"),
                                "volley": h["volley"], "speed_mph": None, "clearance_in": None}
        if f is not None:
            d["speed_mph"] = float(np.linalg.norm(f.v0) * 3600 / 5280)
            X = f.pos(np.linspace(f.t0, min(f.t1, f.t0 + 4), 400))
            k = np.where(np.diff(np.sign(X[:, 1] - NET_Y)) != 0)[0]
            if len(k):
                w = (NET_Y - X[k[0], 1]) / (X[k[0] + 1, 1] - X[k[0], 1])
                p = X[k[0]] + w * (X[k[0] + 1] - X[k[0]])
                d["clearance_in"] = float(p[2] - net_height(p[0])) * 12
        out.append(d)
    return out


def simulate_tracks(seed: int = 7, n_rallies: int = 3, shots_range: tuple[int, int] = (5, 9), fps: float = 30.0, cams: list | None = None,
                    cuts: list[float] | None = None, delays: list[float] | None = None, px_noise: float = 0.6, drop: float = 0.06, foot_noise: float = 0.5, taps: float = 0.0, quick: float = 0.0) -> dict:
    """不渲染影片，直接由模擬器產生「追蹤結果」：球的 2D 軌跡（取整、雜訊、漏失、短暫遮擋）與球員腳的位置。

    幾秒內就能評估 3D 解碼器，不受偵測器影響。cams：多機位時的相機；cuts：每隔幾秒輪流切換機位；delays：各機位慢幾秒；taps：出界之後還有人順手碰一下球的機率；
    quick：等球落地的那些拍裡，有多少是剛彈起來（0.02–0.1 秒）就打的半截擊。
    回傳 {traj, feet, cam, cams, fps, gt}；gt 的格式和 render_video 相同，可以直接交給 evaluate()。
    """
    cams, delays = cams or [SynthCamera()], delays or [0.0] * len(cams or [1])
    tl = simulate_match(n_rallies=n_rallies, seed=seed, shots_range=shots_range, taps=taps, quick=quick)
    rng = np.random.default_rng(1000 + seed)
    n = int((max(b for _, b in tl.visible) + 0.5) * fps)
    cam = np.zeros(n, int)
    for i, c in enumerate(cuts or []):
        cam[int(c * fps):] = (i + 1) % len(cams)
    traj = np.full((n, 2), np.nan)
    for i in range(n):
        c = cams[cam[i]]
        b = tl.ball(i / fps - delays[cam[i]])
        if b is not None:
            uv = np.round(c.project([b])[0]) + rng.normal(0, px_noise, 2)
            if 4 < uv[0] < c.width - 4 and 4 < uv[1] < c.height - 4:
                traj[i] = uv
    lost = rng.random(n) < 0.5 * drop
    for s in np.where(rng.random(n) < 0.1 * drop)[0]:
        lost[s:s + int(rng.integers(3, 8))] = True
    for r in tl.rallies:  # 發球那一刻看得到球
        s = int(np.ceil(r["t0"] * fps))
        lost[s:s + 3] = False
    traj[lost] = np.nan
    feet = {p: np.array([tl.player_pos(p, i / fps - delays[cam[i]]) for i in range(n)]) + rng.normal(0, foot_noise, (n, 2)) for p in TEAM_OF}
    gt = _truth(tl, fps, n)
    gt["players"] = {p: [[i, *map(float, tl.player_pos(p, i / fps))] for i in range(0, n, 5)] for p in TEAM_OF}
    for e in gt["bounces"] + gt["shots"]:  # 前後球都不在畫面裡：不能要求模型看到
        f = int(round(e["t"] * fps))
        e["vis"] = bool(np.isfinite(traj[max(0, f - 4):f + 5, 0]).any())
    return {"traj": traj, "feet": feet, "cam": cam, "cams": cams, "fps": fps, "gt": gt}


def _truth(tl: Timeline, fps: float, n: int) -> dict:
    def fr(t):
        return int(round(t * fps))

    return {
        "fps": fps,
        "frames": n,
        "hits": [{**h, "frame": fr(h["t"]), "team": TEAM_OF[h["pid"]]} for h in tl.hits],
        "bounces": [{**b, "frame": fr(b["t"])} for b in tl.bounces],
        "dead_bounces": tl.dead_bounces,
        "nets": [{**b, "frame": fr(b["t"])} for b in tl.nets],
        "rallies": [{**r, "f0": fr(r["t0"]), "f1": fr(r["t1"])} for r in tl.rallies],
        "shots": gt_shots(tl),
    }


def render_video(tl: Timeline, path: str, cam: SynthCamera | None = None, fps: float = 30.0,
                 noise: float = 2.0, seed: int = 0) -> dict:
    cam = cam or SynthCamera()
    rng = np.random.default_rng(seed)
    end_t = max(b for _, b in tl.visible) + 0.5
    n = int(end_t * fps)
    static = _draw_static(cam)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cam.width, cam.height))
    if not writer.isOpened():
        raise RuntimeError(f"無法寫入影片 {path}")
    ball_gt = []
    players_gt = {p: [] for p in (1, 2, 3, 4)}
    noise_bank = [rng.normal(0, noise, (cam.height, cam.width, 3)).astype(np.int16) for _ in range(6)] \
        if noise > 0 else []
    for i in range(n):
        t = i / fps
        img = static.copy()
        players = sorted((1, 2, 3, 4), key=lambda p: tl.player_pos(p, t)[1])
        if i % 5 == 0:
            for p in (1, 2, 3, 4):
                players_gt[p].append([i, *map(float, tl.player_pos(p, t))])
        b = tl.ball(t)
        far_players = [p for p in players if tl.player_pos(p, t)[1] < NET_Y]
        near_players = [p for p in players if p not in far_players]
        for p in far_players:
            _draw_player(img, cam, p, tl.player_pos(p, t))
        _draw_net(img, cam)
        for p in near_players:
            _draw_player(img, cam, p, tl.player_pos(p, t))
        if b is not None:
            shadow = cam.project([[b[0], b[1], 0]])[0]
            cv2.ellipse(img, (int(shadow[0]), int(shadow[1])), (4, 2), 0, 0, 360, (60, 60, 60), -1)
            uv = cam.project([b])[0]
            r = max(3, int(round(cam.focal * 0.15 / cam.depth([b])[0])))
            cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), r, BALL_COLOR, -1, cv2.LINE_AA)
            ball_gt.append([i, float(uv[0]), float(uv[1]), *map(float, b)])
        if noise > 0:
            img = np.clip(img.astype(np.int16) + noise_bank[i % len(noise_bank)], 0, 255).astype(np.uint8)
        writer.write(img)
    writer.release()

    gt = {
        **_truth(tl, fps, n),
        "image_size": [cam.width, cam.height],
        "focal": cam.focal,
        "corners": cam.corners().tolist(),
        "ball": ball_gt,
        "players": players_gt,
    }
    return gt


def generate(video_path: str, gt_path: str | None = None, n_rallies: int = 4, seed: int = 7,
             fps: float = 30.0, shots_range: tuple[int, int] = (5, 9)) -> dict:
    tl = simulate_match(n_rallies=n_rallies, seed=seed, shots_range=shots_range)
    gt = render_video(tl, video_path, fps=fps, seed=seed)
    if gt_path:
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=1)
    return gt
