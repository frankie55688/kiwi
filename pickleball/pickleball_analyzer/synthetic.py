"""合成匹克球比賽影片產生器（附標準答案），用於驗證整條分析管線。

模擬內容：3D 相機、帶空氣阻力的拋物線球路、落地反彈、4 名球員移動、
發球 / 接發 / 第三拍放小球 / 小球 (dink) / 截擊 / 致勝球 / 出界 / 廚房區截擊犯規。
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
    court_lines,
)
from .physics import G_FTPS2

DRAG_K = 0.0125  # ½ρCdA/m（1/ft）：直徑 74 mm、26 g、Cd≈0.42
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
        right = np.array([1.0, 0, 0]) - fwd[0] * fwd
        right /= np.linalg.norm(right)
        up = np.array([0, 0, 1.0]) - fwd[2] * fwd
        up -= right * (up @ right)
        up /= np.linalg.norm(up)
        R = np.stack([right, -up, fwd])  # 影像右=+x，與球場座標一致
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
    """一段飛行：重力 + 平方空氣阻力 (-k|v|v) + 旋轉造成的垂直升力 (lift·g)，數值積分。

    分析端用的是「每段固定阻力率」的近似模型，兩邊刻意不同，
    評估才會包含真實世界一定有的模型誤差。
    """

    DT = 1 / 400

    def __init__(self, t0, t1, p0, v0, k: float = DRAG_K, lift: float = 0.0, horizon: float = 3.0):
        self.t0, self.t1 = float(t0), float(t1)
        self.p0, self.v0 = np.asarray(p0, float).copy(), np.asarray(v0, float).copy()
        self.k, self.lift = float(k), float(lift)
        self._ts, self._ps, self._vs = _integrate(self.p0, self.v0, horizon, self.k, self.lift, self.DT)

    def _interp(self, arr, t):
        dt = np.clip(np.asarray(t, float) - self.t0, 0.0, self._ts[-1])
        return np.stack([np.interp(dt, self._ts, arr[:, i]) for i in range(3)], axis=-1)

    def pos(self, t):
        return self._interp(self._ps, t)

    def vel(self, t):
        return self._interp(self._vs, t)

    def time_to_ground(self) -> float:
        """從 t0 起多久落地（z 由正轉負的時刻）。"""
        z = self._ps[:, 2]
        j = int(np.where((z[1:] <= 0) & (z[:-1] > 0))[0][0]) if np.any((z[1:] <= 0) & (z[:-1] > 0)) else len(z) - 2
        return float(self._ts[j] + (self._ts[j + 1] - self._ts[j]) * z[j] / max(z[j] - z[j + 1], 1e-9))


def _integrate(p0, v0, horizon, k, lift, dt):
    """中點法積分（純 Python 浮點數，比逐步 numpy 快得多）。"""
    x, y, z = map(float, p0)
    vx, vy, vz = map(float, v0)
    gz = -G_FTPS2 * (1.0 - lift)
    n = int(np.ceil(horizon / dt)) + 1
    ps, vs = np.empty((n, 3)), np.empty((n, 3))
    for i in range(n):
        ps[i] = (x, y, z)
        vs[i] = (vx, vy, vz)
        sp = k * (vx * vx + vy * vy + vz * vz) ** 0.5
        mx, my, mz = vx - 0.5 * dt * sp * vx, vy - 0.5 * dt * sp * vy, vz + 0.5 * dt * (gz - sp * vz)
        sm = k * (mx * mx + my * my + mz * mz) ** 0.5
        x, y, z = x + dt * mx, y + dt * my, z + dt * mz
        vx, vy, vz = vx - dt * sm * mx, vy - dt * sm * my, vz + dt * (gz - sm * mz)
    return np.arange(n) * dt, ps, vs


def launch(p0, target_xy, T, k: float = DRAG_K, lift: float = 0.0):
    """從 p0 出發、T 秒後落在 target_xy (z=0) 的初速度（打靶法）。"""
    p0 = np.asarray(p0, float)
    goal = np.array([target_xy[0], target_xy[1], 0.0])
    v = (goal - p0) / T + np.array([0, 0, 0.5 * G_FTPS2 * T])
    for _ in range(12):
        miss = goal - Flight(0.0, T, p0, v, k, lift, horizon=T).pos(T)
        v = v + 1.1 * miss / T
        if np.abs(miss).max() < 1e-3:
            break
    return v


def _launch_over_net(t, p0, target, T, k, lift, margin):
    """打到 target；若會掛網就把球打高一點（拉長飛行時間），直到過網餘裕 >= margin (ft)。"""
    for _ in range(40):
        fl = Flight(t, t + T, p0, launch(p0, target, T, k, lift), k, lift)
        ts = np.linspace(t, t + T, 200)
        ps = fl.pos(ts)
        j = int(np.argmin(np.abs(ps[:, 1] - NET_Y)))
        if (p0[1] - NET_Y) * (target[1] - NET_Y) >= 0 or ps[j, 2] >= NET_HEIGHT_POST + margin:
            break
        T *= 1.05
    return fl, T


def bounce_flight(f: Flight, t_bounce: float, rng=None) -> Flight:
    """落地反彈。官方規格：球從 78 吋落下反彈 30–34 吋 → 垂直恢復係數約 0.62–0.66。"""
    p = f.pos(t_bounce)
    v = f.vel(t_bounce)
    p[2] = 0.0
    e, fr = (0.64, 0.75) if rng is None else (rng.uniform(0.58, 0.71), rng.uniform(0.62, 0.88))
    return Flight(t_bounce, np.inf, p, np.array([fr * v[0], fr * v[1], -e * v[2]]), f.k, 0.0)


# ---------------------------------------------------------------- 比賽模擬
@dataclass
class Timeline:
    flights: list = field(default_factory=list)
    visible: list = field(default_factory=list)  # (t0, t1)
    keys: dict = field(default_factory=lambda: {p: [] for p in (1, 2, 3, 4)})
    hits: list = field(default_factory=list)
    bounces: list = field(default_factory=list)
    rallies: list = field(default_factory=list)

    def key(self, pid, t, xy):
        ks = self.keys[pid]
        while ks and ks[-1][0] >= t - 1e-6:
            ks.pop()
        ks.append((t, float(xy[0]), float(xy[1])))

    def player_pos(self, pid, t):
        ks = self.keys[pid]
        ts = [k[0] for k in ks]
        return np.array([np.interp(t, ts, [k[1] for k in ks]), np.interp(t, ts, [k[2] for k in ks])])

    def ball(self, t):
        if not any(a <= t < b for a, b in self.visible):
            return None
        for f in reversed(self.flights):
            if f.t0 <= t:
                return f.pos(t) if t < f.t1 else None
        return None


def _toward_net(side):
    return -1.0 if side == NEAR else 1.0


def _home(side, x_slot, at_kitchen):
    y_off = NVZ_DEPTH + 1.0 if at_kitchen else NET_Y - 1.5
    return np.array([x_slot, NET_Y + y_off if side == NEAR else NET_Y - y_off])


def simulate_match(n_rallies: int = 4, seed: int = 7, shots_range: tuple[int, int] = (5, 9)) -> Timeline:
    rng = np.random.default_rng(seed)
    tl = Timeline()
    t = 0.5
    # 劇本：每回合的結尾方式（廚房犯規的那回合會放在第 3 回合）
    endings = ["winner", "out", "kitchen_fault", "winner", "out", "winner"]
    serving_team = NEAR
    for r in range(n_rallies):
        ending = endings[r % len(endings)]
        n_shots = int(rng.integers(shots_range[0], shots_range[1]))
        if ending == "kitchen_fault":
            n_shots = max(n_shots, 7)
        t = _simulate_rally(tl, t, serving_team, server_right=(r % 2 == 0), n_shots=n_shots,
                            ending=ending, rng=rng)
        winner = tl.rallies[-1]["winner"]
        serving_team = winner  # 簡化：贏球方下一球發球
        t += 1.8
    return tl


def _simulate_rally(tl: Timeline, t: float, serving: str, server_right: bool, n_shots: int,
                    ending: str, rng) -> float:
    receiving = FAR if serving == NEAR else NEAR
    pids = {NEAR: (1, 2), FAR: (3, 4)}
    # 預設站位
    srv_x = 15.0 if server_right else 5.0
    if serving == FAR:
        srv_x = COURT_WIDTH - srv_x
    pos = {}
    for side in (NEAR, FAR):
        a, b = pids[side]
        base_y = COURT_LENGTH + 0.8 if side == NEAR else -0.8
        kit_y = _home(side, 0, True)[1]
        if side == serving:
            pos[a], pos[b] = np.array([5.0, base_y]), np.array([15.0, base_y])
        else:
            # 接發者站在對角線底線，隊友站廚房線
            ret_x = COURT_WIDTH - srv_x
            ret_pid = a if ret_x < 10 else b
            part = b if ret_pid == a else a
            pos[ret_pid] = np.array([ret_x, base_y + (0.5 if side == NEAR else -0.5)])
            pos[part] = np.array([COURT_WIDTH - ret_x, kit_y])
    k_ball = DRAG_K * rng.uniform(0.88, 1.12)  # 球、氣溫、風造成的阻力差異
    reach = lambda x: rng.uniform(0.6, 2.4) * (1.0 if x < 10 else -1.0)  # 擊球點在身體側面多遠
    server = min(pids[serving], key=lambda p: abs(pos[p][0] - srv_x))
    for p in (1, 2, 3, 4):
        tl.key(p, t - 1.2, pos[p])
        tl.key(p, t, pos[p])

    rally_start = t
    hitter, foot = server, pos[server].copy()
    side = serving
    bounced_needed = 0
    kitchen_fault_shot = n_shots - 2 if ending == "kitchen_fault" else -1
    visible_start = t
    fault_by = None
    for i in range(n_shots):
        opp = FAR if side == NEAR else NEAR
        tn = _toward_net(side)
        last = i == n_shots - 1
        # ---- 擊球點
        lift = 0.0  # 正 = 下旋（飄），負 = 上旋（下墜）
        if i == 0:
            contact = np.array([foot[0] + reach(foot[0]), foot[1] + 0.8 * tn, 1.8])
        # ---- 目標落點與飛行時間
        if i == 0:  # 發球：斜對角發球區
            x0, x1 = (0.5, 9.5) if contact[0] > 10 else (10.5, 19.5)
            depth = rng.uniform(3, 9)
            target = np.array([rng.uniform(x0 + 1, x1 - 1), depth if opp == FAR else COURT_LENGTH - depth])
            T = 1.15
        elif i == 1:  # 接發：深球
            depth = rng.uniform(3, 8)
            target = np.array([rng.uniform(4, 16), depth if opp == FAR else COURT_LENGTH - depth])
            T = 1.2
        elif last and ending == "out":
            target = np.array([rng.uniform(4, 16), -3.0 if opp == FAR else COURT_LENGTH + 3.0])
            T = 0.75
        elif last and ending == "winner":
            target = np.array([rng.choice([1.5, 18.5]), 12.0 if opp == FAR else 32.0])
            T = 0.6
        elif i >= 4 and rng.random() < 0.22 and not (i + 1 == kitchen_fault_shot):
            # speed-up：又平又快地打向對手（對方多半會截擊 → counter / block）
            d = rng.uniform(10, 15)
            target = np.array([rng.uniform(3, 17), NET_Y - d if opp == FAR else NET_Y + d])
            T = float(rng.uniform(0.42, 0.55))
            lift = float(rng.uniform(-0.25, 0.0))
        else:  # 第三拍放小球 / dink：落在對方廚房
            d = rng.uniform(2.0, 5.5)
            target = np.array([rng.uniform(3, 17), NET_Y - d if opp == FAR else NET_Y + d])
            T = float(rng.uniform(1.0, 1.3))
            lift = float(rng.uniform(-0.08, 0.15))
        fl, T = _launch_over_net(t, contact, target, T, k_ball, lift, margin=float(rng.uniform(0.15, 0.6)))
        tl.flights.append(fl)
        tl.hits.append({"t": t, "pid": hitter, "foot": foot.tolist(), "contact": contact.tolist(),
                        "shot_index": i})
        # 擊球後回到預設位置
        partner = [p for p in pids[side] if p != hitter][0]
        advance = i >= 1 or side == receiving
        home = _home(side, 5.0 if foot[0] < 10 else 15.0, advance)
        tl.key(hitter, t + 0.9, home)
        tl.key(partner, t + 0.9, _home(side, COURT_WIDTH - home[0], advance))

        # ---- 對方的處理方式
        fast = T < 0.6 and not last
        volley = (not last) and i >= 3 and (rng.random() < (0.8 if fast else 0.3) or i + 1 == kitchen_fault_shot)
        if last:
            fb = bounce_flight(fl, t + T, rng)
            tl.flights.append(fb)
            tl.bounces.append({"t": t + T, "xy": fb.p0[:2].tolist()})
            # 第二次落地
            t2 = fb.time_to_ground()
            fb.t1 = t + T + t2
            fb2 = bounce_flight(fb, t + T + t2, rng)
            fb2.t1 = t + T + t2 + 0.5
            tl.flights.append(fb2)
            tl.bounces.append({"t": t + T + t2, "xy": fb2.p0[:2].tolist()})
            end_t = fb2.t1
            break
        if volley:
            # 在對方場地、球仍在空中時截擊
            ts = np.linspace(t + 0.3 * T, t + 0.95 * T, 60)
            ps = np.array([fl.pos(x) for x in ts])
            want_fault = i + 1 == kitchen_fault_shot
            line = NET_Y + (NVZ_DEPTH - 2.0 if want_fault else NVZ_DEPTH + 0.3) * (1 if opp == NEAR else -1)
            k = int(np.argmin(np.abs(ps[:, 1] - line)))
            tc = float(ts[k])
            fl.t1 = tc
            cpt = fl.pos(tc)
        else:
            fb = bounce_flight(fl, t + T, rng)
            tl.flights.append(fb)
            tl.bounces.append({"t": t + T, "xy": fb.p0[:2].tolist()})
            tc = t + T + 1.0 * fb.v0[2] / G_FTPS2
            fb.t1 = tc
            cpt = fb.pos(tc)
        # 接球者：對方離擊球點最近的球員
        recv = min(pids[opp], key=lambda p: np.linalg.norm(tl.player_pos(p, t) - cpt[:2]))
        otn = _toward_net(opp)
        rfoot = np.array([cpt[0] - reach(cpt[0]), cpt[1] - rng.uniform(0.3, 1.6) * otn])
        contact = cpt.copy()  # 下一拍就從球實際所在的位置擊出
        if volley and i + 1 == kitchen_fault_shot:
            fault_by = opp
        tl.key(recv, tc - 0.05, rfoot)
        tl.key(recv, tc, rfoot)
        hitter, foot, side, t = recv, rfoot, opp, tc
        if fault_by is not None:
            # 犯規者把球打回去後，主審判定回合結束
            tl.hits.append({"t": t, "pid": hitter, "foot": foot.tolist(), "contact": cpt.tolist(),
                            "shot_index": i + 1})
            f2, T2 = _launch_over_net(t, cpt, [10.0, 8.0 if side == NEAR else 36.0], 1.0, k_ball, 0.0, 0.4)
            tl.flights.append(f2)
            fb = bounce_flight(f2, t + T2, rng)
            fb.t1 = t + T2 + 0.6
            tl.flights.append(fb)
            tl.bounces.append({"t": t + T2, "xy": fb.p0[:2].tolist()})
            end_t = fb.t1
            break
    tl.visible.append((visible_start, end_t))
    last_hit_side = TEAM_OF[tl.hits[-1]["pid"]]
    if fault_by is not None:
        winner, reason = (FAR if fault_by == NEAR else NEAR), "kitchen_fault"
    elif ending == "out":
        winner, reason = (FAR if last_hit_side == NEAR else NEAR), "out"
    else:
        winner, reason = last_hit_side, "winner"
    tl.rallies.append({"t0": rally_start, "t1": end_t, "serving": serving, "winner": winner,
                       "reason": reason})
    return end_t


# ---------------------------------------------------------------- 繪製
def _draw_static(cam: SynthCamera) -> np.ndarray:
    img = np.full((cam.height, cam.width, 3), (70, 120, 60), np.uint8)  # 外圍綠色
    out = cam.project([[-8, -8, 0], [28, -8, 0], [28, 52, 0], [-8, 52, 0]])
    cv2.fillPoly(img, [out.astype(np.int32)], (90, 140, 75))
    court = cam.corners()
    cv2.fillPoly(img, [court.astype(np.int32)], (150, 95, 40))  # 藍色場地
    for a, b in court_lines():
        pa, pb = cam.project([[*a, 0], [*b, 0]])
        cv2.line(img, tuple(np.round(pa).astype(int)), tuple(np.round(pb).astype(int)),
                 (245, 245, 245), 2, cv2.LINE_AA)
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


def render_video(tl: Timeline, path: str, cam: SynthCamera | None = None, fps: float = 30.0,
                 noise: float = 2.0, seed: int = 0) -> dict:
    cam = cam or SynthCamera()
    rng = np.random.default_rng(seed)
    end_t = tl.rallies[-1]["t1"] + 1.0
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

    def fr(t):
        return int(round(t * fps))

    gt = {
        "fps": fps,
        "frames": n,
        "image_size": [cam.width, cam.height],
        "focal": cam.focal,
        "corners": cam.corners().tolist(),
        "hits": [{**h, "frame": fr(h["t"]), "team": TEAM_OF[h["pid"]]} for h in tl.hits],
        "bounces": [{**b, "frame": fr(b["t"])} for b in tl.bounces],
        "rallies": [{**r, "f0": fr(r["t0"]), "f1": fr(r["t1"])} for r in tl.rallies],
        "ball": ball_gt,
        "players": players_gt,
    }
    return gt


def generate(video_path: str, gt_path: str | None = None, n_rallies: int = 4, seed: int = 7,
             fps: float = 30.0, shots_range: tuple[int, int] = (5, 9)) -> dict:
    tl = simulate_match(n_rallies=n_rallies, seed=seed, shots_range=shots_range)
    gt = render_video(tl, video_path, fps=fps, seed=seed)
    if gt_path:
        with open(gt_path, "w") as f:
            json.dump(gt, f, indent=1)
    return gt
