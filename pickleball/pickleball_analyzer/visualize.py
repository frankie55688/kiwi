"""把分析結果畫回原影片（標註影片），以及分析途中的預覽圖（讓等待的人看到模型看到了什麼）。"""
from __future__ import annotations

import base64
from dataclasses import replace

import cv2
import numpy as np

from .court import COURT_LENGTH, COURT_WIDTH, FAR, NEAR, NET_Y, court_lines
from .physics import cubic_pos
from .video import VideoInfo, frames
from .vision import Tracks

TEAM_BGR = {NEAR: (102, 122, 255), FAR: (194, 211, 53)}
LINE, BALL, INK = (255, 214, 92), (60, 255, 232), (249, 241, 234)
_HEAT = np.array([[12, 60, 255, 232], [30, 40, 205, 255], [48, 66, 122, 255], [66, 150, 60, 255]], float)  # mph → BGR
_BONES = [("nose", "l_ear"), ("nose", "r_ear"), ("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("l_wrist", "l_hand"),
          ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("r_wrist", "r_hand"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"), ("l_hip", "r_hip"),
          ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("l_ankle", "l_toe"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("r_ankle", "r_toe")]


def heat(mph: float) -> tuple[int, int, int]:
    return tuple(int(np.interp(mph, _HEAT[:, 0], _HEAT[:, k])) for k in (1, 2, 3))


def _pt(p) -> tuple[int, int]:
    return int(round(p[0] * 16)), int(round(p[1] * 16))


def _path(img, pts, color, width=2, glow=True):
    """發光的折線。"""
    p = np.round(np.asarray(pts, float).reshape(-1, 2) * 16).astype(np.int32)
    if len(p) < 2 or not np.isfinite(pts).all():
        return
    if glow:
        lo = np.maximum(np.asarray(pts).min(0).astype(int) - 14, 0)
        hi = np.asarray(pts).max(0).astype(int) + 15
        part = img[lo[1]:hi[1], lo[0]:hi[0]]
        if part.size:
            layer = np.zeros_like(part)
            cv2.polylines(layer, [p - lo.astype(np.int32) * 16], False, color, width + 5, cv2.LINE_AA, 4)
            part[:] = cv2.add(part, (cv2.GaussianBlur(layer, (0, 0), 4) * 0.55).astype(np.uint8))
    cv2.polylines(img, [p], False, color, width, cv2.LINE_AA, 4)


def _label(img, xy, text, color=INK, scale=0.55, back=(37, 19, 9), right=0):
    """right：右邊要留給小地圖的寬度。"""
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    x, y = int(np.clip(xy[0], 2, max(2, img.shape[1] - w - 16 - right))), int(np.clip(xy[1], h + 10, img.shape[0] - 8))
    part = img[y - h - 7:y + b + 3, x:x + w + 14]
    part[:] = (part * 0.22 + np.array(back) * 0.78).astype(np.uint8)
    cv2.putText(img, text, (x + 7, y - 1), cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA)


def court_image(clean: np.ndarray, court, color=LINE) -> np.ndarray:
    """校正結果：把球場線與網子畫在乾淨的背景上。"""
    img = (clean * 0.62).astype(np.uint8)
    for a, b in court_lines():
        _path(img, court.to_image(np.linspace(a, b, 24)), color)
    _path(img, court.to_image(np.linspace((-1, NET_Y), (COURT_WIDTH + 1, NET_Y), 24)), INK, 1)
    return img


def tracking_image(frame: np.ndarray, trk: Tracks, g: int) -> np.ndarray:
    """追蹤結果：球的尾巴與球員外框。"""
    img, k = frame.copy(), int(trk.cam[g])
    if g in trk.moves:
        img = cv2.warpPerspective(img, trk.moves[g].astype(float), trk.size)
    if k < 0:
        return img
    for a, b in court_lines():
        _path(img, trk.courts[k].to_image(np.linspace(a, b, 24)), LINE, 1, glow=False)
    for p, box in trk.boxes.items():
        if np.isfinite(box[g]).all() and np.isfinite(trk.feet[p][g]).all():
            _corners(img, box[g], TEAM_BGR[NEAR if trk.feet[p][g, 1] > NET_Y else FAR])
    past = [q for q in range(max(0, g - int(0.5 * trk.fps)), g + 1) if trk.cam[q] == k and np.isfinite(trk.ball[q, 0])]
    if len(past) > 1:
        _path(img, trk.ball[past], BALL, 2)
    if past:
        cv2.circle(img, _pt(trk.ball[past[-1]]), 9 * 16, BALL, 2, cv2.LINE_AA, 4)
    return img


def _corners(img, box, color):
    x0, y0, x1, y1 = map(float, box)
    d = 0.22 * min(x1 - x0, y1 - y0)
    for x, y, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        _path(img, [(x + sx * d, y), (x, y), (x, y + sy * d)], color, 2, glow=False)


# ---------------------------------------------------------------- 標註影片
def ball_at(result: dict, t: float):
    for b in result["ball"]:
        if b["t0"] <= t <= b["t1"]:
            return cubic_pos(b["c"], t - b["t0"])
    return None


class _Bodies:
    """replay.json 裡的骨架。"""

    def __init__(self, poses: dict | None):
        self.hz, self.of = (poses or {}).get("hz", 25.0), {}
        if poses:
            at = {n: i for i, n in enumerate(poses["joints"])}
            self.bones = [(at[a], at[b]) for a, b in _BONES]
            for p, v in poses["players"].items():
                q = np.frombuffer(base64.b64decode(v["data"]), "<i2").astype(float).reshape(v["n"], -1, 3)
                self.of[int(p)] = np.where(q == -32768, np.nan, q) * poses["unit_ft"]

    def at(self, p: int, t: float):
        b, x = self.of[p], t * self.hz
        i = min(max(int(x), 0), len(b) - 2)
        return b[i] + (b[i + 1] - b[i]) * min(max(x - i, 0.0), 1.0)


def draw_minimap(img, feet: dict, teams: dict, ball_xy=None, scale=5.0, right=18, top=18):
    pad, w, h = 3 * scale, COURT_WIDTH * scale, COURT_LENGTH * scale
    ox, oy = img.shape[1] - right - w - pad, top + pad
    part = img[int(oy - pad):int(oy + h + pad), int(ox - pad):int(ox + w + pad)]
    part[:] = (part * 0.2 + np.array((40, 23, 11)) * 0.8).astype(np.uint8)
    at = lambda q: _pt((ox + q[0] * scale, oy + q[1] * scale))
    for a, b in court_lines() + [((-1, NET_Y), (COURT_WIDTH + 1, NET_Y))]:
        cv2.line(img, at(a), at(b), (190, 170, 150), 1, cv2.LINE_AA, 4)
    for p, xy in feet.items():
        cv2.circle(img, at(xy), 5 * 16, TEAM_BGR.get(teams.get(p), INK), -1, cv2.LINE_AA, 4)
    if ball_xy is not None:
        cv2.circle(img, at(ball_xy), 3 * 16, BALL, -1, cv2.LINE_AA, 4)


def annotate_video(info: VideoInfo, trk: Tracks, result: dict, out_path: str):
    w, h = info.size
    cams = result["meta"]["cameras"]
    P = [np.array(c["P"]) for c in cams]
    teams = {int(p["id"]): p["team"] for p in result["players"]}
    shots = [(s, r) for r in result["rallies"] for s in r["shots"]]
    bodies = _Bodies(result.get("poses"))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (w, h))

    def project(k, X):
        q = np.asarray(X, float).reshape(-1, 3) @ P[k][:, :3].T + P[k][:, 3]
        uv = q[:, :2] / np.maximum(q[:, 2:3], 1e-6)
        return trk.courts[k].lens.distort(uv) if trk.courts[k].lens else uv

    for n, frame, _ in frames(replace(info, skip=1)):  # 輸出原本的每一張，不是只有分析過的
        i = n // info.skip
        if i >= trk.n:
            break
        k = int(trk.cam[i])
        if k < 0:  # 重播、特寫
            writer.write(frame)
            continue
        if i in trk.moves:
            frame = cv2.warpPerspective(frame, trk.moves[i].astype(float), (w, h))
        t = n / info.fps - cams[k].get("delay_s", 0.0)  # 這個機位的畫面比回放時間晚多少
        f = min(max(int(round(t * info.rate)), 0), trk.n - 1)
        for a, b in court_lines():
            _path(frame, trk.courts[k].to_image(np.linspace(a, b, 24)), LINE, 1, glow=False)
        feet = {p: xy[f] for p, xy in trk.feet.items() if np.isfinite(xy[f]).all()}
        for p in feet:
            c = TEAM_BGR.get(teams.get(p), INK)
            if p in bodies.of and np.isfinite(J := bodies.at(p, t)).any():
                ok = np.isfinite(J).all(1)
                uv = np.full((len(J), 2), np.nan)
                uv[ok] = project(k, J[ok])
                for a, b in bodies.bones:
                    if ok[a] and ok[b]:
                        cv2.line(frame, _pt(uv[a]), _pt(uv[b]), c, 2, cv2.LINE_AA, 4)
            elif np.isfinite(trk.boxes[p][i]).all():
                _corners(frame, trk.boxes[p][i], c)
        trail = [q for q in (ball_at(result, t - s) for s in np.linspace(0.45, 0, 16)) if q is not None]
        cur = next((x for x in reversed(shots) if x[0]["t"] <= t <= x[1]["end_t"] + 0.3), None)
        if len(trail) > 1:
            _path(frame, project(k, trail), heat((cur and cur[0]["speed_mph"]) or 20.0), 3)
            cv2.circle(frame, _pt(project(k, trail[-1:])[0]), 7 * 16, INK, 2, cv2.LINE_AA, 4)
        if cur:
            s = cur[0]
            text = f"{s['n']}  P{s['player'] or '?'}  {s['type'].replace('_', ' ').upper()}"
            text += "" if s["speed_mph"] is None else f"  {s['speed_mph'] * 1.609:.0f} km/h"
            text += "" if s["net_clearance_in"] is None else f"  net {s['net_clearance_in'] * 2.54:+.0f} cm"
            if t - s["t"] < 0.9:
                at = project(k, [s["contact"]])[0]
                _path(frame, [at, at + [26, -34]], INK, 1, glow=False)
                _label(frame, at + [26, -34], text.split("  ", 2)[2], heat(s["speed_mph"] or 20.0), 0.6, right=150)
            _label(frame, (14, h - 16), text, INK, 0.7)
        b = ball_at(result, t)
        draw_minimap(frame, feet, teams, None if b is None else b[:2])
        writer.write(frame)
    writer.release()
