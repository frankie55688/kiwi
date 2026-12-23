"""標註影片：球場線、球員框與編號、球軌跡、目前擊球資訊、俯視小地圖。"""
from __future__ import annotations

import cv2
import numpy as np

from .court import COURT_LENGTH, COURT_WIDTH, FAR, court_lines
from .physics import cubic_pos
from .video import VideoInfo, frames
from .vision import Tracks

TEAM_BGR = {FAR: (230, 200, 80), "near": (120, 80, 240)}


def draw_minimap(img, players_xy: dict, teams: dict, ball_xy=None, scale=6, origin=(20, 20)):
    ox, oy = origin
    pad = 4 * scale
    w, h = int(COURT_WIDTH * scale), int(COURT_LENGTH * scale)
    cv2.rectangle(img, (ox - pad, oy - pad), (ox + w + pad, oy + h + pad), (25, 25, 25), -1)
    for a, b in court_lines():
        cv2.line(img, (int(ox + a[0] * scale), int(oy + a[1] * scale)),
                 (int(ox + b[0] * scale), int(oy + b[1] * scale)), (200, 200, 200), 1)
    cv2.line(img, (ox - 4, oy + h // 2), (ox + w + 4, oy + h // 2), (120, 230, 180), 2)
    for pid, xy in players_xy.items():
        c = TEAM_BGR.get(teams.get(pid), (255, 255, 255))
        cv2.circle(img, (int(ox + xy[0] * scale), int(oy + xy[1] * scale)), 5, c, -1)
    if ball_xy is not None:
        cv2.circle(img, (int(ox + ball_xy[0] * scale), int(oy + ball_xy[1] * scale)), 3, (0, 230, 255), -1)


def ball_at(result: dict, t: float):
    for b in result["ball"]:
        if b["t0"] <= t <= b["t1"]:
            return cubic_pos(b["c"], t - b["t0"])
    return None


def annotate_video(info: VideoInfo, tracks: Tracks, result: dict, out_path: str):
    w, h = info.size
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), info.fps, (w, h))
    teams = {int(p["id"]): p["team"] for p in result["players"]}
    names = {int(p["id"]): p["name"] for p in result["players"]}
    shots = [(s, r) for r in result["rallies"] for s in r["shots"]]
    for i, frame, _ in frames(info):
        if i >= tracks.n:
            break
        if i in tracks.moves:
            frame = cv2.warpPerspective(frame, tracks.moves[i].astype(float), (w, h))
        k = int(tracks.cam[i])
        if k >= 0:
            for a, b in court_lines():
                p = tracks.courts[k].to_image(np.linspace(a, b, 24))  # 廣角鏡頭裡直線是彎的
                cv2.polylines(frame, [np.round(p).astype(np.int32)], False, (80, 255, 200), 1, cv2.LINE_AA)
        pxy = {}
        for pid, box in tracks.boxes.items():
            if np.isfinite(box[i, 0]) and np.isfinite(tracks.feet[pid][i, 0]):
                x0, y0, x1, y1 = map(int, box[i])
                pxy[pid] = tracks.feet[pid][i]
                c = TEAM_BGR.get(teams.get(pid), (255, 255, 255))
                cv2.rectangle(frame, (x0, y0), (x1, y1), c, 2)
                cv2.putText(frame, names.get(pid, f"P{pid}"), (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        for q in range(max(0, i - 15), i + 1):
            if tracks.cam[q] == k and not np.isnan(tracks.ball[q, 0]):
                cv2.circle(frame, tuple(map(int, tracks.ball[q])), 2 if q < i else 5, (0, 230, 255), -1)
        cur = [x for x in shots if x[0]["frame"] <= i <= x[1]["end_frame"]]
        if cur:
            s, r = cur[-1]
            txt = f"#{s['n']} {names.get(s['player'], '?')} {s['type']}"
            if s["speed_mph"] is not None:
                txt += f"  {s['speed_mph']:.0f} mph"
            if s["net_clearance_in"] is not None:
                txt += f"  net {s['net_clearance_in']:+.1f} in"
            cv2.rectangle(frame, (0, h - 40), (w, h), (20, 20, 20), -1)
            cv2.putText(frame, txt, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        b3 = ball_at(result, i / info.fps)
        draw_minimap(frame, pxy, teams, None if b3 is None else b3[:2], origin=(w - 160, 30))
        writer.write(frame)
    writer.release()
