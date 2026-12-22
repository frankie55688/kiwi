"""標註影片：球場線、球員框與編號、球軌跡、目前擊球資訊、俯視小地圖。"""
from __future__ import annotations

import cv2
import numpy as np

from .court import COURT_LENGTH, COURT_WIDTH, FAR, Court, court_lines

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


def annotate_video(video_path: str, out_path: str, court: Court, result: dict, ball_traj: np.ndarray,
                   player_hist: dict, ball3d: dict):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    teams = {int(p["id"]): p["team"] for p in result["players"]}
    names = {int(p["id"]): p["name"] for p in result["players"]}
    shots = [(s, r) for r in result["rallies"] for s in r["shots"]]
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for a, b in court_lines():
            pa, pb = court.to_image([a, b])
            cv2.line(frame, tuple(pa.astype(int)), tuple(pb.astype(int)), (80, 255, 200), 1, cv2.LINE_AA)
        pxy = {}
        for pid, hist in player_hist.items():
            if i in hist:
                cx, cy, bb = hist[i]
                pxy[pid] = (cx, cy)
                c = TEAM_BGR.get(teams.get(pid), (255, 255, 255))
                cv2.rectangle(frame, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), c, 2)
                cv2.putText(frame, names.get(pid, f"P{pid}"), (int(bb[0]), int(bb[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        for k in range(max(0, i - 15), i + 1):
            if not np.isnan(ball_traj[k, 0]):
                cv2.circle(frame, tuple(ball_traj[k].astype(int)), 2 if k < i else 5, (0, 230, 255), -1)
        cur = [x for x in shots if x[0]["frame"] <= i <= x[1]["end_frame"]]
        if cur:
            s, r = cur[-1]
            txt = f"#{s['n']} {names.get(s['player'], s['player'])} {s['type']}  {s['speed_mph']} mph"
            if s["net_clearance_in"] is not None:
                txt += f"  net +{s['net_clearance_in']:.1f} in"
            cv2.rectangle(frame, (0, h - 40), (w, h), (20, 20, 20), -1)
            cv2.putText(frame, txt, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        b3 = ball3d.get(i)
        draw_minimap(frame, pxy, teams, None if b3 is None else b3[:2], origin=(w - 160, 30))
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
