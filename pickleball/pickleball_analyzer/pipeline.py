"""整條分析管線：影片 → 偵測/追蹤 → 3D 球路與事件 → 規則與統計 → replay.json。"""
from __future__ import annotations

import csv
import json
import os
import time

import cv2
import numpy as np

from . import analytics
from .camera import Camera
from .court import FAR, NEAR, Court
from .detection import BallDetector, SurfaceModel, foreground_mask, make_player_detector, sample_frames
from .events import estimate_noise_px, reconstruct
from .tracking import BallTracker, PlayerTracker

TEAM_COLORS = {NEAR: "#ff3d8b", FAR: "#3ee6c0"}


def analyze(
    video_path: str,
    court: Court | None = None,
    out_dir: str | None = None,
    player_detector: str = "motion",
    names: list[str] | None = None,
    title: str = "Pickleball replay",
    annotate: bool = False,
    focal: float | None = None,
    drag: float = 0.3,
    verbose: bool = True,
    fps_override: float | None = None,
    track_cache: str | None = None,
) -> dict:
    t_start = time.time()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片 {video_path}")
    fps = fps_override or measure_fps(cap) or cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if court is None:
        ok, f0 = cap.read()
        court = Court.auto_detect(f0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    camera = Camera(court, (W, H), focal=focal)
    if verbose:
        print(f"[1/4] 相機校正：f={camera.focal:.0f}px，相機位置 {np.round(camera.center, 1)} ft")

    import pickle

    if track_cache and os.path.exists(track_cache):
        with open(track_cache, "rb") as fh:
            cached = pickle.load(fh)
        traj, n_frames, n_dup = cached["traj"], cached["n_frames"], cached["n_dup"]
        p_trk = PlayerTracker(court)
        p_trk.history = cached["history"]
        cap.release()
    else:
        samples = sample_frames(video_path)
        background = np.median(np.stack(samples), axis=0).astype(np.uint8)
        surface = SurfaceModel(samples, court) if player_detector != "yolo" else None
        del samples
        ball_det = BallDetector()
        p_det = make_player_detector(player_detector, court, background, surface)
        p_trk = PlayerTracker(court)
        b_trk = BallTracker()
        idx, prev, n_dup = 0, None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # 螢幕錄影/轉檔常有重複幀：球位置屬於上一個時間點，視為缺測
            dup = prev is not None and cv2.absdiff(frame, prev).max() < 12
            prev = frame
            fg = foreground_mask(frame, background)
            cands, bmask = ball_det.detect(frame, fg)
            if dup:
                n_dup += 1
                b_trk.missing += 1
            else:
                b_trk.update(idx, cands)
            p_trk.update(idx, p_det.detect(frame, fg, bmask))
            idx += 1
        cap.release()
        n_frames = idx
        traj = b_trk.trajectory(n_frames)
        if track_cache:
            with open(track_cache, "wb") as fh:
                pickle.dump({"traj": traj, "n_frames": n_frames, "n_dup": n_dup, "history": p_trk.history}, fh)
    if verbose:
        print(f"[2/4] 追蹤完成：{n_frames} 幀，球可見 {np.mean(~np.isnan(traj[:, 0])) * 100:.0f}%，"
              f"雜訊估計 {estimate_noise_px(traj):.2f}px，球員軌跡 {len(p_trk.history)} 條，重複幀 {n_dup}")

    def players_at(f):
        return [p for p in (p_trk.position(pid, f, max_gap=20) for pid in p_trk.history) if p is not None]

    rally_tracks = reconstruct(camera.P, traj, fps, drag_c=drag, players_at=players_at)
    players = {pid: {"pos": (lambda f, pid=pid: p_trk.position(pid, f))} for pid in p_trk.history}
    rallies = [analytics.build_rally(rt, players, fps, partial=(rt.start <= 2)) for rt in rally_tracks]
    rallies = [r for r in rallies if r["shots"]]
    analytics.score_match(rallies)
    if verbose:
        print(f"[3/4] 3D 重建：{len(rallies)} 回合，{sum(len(r['shots']) for r in rallies)} 拍")

    pstats = analytics.player_stats(rallies, p_trk.history, fps)
    # 依隊伍與左右位置排名字：近端左、近端右、遠端左、遠端右
    order = sorted(pstats, key=lambda p: (pstats[p]["team"] != NEAR,
                                          (pstats[p]["avg_position"] or [0, 0])[0]))
    names = names or [f"Player {c}" for c in "ABCD"]
    player_list = []
    for k, pid in enumerate(order):
        team = pstats[pid]["team"]
        player_list.append({"id": int(pid), "name": names[k] if k < len(names) else f"P{pid}",
                            "team": team, "color": TEAM_COLORS.get(team, "#ffffff")})

    ball_segments, ball3d = [], {}
    for rt in rally_tracks:
        for s in rt.segments:
            ball_segments.append({"start": int(s.start), "end": int(s.end), "t0": round(s.t0, 4),
                                  "p0": np.round(s.p0, 4).tolist(), "v0": np.round(s.v0, 4).tolist(),
                                  "a": np.round(s.a, 4).tolist(), "rmse_px": round(s.rmse_px, 2)})
            for f in range(s.start, s.end + 1):
                ball3d[f] = s.pos(f / fps)
    tracks = {}
    for pid, hist in p_trk.history.items():
        tracks[str(pid)] = [[int(f), round(v[0], 2), round(v[1], 2)] for f, v in sorted(hist.items()) if f % 2 == 0]

    result = {
        "meta": {"title": title, "video": os.path.basename(video_path), "fps": fps, "frames": n_frames,
                 "image_size": [W, H], "units": "ft", "court": {"width": 20, "length": 44, "net_y": 22,
                                                                "nvz": 7},
                 "camera": {"focal_px": round(camera.focal, 1), "center_ft": np.round(camera.center, 2).tolist()},
                 "processing_s": round(time.time() - t_start, 1)},
        "players": player_list,
        "rallies": rallies,
        "player_stats": {str(k): v for k, v in pstats.items()},
        "summary": analytics.summary(rallies),
        "ball_segments": ball_segments,
        "player_tracks": tracks,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "replay.json"), "w") as f:
            json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        write_events_csv(result, os.path.join(out_dir, "shots.csv"))
        from .viewer import write_viewer

        write_viewer(result, os.path.join(out_dir, "viewer.html"))
        if annotate:
            from .visualize import annotate_video

            annotate_video(video_path, os.path.join(out_dir, "annotated.mp4"), court, result, traj,
                           p_trk.history, ball3d)
    if verbose:
        print(f"[4/4] 完成（{time.time() - t_start:.1f}s）" + (f" → {out_dir}" if out_dir else ""))
    return result


def measure_fps(cap, n: int = 40) -> float | None:
    """由幀時間戳計算真實幀率（容器回報的平均 fps 對可變幀率影片常常不準）。"""
    ts = []
    for _ in range(n):
        if not cap.grab():
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    d = np.diff(ts)
    d = d[d > 0]
    if len(d) < 5:
        return None
    return float(1000.0 / np.median(d))


def write_events_csv(result: dict, path: str):
    names = {p["id"]: p["name"] for p in result["players"]}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rally", "shot", "time_s", "player", "type", "speed_mph", "net_clearance_in",
                    "apex_ft", "volley", "off_kitchen_ft", "landing_x", "landing_y", "landing_zone"])
        for ri, r in enumerate(result["rallies"], 1):
            for s in r["shots"]:
                lx, ly = s["landing"] if s["landing"] else ("", "")
                w.writerow([ri, s["n"], s["t"], names.get(s["player"], s["player"]), s["type"], s["speed_mph"],
                            s["net_clearance_in"], s["apex_ft"], s["volley"], s["off_kitchen_ft"], lx, ly,
                            s["landing_zone"]])
