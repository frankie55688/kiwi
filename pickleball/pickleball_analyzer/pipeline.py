"""整條分析管線：影片 → 偵測/追蹤 → 3D 球路與事件 → 規則與統計 → replay.json。"""
from __future__ import annotations

import csv
import json
import os
import pickle
import time

import numpy as np

from . import analytics, video
from .calibrate import detect, line_image, refine
from .camera import Camera
from .court import COURT_CORNERS, FAR, NEAR, Court
from .events import estimate_noise_px, reconstruct
from .physics import cubic
from .vision import Tracks, track

TEAM_COLORS = {NEAR: "#ff3d8b", FAR: "#3ee6c0"}


def analyze(
    video_path: str,
    court: Court | None = None,
    out_dir: str | None = None,
    detector: str = "auto",
    names: list[str] | None = None,
    title: str = "Pickleball replay",
    annotate: bool = False,
    focal: float | None = None,
    verbose: bool = True,
    fps: float | None = None,
    track_cache: str | None = None,
    rally_scoring: bool = False,
    workers: int | None = None,
    progress=None,
) -> dict:
    """影片 → 分析結果（dict，與 replay.json 內容相同）。

    court：影像中的球場四角（原始影片的像素座標）；沒給就自動從球場線找。
    progress(stage, fraction)：stage 為 "track" | "decode" | "done"。
    """
    t_start = time.time()
    report = progress or (lambda *_: None)
    say = print if verbose else (lambda *_: None)
    info = video.probe(video_path, fps)
    court, camera, cal = calibrate_video(info, court, focal)
    if cal:
        say(f"      球場校正：{cal.support * 100:.0f}% 的球場線吻合，誤差 {cal.error_px:.2f}px")
    cadence = f"（檔案 {info.file_fps:.2f} fps，含重複幀）" if info.ratio < 1 else ""
    say(f"[1/4] 約 {info.n} 幀，{info.fps:.2f} fps{cadence}，{info.size[0]}x{info.size[1]}；"
        f"相機 f={camera.focal:.0f}px，位置 {np.round(camera.center, 1)} ft")
    trk = None
    if track_cache and os.path.exists(track_cache):
        with open(track_cache, "rb") as fh:
            trk = pickle.load(fh)
    if not isinstance(trk, Tracks):
        trk = track(info, court, detector, workers, lambda f: report("track", f))
        if track_cache:
            with open(track_cache, "wb") as fh:
                pickle.dump(trk, fh)
    seen = np.isfinite(trk.ball[~trk.dup, 0]).mean()
    say(f"[2/4] 追蹤完成（{trk.detector}）：球可見 {seen * 100:.0f}%，雜訊 {estimate_noise_px(trk.ball):.2f}px，"
        f"球員 {len(trk.feet)} 位，重複幀 {int(trk.dup.sum())}")
    result = analyze_tracks(camera, court.undistort(trk.ball), trk.feet, trk.fps, names=names, rally_scoring=rally_scoring, workers=workers,
                            progress=lambda f: report("decode", f))
    result["meta"] = {"title": title, "video": os.path.basename(video_path), "fps": round(info.fps, 3), "frames": trk.n,
                      "image_size": list(info.size), "units": "ft", "court": {"width": 20, "length": 44, "net_y": 22, "nvz": 7},
                      "camera": {"focal_px": round(camera.focal, 1), "center_ft": np.round(camera.center, 2).tolist(),
                                 "P": np.round(camera.P / np.linalg.norm(camera.P[2, :3]), 6).tolist()},
                      "detector": trk.detector, "ball_visible": round(float(seen), 3),
                      "processing_s": round(time.time() - t_start, 1)}
    say(f"[3/4] 3D 重建：{len(result['rallies'])} 回合，{sum(len(r['shots']) for r in result['rallies'])} 拍")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "replay.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        write_events_csv(result, os.path.join(out_dir, "shots.csv"))
        from .viewer import write_viewer

        write_viewer(result, os.path.join(out_dir, "viewer.html"))
        if annotate:
            from .visualize import annotate_video

            annotate_video(info, trk, court, result, os.path.join(out_dir, "annotated.mp4"))
    report("done", 1.0)
    say(f"[4/4] 完成（{time.time() - t_start:.1f}s）" + (f" → {out_dir}" if out_dir else ""))
    return result


def calibrate_video(info: video.VideoInfo, court: Court | None = None, focal: float | None = None):
    """球場校正。court：手動指定的角點（原始影片像素），會再用球場線微調；None = 全自動。回傳 (Court, Camera, Calibration|None)。"""
    clean = np.median(np.stack(video.sample(info, 32)), axis=0).astype(np.uint8)
    if court is None:
        cal = detect(clean)
        return cal.court, cal.camera, cal
    court = court.scaled(info.scale)
    camera = Camera(court, info.size, focal=focal * info.scale if focal else None)
    if focal is None:
        cal = refine(line_image(clean), camera)
        moved = np.abs(cal.court.to_image(COURT_CORNERS) - court.to_image(COURT_CORNERS)).max()
        if cal.reliable and moved < 0.03 * info.size[0]:  # 線夠清楚、又沒有跑掉，就相信微調的結果
            return cal.court, cal.camera, cal
    return court, camera, None


def analyze_tracks(camera: Camera, traj: np.ndarray, feet: dict[int, np.ndarray], fps: float, names=None,
                   rally_scoring: bool = False, workers: int | None = None, progress=None) -> dict:
    """已有球與球員軌跡時的後半段：3D 解碼 → 規則 → 統計。"""
    tracks = [t for t in reconstruct(camera.P, traj, fps, feet, workers=workers, progress=progress) if analytics.is_rally(t)]
    rallies = [analytics.build_rally(t, feet, fps) for t in tracks]
    analytics.score_match(rallies, rally_scoring)
    stats = analytics.player_stats(rallies, feet, fps)
    # 依隊伍與左右位置排名字：近端左、近端右、遠端左、遠端右
    order = sorted(stats, key=lambda p: (stats[p]["team"] != NEAR, (stats[p]["avg_position"] or [0, 0])[0]))
    names = names or [f"Player {c}" for c in "ABCDEFGH"]
    players = [{"id": int(pid), "name": names[k] if k < len(names) else f"P{pid}", "team": stats[pid]["team"],
                "color": TEAM_COLORS.get(stats[pid]["team"], "#ffffff")} for k, pid in enumerate(order)]
    ball = []
    for k, t in enumerate(tracks):
        for f in t.flights:
            c, _ = cubic(f)
            ball.append({"rally": k, "t0": round(f.t0, 4), "t1": round(f.t1, 4), "c": np.round(c, 4).tolist(),
                         "rmse_px": round(f.rmse_px, 2)})
    return {
        "players": players,
        "rallies": rallies,
        "player_stats": {str(k): v for k, v in stats.items()},
        "team_stats": analytics.team_stats(rallies),
        "summary": analytics.summary(rallies),
        "ball": ball,
        "player_tracks": {str(p): [[f, *np.round(xy[f], 2).tolist()] for f in range(0, len(xy), 2) if np.isfinite(xy[f, 0])]
                          for p, xy in feet.items()},
    }


CSV_FIELDS = ["n", "t", "player", "type", "speed_mph", "speed_sd_mph", "net_clearance_in", "apex_ft", "volley", "off_kitchen_ft",
              "incoming_mph", "reaction_s", "contact_x", "contact_y", "contact_z", "landing_x", "landing_y", "landing_zone", "result"]


def write_events_csv(result: dict, path: str):
    names = {p["id"]: p["name"] for p in result["players"]}
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rally"] + CSV_FIELDS)
        for ri, r in enumerate(result["rallies"], 1):
            for s in r["shots"]:
                d = {**s, "player": names.get(s["player"], s["player"]), "contact_x": s["contact"][0], "contact_y": s["contact"][1],
                     "contact_z": s["contact"][2], "landing_x": s["landing"] and s["landing"][0], "landing_y": s["landing"] and s["landing"][1]}
                w.writerow([ri] + ["" if d[k] is None else d[k] for k in CSV_FIELDS])
