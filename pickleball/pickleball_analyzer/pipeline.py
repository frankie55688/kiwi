"""整條分析管線：影片 → 偵測/追蹤 → 3D 球路與事件 → 規則與統計 → replay.json。"""
from __future__ import annotations

import csv
import json
import os
import pickle
import time

import cv2
import numpy as np

from . import analytics, hitter, match, motion, pose, sound, video
from .camera import Camera
from .court import NEAR, TEAM_COLORS, Court
from .decoder import kink_score
from .events import estimate_noise_px, noise_by_camera, player_sides, reconstruct, visible_runs
from .physics import cubic
from .sync import apart, estimate_delays, recall, to_world_time
from .view import find_views
from .vision import Tracks, track
from .visualize import annotate_video, court_image, tracking_image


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
    start: float = 0.0,
    end: float | None = None,
    skeletons: bool = True,
    preview=None,
    known: list | None = None,
) -> dict:
    """影片 → 分析結果（dict，與 replay.json 內容相同）。start、end：只分析這一段（秒）。

    court：影像中的球場四角（原始影片的像素座標）；沒給就自動從球場線找。
    progress(stage, fraction)：stage 為 "track" | "pose" | "decode" | "done"。
    preview(image)：分析途中拿到幾張預覽圖（球場校正、追蹤結果）。
    skeletons：要不要量每個人每一刻的動作，3D 動畫才用得到。不量的話快很多：分不清楚是誰打的那幾拍，才回去看那一瞬間（見 hitter.py）。
    known：同一支影片的其他片段分析過的話，那時量到的機位時間差，[sync.remember(result["meta"]), …]。
    """
    t_start = time.time()
    report = progress or (lambda *_: None)
    say = print if verbose else (lambda *_: None)
    info = video.probe(video_path, fps, start=start, end=end)
    scene = find_views(video.sample(info, int(np.clip(info.n / info.rate, 72, 160))), court and Court(info.to_analysis(court.image_corners)),
                       focal * info.scale if focal else None)
    main = scene.views[0]
    cal, camera = main.cal, main.cal.camera
    report("track", 0.02)
    if preview:
        for v in scene.views:
            preview(court_image(v.clean, v.cal.court))
    cadence = f"（檔案 {info.file_fps:.2f} fps，含重複幀）" if info.ratio < 1 else ""
    say(f"[1/4] 約 {info.n} 幀，{info.fps:.2f} fps{cadence}，{info.size[0]}x{info.size[1]}；"
        f"相機 f={camera.focal:.0f}px，位置 {np.round(camera.center, 1)} ft")
    if cal.support:
        say(f"      球場校正：{cal.support * 100:.0f}% 的球場線吻合，誤差 {cal.error_px:.2f}px"
            + ("" if main.share > 0.97 else f"；主鏡頭佔 {main.share * 100:.0f}%") + ("" if main.static else "；相機會移動，逐幀對齊"))
    for v in scene.views[1:]:
        say(f"      另一個機位：佔 {v.share * 100:.0f}%，位置 {np.round(v.cal.camera.center, 1)} ft，{v.cal.support * 100:.0f}% 的球場線吻合")
    trk = None
    if track_cache and os.path.exists(track_cache):
        with open(track_cache, "rb") as fh:
            trk = pickle.load(fh)
    if not isinstance(trk, Tracks) or getattr(trk, "cam", None) is None:
        trk = track(info, scene, detector, workers, lambda f: report("track", f), known=known)
    pad = int(0.5 * trk.fps)
    spans = [(a - pad, b + pad) for a, b in visible_runs(trk.ball, int(trk.fps), int(1.2 * trk.fps), cam=trk.cam, jumps=getattr(trk, "jumps", ()))]

    def look(ask=None):
        """看骨架。ask：只看這幾格的這幾個人。"""
        try:
            return pose.detect(info, trk, spans if ask is None else [], workers=workers, progress=None if ask else lambda f: report("pose", f), watch=preview and _snapshots(trk, preview), ask=ask)
        except (OSError, RuntimeError, ValueError, cv2.error) as e:  # 沒有模型、不能下載
            say(f"      略過骨架：{str(e)[:160]}")

    fresh = skeletons and getattr(trk, "skeletons", None) is None
    if fresh:
        trk.skeletons = seen.result() if (seen := look()) else {}
    if track_cache and (fresh or not os.path.exists(track_cache)):
        with open(track_cache, "wb") as fh:
            pickle.dump(trk, fh)
    strength = sound.listen(video_path, info.start_s, info.start_s + info.n / info.rate)
    result = finish(info, scene, trk, names, title, rally_scoring, workers, lambda f: report("decode", f), say, skeletons, strength, known, look)
    result["meta"]["processing_s"], result["meta"]["animated"] = round(time.time() - t_start, 1), skeletons
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "replay.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
        write_events_csv(result, os.path.join(out_dir, "shots.csv"))
        from .viewer import write_viewer

        write_viewer(result, os.path.join(out_dir, "viewer.html"))
        if annotate:
            annotate_video(info, trk, result, os.path.join(out_dir, "annotated.mp4"))
    report("done", 1.0)
    say(f"[4/4] 完成（{time.time() - t_start:.1f}s）" + (f" → {out_dir}" if out_dir else ""))
    return result


def finish(info: video.VideoInfo, scene, trk: Tracks, names=None, title: str = "", rally_scoring: bool = False, workers: int | None = None,
           progress=None, say=lambda *_: None, skeletons: bool = True, strength: np.ndarray | None = None, known: list | None = None, look=None, dress: bool = True) -> dict:
    """追蹤結果 → 分析結果（3D 解碼、規則、統計，加上影片與相機的資訊）。strength：sound.listen() 的結果，用來對時與核對每一拍。
    known：同一支影片的其他片段量到的機位時間差，[sync.remember(meta), …]。look：見 _drive。
    dress：只有一個回合時，也看每個人穿什麼（之後要合併成整場比賽，靠這個認人）。"""
    return _drive(finishing(info, scene, trk, names, title, rally_scoring, workers, progress, say, skeletons, strength, known, dress), look)


def _drive(steps, look=None):
    """把會停下來問「請看這幾格的這幾個人」的步驟跑完：步驟給 (看什麼, {幀: [球員]})，look({幀: [球員]}) 回 pose.Crops；不能看就回 None。
    手機上看畫面要等，所以拆成一步一步。"""
    got = None
    while True:
        try:
            _, ask = steps.send(got)
        except StopIteration as e:
            return e.value
        got = look(ask) if look else None


def finishing(info: video.VideoInfo, scene, trk: Tracks, names=None, title: str = "", rally_scoring: bool = False, workers: int | None = None,
              progress=None, say=lambda *_: None, skeletons: bool = True, strength: np.ndarray | None = None, known: list | None = None, dress: bool = True):
    """finish() 的每一步，見 _drive。"""
    cal = scene.views[0].cal
    seen = np.isfinite(trk.ball[~trk.dup, 0]).mean() if (~trk.dup).any() else 0.0
    say(f"[2/4] 追蹤完成（{trk.detector}）：球可見 {seen * 100:.0f}%，雜訊 {estimate_noise_px(trk.ball):.2f}px，"
        f"球員 {len(trk.feet)} 位，重複幀 {int(trk.dup.sum())}")
    parts = match.stretches(visible_runs(trk.ball, int(trk.fps), int(1.2 * trk.fps), cam=trk.cam, jumps=getattr(trk, "jumps", ())), trk.cam, trk.fps)
    if skeletons and trk.skeletons:
        worn = {p: list(zip(q.worn, q.wear)) for p, q in trk.skeletons.items() if getattr(q, "worn", None) is not None}
    else:
        ask = match.glimpses(parts, trk) if trk.boxes and (dress or len(parts) > 1) else {}
        got = (yield "wear", ask) if ask else None
        worn = got.wear if got else {}
    if len(parts) > 1 and (n := match.straighten(trk, parts, worn)):
        say(f"      回合之間有 {n} 次把同一隊的兩個人接反了，已經照穿著換回來")
    cams = [Camera(c, info.size, focal=v.cal.camera.focal) for c, v in zip(trk.courts, scene.views)]
    flat = np.full_like(trk.ball, np.nan)  # 去除各機位的鏡頭變形
    for k, c in enumerate(trk.courts):
        flat[trk.cam == k] = c.undistort(trk.ball[trk.cam == k])
    result = yield from _analyzing(cams, flat, trk.feet, trk.fps, names=names, rally_scoring=rally_scoring, workers=workers,
                                   progress=progress, cam=trk.cam, skeletons=trk.skeletons if skeletons else None,
                                   boxes=trk.boxes, foot_sd=0.07 if trk.detector == "motion" else 0.35, strength=strength, jumps=getattr(trk, "jumps", ()),
                                   known={**(getattr(trk, "late", None) or {}), **recall(known, [c.center for c in cams], trk.fps)})
    delays, view, sure = result.pop("sync")
    result["wear"] = {str(p): w for p, q in worn.items() if (w := pose.outfit(np.array([v for _, v in q])))}  # 合併整場比賽時，靠穿著認出同一個人
    for p in result["players"]:
        if w := result["wear"].get(str(p["id"])):
            p["wear"] = [pose.swatch(q) for q in w]
    cuts = np.r_[0, np.where(np.diff(view))[0] + 1]
    for k in np.where(np.abs(delays) >= 0.5)[0]:
        say(f"      機位 {k} 比主機位慢 {delays[k] / trk.fps:.2f} 秒，已對齊")
    jumps = [round(float(g / trk.fps), 3) for g in getattr(trk, "jumps", ())]
    if jumps:
        say(f"      影片剪輯過，有 {len(jumps)} 處直接跳到別的時間（{'、'.join(f'{t:.1f}' for t in jumps[:8])}{'…' if len(jumps) > 8 else ''} 秒），前後分開分析")
    result["meta"] = {"title": title, "video": os.path.basename(info.path), "fps": round(trk.fps, 3), "frames": trk.n,
                      "image_size": list(info.size), "source": {"size": list(info.source), "crop": list(info.crop) if info.crop else None, "start_s": round(info.start_s, 3)},
                      "units": "ft", "court": {"width": 20, "length": 44, "net_y": 22, "nvz": 7},
                      "cameras": [{"focal_px": round(c.focal, 1), "center_ft": np.round(c.center, 2).tolist(),
                                   "P": np.round(c.P / np.linalg.norm(c.P[2, :3]), 6).tolist(), "k1": round(c.lens.k1, 5) if c.lens else 0.0,
                                   "delay_s": round(float(delays[k] / trk.fps), 4),  # 影片時間 = 回放時間 + delay_s
                                   **({"synced": bool(sure[k] and all(getattr(trk, "placed", None) or [True]))} if len(cams) > 1 else {}),  # 方向和 delay_s 都有把握，別的片段可以沿用
                                   "share": round(float((trk.cam == k).mean()), 3), "lines_matched": round(v.cal.support, 3)}
                                  for k, (c, v) in enumerate(zip(cams, scene.views))],
                      "cuts": [[round(float(g / trk.fps), 3), int(view[g])] for g in cuts],  # [時間, 機位]；-1 = 重播、特寫
                      "detector": trk.detector, "ball_visible": round(float(seen), 3),
                      "calibration": {"lines_matched": round(cal.support, 3), "error_px": None if np.isnan(cal.error_px) else round(cal.error_px, 2)},
                      "shown": shown(trk.cam, trk.fps), "moves": moves(trk.moves, trk.cam, trk.size),
                      **({"jumps": jumps} if jumps else {}),  # 影片的第幾秒直接跳到別的時間（剪輯過）
                      "live_view": round(float((trk.cam >= 0).mean()), 3), "camera_moves": bool(trk.moves)}
    say(f"[3/4] 3D 重建：{len(result['rallies'])} 回合，{sum(len(r['shots']) for r in result['rallies'])} 拍")
    if heard := sound.verify(result, strength):
        say(f"      擊球聲：{heard['of']} 拍裡聽得到 {heard['heard']} 拍（隨便挑時刻只會碰巧對上 {heard['chance'] * 100:.0f}%）")
    return result


def shown(cam: np.ndarray, fps: float) -> list[list]:
    """影片的每一段是哪個機位拍的：[影片時間, 機位]（−1 = 重播、特寫）。分界放在兩幀正中間，拿影片的時間來查就不會差一格。"""
    g = np.r_[0, np.where(np.diff(cam))[0] + 1]
    return [[round(max(0.0, (float(q) - 0.5) / fps), 4), int(cam[q])] for q in g]


def moves(raw: dict, cam: np.ndarray, size, tol: float = 0.3) -> list[list] | None:
    """相機晃動或轉動時，每一幀要怎麼搬才會對齊參考畫面：[幀, 四個角各移動多少（0.1 像素；左上、右上、右下、左下）]，兩筆之間直線內插。
    相機沒有動就是 None。"""
    if not raw:
        return None
    w, h = size
    corner = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]])
    out = []
    for run in np.split(np.arange(len(cam)), np.where(np.diff(cam))[0] + 1):
        if cam[run[0]] < 0:
            continue
        q = np.stack([np.asarray(raw.get(int(g), np.eye(3)), float) @ corner.T for g in run])  # n × 3 × 4
        d = ((q[:, :2] / q[:, 2:]).transpose(0, 2, 1) - corner[:, :2]).reshape(len(run), 8)
        a = 0
        out.append([int(run[0]), *np.round(d[0] * 10).astype(int).tolist()])
        while a < len(run) - 1:  # 能用直線帶過的就不必每一幀都記
            b = min(a + 1, len(run) - 1)
            while b < min(a + 24, len(run) - 1):
                u = np.arange(1, b + 1 - a)[:, None] / (b + 1 - a)
                if np.abs(d[a] * (1 - u) + d[b + 1] * u - d[a + 1:b + 1]).max() > tol:
                    break
                b += 1
            a = b
            out.append([int(run[a]), *np.round(d[a] * 10).astype(int).tolist()])
    return out


def _snapshots(trk: Tracks, preview, every: float = 2.5, most: int = 24):
    """挑幾個看得到球的瞬間，把追蹤結果畫出來。"""
    state = {"next": 0, "count": 0}
    gap = max(int(every * trk.fps), int(np.isfinite(trk.ball[:, 0]).sum() / most))

    def watch(g, frame):
        if g >= state["next"] and state["count"] < most and np.isfinite(trk.ball[g, 0]):
            state.update(next=g + gap, count=state["count"] + 1)
            preview(tracking_image(frame, trk, g))

    return watch


def analyze_tracks(*args, look=None, **options) -> dict:
    """已有球與球員軌跡時的後半段：3D 解碼 → 規則 → 統計。參數見 _analyzing，look 見 _drive。"""
    return _drive(_analyzing(*args, **options), look)


def _analyzing(camera: Camera | list[Camera], traj: np.ndarray, feet: dict[int, np.ndarray], fps: float, names=None,
               rally_scoring: bool = False, workers: int | None = None, progress=None, cam: np.ndarray | None = None,
               skeletons: dict | None = None, boxes: dict | None = None, foot_sd: float = 0.07, strength: np.ndarray | None = None, known: dict | None = None, jumps=()):
    """多機位時 camera 是清單，cam 是每一幀的機位。
    skeletons、boxes：pose.detect() 的結果與球員外框（有的話，擊球者與擊球點會準很多）。foot_sd：腳的位置誤差 (ft)。
    strength：錄音（sound.listen() 的結果），看不出機位之間的時間差時會用到。known：{(i, j): 機位 j 比 i 慢幾幀}，已經有把握的時間差。
    jumps：影片直接跳到別的時間，跳過去之後的第一幀們（見 vision.find_jumps）。"""
    cams = list(camera) if isinstance(camera, (list, tuple)) else [camera]
    P = np.stack([c.P for c in cams])
    cam = np.zeros(len(traj), int) if cam is None else np.asarray(cam, int)
    delays, late, sure, jumps = np.zeros(len(P)), None, [True] * len(P), sorted(jumps)
    if len(P) > 1:  # 各攝影機的傳輸延遲不同：先換算到同一個時鐘
        traj = np.where((cam >= 0)[:, None], traj, np.nan)
        delays = estimate_delays(P, traj, apart(cam, jumps), fps, noise_by_camera(traj, cam, len(P)), strength=strength, feet=feet,
                                 known=known, sure=sure, workers=workers)
    n, filmed, swings, bodies, hands, toes = len(traj), cam, {}, {}, {}, {}
    if skeletons:
        bodies = pose.lift(skeletons, cams, [c.court for c in cams], cam, boxes, fps, delays, n / fps, jumps=jumps)
    if np.any(np.abs(delays) >= 0.25):
        was = cam
        cam, late, traj, feet, src = to_world_time(delays, cam, traj, feet)
        for i, g in enumerate(jumps):
            jumps[i] = w = int(np.clip(g - round(delays[max(was[g], 0)]), 1, n - 1))
            old = w + np.where((src[w:w + int(fps)] >= 0) & (src[w:w + int(fps)] < g))[0]  # 比較慢的機位，跳接前的最後幾幀會排到跳接之後
            cam[old], traj[old] = was[g], np.nan
    if bodies:
        sigma = noise_by_camera(traj, cam, len(P))[np.maximum(cam, 0)]
        take = np.searchsorted(jumps, np.arange(n), "right")
        hands = pose.paddle_hands(bodies, P, cam, traj, kink_score(traj, 0, n - 3, fps, sigma, cam + len(P) * take), fps)
        swings = {p: pose.swing(b, hands[p], n, fps, P, cam) for p, b in bodies.items()}
        sides = player_sides(feet)
        toes = {p: pose.front_toe(b, n, fps, sides.get(p) == NEAR) for p, b in bodies.items()}
        for p in swings:
            swings[p]["toe"], swings[p]["toe_sd"] = toes[p]
        feet = {p: np.where(np.isfinite(q := pose.feet_on_grid(bodies[p], n, fps)), q, xy) if p in bodies else xy for p, xy in feet.items()}
    tracks = [t for t in reconstruct(P, traj, fps, feet, workers=workers, progress=progress, cam=cam, late=late, swings=swings, jumps=jumps)
              if analytics.is_rally(t)]
    if boxes:  # 同一隊的兩個人都在球旁邊：回去看那一瞬間，誰的手在打
        doubts = hitter.beside(tracks, cams, filmed, delays, boxes, fps, player_sides(feet))
        got = None if skeletons or not doubts else (yield "hands", hitter.moments(doubts, filmed))
        hitter.settle(doubts, hitter.known(doubts, skeletons) if skeletons else got.looks() if got else {}, fps)
    rallies = [analytics.build_rally(t, feet, fps, toes, foot_sd) for t in tracks]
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
        "tactics": analytics.tactics(rallies),
        "summary": analytics.summary(rallies),
        "ball": ball,
        "player_tracks": {str(p): [[f, *np.round(xy[f], 2).tolist()] for f in range(0, len(xy), 2) if np.isfinite(xy[f, 0])]
                          for p, xy in feet.items()},
        "poses": pose.pack(motion.refine(bodies, cams, hands, [s for r in rallies for s in r["shots"]]), hands, True) if bodies else None,
        "sync": (delays, cam, sure),
    }


CSV_FIELDS = ["n", "t", "player", "type", "tactic", "speed_mph", "speed_sd_mph", "net_clearance_in", "apex_ft", "volley", "off_kitchen_ft",
              "incoming_mph", "reaction_s", "contact_x", "contact_y", "contact_z", "landing_x", "landing_y", "landing_zone", "result", "sound_ms"]


def write_events_csv(result: dict, path: str):
    names = {p["id"]: p["name"] for p in result["players"]}
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rally"] + CSV_FIELDS)
        for ri, r in enumerate(result["rallies"], 1):
            tags = analytics.tactic_tags(r)
            for s in r["shots"]:
                d = {**s, "tactic": " ".join(tags.get(s["n"], [])), "player": names.get(s["player"], s["player"]), "contact_x": s["contact"][0], "contact_y": s["contact"][1],
                     "contact_z": s["contact"][2], "landing_x": s["landing"] and s["landing"][0], "landing_y": s["landing"] and s["landing"][1]}
                w.writerow([ri] + ["" if d.get(k) is None else d[k] for k in CSV_FIELDS])
