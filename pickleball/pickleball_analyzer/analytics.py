"""比賽邏輯：把 3D 球路事件變成「擊球 (shot)」並套用匹克球規則與統計。

每一拍輸出：擊球者、擊球種類、球速 (mph)、過網高度 (in)、最高點、
落點與界內外、擊球者與廚房線距離 (ft OFF KITCHEN)；
每回合輸出：勝方、原因（致勝球/出界/掛網/廚房犯規/雙彈跳/發球失誤）與比分。
"""
from __future__ import annotations

import numpy as np

from .court import (
    COURT_WIDTH,
    FAR,
    NEAR,
    NET_HEIGHT_CENTER,
    NET_HEIGHT_POST,
    NET_Y,
    NVZ_DEPTH,
    in_bounds,
    in_kitchen,
    other_side,
    service_box,
    side_of,
    zone_of,
)
from .events import RallyTrack

FTPS_TO_MPH = 3600 / 5280
FAST_MPH = 30.0


def net_height_at(x: float) -> float:
    """網高（ft）：中央 34"，往兩側柱子線性增加到 36"。"""
    frac = min(1.0, abs(x - COURT_WIDTH / 2) / (COURT_WIDTH / 2 + 1))
    return NET_HEIGHT_CENTER + (NET_HEIGHT_POST - NET_HEIGHT_CENTER) * frac


def kitchen_distance(foot_y: float, side: str) -> float:
    """擊球者腳點到自己廚房線的距離（ft），正值 = 在廚房線後方，負值 = 踩進廚房。"""
    line = NET_Y + NVZ_DEPTH if side == NEAR else NET_Y - NVZ_DEPTH
    return (foot_y - line) if side == NEAR else (line - foot_y)


def _net_crossing(rt: RallyTrack, f0: int, f1: int):
    """在 [f0, f1] 幀之間找球越過網子 (y=22) 的時刻，回傳 (高度餘裕 in, x)。"""
    for seg in rt.segments:
        if seg.end <= f0 or seg.start >= f1:
            continue
        ts = np.linspace(max(seg.start, f0), min(seg.end, f1), 80) / seg.fps
        ps = seg.pos(ts)
        d = ps[:, 1] - NET_Y
        idx = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        if len(idx):
            k = idx[0]
            w = d[k] / (d[k] - d[k + 1])
            p = ps[k] * (1 - w) + ps[k + 1] * w
            return float((p[2] - net_height_at(p[0])) * 12), float(p[0])
    return None, None


def _min_height(rt: RallyTrack, f0: int, f1: int) -> float:
    zs = []
    for seg in rt.segments:
        a, b = max(seg.start, f0), min(seg.end, f1)
        if b > a:
            zs.append(seg.pos(np.linspace(a, b, 20) / seg.fps)[:, 2].min())
    return float(min(zs)) if zs else np.inf


def _flight_speed(rt: RallyTrack, f0: int, f1: int) -> float:
    """擊球後到下一個事件的平均球速 (ft/s)：沿擬合弧線的路徑長 / 時間，比單點速度穩定。"""
    if f1 <= f0:
        return 0.0
    pts = []
    for seg in rt.segments:
        if seg.end <= f0 or seg.start >= f1:
            continue
        ts = np.linspace(max(seg.start, f0), min(seg.end, f1), 30) / seg.fps
        pts.append(seg.pos(ts))
    if not pts:
        return 0.0
    pts = np.vstack(pts)
    fps = rt.segments[0].fps
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() / ((f1 - f0) / fps))


def _apex(rt: RallyTrack, f0: int, f1: int) -> float:
    best = 0.0
    for seg in rt.segments:
        if seg.end <= f0 or seg.start >= f1:
            continue
        ts = np.linspace(max(seg.start, f0), min(seg.end, f1), 40) / seg.fps
        best = max(best, float(seg.pos(ts)[:, 2].max()))
    return best


def find_hitter(players: dict, frame: int, ball_xy, side: str, any_side: bool = False):
    """擊球方中離球最近的球員。players: id -> {"pos": callable(frame) -> xy|None}"""
    best, best_d = None, np.inf
    for pid, info in players.items():
        p = info["pos"](frame)
        if p is None:
            continue
        if not any_side and side_of(p[1]) != side and abs(p[1] - NET_Y) > 1.0:
            continue
        d = float(np.linalg.norm(np.asarray(p) - np.asarray(ball_xy)))
        if d < best_d:
            best, best_d = pid, d
    return best, best_d


def classify_shot(idx: int, volley: bool, speed: float, apex: float, foot_kd: float,
                  lands_kitchen: bool, prev: dict | None) -> str:
    if idx == 0:
        return "serve"
    if idx == 1:
        return "return"
    prev_fast = prev is not None and prev["speed_mph"] >= FAST_MPH
    prev_soft = prev is not None and prev["speed_mph"] < 20
    if apex > 12:
        return "lob"
    if volley:
        if prev_fast and speed >= FAST_MPH:
            return "counter"
        if prev_fast:
            return "block" if not lands_kitchen else "reset"
        if prev_soft and speed >= FAST_MPH and foot_kd < 3:
            return "speed-up"
        return "volley" if speed < FAST_MPH else "punch"
    if lands_kitchen:
        if foot_kd < 3:
            return "dink"
        if idx == 2:
            return "third-shot drop"
        return "reset" if prev_fast else "drop"
    if speed >= FAST_MPH:
        return "drive"
    return "groundstroke"


MAX_REACH_FT = 6.0


def validate_events(rt: RallyTrack, players: dict) -> None:
    """用球員位置與物理合理性檢查 3D 事件（就地修正 rt.events）。

    * 擊球點附近 MAX_REACH_FT 內沒有任何球員、或位置/高度不合理 → 不是擊球，刪除
    * 擊球點高度 < 0.5 ft → 視為落地
    """
    kept = []
    for ev in rt.events:
        if ev.kind == "hit":
            x, y, z = ev.pos
            if z < 0.5 and -2 <= x <= 22 and -3 <= y <= 47:
                ev.kind = "bounce"
                ev.pos = np.array([x, y, 0.0])
            elif not (-6 <= x <= 26 and -12 <= y <= 56 and -0.5 <= z <= 14):
                continue
            else:
                pid, d = find_hitter(players, ev.frame, ev.pos[:2], side_of(y), any_side=True)
                if pid is None or d > MAX_REACH_FT:
                    continue
        kept.append(ev)
    rt.events = kept


def build_rally(rt: RallyTrack, players: dict, fps: float, partial: bool = False) -> dict:
    """partial=True：影片從回合中途開始（第一幀球已在飛），不套用發球/雙彈跳規則。"""
    validate_events(rt, players)
    hits = [e for e in rt.events if e.kind in ("hit", "start")]
    shots = []
    for k, ev in enumerate(hits):
        nxt = hits[k + 1].frame if k + 1 < len(hits) else rt.end
        side = side_of(ev.pos[1])
        pid, dist = find_hitter(players, ev.frame, ev.pos[:2], side)
        foot = players[pid]["pos"](ev.frame) if pid is not None else None
        bounces = [b for b in rt.events if b.kind == "bounce" and ev.frame < b.frame <= nxt]
        prev_bounces = [b for b in rt.events if b.kind == "bounce" and
                        (hits[k - 1].frame if k else -1) < b.frame < ev.frame]
        f_end = bounces[0].frame if bounces else nxt
        speed = _flight_speed(rt, ev.frame, f_end) * FTPS_TO_MPH
        # 健全性：路徑速度不應遠大於「起點→終點直線距離 / 時間」（重建抖動會灌高路徑長）
        end_ev = next((e for e in rt.events if e.frame == f_end), None)
        if end_ev is not None and f_end > ev.frame:
            chord = np.linalg.norm(end_ev.pos - ev.pos) / ((f_end - ev.frame) / fps) * FTPS_TO_MPH
            speed = min(speed, 1.25 * chord + 3.0)
        speed = min(speed, 75.0)  # 職業比賽極限附近；超過幾乎一定是重建誤差
        clearance, _ = _net_crossing(rt, ev.frame, nxt)
        nxt_side = side_of(hits[k + 1].pos[1]) if k + 1 < len(hits) else None
        if clearance is not None and clearance < 0 and nxt_side is not None and nxt_side != side:
            clearance = None  # 球確實過網但重建出負的過網高度：數值不可靠，不顯示
        apex = _apex(rt, ev.frame, nxt)
        landing = bounces[0].pos[:2] if bounces else None
        lands_kitchen = landing is not None and in_kitchen(*landing) and side_of(landing[1]) != side
        foot_kd = kitchen_distance(foot[1], side) if foot is not None else None
        # 截擊：上一拍到這一拍之間沒有落地。漏偵測的落地會讓弧線在中途貼近地面，
        # 所以也要求重建的飛行最低點離地 > 0.5 ft，避免誤判截擊（進而誤判雙彈跳/廚房犯規）
        in_air_min = _min_height(rt, hits[k - 1].frame + 2, ev.frame - 2) if k > 0 else 0.0
        volley = k > 0 and not prev_bounces and in_air_min > 0.5
        shot = {
            "n": k + 1,
            "frame": int(ev.frame),
            "t": round(ev.frame / fps, 3),
            "player": pid,
            "side": side,
            "contact": [round(float(c), 2) for c in ev.pos],
            "foot": [round(float(c), 2) for c in foot] if foot is not None else None,
            "speed_mph": round(speed, 1),
            "net_clearance_in": None if clearance is None else round(clearance, 2),
            "in_air_min_ft": round(float(min(in_air_min, 99.0)), 2),
            "apex_ft": round(apex, 2),
            "volley": bool(volley),
            "off_kitchen_ft": None if foot_kd is None else round(float(foot_kd), 2),
            "landing": None if landing is None else [round(float(c), 2) for c in landing],
            "landing_zone": None if landing is None else zone_of(*landing),
            "landing_in": None if landing is None else bool(in_bounds(*landing)),
        }
        shot["type"] = classify_shot(k + (3 if partial else 0), volley, speed, apex, foot_kd if foot_kd is not None else 99,
                                     lands_kitchen, shots[-1] if shots else None)
        shots.append(shot)

    rally = {
        "start_frame": int(rt.start),
        "end_frame": int(rt.end),
        "duration_s": round((rt.end - rt.start) / fps, 2),
        "shots": shots,
        "partial": partial,
        "bounces": [{"frame": int(b.frame), "pos": [round(float(c), 2) for c in b.pos[:2]],
                     "zone": zone_of(*b.pos[:2]), "in": bool(in_bounds(*b.pos[:2]))}
                    for b in rt.events if b.kind == "bounce"],
    }
    rally.update(judge(rally, players))
    return rally


def judge(rally: dict, players: dict) -> dict:
    """套用規則決定勝負。回傳 {serving, winner, reason, faults}。"""
    shots, faults = rally["shots"], []
    if not shots:
        return {"serving": None, "winner": None, "reason": "no_shots", "faults": []}
    partial = rally.get("partial", False)
    serving = None if partial else shots[0]["side"]
    serve = shots[0]
    # 發球必須落在對角線發球區（廚房區含線算失誤）
    if not partial and serve["landing"] is not None:
        x0, x1, y0, y1 = service_box(other_side(serving), serve["contact"][0])
        lx, ly = serve["landing"]
        if not (x0 - 0.1 <= lx <= x1 + 0.1 and y0 - 0.1 <= ly <= y1 + 0.1):
            faults.append({"shot": 1, "side": serving, "type": "serve_fault"})
    # 拍數編號可信的前綴：一旦出現「兩拍之間落地兩次以上」或「同側連續擊球」，代表中間漏拍，
    # 後面的拍數就不可信，依拍數的規則（雙彈跳）不能再套用
    reliable = len(shots)
    for k in range(1, len(shots)):
        a, b = shots[k - 1], shots[k]
        nb = sum(1 for x in rally["bounces"] if a["frame"] < x["frame"] < b["frame"])
        if nb >= 2 or a["side"] == b["side"]:
            reliable = k
            break
    for s in ([] if partial else shots[1:min(3, reliable)]):  # 雙彈跳規則：接發與第三拍必須先落地
        # 證據要夠強才判：職業比賽幾乎不會犯這條，漏偵測一次落地遠比真的犯規常見
        if s["volley"] and s.get("in_air_min_ft", 0) > 1.5:
            faults.append({"shot": s["n"], "side": s["side"], "type": "two_bounce_fault"})
    for s in shots:
        if s["volley"] and s["off_kitchen_ft"] is not None and s["off_kitchen_ft"] < 0:
            faults.append({"shot": s["n"], "side": s["side"], "type": "kitchen_fault"})
    if faults:
        f = min(faults, key=lambda x: x["shot"])
        return {"serving": serving, "winner": other_side(f["side"]), "reason": f["type"], "faults": faults}
    last = shots[-1]
    after = [b for b in rally["bounces"] if b["frame"] > last["frame"]]
    if not after:
        return {"serving": serving, "winner": None, "reason": "unknown", "faults": []}
    # 只看「最後一拍之後的第一個落地點」，不依賴最後擊球者是否辨識正確：
    #   界內 → 落地那一側沒有回擊，對方贏（落在擊球者自己這側 = 掛網）
    #   界外 → 球是從另一側打過來的，落地那一側贏
    b = after[0]
    land_side = side_of(b["pos"][1])
    if not b["in"]:
        return {"serving": serving, "winner": land_side, "reason": "out", "faults": []}
    reason = "net" if land_side == last["side"] else "winner"
    return {"serving": serving, "winner": other_side(land_side), "reason": reason, "faults": []}


def score_match(rallies: list[dict]) -> None:
    """傳統發球得分制：只有發球方贏回合才得分，否則換發 (side out)。就地寫入比分。"""
    pts = {NEAR: 0, FAR: 0}
    for r in rallies:
        if r["winner"] is not None and r["winner"] == r["serving"]:
            pts[r["winner"]] += 1
        r["score_after"] = {NEAR: pts[NEAR], FAR: pts[FAR]}
        r["point_scored"] = bool(r["winner"] is not None and r["winner"] == r["serving"])


def player_stats(rallies: list[dict], player_tracks: dict, fps: float) -> dict:
    stats = {}
    for pid, tr in player_tracks.items():
        frames = sorted(tr)
        pts = np.array([tr[f][:2] for f in frames]) if frames else np.zeros((0, 2))
        dist = 0.0
        if len(pts) > 1:
            # 先做平滑再算距離，避免偵測抖動造成高估
            k = 5
            sm = np.array([pts[max(0, i - k):i + k + 1].mean(axis=0) for i in range(len(pts))])
            gaps = np.diff(frames)
            steps = np.linalg.norm(np.diff(sm, axis=0), axis=1)
            dist = float(steps[gaps <= 3].sum())
        side = side_of(float(np.median(pts[:, 1]))) if len(pts) else None
        # 「網前時間」：站在廚房區內或廚房線後 3 ft 以內（職業雙打的主要站位）
        kitchen_time = float(np.mean([abs(y - 22.0) <= 7.0 + 3.0 and 0 <= x <= 20 for x, y in pts])) if len(pts) else 0.0
        my = [s for r in rallies for s in r["shots"] if s["player"] == pid]
        types: dict[str, int] = {}
        for s in my:
            types[s["type"]] = types.get(s["type"], 0) + 1
        speeds = [s["speed_mph"] for s in my]
        stats[pid] = {
            "team": side,
            "shots": len(my),
            "shot_types": types,
            "volleys": sum(s["volley"] for s in my),
            "avg_speed_mph": round(float(np.mean(speeds)), 1) if speeds else None,
            "max_speed_mph": round(float(np.max(speeds)), 1) if speeds else None,
            "distance_ft": round(dist, 1),
            "kitchen_time_pct": round(100 * kitchen_time, 1),
            "avg_position": [round(float(v), 2) for v in pts.mean(axis=0)] if len(pts) else None,
            "faults": sum(1 for r in rallies for f in r["faults"]
                          if any(s["n"] == f["shot"] and s["player"] == pid for s in r["shots"])),
        }
    return stats


def summary(rallies: list[dict]) -> dict:
    shots = [s for r in rallies for s in r["shots"]]
    clear = [s["net_clearance_in"] for s in shots if s["net_clearance_in"] is not None]
    return {
        "rallies": len(rallies),
        "shots": len(shots),
        "avg_shots_per_rally": round(len(shots) / max(1, len(rallies)), 2),
        "longest_rally_shots": max((len(r["shots"]) for r in rallies), default=0),
        "avg_speed_mph": round(float(np.mean([s["speed_mph"] for s in shots])), 1) if shots else None,
        "avg_net_clearance_in": round(float(np.mean(clear)), 2) if clear else None,
        "rally_wins": {side: sum(r["winner"] == side for r in rallies) for side in (NEAR, FAR)},
        "end_reasons": {k: sum(r["reason"] == k for r in rallies) for k in {r["reason"] for r in rallies}},
        "final_score": rallies[-1]["score_after"] if rallies else None,
    }
