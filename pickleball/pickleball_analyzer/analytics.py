"""比賽邏輯：把 3D 事件變成「每一拍」，套用匹克球規則，再算出比分與統計。

每一拍：擊球者、種類、球速、過網高度、最高點、落點、離廚房線距離、是否截擊、來球速度與反應時間。
每回合：發球方、勝方與原因（致勝球 / 出界 / 掛網 / 各種犯規）、比分。
數字只在不確定度夠小時才給，否則是 None（顯示為「—」），不會硬湊一個看似精確的值。
"""
from __future__ import annotations

import numpy as np

from .court import (
    COURT_LENGTH,
    COURT_WIDTH,
    FAR,
    NEAR,
    NET_Y,
    NVZ_DEPTH,
    in_bounds,
    in_kitchen,
    other_side,
    service_box,
    side_of,
    zone_of,
)
from .decoder import DRAG_K, Event, Flight, net_height
from .events import RallyTrack, player_sides

FTPS_TO_MPH = 3600 / 5280
FAST_MPH = 28.0  # 快攻與慢球的分界
ATTACK_MPH = 22.0  # 在網前、目標在對方廚房區之後，超過這個速度就算主動加速
HOT_MPH = 20.0  # 飛到拍子前還有這麼快：對方是攻擊。丁克飛到時大多不到 16，30 以上的加速球飛到時剩 22–28
DRIVE_MPH = 24.0  # 從後場打：比這慢的是掉球；快的看落點，會落在廚房線附近的還是掉球
KITCHEN_LINE_FT = 4.0  # 離廚房線這個距離以內算「在網前」
DINK_FT = 5.0  # 退後一步等球彈起來再輕輕放過去，還是丁克
SHALLOW_FT = 3.0  # 落在對方廚房線後這個距離以內：目標是廚房，只是放深了
PUSH_MPH = 19.0  # 在網前打到更深的地方，這個速度以上就是加速
BALL_FT = 0.12  # 球的半徑：碰到一點線就是界內
SPEED_FLOOR = 0.4, 0.015  # 球速再怎麼準也有的誤差 (mph, 比例)：球的阻力、旋轉和模型不完全一樣

SHOT_TYPES = ("serve", "return", "drop", "drive", "dink", "speed-up", "counter", "block", "reset", "volley",
              "lob", "smash", "groundstroke")


def kitchen_distance(foot_y: float, side: str) -> float:
    """腳點到自己廚房線的距離（ft）：正值在線後，負值踩進廚房。"""
    return foot_y - (NET_Y + NVZ_DEPTH) if side == NEAR else (NET_Y - NVZ_DEPTH) - foot_y


def fly_to_ground(fl: Flight, t: float | None = None) -> tuple[float, np.ndarray]:
    """從這段飛行的時刻 t（預設結尾）繼續飛，直到落地。回傳 (落地時刻, 位置)。"""
    t = fl.t1 if t is None else t
    p, v, a, dt = fl.pos(t).copy(), fl.vel(t).copy(), fl.acc, 0.01
    while p[2] > 0 and t < fl.t0 + 6:
        v2 = v + dt * (a - DRAG_K * np.linalg.norm(v) * v)
        p2 = p + dt * 0.5 * (v + v2)
        if p2[2] <= 0:
            f = p[2] / max(p[2] - p2[2], 1e-9)
            return t + f * dt, np.array([*(p + f * (p2 - p))[:2], 0.0])
        p, v, t = p2, v2, t + dt
    return t, p


def classify_shot(s: dict, vz_out: float) -> str:
    """依位置、速度與弧線判斷球種。"""
    if s["role"] in ("serve", "return"):
        return s["role"]
    z, speed, incoming = s["contact"][2], s["_speed"], s["incoming_mph"] or 0.0
    kd = s["off_kitchen_ft"]
    if kd is None:
        kd = kitchen_distance(s["contact"][1], s["side"])
    fast, soft_target = speed >= FAST_MPH, s["_aim_kitchen"]
    shallow = soft_target or s["_deep"] is None or s["_deep"] < SHALLOW_FT  # None：沒過網，看不出想打多深
    if z >= 5.6 and fast and vz_out < 6:
        return "smash"
    if s["apex_ft"] >= 11 and s["apex_ft"] - z >= 5 and not soft_target:
        return "lob"
    if s["volley"] and incoming >= HOT_MPH:  # 對方打得很快，在空中直接接：放掉力道、打回去、或只是擋住
        return "reset" if soft_target and not fast else "counter" if speed >= ATTACK_MPH else "block"
    if kd < DINK_FT and speed < ATTACK_MPH and (soft_target or (shallow and not s["volley"])):
        return "dink"
    if kd < KITCHEN_LINE_FT:
        if soft_target and not fast:
            return "dink"
        if speed >= (ATTACK_MPH if shallow else PUSH_MPH):
            return "speed-up"
        return "volley" if s["volley"] else "groundstroke"
    if soft_target and speed < 34:
        return "drop"
    if s["volley"] and not fast:
        return "volley"
    return "drive" if fast or (speed >= DRIVE_MPH and not shallow) else "drop"


def _r(v, nd=2):
    return None if v is None else [round(float(x), nd) for x in v] if np.ndim(v) else round(float(v), nd)


def _miss(land: Event, hit: Event) -> float:
    """落點離界內多遠（ft，負的是界內）。發球要落在對角的發球區。"""
    x, y = land.pos[:2]
    x0, x1, y0, y1 = service_box(other_side(hit.side), hit.pos[0]) if hit.role == "serve" else (0.0, COURT_WIDTH, 0.0, COURT_LENGTH)
    return max(x0 - x, x - x1, y0 - y, y - y1)


def played_out(ev: list[Event]) -> list[Event]:
    """球已經落在界外，之後只是有人順手再碰一下（擋下來、打回去給人撿）：那一下和它後面的都不算。

    只看最後兩拍：出界之後又連打好幾拍，表示場上的人都認為是界內，多半是量測誤差。
    """
    hits = [i for i, e in enumerate(ev) if e.kind == "hit"]
    if len(hits) < 2:
        return ev
    a, b = hits[-2:]
    land = next((e for e in ev[a + 1:b] if e.kind == "bounce"), None)
    if land is None or side_of(land.pos[1]) == ev[a].side:
        return ev
    sd = float(np.hypot(0.08, 0.3 if land.pos_sd is None else np.linalg.norm(land.pos_sd[:2])))  # 0.08：球場線本身的誤差
    then = next((e for e in ev[b + 1:] if e.kind in ("bounce", "net")), None)
    failed = then is not None and (then.kind == "net" or side_of(then.pos[1]) == ev[b].side)  # 再碰的那一下沒打過去：更像是死球
    return ev[:b] if _miss(land, ev[a]) > BALL_FT + (0.6 if failed else 1.3) * sd else ev


def is_rally(rt: RallyTrack) -> bool:
    """排除撿球、拋球給隊友之類的假回合：只有一拍時，必須像一個真的發球。"""
    hits = [i for i, e in enumerate(rt.events) if e.kind == "hit"]
    if not hits:
        return False
    if len(hits) > 1:
        return True
    i = hits[0]
    if i >= len(rt.flights) or rt.events[i].role != "serve":
        return False
    fl = rt.flights[i]
    return bool(np.linalg.norm(rt.events[i].v_out) * FTPS_TO_MPH > 14 and abs(fl.pos(fl.t1)[1] - fl.p0[1]) > 12)


def build_rally(rt: RallyTrack, feet: dict[int, np.ndarray], fps: float, toes: dict[int, np.ndarray] | None = None, foot_sd: float = 0.07) -> dict:
    """把一個回合的事件轉成擊球清單，並判定勝負。

    toes：每一幀最靠近網子的腳尖 (y, 標準差)（有骨架時）；沒有就用兩腳中點與 foot_sd。誤差決定多有把握才判踩廚房。
    """
    ev, fl = played_out(rt.events), rt.flights
    hits = [i for i, e in enumerate(ev) if e.kind == "hit"]
    shots = []
    for n, i in enumerate(hits):
        e, nxt = ev[i], hits[n + 1] if n + 1 < len(hits) else len(ev)
        f = min(max(int(round(e.t * fps)), 0), 10**9)
        foot = None
        if e.player in feet:
            xy = feet[e.player]
            foot = xy[min(f, len(xy) - 1)]
            foot = foot if np.isfinite(foot[0]) else None
        toe, toe_sd = None, foot_sd
        if toes and e.player in toes:
            y, dev = (q[max(0, f - int(0.05 * fps)):f + int(0.05 * fps) + 1] for q in toes[e.player])
            if np.isfinite(y).any():
                toe, toe_sd = float(np.nanmedian(y)), float(np.nanmedian(dev))
        toe = foot[1] if toe is None and foot is not None else toe
        flight = fl[i] if i < len(fl) else None
        land = next((b for b in ev[i + 1:nxt] if b.kind == "bounce"), None)
        net = next((b for b in ev[i + 1:nxt] if b.kind == "net"), None)
        cord = next((b for b in ev[i + 1:nxt] if b.kind == "cord"), None)
        speed = float(np.linalg.norm(e.v_out)) * FTPS_TO_MPH if e.v_out is not None else 0.0
        sd = float(np.linalg.norm([(e.speed_sd or 0.0) * FTPS_TO_MPH, SPEED_FLOOR[0], SPEED_FLOOR[1] * speed]))
        clear = None if e.net_z is None or net else (e.net_z - float(net_height(e.net_x))) * 12
        clear_sd = (e.net_z_sd or 0.0) * 12
        # 原本想打到哪裡：擦網之後方向被改掉了，落點不算，要從碰網之前的飛行接著算
        aim = land.pos if land is not None and (cord is None or flight is None) else fly_to_ground(flight)[1] if flight is not None else e.pos
        over = side_of(aim[1]) != e.side
        aim_kitchen = in_kitchen(aim[0], aim[1], 1.0) and over
        before = ev[hits[n - 1] + 1:i] if n else ev[:i]
        bounced = any(b.kind == "bounce" for b in before)
        volley = None if n == 0 else not bounced
        prev_t = ev[hits[n - 1]].t if n else None
        ts = np.linspace(e.t, flight.t1, 24) if flight is not None else np.array([e.t])
        s = {
            "n": n + 1,
            "t": _r(e.t, 3),
            "frame": f,
            "player": e.player,
            "side": e.side,
            "role": e.role if not rt.partial else None,
            "contact": _r(e.pos),
            "contact_sd_ft": _r(np.linalg.norm(e.pos_sd)) if e.pos_sd is not None else None,
            "foot": _r(foot),
            "off_kitchen_ft": None if toe is None or toe_sd > 1.0 else _r(kitchen_distance(toe, e.side)),
            "foot_sd_ft": None if toe is None else _r(toe_sd),
            "speed_mph": _r(speed, 1) if flight is not None and sd < max(4.0, 0.2 * speed) else None,
            "speed_sd_mph": _r(sd, 1),
            "incoming_mph": _r(np.linalg.norm(e.v_in) * FTPS_TO_MPH, 1) if e.v_in is not None else None,
            "reaction_s": _r(e.t - prev_t) if n else None,
            "net_clearance_in": _r(clear, 1) if clear is not None and clear_sd < 8 else None,
            "net_clearance_sd_in": _r(clear_sd, 1) if clear is not None else None,
            "net_x": _r(e.net_x),
            "net_cord": _r(cord.t, 3) if cord is not None else None,  # 擦網過網的時刻
            "apex_ft": _r(max(flight.pos(ts)[:, 2].max(), e.pos[2])) if flight is not None else _r(e.pos[2]),
            "volley": volley,
            "landing": _r(land.pos[:2]) if land is not None else None,
            "landing_t": _r(land.t, 3) if land is not None else None,
            "landing_sd_ft": _r(np.linalg.norm(land.pos_sd[:2])) if land is not None and land.pos_sd is not None else None,
            "landing_zone": zone_of(*land.pos[:2]) if land is not None else None,
            "landing_in": bool(in_bounds(*land.pos[:2])) if land is not None else None,
            "aim": _r(aim[:2]),
            "result": "in_play",
            "_speed": speed,
            "_aim_kitchen": aim_kitchen,
            "_deep": -float(kitchen_distance(aim[1], e.side)) - 2 * NVZ_DEPTH if over else None,  # 會落在對方廚房線後多遠
        }
        s["type"] = classify_shot(s, float(e.v_out[2]) if e.v_out is not None else 0.0)
        shots.append(s)

    seen, bounces = 0, []
    for b in ev:
        if b.kind != "bounce" or b.role == "pre":
            continue
        seen += b.dead
        if seen <= 1:  # 死球之後的彈跳與比賽無關
            bounces.append({"t": _r(b.t, 3), "frame": int(round(b.t * fps)), "pos": _r(b.pos[:2]), "zone": zone_of(*b.pos[:2]),
                            "in": bool(in_bounds(*b.pos[:2])), "sd_ft": _r(np.linalg.norm(b.pos_sd[:2])) if b.pos_sd is not None else None})
    end = ev[-1]
    exit_pos = None
    if end.kind == "end" and fl:  # 球飛出畫面（或影片結束）：外推落點
        t_land, p = fly_to_ground(fl[-1])
        gone = max(0.0, t_land - end.t)
        exit_pos = {"pos": _r(p[:2]), "sd_ft": _r(0.3 + gone * (4.0 + 0.1 * np.linalg.norm(fl[-1].vel(end.t)))), "lead_s": _r(gone)}
    last_live = bounces[-1]["t"] if bounces and bounces[-1]["t"] > shots[-1]["t"] else end.t if end.kind == "net" else shots[-1]["t"]
    rally = {
        "start_t": _r(rt.start, 3),
        "end_t": _r(rt.end, 3),
        "start_frame": int(round(rt.start * fps)),
        "end_frame": int(round(rt.end * fps)),
        "duration_s": _r(last_live - rt.start),
        "partial": rt.partial,
        "rmse_px": _r(rt.rmse_px),
        "shots": shots,
        "bounces": bounces,
        "nets": [{"t": _r(e.t, 3), "pos": _r(e.pos)} for e in ev if e.kind == "net"],
        "exit": exit_pos,
    }
    rally.update(judge(rally))
    for s in shots:
        s.pop("_speed"), s.pop("_aim_kitchen"), s.pop("_deep")
    return rally


def judge(rally: dict) -> dict:
    """依規則決定勝負。

    回傳 serving / server / winner / reason / faults / decided_by（決定勝負的那一拍）。
    犯規要「證據夠」才判：如果犯規之後大家還繼續打了好幾拍，多半是量測誤差而不是真的犯規。
    """
    shots, partial = rally["shots"], rally.get("partial", False)
    base = {"serving": None, "server": None, "winner": None, "reason": "unknown", "faults": [], "decided_by": None}
    if not shots:
        return base
    first, last = shots[0], shots[-1]
    if not partial:
        base["serving"], base["server"] = first["side"], first.get("player")

    def fault(s, kind):
        s["result"] = kind
        return {**base, "winner": other_side(s["side"]), "reason": kind, "decided_by": s["n"],
                "faults": [{"shot": s["n"], "side": s["side"], "player": s.get("player"), "type": kind}]}

    # ---- 犯規
    if not partial and first.get("landing") is not None and len(shots) <= 3:
        x0, x1, y0, y1 = service_box(other_side(first["side"]), first["contact"][0])
        lx, ly = first["landing"]
        miss = max(x0 - lx, lx - x1, y0 - ly, ly - y1)  # 發球壓到廚房線算失誤，壓其他線算好球
        if miss > 0.15 + (first.get("landing_sd_ft") or 0.0) + (0.5 if len(shots) == 3 else 0.0):
            return fault(first, "serve_fault")
    for s in shots[1:]:
        if not s.get("volley"):
            continue
        rest = len(shots) - s["n"]
        if not partial and s["n"] <= 3 and rest <= 1:
            return fault(s, "two_bounce_fault")
        kd = s.get("off_kitchen_ft")
        if kd is not None and rest <= 1 and kd < -2 * (s.get("foot_sd_ft") or 0.07) - (0.0 if rest == 0 else 0.85):
            return fault(s, "kitchen_fault")
    # ---- 最後一拍之後發生了什麼
    if any(n["t"] > last["t"] for n in rally.get("nets", [])):
        return fault(last, "net")
    after = [b for b in rally["bounces"] if b["t"] > last["t"]]
    spot, sd = (after[0]["pos"], after[0].get("sd_ft") or 0.0) if after else (None, 0.0)
    if spot is None and rally.get("exit"):
        spot, sd = rally["exit"]["pos"], rally["exit"]["sd_ft"]
        edge = max(-spot[0], spot[0] - COURT_WIDTH, -spot[1], spot[1] - COURT_LENGTH)
        if abs(edge) < sd or sd > 4:
            return base  # 球在落地前就離開畫面，而且外推的落點離邊線太近 → 不判
        if edge < 0:
            return base  # 會落在界內，但看不到之後有沒有人接起來
    if spot is None:
        return base
    if side_of(spot[1]) == last["side"]:
        return fault(last, "net")  # 落在自己這邊：根本沒過網，不管是不是在場內
    if not in_bounds(*spot):
        return fault(last, "out")
    last["result"] = "winner"
    return {**base, "winner": last["side"], "reason": "ace" if len(shots) == 1 and not partial else "winner",
            "decided_by": last["n"]}


def score_match(rallies: list[dict], rally_scoring: bool = False) -> None:
    """依序寫入比分。傳統制只有發球方得分；rally_scoring=True 則每球得分。

    「下一球是誰發」本身就透露上一球的結果，所以看不清楚勝負的回合可以用它補上：
    換邊發球 → 上一球是接發方贏；同一人繼續發 → 發球方贏；換隊友發 → 發球方輸。
    """
    for a, b in zip(rallies, rallies[1:]):
        if a["winner"] is None and a["serving"] and b["serving"]:
            if a["serving"] != b["serving"]:
                a["winner"], a["inferred"] = b["serving"], True
            elif a["server"] is not None and b["server"] is not None:
                a["winner"], a["inferred"] = a["serving"] if a["server"] == b["server"] else other_side(a["serving"]), True
    pts = {NEAR: 0, FAR: 0}
    for r in rallies:
        r["score_before"] = dict(pts)
        point = r["winner"] is not None and (rally_scoring or r["winner"] == r["serving"])
        if point:
            pts[r["winner"]] += 1
        r["point_scored"], r["score_after"] = bool(point), dict(pts)


# ---------------------------------------------------------------- 統計
def _mean(v, nd=1):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), nd) if v else None


def _pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def _depth(s):
    """落點離對方底線多遠（ft）：越小越深。"""
    if s["landing"] is None or not s["landing_in"]:
        return None
    return s["landing"][1] if s["side"] == NEAR else COURT_LENGTH - s["landing"][1]


def live_mask(rallies: list[dict], n: int, fps: float) -> np.ndarray:
    m = np.zeros(n, bool)
    for r in rallies:
        m[max(0, r["start_frame"]):int(r["start_frame"] + r["duration_s"] * fps) + 1] = True
    return m


def player_stats(rallies: list[dict], feet: dict[int, np.ndarray], fps: float) -> dict:
    sides = player_sides(feet)
    stats = {}
    for pid, xy in feet.items():
        live = live_mask(rallies, len(xy), fps)
        ok = np.isfinite(xy[:, 0])
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        moving = ok[1:] & ok[:-1] & live[1:] & (step * fps < 35)  # 跑不了這麼快：影片跳接，或看錯人
        v = step[moving] * fps
        play = xy[ok & live] if (ok & live).any() else xy[ok]
        kd = np.abs(play[:, 1] - NET_Y) - NVZ_DEPTH
        my = [s for r in rallies for s in r["shots"] if s["player"] == pid]
        types: dict[str, int] = {}
        for s in my:
            types[s["type"]] = types.get(s["type"], 0) + 1
        speeds = [s["speed_mph"] for s in my if s["speed_mph"] is not None]
        serves = [s for s in my if s["role"] == "serve"]
        returns = [s for s in my if s["role"] == "return"]
        thirds = [s for s in my if s["n"] == 3 and s["type"] in ("drop", "drive")]
        stats[pid] = {
            "team": sides.get(pid),
            "shots": len(my),
            "shot_types": dict(sorted(types.items(), key=lambda kv: -kv[1])),
            "volleys": sum(bool(s["volley"]) for s in my),
            "avg_speed_mph": _mean(speeds),
            "max_speed_mph": round(max(speeds), 1) if speeds else None,
            "avg_net_clearance_in": _mean([s["net_clearance_in"] for s in my]),
            "winners": sum(s["result"] == "winner" for s in my),
            "errors": sum(s["result"] not in ("winner", "in_play") for s in my),
            "serves": len(serves),
            "serve_in_pct": _pct(sum(s["result"] != "serve_fault" for s in serves), len(serves)),
            "serve_depth_ft": _mean([_depth(s) for s in serves]),
            "return_depth_ft": _mean([_depth(s) for s in returns]),
            "third_shot_drop_pct": _pct(sum(s["type"] == "drop" for s in thirds), len(thirds)),
            "fastest_reaction_s": min((s["reaction_s"] for s in my if s["volley"] and s["reaction_s"]), default=None),
            "distance_ft": round(float(step[moving].sum()), 1),
            "top_speed_mph": round(float(np.quantile(v, 0.99)) * FTPS_TO_MPH, 1) if len(v) > 10 else None,
            "kitchen_time_pct": _pct(int((kd <= KITCHEN_LINE_FT).sum()), len(kd)),
            "avg_position": _r(play.mean(0)) if len(play) else None,
        }
    return stats


def team_stats(rallies: list[dict]) -> dict:
    out = {}
    for side in (NEAR, FAR):
        served = [r for r in rallies if r["serving"] == side and r["winner"]]
        recv = [r for r in rallies if r["serving"] == other_side(side) and r["winner"]]
        decided = [r for r in rallies if r["winner"]]
        shots = [(s, r) for r in rallies for s in r["shots"] if s["side"] == side]
        ups = [r for s, r in shots if s["type"] == "speed-up" and r["winner"]]
        bins = {}
        for name, lo, hi in (("1-4", 1, 4), ("5-9", 5, 9), ("10+", 10, 10**6)):
            q = [r for r in decided if lo <= len(r["shots"]) <= hi]
            bins[name] = {"won": sum(r["winner"] == side for r in q), "played": len(q)}
        out[side] = {
            "rallies_won": sum(r["winner"] == side for r in rallies),
            "serve_win_pct": _pct(sum(r["winner"] == side for r in served), len(served)),
            "return_win_pct": _pct(sum(r["winner"] == side for r in recv), len(recv)),
            "winners": sum(s["result"] == "winner" for s, _ in shots),
            "errors": sum(s["result"] not in ("winner", "in_play") for s, _ in shots),
            "dinks": sum(s["type"] == "dink" for s, _ in shots),
            "speed_ups": sum(s["type"] == "speed-up" for s, _ in shots),
            "speed_up_win_pct": _pct(sum(r["winner"] == side for r in ups), len(ups)),
            "avg_net_clearance_in": _mean([s["net_clearance_in"] for s, _ in shots]),
            "by_rally_length": bins,
        }
    return out


def third_shot(s: dict) -> str:
    """第三拍是掉球 (drop)、抽球 (drive) 還是高吊 (lob)。球種已經分好的就照用，其他的看球速。"""
    if s["type"] == "lob":
        return "lob"
    if s["type"] in ("drop", "dink", "reset"):
        return "drop"
    if s["type"] in ("drive", "speed-up", "counter", "smash"):
        return "drive"
    return "drive" if (s["speed_mph"] or 0) >= DRIVE_MPH else "drop"


def _soft(s: dict) -> bool:
    """軟球：丁克、掉球、卸力，或是輕輕推回去的截擊。打出這種球不算打破丁克。"""
    return s["type"] in ("dink", "drop", "reset") or (s["type"] in ("volley", "groundstroke", "block") and (s["speed_mph"] or 99) < ATTACK_MPH)


def rally_tactics(r: dict) -> dict:
    """一個回合的戰術紀錄：發球、第三拍、每一段丁克對打和誰先打破、最後是致勝球還是失誤。shot 都是這個回合的第幾拍。"""
    shots, whole = r["shots"], not r.get("partial")
    who = lambda s: {"shot": s["n"], "player": s.get("player"), "side": s["side"]}
    out = {"shots": len(shots), "serve": None, "third": None, "dinks": sum(s["type"] == "dink" for s in shots), "exchanges": [], "end": None}
    if whole and shots:
        out["serve"] = {**who(shots[0]), "speed_mph": shots[0]["speed_mph"], "depth_ft": None if (d := _depth(shots[0])) is None else round(d, 1)}
    if whole and len(shots) > 2:
        t = shots[2]
        out["third"] = {**who(t), "kind": third_shot(t), "speed_mph": t["speed_mph"], "net_clearance_in": t["net_clearance_in"], "won": None if r["winner"] is None else r["winner"] == t["side"]}
    i = 0
    while i < len(shots):  # 丁克對打：從第一拍丁克開始，到有人不再打軟球為止，中間至少兩拍丁克
        j = i
        while j < len(shots) and (_soft(shots[j]) if j > i else shots[j]["type"] == "dink"):
            j += 1
        if sum(s["type"] == "dink" for s in shots[i:j]) >= 2:
            run = {"from": i + 1, "to": j, "count": j - i, "broken_by": None}
            if j < len(shots):
                b = shots[j]
                run["broken_by"] = {**who(b), "type": b["type"], "speed_mph": b["speed_mph"], "won": None if r["winner"] is None else r["winner"] == b["side"]}
            out["exchanges"].append(run)
        i = max(j, i + 1)
    if r.get("decided_by"):
        s = shots[r["decided_by"] - 1]
        won = r["reason"] in ("winner", "ace")
        before = shots[s["n"] - 2]["type"] if s["n"] > 1 else None  # 受迫：對手上一拍是攻擊，或球來得太快、時間太短
        hurried = before is not None and (before in ("speed-up", "counter", "drive", "smash") or (s.get("incoming_mph") or 0) >= HOT_MPH or (s.get("reaction_s") or 9) < 0.55)
        out["end"] = {**who(s), "kind": "winner" if won else "error", "how": r["reason"], "type": s["type"], "forced": None if won else bool(hurried)}
    return out


def tactic_tags(r: dict) -> dict[int, list[str]]:
    """第幾拍 → 在戰術紀錄裡是什麼：serve、third_drop、dinks_3（這段丁克對打的第 3 拍）、broke_dinks、winner、forced_error…"""
    t, tags = r.get("tactics") or rally_tactics(r), {}
    put = lambda n, tag: tags.setdefault(n, []).append(tag)
    if t["serve"]:
        put(1, "serve")
    if t["third"]:
        put(3, f"third_{t['third']['kind']}")
    for x in t["exchanges"]:
        for n in range(x["from"], x["to"] + 1):
            put(n, f"dinks_{n - x['from'] + 1}")
        if x["broken_by"]:
            put(x["broken_by"]["shot"], "broke_dinks")
    if t["end"]:
        put(t["end"]["shot"], "winner" if t["end"]["kind"] == "winner" else "forced_error" if t["end"]["forced"] else "unforced_error")
    return tags


def tactics(rallies: list[dict]) -> dict:
    """每個回合加上 r["tactics"]，回傳整場的統計：{"players": {編號: …}, "teams": {隊: …}, "longest_exchange": …}。"""
    blank = lambda: {"serves": 0, "serve_mph": [], "serve_depth_ft": [], "third": {k: {"n": 0, "won": 0} for k in ("drop", "drive", "lob")},
                     "dinks": 0, "broke": {"n": 0, "won": 0}, "winners": 0, "errors": {"unforced": 0, "forced": 0}, "shots": 0}
    players, teams, longest = {}, {NEAR: blank(), FAR: blank()}, None
    for i, r in enumerate(rallies):
        t = r["tactics"] = rally_tactics(r)

        def add(e, f):
            for box in ([players.setdefault(e["player"], blank())] if e["player"] is not None else []) + [teams[e["side"]]]:
                f(box)

        for s in r["shots"]:
            add({"player": s.get("player"), "side": s["side"]}, lambda b, s=s: b.update(shots=b["shots"] + 1, dinks=b["dinks"] + (s["type"] == "dink")))
        if e := t["serve"]:
            add(e, lambda b: (b.update(serves=b["serves"] + 1), b["serve_mph"].append(e["speed_mph"]), b["serve_depth_ft"].append(e["depth_ft"])))
        if e := t["third"]:
            add(e, lambda b: b["third"][e["kind"]].update(n=b["third"][e["kind"]]["n"] + 1, won=b["third"][e["kind"]]["won"] + bool(e["won"])))
        for x in t["exchanges"]:
            if longest is None or x["count"] > longest["count"]:
                longest = {"rally": i + 1, "from": x["from"], "to": x["to"], "count": x["count"]}
            if e := x["broken_by"]:
                add(e, lambda b: b["broke"].update(n=b["broke"]["n"] + 1, won=b["broke"]["won"] + bool(e["won"])))
        if e := t["end"]:
            add(e, lambda b: b.update(winners=b["winners"] + 1) if e["kind"] == "winner" else b["errors"].update({(k := "forced" if e["forced"] else "unforced"): b["errors"][k] + 1}))
    for b in [*players.values(), *teams.values()]:
        b["serve_mph"], b["serve_depth_ft"] = _mean(b["serve_mph"]), _mean(b["serve_depth_ft"])
    return {"players": {str(k): v for k, v in sorted(players.items())}, "teams": teams, "longest_exchange": longest}


def summary(rallies: list[dict]) -> dict:
    shots = [s for r in rallies for s in r["shots"]]
    speeds = [s["speed_mph"] for s in shots if s["speed_mph"] is not None]
    reasons: dict[str, int] = {}
    for r in rallies:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return {
        "rallies": len(rallies),
        "shots": len(shots),
        "avg_shots_per_rally": round(len(shots) / max(1, len(rallies)), 2),
        "longest_rally_shots": max((len(r["shots"]) for r in rallies), default=0),
        "avg_speed_mph": _mean(speeds),
        "max_speed_mph": round(max(speeds), 1) if speeds else None,
        "avg_net_clearance_in": _mean([s["net_clearance_in"] for s in shots]),
        "rally_wins": {side: sum(r["winner"] == side for r in rallies) for side in (NEAR, FAR)},
        "end_reasons": reasons,
        "final_score": rallies[-1]["score_after"] if rallies else None,
    }
