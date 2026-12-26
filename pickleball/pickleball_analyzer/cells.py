"""一分的球路（solve.Scene）→ 標記表的一列：每一拍、開始、結束、總拍數。每一格都附信心和理由，看不出來就說看不出來。

計分板已經知道是哪一隊發球、哪一隊得分，所以拿來核對球路，不拿來湊答案：
  * 發球隊在畫面的哪一邊，由整場的發球一起決定（ends）。第一拍沒看到（剛好切鏡頭）的時候，看第一個看得到的是哪一邊打的，就知道漏了幾拍。
  * 最後一拍打完，球是掛網、出界、還是落在界內沒人接，應該和得分隊對得上。對不上就降低信心，並寫出原因。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .analytics import build_rally
from .court import NEAR, other_side
from .decoder import DRAG_K
from .events import RallyTrack
from .marks import UNSURE, implied

SERVE_S = 1.25  # 發球到接發球大約多久（看不到發球的時候往回推）
JOIN_S = 2.6  # 中間被特寫或重播切斷，多久以內當成同一分
BLIND_S = 0.45  # 兩拍之間這麼久看不到球：可能漏了一拍


def cell(v, c: str, why: str = "") -> dict:
    return {"v": v, "c": c, **({"why": why} if why else {})}


@dataclass
class Play:
    """看得到的一段連續來回。時間都是影片的第幾秒。"""

    shots: list[dict] = field(default_factory=list)  # analytics.build_rally 的每一拍，另外加 "at"：影片的第幾秒
    served: bool = False  # 有看到發球
    first: float = 0.0  # 第一個事件
    over: float = 0.0  # 死球
    winner: str | None = None  # 照球路看，哪一邊贏（near / far）；看不出來是 None
    reason: str = ""  # net | out | winner | …
    touch: bool = False  # 最後一球落地後跟丟了，旁邊有人，可能有人碰到
    blind: list[int] = field(default_factory=list)  # 哪幾拍之前有一段時間看不到球（shots 的第幾個）
    raw: RallyTrack | None = None


def play(track: RallyTrack, feet: dict, fps: float, t: np.ndarray, ball: np.ndarray) -> Play:
    d = build_rally(track, feet, fps)
    at = lambda x: float(np.interp(x * fps, np.arange(len(t)), t)) + max(0.0, x - (len(t) - 1) / fps)
    out = Play(d["shots"], not track.partial, at(track.start), at(track.end), d["winner"], d["reason"], raw=track)
    seen = np.where(np.isfinite(ball[:, 0]))[0]
    for k, s in enumerate(out.shots):
        s["at"] = at(s["t"])
        a = out.shots[k - 1]["t"] if k else track.start
        near = np.r_[a * fps, seen[(seen > a * fps) & (seen < s["t"] * fps)], s["t"] * fps]
        if np.diff(near).max(initial=0) > BLIND_S * fps:
            out.blind.append(k)
    if out.shots:
        last = out.shots[-1]["t"]
        if out.reason in ("out", "winner"):
            land = next((e for e in track.events if e.kind == "bounce" and e.t > last), None)
            if land is not None and _on_line(land):
                out.winner, out.reason = None, "line"
            elif land is not None and out.reason == "winner":  # 落地之後球路就斷了，旁邊又有人：也許有人碰到了
                i, side = int(round(land.t * fps)), (3, 4) if land.pos[1] < 22 else (1, 2)
                close = [np.hypot(*(feet[p][i:i + int(0.5 * fps)] - land.pos[:2]).T).min(initial=99) for p in side if p in feet]
                out.touch = min(close, default=99) < 5.0 and not any(e.t > land.t + 0.05 for e in track.events)
        after = [b["t"] for b in d["bounces"] if b["t"] > last]
        nets = [n["t"] for n in d["nets"] if n["t"] > last]
        if out.reason == "net" and (nets or after):
            out.over = at(min(nets + after))
        elif out.reason in ("out", "serve_fault") and after:
            out.over = at(after[0])
        elif after:  # 落在界內：第二次落地才是死球
            dead = [e.t for e in track.events if e.kind == "bounce" and e.t > after[0] + 0.05]
            out.over = at(dead[0] if dead else after[0] + 0.6)
        else:
            out.over = min(out.over, at(last) + 1.0)
    return out


def _on_line(e) -> bool:
    """落點離邊線、底線、網子太近，照量測的誤差分不出是哪一邊。"""
    (x, y), (sx, sy) = e.pos[:2], e.pos_sd[:2] if e.pos_sd is not None else (0.3, 0.3)
    side, end = min(abs(x), abs(x - 20)), min(abs(y), abs(y - 44), abs(y - 22))
    inside = -1 < x < 21 and -1 < y < 45
    return bool(inside and (side < 0.3 + 2 * sx or end < 0.3 + 2 * sy))


def without_last(p: Play, feet: dict, fps: float, t: np.ndarray, ball: np.ndarray) -> Play | None:
    """最後碰的那一下不算（球已經死了，順手接住或打回去）。"""
    ev = p.raw.events
    k = max((i for i, e in enumerate(ev) if e.kind == "hit"), default=0)
    if k < 1 or len(p.shots) < 2:
        return None
    return play(RallyTrack(p.raw.start, ev[k - 1].t if ev[k - 1].kind != "hit" else ev[k].t, ev[:k], p.raw.flights[:k], p.raw.rmse_px), feet, fps, t, ball)


# ---------------------------------------------------------------- 發球隊在哪一邊
def ends(rows: list[dict], switch: float = 5.0) -> list[tuple[str | None, float]]:
    """每一分，A 隊在畫面的近端還是遠端：[("near" | "far" | None, 對數勝算)]。

    rows：每一分 {"serve": "A"|"B"|None, "side": 看到的第一拍在哪一邊（發球的話）, "sure": 多可靠（對數勝算）, "new_game": bool}。
    換場只會發生在換局、決勝局的中間，所以整場一起看，單獨一分看錯不會影響。
    """
    n = len(rows)
    if not n:
        return []
    like = np.zeros((n, 2))  # [A 在近端, A 在遠端] 的對數機率
    for i, r in enumerate(rows):
        if r.get("serve") in ("A", "B") and r.get("side"):
            like[i, 0 if (r["serve"] == "A") == (r["side"] == NEAR) else 1] += r.get("sure", 2.0)
    f, b = np.zeros((n, 2)), np.zeros((n, 2))
    stay = lambda i: np.array([[0.0, -switch], [-switch, 0.0]]) if not rows[i].get("new_game") else np.array([[-3.0, 0.0], [0.0, -3.0]])
    f[0] = like[0]
    for i in range(1, n):
        f[i] = like[i] + np.logaddexp.reduce(f[i - 1][:, None] + stay(i), axis=0)
    for i in range(n - 2, -1, -1):
        b[i] = np.logaddexp.reduce(stay(i + 1) + like[i + 1] + b[i + 1], axis=1)
    odds = (f + b)[:, 0] - (f + b)[:, 1]
    return [(None if abs(v) < 0.5 else NEAR if v > 0 else other_side(NEAR), float(abs(v))) for v in odds]


# ---------------------------------------------------------------- 填表
FT = 0.3048
SIDES = {"near": "近端", "far": "遠端"}


def main_play(plays: list[Play], serve: str | None) -> Play | None:
    """這一段影片裡，哪一段來回才是這一分（前面可能有撿球、試打，後面可能有人把球打回去）。serve：發球的那一邊。"""
    def worth(p):
        first = p.shots[0]
        right = 1.5 if p.served and first["side"] == serve else 0.0
        toy = 3.0 if len(p.shots) == 1 and not (p.served and abs(first["landing"][1] - first["contact"][1]) > 12 if first.get("landing") else p.served) else 0.0
        return len(p.shots) + right - toy

    plays = [p for p in plays if p.shots]
    return max(plays, key=worth) if plays else None


def missing(p: Play, serve: str | None) -> tuple[int, str]:
    """第一個看得到的那一拍之前，漏了幾拍：(幾拍, 為什麼)。"""
    first = p.shots[0]["side"]
    if serve is None:
        return (0, "") if p.served else (1, "沒看到發球；不知道發球隊在哪一邊，先當成只漏了發球")
    if first != serve:
        return 1, "沒看到發球（看到的第一拍是接發球）"
    if p.served:
        return 0, ""
    came, hit = p.raw.events[0], next(e for e in p.raw.events if e.kind == "hit")
    home = lambda e: (e.pos[1] > 22) == (first == NEAR)
    toss = came.kind == "start" and home(came) and came.v_out is not None and abs(came.v_out[1]) < 12  # 球本來就在這一邊、幾乎不動：拋起來或讓它落地再發
    return (0, "") if toss and abs(hit.pos[1] - 22) > 18.5 else (2, "沒看到發球和接發球")


def fill(r: dict, plays: list[Play], end: tuple[str | None, float], scene=None) -> tuple[dict, list[dict]]:
    """r：切好的一分（auto 裡有計分板讀到的發球隊、得分隊）；end：ends() 的結果；scene：solve.Scene，球員在哪裡。
    → (要換掉的格子, 每一拍)。"""
    board = {f: r["auto"].get(f, {}).get("v") for f in ("serve", "winner")}
    where = {} if end[0] is None else {"A": end[0], "B": other_side(end[0])}
    team = {v: k for k, v in where.items()}
    serve, winner = where.get(board["serve"]), where.get(board["winner"])
    p = main_play(plays, serve)
    if p is None:
        return {"total": cell(UNSURE, "低", "這一段看不出球路")}, []
    doubt: list[tuple[float, str]] = []
    if winner and p.winner and winner != p.winner:  # 對不上：最後碰的那一下，可能是球死了之後順手碰的
        q = without_last(p, scene.feet, scene.fps, scene.t, scene.ball) if scene else None
        if q is not None and q.shots and q.winner == winner:
            p, touched = q, True
            doubt.append((0.6, "最後還有人碰了一下球，看起來已經死球，沒有算進去"))
        else:
            doubt.append((2.0, f"照球路看是{_team(team, p.winner)}得分，和計分板不一樣，可能少算或多算一拍"))
    elif winner and not p.winner:
        doubt.append((0.6, "最後一球落在線邊，分不出界內界外，沒辦法和得分隊核對" if p.reason == "line" else "看不出最後一球落在哪裡，沒辦法和得分隊核對"))
    if p.touch:
        doubt.append((1.0, "最後一球落地之後跟丟了，旁邊就有人，可能有人碰到（那就要多一拍）"))
    lost, why = missing(p, serve)
    if lost:
        doubt.append(((0.3 if scene and _as_return(p, scene) else 0.6) if lost == 1 and serve else 1.5, why))
    if serve is None:
        doubt.append((0.6, "還不能確定發球隊在畫面的哪一邊"))
    elif end[1] < 2.0:
        doubt.append((0.6, "發球隊在哪一邊不太確定"))
    if p.blind:
        doubt.append((0.5 * len(p.blind), f"第 {'、'.join(str(k + lost + 1) for k in p.blind)} 拍之前有一段看不到球"))
    if p.raw is not None and p.raw.rmse_px > 3.0:
        doubt.append((2.0, "算出來的球路和畫面對不起來"))
    total, bad = lost + len(p.shots), sum(d for d, _ in doubt)
    level = "高" if bad < 0.5 else "中" if bad < 1.4 else "低"
    out = {"total": cell(total, level, "；".join(w for _, w in doubt))}
    if scene and serve and total >= 5:
        out["net"] = arrive(p, lost, serve, scene)
        if (lost > 1 or p.blind) and out["net"]["v"] not in (UNSURE, "沒到") and out["net"]["c"] == "高":  # 前面可能漏了一拍，那「第幾拍」就會跟著差
            out["net"].update(c="中", why="前面有一段看不到球，第幾拍可能會差")
    if scene:
        out["second"] = landed(p, lost, total, bool(winner and winner == serve), scene)
        for f, n in (("third", 3), ("fifth", 5)):
            if total >= n:
                out[f] = stroke(p, n - 1 - lost, scene, n == 5)
    for f, v in implied(total, board["serve"], board["winner"]).items():
        out[f] = cell(v, level, "照總拍數推的")
    shots = []
    t0 = p.shots[0]["at"]
    for k in range(lost):
        shots.append({"n": k + 1, "t": round(t0 - SERVE_S * (lost - k), 2), "side": SIDES[serve if k % 2 == 0 else other_side(serve)] if serve else None,
                      "team": board["serve"] if serve and k % 2 == 0 else team.get(other_side(serve)) if serve else None, "c": "低", "why": "沒拍到，時間是往回推的"})
    for k, s in enumerate(p.shots):
        foot = s.get("foot") or None
        hidden = k in p.blind
        shots.append({"n": lost + k + 1, "t": round(s["at"], 2), "team": team.get(s["side"]), "side": SIDES[s["side"]],
                      **({"x": round(foot[0] * FT, 2), "y": round((foot[1] - 22.0) * FT, 2)} if foot else {}),
                      "c": "中" if hidden or not foot else "高", **({"why": "擊球前有一段看不到球"} if hidden else {"why": "看不清楚是誰打的"} if not foot else {})})
    shots = [{k: v for k, v in s.items() if v is not None} for s in shots]
    out["start"] = cell(shots[0]["t"], "高" if not lost else "低" if lost > 1 else "中", why if lost else "")
    out["end"] = cell(round(p.over, 2), "高" if p.winner else "中", "" if p.winner else "看不出死球的那一刻")
    return out, shots


# ---------------------------------------------------------------- 第二拍落點
DEEP, DRIFT = 4.57 / 3 / FT, 0.2  # 離底線多近算「後」（ft）：非截擊區線到底線分三等份，最靠近底線的一份；場地校正本身的誤差


def landed(p: Play, lost: int, total: int, missed: bool, scene) -> dict:
    """接發球第一次落地的位置：中／後；出界或掛網是「無」。missed：計分板說這一分是發球方贏的（只打兩拍的時候，就是接發球失誤）。"""
    k = 1 - lost
    if total < 2:
        return cell("無", "高", "發球失誤，沒有第二拍")
    if total == 2 and missed:
        return cell("無", "高" if p.reason in ("net", "out") else "中", "接發球" + {"net": "掛網", "out": "出界"}.get(p.reason, "失誤"))
    if k < 0:
        return cell(UNSURE, "低", "沒拍到接發球")
    until = p.shots[k + 1]["t"] if k + 1 < len(p.shots) else math.inf
    e = next((e for e in p.raw.events if e.kind == "bounce" and p.shots[k]["t"] < e.t <= until), None)
    if e is None or e.pos_sd is None or p.raw.rmse_px > 3.0:
        return cell(UNSURE, "低", "看不出接發球落在哪裡")
    y = float(e.pos[1])
    d, f = 44.0 - y if y > 22 else y, int(round(e.t * scene.fps))
    deep = 0.5 * (1 + math.erf((DEEP - d) / (math.hypot(float(e.pos_sd[1]), DRIFT) * math.sqrt(2))))
    v, c = ("後", deep) if deep >= 0.5 else ("中", 1 - deep)
    hidden = np.isfinite(scene.ball[max(0, f - 3):f + 5, 0]).sum() < 3
    if c < 0.7:
        return cell(UNSURE, "低", f"落點離底線約 {d * FT:.2f} 公尺，剛好在 {DEEP * FT:.2f} 公尺的分界上" + ("，球又被擋住" if hidden else "") + "，看不準")
    why = "落地那一刻球被擋住，位置是用前後的球路算的" if hidden else "落點離分界很近" if c < 0.95 else ""
    return cell(v, "高" if c >= 0.95 and not hidden else "中" if c > 0.85 else "低", why)


# ---------------------------------------------------------------- 第三拍、第五拍球種
LOB_FT = 10.0  # 最高點超過這個高度、又打得深，是挑高球
FLAT = ((1.7, 0.2), (26.0, -3.0), (18.0, 3.0))  # 吊球和抽球的分界和寬度：球速是「剛好吊進非截擊區」的幾倍、落地角度（度）、會落在離網多遠（ft）


def flatness(e, flight) -> tuple[float, dict]:
    """這一拍有多像抽球：正的是又快又平，負的是又慢又有弧線。只看球路，掛網、出界的也一樣算（當作沒有網子、沒有人碰，一直飛到落地）。"""
    p, v, dt = flight.pos(flight.t1).copy(), flight.vel(flight.t1).copy(), 0.01
    for _ in range(600):
        if p[2] <= 0:
            break
        p, v = p + dt * v, v + dt * (flight.acc - DRAG_K * np.linalg.norm(v) * v)
    back, away = abs(float(e.pos[1]) - 22.0), abs(float(p[1]) - 22.0) if (p[1] > 22) != (e.pos[1] > 22) else 0.0
    speed, soft = float(np.linalg.norm(e.v_out)), math.sqrt(32.2 * (back + 5.0) / 0.81) * (1 + 0.004 * back)  # 從這裡用 27 度吊到網後 5 呎要多快
    drop = math.degrees(math.atan2(-v[2], math.hypot(v[0], v[1])))
    got = {"ratio": speed / soft, "drop": drop, "deep": away, "apex": _apex(flight), "mph": speed * 0.6818}
    return float(np.mean([(x - m) / w for x, (m, w) in zip((got["ratio"], drop, away), FLAT)])), got


def _apex(flight) -> float:
    return float(max(flight.pos(t)[2] for t in np.linspace(flight.t0, flight.t1, 40)))


def stroke(p: Play, k: int, scene, dinks: bool) -> dict:
    """吊球：慢、弧線高、送往非截擊區；抽球：快、平；挑高球是其他。dinks：第五拍，已經在網前打的丁克也算其他。k：看得到的第幾拍。"""
    if k < 0:
        return cell(UNSURE, "低", "沒拍到這一拍")
    ev, at = p.raw.events, p.shots[k]["t"]
    i = min((i for i, e in enumerate(ev[:-1]) if e.kind == "hit"), key=lambda i: abs(ev[i].t - at), default=None)
    if i is None or i >= len(p.raw.flights) or ev[i].v_out is None or p.raw.rmse_px > 3.0:
        return cell(UNSURE, "低", "看不出這一拍的球路")
    z, got = flatness(ev[i], p.raw.flights[i])
    lob = 1 / (1 + math.exp(-1.5 * (got["apex"] - LOB_FT))) if got["deep"] > 11 else 0.0
    drive = 1 / (1 + math.exp(-1.7 * z))
    near = 0.0
    if dinks and p.shots[k].get("player") in scene.feet:
        d, sd, gap = stand(scene, p.shots[k]["player"], at)
        near = 0.5 * (1 + math.erf((NEAR_NET - d) / (sd * math.sqrt(2)))) if gap <= LOOK_S else 0.5
    chance = {"抽球": (1 - lob) * drive, "吊球": (1 - lob) * (1 - drive) * (1 - near), "其他": lob + (1 - lob) * (1 - drive) * near}
    v = max(chance, key=chance.get)
    c, how = chance[v], f"球速約 {got['mph']:.0f} mph、最高約 {got['apex'] * FT:.1f} 公尺"
    few = p.raw.flights[i].n_obs < 4 or k in p.blind
    if c < 0.6:
        return cell(UNSURE, "低", ("球速和弧線剛好在吊球和抽球中間" if 0.25 < drive < 0.75 else "剛好站在離非截擊區線 1 公尺的地方，分不出是吊球還是網前的丁克") + f"（{how}）")
    return cell(v, "高" if c >= 0.88 and not few else "中" if c >= 0.75 else "低", (how + ("，飛行中有一段看不到" if few else "，不是很明顯")) if c < 0.88 or few else "")


# ---------------------------------------------------------------- 球員在哪裡
KITCHEN, NEAR_NET = 7.0, 7.0 + 1 / FT  # 離網多遠（ft）：非截擊區線；線後 1 公尺
LOOK_S = 0.35  # 擊球前後這麼久都沒看到這個人，就說不知道他在哪裡


def stand(scene, player: int, t: float) -> tuple[float, float, float]:
    """球員在第 t 秒（從這一段開始算）的位置：(離網幾 ft, 標準差, 離最近一次真的看到他幾秒)。看兩隻腳的中間。"""
    f, xy, seen = t * scene.fps, scene.feet[player], np.fromiter(scene.tracks.get(player, {}), int)
    i = int(np.clip(round(f), 0, len(xy) - 1))
    p = np.array([np.interp(f, np.arange(len(xy)), xy[:, k]) for k in (0, 1)])
    gap = float(np.abs(seen - f).min()) / scene.fps if len(seen) else 9.0
    q = scene.P[i][:, [0, 1, 3]] @ np.r_[p, 1.0]  # 畫面上差 1.5 個像素（寬 960），在地上差多少
    J = (scene.P[i][:2, :2] - np.outer(q[:2] / q[2], scene.P[i][2, :2])) / q[2]
    return abs(float(p[1]) - 22.0), float(np.hypot(0.15 + 4.0 * max(0.0, gap - 0.07), 1.5 * np.linalg.norm(np.linalg.pinv(J)[1]))), gap


def _as_return(p: Play, scene) -> bool:
    """看到的第一拍，站的位置像不像接發球：打的人在底線附近，搭檔在網前。"""
    s = p.shots[0]
    mate = {1: 2, 2: 1, 3: 4, 4: 3}.get(s.get("player"))
    return bool(mate in scene.feet and stand(scene, s["player"], s["t"])[0] > 17 and stand(scene, mate, s["t"])[0] < 13)


def arrive(p: Play, lost: int, serve: str, scene) -> dict:
    """第幾拍到網前：從第五拍起，發球方擊球瞬間，兩個人第一次都在非截擊區線後 1 公尺內（或已在區內）。"""
    who, left, best, blind = (1, 2) if serve == NEAR else (3, 4), 1.0, {}, None
    for k, s in enumerate(p.shots):
        n = lost + k + 1
        if n < 5 or n % 2 == 0:
            continue
        both, hidden = 1.0, False
        for z in who:
            d, sd, gap = stand(scene, z, s["t"]) if z in scene.feet else (0.0, 1.0, 9.0)
            if gap > LOOK_S:
                hidden = True
            else:
                both *= 0.5 * (1 + math.erf((NEAR_NET - d) / (sd * math.sqrt(2))))
        if hidden and both > 0.03:  # 看得到的那一位離得很遠，就一定還沒到，不必看另一位
            blind = n
            break
        best[n] = left * both
        left *= 1 - both
        if left < 0.02:
            break
    best["沒到"] = 0.0 if blind else left
    v = max(best, key=best.get)
    c = best[v]
    if blind and c < 0.8:
        return cell(UNSURE, "低", f"第 {blind} 拍的時候，有一位發球方的球員看不到")
    if c < 0.65:
        n = next(k for k, q in best.items() if q > 0.12)
        return cell(UNSURE, "低", f"第 {n} 拍的時候，有一位球員剛好站在 1 公尺的界線上，差幾公分，看不準")
    return cell(v, "高" if c > 0.93 else "中" if c > 0.8 else "低", "" if c > 0.93 else "有一拍站的位置離 1 公尺的界線很近")


def _team(team: dict, side: str) -> str:
    return f" {team[side]} 隊" if side in team else SIDES[side]
