"""一分的球路（solve.Scene）→ 標記表的一列：每一拍、開始、結束、總拍數。每一格都附信心和理由，看不出來就說看不出來。

計分板已經知道是哪一隊發球、哪一隊得分，所以拿來核對球路：
  * 發球隊在畫面的哪一邊，由整場的發球一起決定（ends）。第一拍沒看到（剛好切鏡頭）的時候，看第一個看得到的是哪一邊打的，就知道漏了幾拍。
  * 最後一拍打完，球是掛網、出界、還是落在界內沒人接，應該和得分隊對得上。對不上，就看有沒有另一種也說得通的結尾和計分板一樣（judge）；
    有就用那一種，但是信心降低，並寫出原因。沒有就維持原來的，信心是低。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .analytics import build_rally
from .court import NEAR, other_side, side_of
from .decoder import DRAG_K, NEVER
from .events import RallyTrack
from .marks import EMPTY, LEVELS, UNSURE, implied

SERVE_S = 1.25  # 發球到接發球大約多久（看不到發球的時候往回推）
APART = 8.0  # 兩段來回隔不到這麼久：多半是同一分，中間有一段看不到球
BLIND_S = 0.45  # 兩拍之間這麼久看不到球：可能漏了一拍
CLOSE, QUIET = 0.36, 0.13  # 兩拍隔不到幾秒、離最近的一聲又都超過幾秒：打得這麼快，不會兩拍都沒聲音
BESIDE = 3.0  # ft：球離人這麼近，就在他手邊
AIMED = 4.0  # 鏡頭的方向（對數勝算）比這還有把握，才當成確定
STRAIGHT = 0.7  # 碰球前後的方向（cos）比這還一致、又繼續往他身後飛：沒有人碰到（真的有碰到的最高 0.42）
GRAZE_S = 0.07, 0.6  # 落地之後幾秒到幾秒之間的聲音，才可能是對方碰到的（更早的是落地聲）
AFTER = 2.5  # 看不到球之後這麼久以內又有人碰球：後面可能還有
AT_NET = 3.5  # ft：最後一拍離網這麼近，多半只是球碰到網子（算對的最近 1.5 公尺）
TAPE, ALONE = 1.0, 7.0  # ft：最後一拍就在網子上，那一隊的人又都離這麼遠：一定是球碰到網子
ANSWER, CLEAR = 2.0, 8  # 說結束之後幾秒內、看得到幾張畫面的球：對方又打了一拍，就是還沒結束
FLY, EARLY, LATE = 6.0, 2.0, 1.0  # 每 1/30 秒移動超過幾個像素（寬 960）算在飛；第一拍之前、死球之後，不屬於任何一拍的飛行超過幾秒就是少算了（算對的最多 1.5、0.6）
SOON, FAINT, DEAD, HUM = 6, 0.4, 0.85, (0.15, 3.2, 3)  # 說打不到幾拍就結束的要多查一次：之後還有幾秒的球在飛；最後一拍之後過了幾秒才死球，那段時間（幾秒到幾秒）又有幾聲像擊球
KMH = 1.09728  # 每秒 1 呎是時速幾公里
OFF, ASTRAY = 3.0, 6.0  # 算出來的球路和畫面差幾個像素（寬 960）就是對不起來：整分平均、單獨一段
LOOSE = 0.5  # 場地線對得上不到這麼多：換算出來的位置不可靠
HIDDEN, AWAY = "重播遮住", "切鏡頭"  # 備註要寫的字（標記規則）
VAGUE = "場地線只對上一部分，位置算不準"
FORCED = "看得到的球很少，本來看不出球路；因為這裡一定有一分，才勉強找出來的"
PACE, WAIT = 0.45, 0.9  # 秒：好幾拍都看不到的時候，平均一拍最少隔這麼久；球落地（或飛到手邊）之後，最晚這麼久就要打
LOW, BEHIND = 7.0, "鏡頭很低、貼在球員背後：球常常被人擋住，遠近也看不準"  # ft：一般的轉播鏡頭在 9.5 以上，場邊手持的在 4.7 左右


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
    off: float = 0.0  # 到死球為止，球路和畫面平均差幾個像素（死球之後沒對上沒關係）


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
                close = [np.nan_to_num(np.hypot(*(feet[p][i:i + int(0.5 * fps)] - land.pos[:2]).T), nan=99).min(initial=99) for p in side if p in feet]  # 沒看到的人（nan）不算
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
    live = [f for f in track.flights if f.n_obs and at(f.t0) < out.over - 0.02]
    out.off = math.sqrt(sum(f.n_obs * f.rmse_px**2 for f in live) / sum(f.n_obs for f in live)) if live else track.rmse_px
    return out


def astray(p: Play, *k: int) -> bool:
    """第 k 段球路和畫面對不起來。"""
    f = p.raw.flights
    return any(0 <= i < len(f) and f[i].n_obs > 2 and f[i].rmse_px > ASTRAY for i in k)


def loose(scene, t: float) -> bool:
    """第 t 秒前後，場地線只對上一部分：人和球在場地的哪裡，可能差很多。"""
    if scene is None or scene.fit is None:
        return False
    a, b = max(0, int((t - 0.35) * scene.fps)), int((t + 0.35) * scene.fps) + 1
    q = scene.fit[a:b][scene.cam[a:b] >= 0]
    return bool(len(q) and np.median(q) < LOOSE)


def low(p: Play, scene) -> bool:
    """打的時候鏡頭是不是很低。"""
    P = scene.P[[min(int(s["t"] * scene.fps), len(scene.P) - 1) for s in p.shots]] if scene else np.zeros((0, 3, 4))
    P = P[np.isfinite(P).all((1, 2)) & (np.abs(np.linalg.det(np.nan_to_num(P[:, :, :3]))) > 1e-9)]
    return len(P) > 0 and float(np.median([-np.linalg.solve(M[:, :3], M[:, 3])[2] for M in P])) < LOW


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
    return play(RallyTrack(p.raw.start, ev[k - 1].t if ev[k - 1].kind != "hit" else ev[k].t, ev[:k], p.raw.flights[:k], p.raw.rmse_px, joined=p.raw.joined, forced=p.raw.forced), feet, fps, t, ball)


def twice(got: dict, deaf: dict):
    """同一分不用聲音再算一次（deaf）：撞網、落地的聲音會被當成有人打，兩次答案不一樣的格子，信心降一級，寫出另一個答案。"""
    for f in SHOTS:
        a, b = got.get(f), deaf.get(f)
        if a and b and a["v"] not in (UNSURE, b["v"]):
            other = "不用聲音就看不出來" if b["v"] == UNSURE else f"不用聲音再算一次是「{b['v']}」，兩次不一樣"
            a.update(c=LEVELS[min(LEVELS.index(a["c"]) + 1, 2)], why="；".join(x for x in (a.get("why"), other) if x))


def judge(winner: str, feet: dict, fps: float, t: np.ndarray, ball: np.ndarray):
    """計分板說是 winner 那一邊得分 → 解碼器挑結尾的時候，另外要付的代價：最後一拍是誰打的、怎麼結束的，要和得分的那一邊說得通。"""
    def cost(tracks: list[RallyTrack]) -> float:
        last = next((p for p in reversed([play(q, feet, fps, t, ball) for q in tracks]) if len(p.shots) > 1), None)
        return 0.0 if last is None or last.winner == winner else 6.0 if last.winner is None else NEVER

    return cost


# ---------------------------------------------------------------- 發球隊在哪一邊
def sides(r: dict, end: tuple[str | None, float]) -> tuple[str | None, str | None]:
    """(發球的那一邊, 得分的那一邊)：計分板讀到的隊伍，換成畫面的近端、遠端。end：ends() 的結果。"""
    where = {} if end[0] is None else {"A": end[0], "B": other_side(end[0])}
    return tuple(where.get(r["auto"].get(f, {}).get("v")) for f in ("serve", "winner"))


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
SHOTS = ("total", "second", "third", "fourth", "fifth", "net")  # 要看每一拍才填得出來的格子


def settings() -> dict[str, str]:
    """判斷用的分界（寫進 Excel 的紀錄，論文要用）。"""
    return {"第二拍落點": f"第一次落地離底線 {DEEP * FT:.2f} 公尺以內是「後」，其餘是「中」",
            "第三拍和第五拍球種": f"三項平均：球速是「剛好吊進非截擊區」的幾倍（分界 {FLAT[0][0]}）、落地角度（分界 {FLAT[1][0]:.0f} 度）、會落在離網多遠（分界 {FLAT[2][0] * FT:.1f} 公尺）；"
                         f"最高點超過 {LOB_FT * FT:.1f} 公尺又打得深是「其他」；第五拍已經站在網前打的軟球也是「其他」",
            "第四拍高低": f"碰球點和同一個人的腰比，腰＝髖關節往肩膀 {WAIST:.0%} 的高度",
            "第四拍擋": f"碰到球的時候，球拍往前的時速不到約 {PUSH * KMH:.0f} 公里算「擋」（由球進來和出去的速度推算）",
            "到網前": f"兩腳中間離非截擊區線 {(NEAR_NET - KITCHEN) * FT:.1f} 公尺以內，發球方兩個人都要到"}


def main_play(plays: list[Play], serve: str | None) -> Play | None:
    """這一段影片裡，哪一段來回才是這一分（前面可能有撿球、試打，後面可能有人把球打回去）。serve：發球的那一邊。"""
    def worth(p):
        first = p.shots[0]
        right = 1.5 if p.served and first["side"] == serve else 0.0
        toy = 3.0 if len(p.shots) == 1 and not (p.served and abs(first["landing"][1] - first["contact"][1]) > 12 if first.get("landing") else p.served) else 0.0
        return len(p.shots) + right - toy

    plays = [p for p in plays if p.shots]
    return max(plays, key=worth) if plays else None


def near(plays: list[Play], p: Play, step: int) -> Play | None:
    """p 的前一段（step＝-1）或後一段（1）來回：也連打了好幾拍，而且隔得不久。"""
    many = [q for q in plays if len(q.shots) > 1]
    i = next((k for k, q in enumerate(many) if q is p), -9) + step
    if not 0 <= i < len(many):
        return None
    a, b = (p, many[i]) if step > 0 else (many[i], p)
    return many[i] if b.shots[0]["at"] - a.shots[-1]["at"] < APART else None


def received(p: Play, serve: str | None, scene) -> Play:
    """計分板說是另一邊發球：看到的第一拍是接發球，不是發球。發球的規則（要落在對角的發球區、前兩拍要等球落地）套錯了人，
    會把好球當成發球失誤、後面的都不算，所以照接發球重看一次。"""
    if scene is None or serve is None or not p.served or not p.shots or p.shots[0]["side"] == serve:
        return p
    return play(replace(p.raw, joined=True, events=[replace(e, role=None) if e.role == "serve" else e for e in p.raw.events]), scene.feet, scene.fps, scene.t, scene.ball)


def parts(plays: list[Play], serve: str | None, scene=None) -> tuple[Play | None, Play | None]:
    """(這一分, 看不到球之後的後半段)。計分板兩次變動之間只會有一分：前後兩段都連打了好幾拍、隔得又不久，多半是中間看不到球、被拆開了。

    從最前面的那一段開始算拍；後半段是第幾拍開始的不知道，只知道還沒打完。"""
    p = main_play(plays, serve)
    if p is None:
        return None, None
    last = p
    while q := near(plays, p, -1):
        p = q
    while q := near(plays, last, 1):
        last = q
    return received(p, serve, scene), None if last is p else last


def between(p: Play, later: Play, scene) -> list[float] | None:
    """中間有一段看不到球：兩隊一定輪流打，前一段最後的球什麼時候飛到對方那裡、後一段最前面的球是什麼時候打出來的，也都算得出來。
    只有一種拍數說得通的話 → 那幾拍大約是影片的第幾秒（沒有漏掉就是 []）。說不準：None。"""
    a, b = p.shots[-1], later.shots[0]
    at = lambda x: float(np.interp(x * scene.fps, np.arange(len(scene.t)), scene.t))

    def there(q, x: float, side: str) -> bool:  # 球到 side 那一邊的人手邊了，或落地了
        i, far = min(max(int(x * scene.fps), 0), len(scene.t) - 1), (q[1] - 22) * (1 if side == NEAR else -1)
        if far < 0:
            return False
        men = [scene.feet[z][i] for z in ((1, 2) if side == NEAR else (3, 4)) if z in scene.feet]
        return q[2] < 0.3 or far > 24 or any(np.hypot(*(m - q[:2])) < BESIDE and q[2] < 8 for m in men)

    land = next((e.t for e in p.raw.events if e.kind == "bounce" and e.t > a["t"]), None)
    f = next((f for f in p.raw.flights if f.t0 - 0.01 <= a["t"] + 0.02 < f.t1), None)
    came = land if land is not None else next((x for x in np.arange(a["t"] + 0.1, a["t"] + 2.5, 1 / 60) if there(f.pos(x), x, other_side(a["side"]))), None) if f else None
    f = later.raw.flights[0] if later.raw.flights and later.raw.events[0].kind == "start" and later.raw.events[0].t < b["t"] - 0.05 else None
    left = next((x for x in np.arange(f.t0, f.t0 - 2.0, -1 / 60) if there(f.pos(x), x, other_side(b["side"]))), None) if f else None
    if came is None or left is None:
        return None
    came, left = at(came), at(left)
    gap, fits = left - came, []
    for n in range(1 if a["side"] == b["side"] else 0, 8, 2):
        if abs(left - a["at"]) < 0.35 if n == 0 else (n - 1) * PACE < gap + 0.1 and -0.3 < gap < WAIT + (n - 1) * 1.5:
            fits.append(n)
    return None if len(fits) != 1 else [came + gap * (k + 0.5) / fits[0] for k in range(fits[0])]


def adrift(plays: list[Play], first: float, over: float, scene) -> tuple[float, float]:
    """看得到球在飛、卻不屬於任何一拍的時間，各有幾秒：(first 之前, over 之後)。"""
    i = np.where(np.isfinite(scene.ball[:, 0]))[0]
    if len(i) < 3:
        return 0.0, 0.0
    gap, t = i[2:] - i[:-2], i[1:-1] / scene.fps
    fly = (gap <= 6) & (np.hypot(*(scene.ball[i[2:]] - scene.ball[i[:-2]]).T) > FLY * 30.0 / scene.fps * gap)
    for f in (f for q in plays for f in q.raw.flights):
        fly &= (t < f.t0 - 0.02) | (t > f.t1 + 0.02)
    at = scene.t[i[1:-1]]
    return float((fly & (at < first)).sum() / scene.fps), float((fly & (at > over)).sum() / scene.fps)


def hasty(p: Play, total: int, late: float, scene) -> str:
    """說沒幾拍就結束了。把球跟丟了也會看成這樣，所以之後還有動靜的要說出來；一拍就結束（發球失誤）本來就少見，一定請人看一眼。"""
    if total > SOON:
        return ""
    if total == 1:
        return "只看到發球就結束了：發球失誤很少見，也可能是接發球之後都沒看到球"
    if late >= FAINT:
        return f"說 {total} 拍就結束，但之後還看得到球在飛，也可能是中間跟丟了球"
    c, at = getattr(scene, "clicks", None), p.shots[-1]["at"]
    if c is not None and p.over - at >= DEAD and ((np.asarray(c) > at + HUM[0]) & (np.asarray(c) < at + HUM[1])).sum() >= HUM[2]:
        return f"說 {total} 拍就結束，但之後還有好幾聲像擊球的聲音，也可能是後面沒看到球"
    return ""


def unheard(p: Play, scene) -> list[int]:
    """連著兩拍隔得很近、又都聽不到聲音的，是哪幾對（shots 的第幾個和下一個）。"""
    c = getattr(scene, "clicks", None)
    if c is None or not len(c):
        return []
    quiet = [np.abs(c - s["at"]).min() > QUIET for s in p.shots]
    return [k for k in range(len(p.shots) - 1) if quiet[k] and quiet[k + 1] and p.shots[k + 1]["at"] - p.shots[k]["at"] < CLOSE]


def unseen(p: Play, winner: str, scene) -> float | None:
    """球飛到得分的那一隊手邊就看不到了，那一刻又有擊球聲：最後還有一拍（打得太快，或被人擋住）。→ 那一拍是第幾秒。"""
    e, c = p.raw.events[-1], getattr(scene, "clicks", None)
    if e.kind != "end" or p.shots[-1]["side"] == winner or c is None or not len(c):
        return None
    i = min(int(e.t * scene.fps), len(scene.t) - 1)
    near = min((float(np.nan_to_num(np.hypot(*(scene.feet[z][i] - e.pos[:2])), nan=99)) for z in ((1, 2) if winner == NEAR else (3, 4)) if z in scene.feet), default=99.0)
    at = float(np.interp(e.t * scene.fps, np.arange(len(scene.t)), scene.t))
    return at if near < BESIDE and np.abs(c - at).min() < QUIET else None


def taped(p: Play, scene) -> bool:
    """最後一拍碰球的地方就在網子上，那一隊的兩個人又都搆不到：是球碰到網子，不是有人打。"""
    x = p.shots[-1]
    i, who = min(int(x["t"] * scene.fps), len(scene.t) - 1), (1, 2) if x["side"] == NEAR else (3, 4)
    far = [float(np.hypot(*(scene.feet[z][i] - x["contact"][:2]))) for z in who if z in scene.feet]
    return abs(x["contact"][1] - 22) < TAPE and len(far) == 2 and all(v > ALONE for v in far)  # 有人沒看到（nan）就不算


def answered(plays: list[Play], p: Play) -> float | None:
    """說這一分結束了，可是對方很快又打了一拍，球也看得很清楚：擦網過去了、或是落在線上，其實還在打。→ 結束之後幾秒。"""
    for q in plays:
        if q is p or not q.shots or not q.raw or q.shots[0]["side"] == p.shots[-1]["side"]:
            continue
        gone, out = q.shots[0]["at"] - p.over, next((f for f in q.raw.flights if f.t0 > q.shots[0]["t"] - 0.02), None)
        if q.shots[0]["at"] > p.shots[-1]["at"] and gone < ANSWER and out is not None and out.n_obs >= CLEAR:
            return gone
    return None


def grazed(p: Play, scene) -> float | None:
    """最後一球落在界內之後，經過對方手邊（或就在那裡跟丟了），那一刻又有擊球聲：有碰到、沒有接好，也算一拍。→ 那一拍是第幾秒。"""
    c, side = getattr(scene, "clicks", None), p.shots[-1]["side"]
    k = next((k for k, e in enumerate(p.raw.events) if e.kind == "bounce" and e.t > p.shots[-1]["t"]), None)
    if c is None or not len(c) or p.reason not in ("winner", "line") or k is None or side_of(p.raw.events[k].pos[1]) == side:
        return None
    i = np.arange(len(scene.t))
    a, b = p.raw.events[k].t, min((e.t for e in p.raw.events[k + 1:]), default=np.inf)
    f, who = next((f for f in p.raw.flights if f.t0 - 0.01 <= a + 0.02 < f.t1), None), (3, 4) if side == NEAR else (1, 2)
    for u in c:
        x = float(np.interp(u, scene.t, i)) / scene.fps
        if not GRAZE_S[0] < x - a < GRAZE_S[1] or x > b - 0.05:
            continue
        if p.touch:
            return float(u)
        for y in np.arange(max(x - 0.08, a), min(x + 0.08, b), 1 / 60) if f is not None else ():
            q, j = f.pos(y), min(int(y * scene.fps), len(scene.t) - 1)
            if q[2] < 8 and any(np.hypot(*(scene.feet[z][j] - q[:2])) < BESIDE for z in who if z in scene.feet):
                return float(u)
    return None


def passed(p: Play) -> bool:
    """最後一拍的球沒有轉向，繼續往那個人的身後飛：只是從旁邊經過，沒有人碰到。"""
    h = next((e for e in reversed(p.raw.events) if e.kind == "hit"), None)
    if h is None or h.v_in is None or h.v_out is None:
        return False
    a, b = h.v_in[:2], h.v_out[:2]
    return bool((b[1] > 0) == (h.pos[1] > 22) and a @ b > STRAIGHT * np.linalg.norm(a) * np.linalg.norm(b))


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


def covered(p: Play, lost: int, scene) -> str:
    """重播擋住了這一分的哪裡："start" 前面幾拍、"middle" 中間、""：沒有。"""
    first, last = p.shots[0]["at"], p.shots[-1]["at"]
    runs = scene.replays if scene is not None else []
    if lost and any(a < first and b > first - SERVE_S * lost - 0.4 for a, b in runs):
        return "start"
    return "middle" if any(a > first and b < last for a, b in runs) else ""


def turned_over(p: Play, scene) -> bool:
    """這一分中間切到（或切離）一個方向還不確定的鏡頭：近端和遠端可能弄反。"""
    i = np.minimum(np.searchsorted(scene.t, [q["at"] for q in p.shots]), len(scene.t) - 1)
    on = {scene.where.of(scene.shots[k].spot) for k in scene.cam[i] if k >= 0} if scene.where else set()
    return any(scene.where.sure(a, b) < AIMED for a in on for b in on if a != b)


def remark(p: Play | None, lost: int, replay: str, scene) -> str:
    """備註：影片裡真的沒拍到的才寫。拍到了、只是軟體看不清楚的，寫在那一格的理由裡，不寫在備註。"""
    if replay or (p is None and scene is not None and scene.replays):
        return HIDDEN
    if p is None or scene is None or not lost:
        return ""
    i = int(np.clip(np.searchsorted(scene.t, p.shots[0]["at"] - SERVE_S * lost), 0, len(scene.t) - 1))
    return f"{AWAY}，沒拍到{'發球' if lost == 1 else '發球和接發球'}" if scene.cam[i] < 0 else ""


def broken(p: Play, lost: int, scene, soon: float = 2.5) -> tuple[bool, bool]:
    """看的這一段是不是把這一分切斷了：(一開始就已經在打, 看到最後還在打)。soon：開始之後多久以內就看到第一拍。"""
    t = scene.t if scene is not None and len(scene.t) else np.array([0.0, p.over + 9.0])
    return bool(lost and p.shots[0]["at"] - t[0] < soon), bool(p.winner is None and t[-1] - p.over < (0.4 if p.reason == "line" else 2.0))


def short(r: dict, plays: list[Play], end: tuple[str | None, float], scene) -> tuple[bool, bool]:
    """要不要再往前、往後多看一點：這一分被切斷了，或整段都沒看到球。"""
    serve = r["auto"].get("serve", {}).get("v")
    side = None if end[0] is None or serve not in ("A", "B") else end[0] if serve == "A" else other_side(end[0])
    p, later = parts(plays, side, scene)
    return (True, True) if p is None else (broken(p, missing(p, side)[0], scene, 5.0)[0], broken(later or p, 0, scene)[1])


def fill(r: dict, plays: list[Play], end: tuple[str | None, float], scene=None) -> tuple[dict, list[dict]]:
    """r：切好的一分（auto 裡有計分板讀到的發球隊、得分隊）；end：ends() 的結果；scene：solve.Scene，球員在哪裡。
    → (要換掉的格子, 每一拍)。"""
    board = {f: r["auto"].get(f, {}).get("v") for f in ("serve", "winner")}
    team = {} if end[0] is None else {end[0]: "A", other_side(end[0]): "B"}
    (serve, winner), told = sides(r, end), board["winner"] in ("A", "B")
    p, later = parts(plays, serve, scene)
    if p is None:
        note = remark(p, 0, "", scene)
        return {**{f: cell(UNSURE, "低", "這一段看不出球路" + (f"（{note}）" if note else "")) for f in SHOTS}, **({"note": cell(note, "中")} if note else {})}, []
    doubt: list[tuple[float, str]] = []
    clash: list[str] = []  # 和看到的拍數互相矛盾的證據：有的話，這個拍數不可能對
    last = None  # 最後一拍看不到球、只聽到聲音的話，是第幾秒
    if not later and scene and (by := passed(p) or taped(p, scene)) and (q := without_last(p, scene.feet, scene.fps, scene.t, scene.ball)) and q.shots and q.winner in (None, winner or q.winner):
        by = "球的方向沒有變，當成只是從旁邊經過" if passed(p) else "是球碰到網子，旁邊沒有人"
        p = q
        doubt.append((0.6, f"最後還有一下，{by}，沒有算進去"))
    gap = between(p, later, scene) if later and scene else None  # 中間看不到的那幾拍
    if later:
        away = f"打到一半有 {later.shots[0]['at'] - p.shots[-1]['at']:.0f} 秒看不到球"
        doubt.append((2.0, f"{away}，後面又還在打") if gap is None else (0.6, f"{away}，照前後的球路和兩隊輪流打，推算中間{'打了 %d 拍' % len(gap) if gap else '沒有漏掉'}"))
        if gap is not None and winner and later.winner != winner:
            if later.winner:
                clash.append(f"照球路看是{_team(team, later.winner)}得分，和計分板不一樣")
            else:
                doubt.append((0.6, "看不出最後一球落在哪裡，沒辦法和得分隊核對"))
    elif winner and p.winner and winner != p.winner:  # 對不上：最後碰的那一下，可能是球死了之後順手碰的
        q = without_last(p, scene.feet, scene.fps, scene.t, scene.ball) if scene else None
        if q is not None and q.shots and q.winner == winner:
            p, touched = q, True
            doubt.append((0.6, "最後還有人碰了一下球，看起來已經死球，沒有算進去"))
        else:
            clash.append(f"照球路看是{_team(team, p.winner)}得分，和計分板不一樣")
    elif winner and not p.winner and scene and (last := unseen(p, winner, scene)):
        doubt.append((0.6, "最後一拍看不到球：球飛到得分的那一隊手邊的時候有擊球聲，所以多算一拍"))
    elif winner == p.shots[-1]["side"] and scene and (last := grazed(p, scene)):
        doubt.append((0.6, "最後一球落地之後經過對方手邊，那一刻有擊球聲，當成有碰到、沒有接好，所以多算一拍"))
    elif winner and not p.winner:
        doubt.append((0.6, "最後一球落在線邊，分不出界內界外，沒辦法和得分隊核對" if p.reason == "line" else "看不出最後一球落在哪裡，沒辦法和得分隊核對"))
        if p.reason != "line" and any(q.shots and 0 < q.shots[0]["at"] - p.shots[-1]["at"] < AFTER for q in plays):
            doubt.append((1.0, "看不到球之後又有人碰球，後面可能少算了"))
    elif not told and not p.winner:
        doubt.append((1.0, "看不出最後一球落在哪裡，也沒有計分板可以核對"))
    if last is None and (later or p).winner and (gone := answered(plays, later or p)) is not None:
        clash.append(f"看起來結束之後 {max(gone, 0):.1f} 秒，對方又打了一拍，其實還沒結束")
    if (raw := (later or p).raw) and raw.extra > 0.5:
        doubt.append((0.6 + min(1.0, raw.extra / 10), "最後一拍怎麼結束，看起來有兩種可能，選了和計分板對得上的那一種"))
    if scene is not None and turned_over(p, scene):
        doubt.append((1.0, "有一個鏡頭分不出是從哪一邊拍的，切過去之後可能多算或少算一拍"))
    if any(q.raw and q.raw.rushed for q in (p, later) if q):
        doubt.append((0.6, "有兩拍隔不到 0.2 秒，不可能，當成看錯拿掉了"))
    if p.touch and not later and last is None:
        doubt.append((1.0, "最後一球落地之後跟丟了，旁邊就有人，可能有人碰到（那就要多一拍）"))
    lost, before = missing(p, serve)
    replay, back = covered(p, lost, scene), bool(scene and serve and (lost == 1 and _as_return(p, scene) or lost == 2 and _as_third(p, scene)))
    halfway = bool(scene and serve and lost and _engaged(p, scene))
    if replay == "start":
        before = f"{HIDDEN}，{before}"
    if lost:
        doubt.append((0.3 if back else 0.6 if lost == 1 and serve else 1.5, before))
    if serve is None:
        doubt.append((0.6, "還不能確定發球隊在畫面的哪一邊"))
    elif end[1] < 2.0:
        doubt.append((0.6, "發球隊在哪一邊不太確定"))
    if p.blind:
        doubt.append((0.5 * len(p.blind), f"第 {'、'.join(str(k + lost + 1) for k in p.blind)} 拍之前有一段看不到球" + (f"（{HIDDEN}）" if replay == "middle" else "")))
    if p.off > OFF:
        doubt.append((2.0, "算出來的球路和畫面對不起來"))
    if forced := p.raw.forced:
        doubt.append((2.0, FORCED))
    if pairs := unheard(p, scene):
        doubt.append((1.0, f"第 {'、'.join(f'{lost + k + 1} 和 {lost + k + 2}' for k in pairs)} 拍隔不到 {CLOSE} 秒，又都聽不到聲音，可能不是有人打（那就要少兩拍）"))
    if not later and (p.reason == "kitchen_fault" or abs(p.shots[-1]["contact"][1] - 22) < AT_NET):
        doubt.append((1.0, "最後一拍貼著網子，可能只是球碰到網子、不是有人打（那就要少一拍）"))
    early, late = adrift(plays, p.shots[0]["at"], (later or p).over, scene) if scene else (0.0, 0.0)
    if late > LATE:
        clash.append(f"看起來結束之後，還有 {late:.0f} 秒看得到球在飛")
    if early > EARLY:
        doubt.append((1.0, f"第一拍之前還有 {early:.0f} 秒看得到球在飛，前面可能少算了"))
    seen = lost + len(p.shots)
    resume = seen + len(gap or [])  # 後半段的第一拍是第 resume + 1 拍
    if gap is not None and later.blind:
        doubt.append((0.5 * len(later.blind), f"第 {'、'.join(str(k + resume + 1) for k in later.blind)} 拍之前有一段看不到球"))
    if vague := [lost + k + 1 for k, s in enumerate(p.shots) if loose(scene, s["t"])]:
        doubt.append((0.6 if len(vague) < 3 else 1.0, f"第 {'、'.join(map(str, vague[:4]))}{'…' if len(vague) > 4 else ''} 拍的時候，場地線只對上一部分"))
    if behind := low(p, scene):
        doubt.append((1.0, BEHIND))
    total = seen + (last is not None) if gap is None else resume + len(later.shots)
    if late <= LATE and (why := hasty(later or p, total, late, scene) if scene else ""):
        doubt.append((0.6, why))
    bad = 2.0 * len(clash) + sum(d for d, _ in doubt)
    level = "高" if bad < 0.5 else "中" if bad < 1.4 else "低"
    out = {"total": cell(total, level, "；".join(w for _, w in doubt))}
    if scene and total >= 5:  # 讀不到計分板：看到誰發球，就是誰
        first = p.shots[0]["side"]
        out["net"] = arrive(p, lost, serve or (other_side(first) if lost % 2 else first), scene)
        if gap is not None and out["net"]["v"] == "沒到":  # 後半段才到的
            out["net"] = arrive(later, resume, serve or (other_side(first) if lost % 2 else first), scene)
    if scene:
        out["second"] = landed(p, lost, total, bool(winner and winner == serve and not later), scene)
        for f, n in (("third", 3), ("fourth", 4), ("fifth", 5)):
            if total >= n:
                q, k = (p, n - 1 - lost) if n <= seen else (later, n - 1 - resume) if gap is not None and n > resume else (None, 0)
                out[f] = cell(UNSURE, "低", "這一拍看不到球" + ("" if later else "，只聽到聲音")) if q is None else contact(q, k, scene) if n == 4 else stroke(q, k, scene, n == 5)
        for f, n in (("third", 3), ("fourth", 4), ("fifth", 5), ("net", total)):  # 前面可能漏了一拍，那「第幾拍」就會跟著差
            if (lost > (0 if later and not back else 1 if serve else 0) or any(b + lost + 1 <= n for b in p.blind) or later and n > seen) and out.get(f, {}).get("c") == "高" and out[f]["v"] != "沒到":
                out[f].update(c="低" if later and not back else "中", why="前面有一段看不到球，第幾拍可能會差")
        for f, n in (("third", 3), ("fourth", 4), ("fifth", 5)):
            if out.get(f, {}).get("v", UNSURE) != UNSURE and loose(scene, (p.shots[n - 1 - lost] if n <= seen else later.shots[n - 1 - resume])["t"]):
                out[f].update(c="低", why=VAGUE)
        for f in SHOTS[1:]:
            if behind and out.get(f, {}).get("c") == "高":
                out[f].update(c="中", why=BEHIND)
            if forced and out.get(f, {}).get("c") in ("高", "中"):
                out[f].update(c="低", why=FORCED)
    for f, v in implied(total, board["serve"], board["winner"]).items():
        out[f] = cell(v, level, "照總拍數推的")
    shots = []
    t0 = p.shots[0]["at"]
    for k in range(lost):
        shots.append({"n": k + 1, "t": round(max(0.0, t0 - SERVE_S * (lost - k)), 2), "side": SIDES[serve if k % 2 == 0 else other_side(serve)] if serve else None,
                      "team": board["serve"] if serve and k % 2 == 0 else team.get(other_side(serve)) if serve else None, "c": "低", "why": "沒拍到，時間是往回推的"})
    for q, before_it in ((p, lost), *(((later, resume),) if gap is not None else ())):
        for k, x in enumerate(gap or [] if q is later else []):
            z = other_side(p.shots[-1]["side"]) if k % 2 == 0 else p.shots[-1]["side"]
            shots.append({"n": seen + k + 1, "t": round(x, 2), "team": team.get(z), "side": SIDES[z], "c": "低", "why": "看不到球，時間是照前後的球路推算的"})
        for k, s in enumerate(q.shots):
            vaguely = loose(scene, s["t"])
            foot = None if vaguely else s.get("foot") or None
            why = "擊球前有一段看不到球" if k in q.blind else VAGUE if vaguely else "" if foot else "看不清楚是誰打的"
            shots.append({"n": before_it + k + 1, "t": round(s["at"], 2), "team": team.get(s["side"]), "side": SIDES[s["side"]],
                          **({"x": round(foot[0] * FT, 2), "y": round((foot[1] - 22.0) * FT, 2)} if foot else {}), "c": "中" if why else "高", **({"why": why} if why else {})})
    if last is not None:
        z = other_side(p.shots[-1]["side"])
        shots.append({"n": total, "t": round(last, 2), "team": team.get(z), "side": SIDES[z], "c": "低", "why": "看不清楚，照聲音和計分板算的"})
    shots = [{k: v for k, v in s.items() if v is not None} for s in shots]
    out["start"] = cell(shots[0]["t"], "高" if not lost else "低" if lost > 1 else "中", before if lost else "")
    rest = later if gap is not None else p
    out["end"] = cell(round(max(rest.over, last or 0.0), 2), "高" if rest.winner else "中", "" if rest.winner else "看不出死球的那一刻")
    (head, tail), (began, broke) = r.get("edge") or (False, False), (broken(p, lost, scene)[0], broken(later or p, 0, scene)[1])
    began, broke, open_ = began and head, broke and tail, tail and not told and (later or p).winner is None  # 影片只拍到半分；影片結束之前跟丟了，計分板也還沒變
    if broke or later and gap is None or open_:
        why = "影片在這一分打完之前就結束了" if broke else f"第 {total} 拍之後有一段看不到球，後面又還在打" if later and gap is None else "影片到這裡為止，看不出這一分打完了沒有"
        out["total"] = cell(UNSURE, "低", f"{why}，不知道中間打了幾拍" if later and gap is None and not broke else f"{why}，到那時候看到 {total} 拍")
        out["end"] = cell(round((later or p).over, 2), "低", why)
        for f, v in (("net", "沒到"), ("third", EMPTY), ("fourth", "結束"), ("fifth", "無"), ("net", "無")):  # 後面還會不會有，不知道
            if out.get(f, {}).get("v") == v:
                out[f] = cell(UNSURE, "低", why)
    elif clash:  # 少算或多算了，差幾拍不知道：不猜
        why = "；".join(clash)
        out["total"] = cell(UNSURE, "低", f"看到 {total} 拍，但{why}")
        out["end"].update(c="低", why=why)
        for f, v in (("third", EMPTY), ("fourth", "結束"), ("fifth", "無"), ("net", "無")):  # 照總拍數推的，也不能算
            if out.get(f, {}).get("v") == v:
                out[f] = cell(UNSURE, "低", why)
        if out.get("net", {}).get("v") == "沒到":
            out["net"].update(c="低", why=why)
    if note := remark(p, lost, replay, scene):
        out["note"] = cell(note, "高" if replay else "中")
    if began or halfway or (replay == "start" and not back):  # 只看到後半段，不知道第一個看到的是第幾拍：不猜
        why = "影片一開始就已經在打了，不知道前面打了幾拍" if began else f"{HIDDEN}，不知道前面打了幾拍" if replay == "start" else "看到第一拍的時候，那一隊兩個人都已經在網前了：已經打到一半，不知道前面打了幾拍"
        out.update({f: cell(UNSURE, "低", why) for f in ("second", "third", "fourth", "fifth", "net", "total")}, start=cell(out["start"]["v"], "低", why))
        shots = [{**s, "c": "低", "why": why} for s in shots[lost:]]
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
    if e is None or e.pos_sd is None or astray(p, p.raw.events.index(e) - 1):
        return cell(UNSURE, "低", "看不出接發球落在哪裡")
    if loose(scene, e.t):
        return cell(UNSURE, "低", VAGUE)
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
BRISK = 0.55  # 兩拍隔的時間不到軟球要飛的幾成：一定是抽球
FLAT = ((1.55, 0.2), (28.5, -3.0), (13.8, 3.0))  # 吊球和抽球的分界和寬度：球速是「剛好吊進非截擊區」的幾倍、落地角度（度）、會落在離網多遠（ft）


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
    got = {"ratio": speed / soft, "drop": drop, "deep": away, "apex": _apex(flight), "kmh": speed * KMH}
    return float(np.mean([(x - m) / w for x, (m, w) in zip((got["ratio"], drop, away), FLAT)])), got


def _apex(flight) -> float:
    return float(max(flight.pos(t)[2] for t in np.linspace(flight.t0, flight.t1, 40)))


def brisk(p: Play, k: int) -> dict | None:
    """看不出球路的時候：對方很快就打回來，軟球飛不了那麼快，那就是抽球。隔得久的不猜（也可能是抽球落地之後才打）。"""
    a, b = p.shots[k], p.shots[k + 1] if k + 1 < len(p.shots) else {}
    if not a.get("foot") or not b.get("foot") or a["side"] == b["side"]:
        return None
    soft = math.sqrt(2 * math.dist(a["foot"], b["foot"]) * math.tan(math.radians(27)) / 32.2)  # 用 27 度吊過去要飛幾秒
    if b["t"] - a["t"] > BRISK * soft:
        return None
    return cell("抽球", "低" if {k, k + 1} & set(p.blind) else "中", "看不清楚球路，是從對方很快就打回來看出來的")


def stroke(p: Play, k: int, scene, dinks: bool) -> dict:
    """吊球：慢、弧線高、送往非截擊區；抽球：快、平；挑高球是其他。dinks：第五拍，已經在網前打的丁克也算其他。k：看得到的第幾拍。"""
    if k < 0:
        return cell(UNSURE, "低", "沒拍到這一拍")
    ev, at = p.raw.events, p.shots[k]["t"]
    i = min((i for i, e in enumerate(ev[:-1]) if e.kind == "hit"), key=lambda i: abs(ev[i].t - at), default=None)
    if i is None or i >= len(p.raw.flights) or ev[i].v_out is None or astray(p, i):
        return brisk(p, k) or cell(UNSURE, "低", "看不出這一拍的球路")
    z, got = flatness(ev[i], p.raw.flights[i])
    lob = 1 / (1 + math.exp(-1.5 * (got["apex"] - LOB_FT))) if got["deep"] > 11 else 0.0
    drive = 1 / (1 + math.exp(-2.0 * z))
    near = 0.0
    if dinks and p.shots[k].get("player") in scene.feet:
        d, sd, gap = stand(scene, p.shots[k]["player"], at)
        near = 0.5 * (1 + math.erf((NEAR_NET - d) / (sd * math.sqrt(2)))) if gap <= LOOK_S else 0.5
    chance = {"抽球": (1 - lob) * drive, "吊球": (1 - lob) * (1 - drive) * (1 - near), "其他": lob + (1 - lob) * (1 - drive) * near}
    v, second = sorted(chance, key=chance.get)[:0:-1]
    c, few = chance[v], p.raw.flights[i].n_obs < 4 or k in p.blind
    a, b = (("挑高球" if lob > near else "網前的丁克") if q == "其他" else q for q in (v, second))
    if c < 0.6:
        return cell(UNSURE, "低", "剛好站在離非截擊區線 1 公尺的地方，分不出是吊球還是網前的丁克" if {a, b} == {"吊球", "網前的丁克"} else f"球速和弧線剛好在{a}和{b}中間")
    why = "；".join(w for w, q in (("球飛的時候有一段看不到", few), (f"不是很明顯，也有點像{b}", c < 0.88)) if q)
    return cell(v, "高" if c >= 0.88 and not few else "中" if c >= 0.75 else "低", why)


# ---------------------------------------------------------------- 第四拍：碰到球的那一刻
WAIST = 0.25  # 腰在髖關節往肩膀的幾分之幾（約肚臍的高度）
REACH, REACH_SD, WIDE_SD = 2.3, 1.0, 2.5  # 擊球點在腳前面多遠（ft）：場邊鏡頭看得最準，實測 49 拍的中位數和標準差；左右差多少
BODY_SD = 0.22  # 用關節量腰的高度，差多少（ft）
KEEP, KEEP_SD = 0.35, 0.08  # 球撞上不動的球拍，彈回來剩幾成的速度
PUSH, PUSH_SD = 9.0, 3.0  # 球拍碰球時多快（ft/s）算有揮拍：約 6 以下幾乎不動，15 以上看得出揮拍


def tall(scene, player: int, t: float) -> tuple[float, float] | None:
    """這個人第 t 秒的腰離地多高：(ft, 離最近一次看到他幾秒)。人站在哪裡知道，畫面上的高度就能換成實際的高度。"""
    out, f = [], t * scene.fps
    J = scene.joints.get(player, {})
    for i in sorted((i for i in J if abs(i - f) <= LOOK_S * scene.fps and J[i][[5, 6, 11, 12], 2].min() > 0.3), key=lambda i: abs(i - f))[:2]:
        P, xy = scene.P[i], np.array(scene.tracks[player][i][:2])
        a, b = P[:, :2] @ xy + P[:, 3], P[:, 2]
        hip, top = ((a[1] - v * a[2]) / (v * b[2] - b[1]) for v in (J[i][[11, 12], 1].mean(), J[i][[5, 6], 1].mean()))
        out.append((hip + WAIST * (top - hip), 1 / (abs(i - f) + 0.5), abs(i - f) / scene.fps))
    if not out:
        return None
    h, w, gap = np.array(out).T
    return float(h @ w / w.sum()), float(gap[0])


def met(e, scene, player: int) -> tuple[float, float]:
    """碰球點離地多高：(ft, 標準差)。球路算出來的位置，沿著視線的方向最不準；用「通常在腳前面多遠」一起決定。"""
    i = int(np.clip(round(e.t * scene.fps), 0, len(scene.P) - 1))
    eye = -np.linalg.solve(scene.P[i][:, :3], scene.P[i][:, 3])
    ray = (e.pos - eye) / np.linalg.norm(e.pos - eye)
    x, y = (np.interp(e.t * scene.fps, np.arange(len(scene.feet[player])), scene.feet[player][:, k]) for k in (0, 1))
    front = -1.0 if y > 22 else 1.0
    sd = float(np.linalg.norm(e.pos_sd)) if e.pos_sd is not None else 1.5
    rows = np.array([[1 / sd, 0.0], [front * ray[1] / REACH_SD, (REACH - front * (e.pos[1] - y)) / REACH_SD], [ray[0] / WIDE_SD, (x - e.pos[0]) / WIDE_SD]])
    s = float(rows[:, 0] @ rows[:, 1] / (rows[:, 0] @ rows[:, 0]))
    return float(e.pos[2] + s * ray[2]), float(math.hypot(ray[2] / math.sqrt(rows[:, 0] @ rows[:, 0]), 0.08))


def push(e) -> tuple[float, float]:
    """碰球那一刻球拍往前多快：(ft/s, 標準差)。球拍不動的話，球只會彈回來幾成；多出來的速度都是球拍給的。"""
    turn = e.v_out - e.v_in
    n = turn / max(float(np.linalg.norm(turn)), 1e-6)
    came, went = -float(e.v_in @ n), float(e.v_out @ n)
    v = (went - KEEP * came) / (1 + KEEP)
    return v, math.hypot((e.speed_sd or 3.0) / (1 + KEEP), KEEP_SD * (came + v) / (1 + KEEP))


def contact(p: Play, k: int, scene) -> dict:
    """第四拍：先落地才打是「落地」；不然看碰到球的瞬間比同一個人的腰高還是低，球拍幾乎沒動的是「擋」。k：看得到的第幾拍。"""
    if k < 0:
        return cell(UNSURE, "低", "沒拍到這一拍")
    ev, at, who = p.raw.events, p.shots[k]["t"], p.shots[k].get("player")
    i = min((i for i, e in enumerate(ev) if e.kind == "hit"), key=lambda i: abs(ev[i].t - at), default=None)
    e, before = (ev[i], ev[i - 1] if i else None) if i is not None else (None, None)
    if e is None or e.v_in is None or e.v_out is None or astray(p, i, i - 1, i - 2 if before is not None and before.kind == "bounce" else i):
        return cell(UNSURE, "低", "看不出這一拍的球路")
    f = int(round(e.t * scene.fps))
    hidden = np.isfinite(scene.ball[max(0, f - 2):f + 3, 0]).sum() < 2 or k in p.blind
    late = "碰到球的那一刻球被擋住，是用前後的球路算的" if hidden else ""
    if before is not None and before.kind == "bounce" and e.t - before.t > 0.09:
        return cell("落地", "中" if hidden else "高", late)
    waist = tall(scene, who, e.t) if who in scene.feet else None
    if waist is None:
        return cell(UNSURE, "低", "打球的人被擋住，看不出腰的高度")
    z, sd = met(e, scene, who)
    phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    short = 0.9 if before is not None and before.kind == "bounce" else phi((0.5 - z) / 0.25)  # 貼著地面碰到球：多半是剛彈起來
    high = phi((z - waist[0]) / math.hypot(sd, BODY_SD, 1.5 * waist[1]))
    v, vs = push(e)
    held = phi((PUSH - v) / math.hypot(PUSH_SD, vs))
    chance = {"落地": short, "高": (1 - short) * high * (1 - held), "低": (1 - short) * (1 - high) * (1 - held),
              "高擋": (1 - short) * high * held, "低擋": (1 - short) * (1 - high) * held}
    v_, c = max(chance.items(), key=lambda q: q[1])
    if c < 0.7:
        why = [w for w, q in (("碰球的高度和腰差不多", high), ("球拍只有輕輕動，分不出是擋還是揮", held),
                              ("球幾乎貼著地面，分不出是不是先落地了", short)) if 0.15 < q < 0.85]
        return cell(UNSURE, "低", "；".join(why) or "分不清楚")
    air = v_ != "落地"
    why = "；".join(w for w, q in ((late, hidden), ("球幾乎一落地就被打到", not air and c < 0.95), (f"碰球點只比腰{'高' if z > waist[0] else '低'}一點點", air and max(high, 1 - high) < 0.97),
                                 ("球拍幾乎沒動", "擋" in v_), (f"球拍動得不快，也可能算{'有揮拍' if '擋' in v_ else '擋'}", air and 0.04 < held < 0.96)) if q)
    level = "高" if c >= 0.95 and not hidden and "擋" not in v_ else "中" if c >= 0.85 else "低"
    return cell(v_, level, "" if level == "高" else why)


# ---------------------------------------------------------------- 球員在哪裡
KITCHEN, NEAR_NET = 7.0, 7.0 + 1 / FT  # 離網多遠（ft）：非截擊區線；線後 1 公尺
ENGAGED = 15.0  # ft：兩個人都離網這麼近，就是已經打到網前了（接發球、第三拍的時候，後面那一位至少 21 ft）
BACK_S = 0.35  # 切回現場之後，這麼久以內就看到球在飛
LOST = 9.0  # 不知道站在哪裡：標準差（ft）和「離最近一次看到他幾秒」都填這個
LOOK_S = 0.35  # 擊球前後這麼久都沒看到這個人，就說不知道他在哪裡


def stand(scene, player: int, t: float) -> tuple[float, float, float]:
    """球員在第 t 秒（從這一段開始算）的位置：(離網幾 ft, 標準差, 離最近一次真的看到他幾秒)。看兩隻腳的中間。"""
    f, xy, seen = t * scene.fps, scene.feet[player], np.fromiter(scene.tracks.get(player, {}), int)
    i = int(np.clip(round(f), 0, len(xy) - 1))
    p = np.array([np.interp(f, np.arange(len(xy)), xy[:, k]) for k in (0, 1)])
    gap = float(np.abs(seen - f).min()) / scene.fps if len(seen) else 9.0
    if not (np.isfinite(scene.P[i]).all() and np.isfinite(p).all()):  # 這一張找不到球場：不知道他站在哪裡
        return abs(float(p[1]) - 22.0), LOST, max(gap, LOST)
    q = scene.P[i][:, [0, 1, 3]] @ np.r_[p, 1.0]  # 畫面上差 1.5 個像素（寬 960），在地上差多少
    J = (scene.P[i][:2, :2] - np.outer(q[:2] / q[2], scene.P[i][2, :2])) / q[2]
    return abs(float(p[1]) - 22.0), float(np.hypot(0.15 + 4.0 * max(0.0, gap - 0.07), 1.5 * np.linalg.norm(np.linalg.pinv(J)[1]))), gap


def _as_return(p: Play, scene) -> bool:
    """看到的第一拍，站的位置像不像接發球：那一隊一個人在底線附近，一個人在網前。"""
    d = sorted(q[0] for q in _pair(p, scene))
    return len(d) == 2 and d[0] < 13 and d[1] > 17


def _pair(p: Play, scene) -> list[tuple[float, float, float]]:
    """看到的第一拍，打球那一隊的兩個人站在哪裡（stand）。"""
    s = p.shots[0]
    return [stand(scene, z, s["t"]) for z in ((1, 2) if s["side"] == NEAR else (3, 4)) if z in scene.feet]


def _engaged(p: Play, scene) -> bool:
    """看到的第一拍，打球那一隊兩個人都已經在網前：不可能是接發球，也不可能是第三拍。"""
    d = _pair(p, scene)
    return len(d) == 2 and all(q[0] < ENGAGED and q[2] <= LOOK_S for q in d)


def _as_third(p: Play, scene) -> bool:
    """一切回現場，球就已經在飛：是不是接發球打過來的。打完接發球的人還在往前跑，搭檔在網前；發球方兩個人都還在底線附近。"""
    e, side = p.raw.events[0], p.shots[0]["side"]
    i = int(round(e.t * scene.fps))
    if e.kind != "start" or i > BACK_S * scene.fps and (scene.cam[i - int(BACK_S * scene.fps):i] >= 0).all():  # 切回來一陣子才看到球：中間可能又打了一拍
        return False
    away = lambda who: sorted(stand(scene, z, e.t)[0] for z in who if z in scene.feet)  # noqa: E731
    ours, theirs = (away(who) for who in (((1, 2), (3, 4)) if side == NEAR else ((3, 4), (1, 2))))
    return len(ours) == len(theirs) == 2 and ours[0] > 17 and theirs[0] < 13 and theirs[1] > 14.5


def arrive(p: Play, lost: int, serve: str, scene) -> dict:
    """第幾拍到網前：從第五拍起，發球方擊球瞬間，兩個人第一次都在非截擊區線後 1 公尺內（或已在區內）。"""
    who, left, best, blind = (1, 2) if serve == NEAR else (3, 4), 1.0, {}, None
    for k, s in enumerate(p.shots):
        n = lost + k + 1
        if n < 5 or n % 2 == 0:
            continue
        if loose(scene, s["t"]):
            return cell(UNSURE, "低", f"第 {n} 拍的時候，{VAGUE}")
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
