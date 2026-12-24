"""把各自分析好的回合合併成一場比賽。

長影片是一個回合一個回合分開分析的：各有各的時間、機位和球員編號。合併時
  1. 時間都換成「整支影片的第幾秒」；
  2. 認出每一段的球員是同一場裡的誰：看帽子、上衣、褲子、鞋子的顏色，加上體型和慣用手。兩隊換過場地的回合轉 180°，
     所以同一隊永遠在同一邊、同一個顏色；
  3. 用合併後的資料重新算每位球員和兩隊的統計。
分不清楚搭檔兩人的回合會標出來（meta.match.parts[k].unsure），不會假裝知道。

合併的結果和單一段的 replay.json 格式相同，只有三個地方不一樣：骨架一個回合一段（poses.players[id].parts）、
每個回合各有錄音的時間差（rallies[k].sound.lag_ms）、多了 meta.match。
"""
from __future__ import annotations

import base64
import copy
import itertools

import numpy as np

from . import analytics, pose, sound, sync
from .court import COURT_LENGTH, COURT_WIDTH, FAR, NEAR, TEAM_COLORS, other_side, zone_of

PAD = 0.6  # 每個回合前後多留幾秒的動作
SIDES = (NEAR, FAR)


# ---------------------------------------------------------------- 1. 換場地：整個回合轉 180°
def turn(r: dict) -> dict:
    """把一段分析結果轉 180°：遠端變近端、左邊變右邊。球員的編號不變，只有隊伍的位置換了。會改到傳進來的 r。"""
    flip = lambda p: None if p is None else [round(COURT_WIDTH - p[0], 2), round(COURT_LENGTH - p[1], 2), *p[2:]]
    side = lambda s: other_side(s) if s in SIDES else s
    for p in r["players"]:
        p["team"] = side(p["team"])
        p["color"] = TEAM_COLORS.get(p["team"], p["color"])
    for q in r["rallies"]:
        for s in q["shots"]:
            s["side"] = side(s["side"])
            for k in ("contact", "foot", "landing", "aim"):
                s[k] = flip(s[k])
            s["net_x"] = None if s["net_x"] is None else round(COURT_WIDTH - s["net_x"], 2)
            s["landing_zone"] = zone_of(*s["landing"]) if s["landing"] else s["landing_zone"]
        for b in q["bounces"]:
            b["pos"] = flip(b["pos"])
            b["zone"] = zone_of(*b["pos"])
        for n in q["nets"]:
            n["pos"] = flip(n["pos"])
        if q.get("exit"):
            q["exit"]["pos"] = flip(q["exit"]["pos"])
        q["serving"], q["winner"] = side(q["serving"]), side(q["winner"])
        for f in q["faults"]:
            f["side"] = side(f["side"])
        for k in ("score_before", "score_after"):
            if q.get(k):
                q[k] = {NEAR: q[k][FAR], FAR: q[k][NEAR]}
    for b in r["ball"]:
        c = np.array(b["c"], float)
        c[:, :2] *= -1
        c[0, :2] += [COURT_WIDTH, COURT_LENGTH]
        b["c"] = np.round(c, 4).tolist()
    for t in r["player_tracks"].values():
        for q in t:
            q[1], q[2] = round(COURT_WIDTH - q[1], 2), round(COURT_LENGTH - q[2], 2)
    for q in ((r.get("poses") or {}).get("players") or {}).values():
        v = _joints(q["data"])
        gone = v[..., 0] == -32768
        v = v.astype(np.int32)
        v[..., 0], v[..., 1] = 100 * COURT_WIDTH - v[..., 0], 100 * COURT_LENGTH - v[..., 1]
        v[gone] = -32768
        q["data"] = _packed(v)
    spin = np.array([[-1, 0, 0, COURT_WIDTH], [0, -1, 0, COURT_LENGTH], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    for c in r["meta"]["cameras"]:
        c["center_ft"] = flip(c["center_ft"])
        if c.get("P"):
            c["P"] = np.round(np.array(c["P"], float) @ spin, 6).tolist()
    return r


def _joints(data: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data), "<i2").reshape(-1, 21, 3)


def _packed(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v).astype("<i2").tobytes()).decode()


# ---------------------------------------------------------------- 2. 誰是誰
SPREAD = np.array([11.0, 5.0, 5.0])  # 同一件衣服在不同回合之間會差多少 (L, a, b)：光線、角度、距離
WEIGHT = np.array([0.7, 1.0, 1.0, 0.5])  # 帽子或頭髮、上衣、褲子、鞋子
SCALE_SD = 0.035  # 體型（對數）
SWITCH = 3.5  # 沒有證據時，換場地的代價（約 3 % 的機會）
SURE = 2.0  # 比另一種可能好這麼多，才算有把握


class _Seen:
    """某一段裡看到的一位球員。"""

    def __init__(self, r: dict, p: dict):
        pid = str(p["id"])
        self.id, self.side = int(p["id"]), p["team"]
        w = (r.get("wear") or {}).get(pid) or [None] * 4
        self.wear = np.array([[np.nan] * 3 if q is None else q[:3] for q in w], float)
        body = ((r.get("poses") or {}).get("players") or {}).get(pid)
        self.scale = np.log(body["scale"]) if body else np.nan
        self.hits = sum(s["player"] == self.id for q in r["rallies"] for s in q["shots"])
        self.hand = body["hand"] if body and self.hits >= 3 else None


class _Known:
    """整場裡的一位球員：到目前為止看到的平均。"""

    def __init__(self, seen: list, shift: list):
        w = [s.wear - d for s, d in zip(seen, shift)]
        self.wear = np.full((4, 3), np.nan)
        for k in range(4):
            q = np.array([v[k] for v in w if np.isfinite(v[k, 0])])
            if len(q):
                self.wear[k] = np.median(q, axis=0) if len(q) > 2 else q.mean(0)
        s = [q.scale for q in seen if np.isfinite(q.scale)]
        self.scale = float(np.median(s)) if s else np.nan
        votes = sum((q.hits if q.hand == "l" else -q.hits) for q in seen if q.hand)
        self.hand = None if not votes else "l" if votes > 0 else "r"

    def cost(self, s: _Seen, shift: np.ndarray) -> float:
        """看到的 s 是這個人的代價（−對數機率，尾巴放厚一點：偶爾看錯一件衣服不要緊）。"""
        d = (((s.wear - shift - self.wear) / SPREAD) ** 2).sum(1)
        c = float(np.nansum(np.where(np.isfinite(d), WEIGHT * 3.0 * np.log1p(d / 4.0), 0.0)))
        if np.isfinite(s.scale) and np.isfinite(self.scale):
            c += min(0.5 * ((s.scale - self.scale) / SCALE_SD) ** 2, 2.0)
        if s.hand and self.hand and s.hand != self.hand:
            c += 1.5
        return c


def identify(parts: list[dict]) -> list[dict]:
    """每一段的球員是同一場裡的誰。parts：依時間排好的分析結果。

    回傳每一段的 {"map": 這一段的編號 → 整場的編號, "turned": 和第一段比起來兩隊有沒有換場地,
    "unsure": 沒有把握的事（"near"、"far"＝那一隊的兩個人分不清楚，"ends"＝不確定有沒有換場地）}。
    整場的編號：第一段的近端隊是 1、2，遠端隊是 3、4。
    """
    seen = [[_Seen(r, p) for p in r["players"]] for r in parts]
    rows = [{e: sorted((s for s in q if s.side == e), key=lambda s: s.id) for e in SIDES} for q in seen]
    doubles = [max(len(r[e]) for e in SIDES) > 1 for r in rows if any(r.values())]
    if not doubles:
        return [{"map": {}, "turned": False, "unsure": []} for _ in parts]
    size, n, zero = 2 if np.mean(doubles) >= 0.5 else 1, len(parts), np.zeros(3)
    team = {NEAR: [1, 2][:size], FAR: [3, 4][:size]}

    def seat(k, known, shift):
        """第 k 段 → [沒換場地, 換了場地] 各自最好的 (代價, 對照表, 每一隊兩人對調會差多少)"""
        price, out = {(s.id, i): q.cost(s, shift) for s in seen[k] for i, q in known.items()}, []
        for turned in (False, True):
            total, who, gap = 0.0, {}, {}
            for t in SIDES:
                ids = [s.id for s in rows[k][other_side(t) if turned else t]][:4]
                ways = [q[:len(ids)] for q in itertools.permutations([*team[t], *[None] * max(0, len(ids) - size)])]  # 人比位子多：多的那個不算
                c = [sum(price.get((a, i), 0.0) if i else 9.0 for a, i in zip(ids, q)) for q in ways]
                i = int(np.argmin(c))
                total += c[i]
                who.update({a: q for a, q in zip(ids, ways[i])})
                if ids and size > 1:
                    gap[t] = float(min((v for v, q in zip(c, ways) if q != ways[i]), default=np.inf) - c[i])
            out.append((total, who, gap))
        return out

    def drift(k, who, known):
        """這一段整體比平常亮多少、偏什麼顏色（自動曝光、白平衡、雲遮住太陽）：每個人一起變的部分。"""
        d = [s.wear - known[who[s.id]].wear for s in seen[k] if who.get(s.id) in known]
        d = np.concatenate(d) if d else np.zeros((0, 3))
        d = d[np.isfinite(d[:, 0])]
        return np.median(d, axis=0) * len(d) / (len(d) + 4.0) if len(d) >= 6 else zero

    def learn(maps, shifts, among):
        out = {}
        for i in (*team[NEAR], *team[FAR]):
            q = [(s, shifts[k]) for k in among for s in seen[k] if maps[k].get(s.id) == i]
            if q:
                out[i] = _Known(*map(list, zip(*q)))
        return out

    def path(known, shifts):
        """整場一起決定哪幾段換了場地：換一次要付代價，所以不會跳來跳去。→ (每一段的坐法, 換了沒, 換場地的把握, 總代價)"""
        got = [seat(k, known, shifts[k]) for k in range(n)]
        cost, step = np.array([[g[0] for g in q] for q in got]), SWITCH * (1 - np.eye(2))
        f, b = [cost[0]], [zero[:2]]
        for c in cost[1:]:
            f.append(c + (f[-1][None] + step).min(1))
        for c in cost[:0:-1]:
            b.append(((b[-1] + c)[None] + step).min(1))
        m = np.array(f) + np.array(b[::-1])  # 經過 [第幾段, 換了沒] 的最好走法
        e = m.argmin(1)
        return [got[k][e[k]] for k in range(n)], e.astype(bool).tolist(), np.abs(m[:, 0] - m[:, 1]), float(m[0].min())

    def settle(first):
        """從第 first 段出發，一段一段認，再反覆修正到不變為止。"""
        maps, shifts, done = [None] * n, [zero] * n, [first]
        maps[first] = {s.id: i for t in SIDES for s, i in zip(rows[first][t], team[t])}
        for k in sorted(range(n), key=lambda k: abs(k - first))[1:]:
            known = learn(maps, shifts, done[-12:])
            maps[k] = min(seat(k, known, zero), key=lambda q: q[0])[1]
            shifts[k] = drift(k, maps[k], known)
            done.append(k)
        ends = None
        for _ in range(12):
            known = learn(maps, shifts, range(n))
            got, now, sure, total = path(known, shifts)
            same, maps, ends = [g[1] for g in got] == maps and now == ends, [g[1] for g in got], now
            shifts = [drift(k, maps[k], known) for k in range(n)]
            if same:
                break
        return total, maps, ends, [{**g[2], "ends": v} for g, v in zip(got, sure)]

    full = sorted(range(n), key=lambda k: -sum(len(rows[k][t]) for t in SIDES))[:3]
    _, maps, ends, gaps = min((settle(k) for k in full), key=lambda q: q[0])
    # 編號跟著第一段：第一段的近端隊是 1、2（左、右），遠端隊是 3、4
    swap = {i: i for t in SIDES for i in team[t]}
    if ends[0]:
        ends, gaps = [not e for e in ends], [{**g, NEAR: g.get(FAR, np.inf), FAR: g.get(NEAR, np.inf)} for g in gaps]
        swap = dict(zip((*team[NEAR], *team[FAR]), (*team[FAR], *team[NEAR])))
    for t in SIDES:
        if [swap.get(maps[0].get(s.id)) for s in rows[0][t]] == team[t][::-1] and size == 2:
            swap = {a: team[t][::-1][team[t].index(b)] if b in team[t] else b for a, b in swap.items()}
    return [{"map": {a: swap.get(i) for a, i in m.items()}, "turned": e, "unsure": [t for t in (*SIDES, "ends") if g.get(t, np.inf) < SURE] if n > 1 else []} for m, e, g in zip(maps, ends, gaps)]


# ---------------------------------------------------------------- 同一段影片裡的幾個回合
def stretches(runs: list[tuple[int, int]], cam: np.ndarray, fps: float, apart_s: float = 2.0) -> list[tuple[int, int, int, int]]:
    """有球在飛的幾段（events.visible_runs）→ 把整支影片切成 [(從第幾格, 到第幾格, 有球的頭, 有球的尾), …]。
    兩段之間隔了 apart_s 秒以上，人可能換了位子，中間又常常是重播，追蹤不一定接得對。"""
    runs = sorted(runs)
    out = [list(runs[0])] if runs else []
    for a, b in runs[1:]:
        if a - out[-1][1] < apart_s * fps:
            out[-1][1] = max(b, out[-1][1])
        else:
            out.append([a, b])
    edge = [0]
    for (_, b), (a, _) in zip(out, out[1:]):  # 切在中間沒有拍球場的那一段（最長的）的正中間
        gone = np.where(cam[b:a] < 0)[0]
        g = max(np.split(gone, np.where(np.diff(gone) > 1)[0] + 1), key=len) if len(gone) else [0, a - b]
        edge.append(b + int(g[0] + g[-1]) // 2)
    return [(lo, hi, a, b) for lo, hi, (a, b) in zip(edge, [*edge[1:], len(cam)], out)]


def glimpses(parts: list[tuple[int, int, int, int]], trk, looks: int = 8) -> dict[int, list[int]]:
    """要認每個人的穿著，該看哪幾格：每一段平均挑幾個看得到最多人的瞬間。→ {幀: [球員, …]}"""
    seen = sum(np.isfinite(b[:, 0]).astype(int) for b in trk.boxes.values()) * ((trk.cam >= 0) & ~trk.dup)
    out = {}
    for _, _, a, b in parts:
        g = a + np.where(seen[a:b + 1] >= max(1, seen[a:b + 1].max()))[0]
        for k in g[np.unique(np.linspace(0, len(g) - 1, looks).round().astype(int))] if len(g) else ():
            out[int(k)] = [p for p, q in trk.boxes.items() if np.isfinite(q[k, 0])]
    return out


def straighten(trk, parts: list[tuple[int, int, int, int]], worn: dict[int, list]) -> int:
    """追蹤在某一段把同一隊的兩個人接反了的話，照穿著換回來。worn：球員 → [(第幾格, 穿著), …]。會改到 trk 和 worn；→ 換了幾次。
    分不清楚的（兩個人穿得一樣）就不動。"""
    side = {1: NEAR, 2: NEAR, 3: FAR, 4: FAR}  # players.associate 的編號
    seen = [{"players": [{"id": p, "team": side[p]} for p in sorted(trk.feet) if p in side], "rallies": [],
             "wear": {str(p): pose.outfit(np.array([w for g, w in v if lo <= g < hi])) for p, v in worn.items()}} for lo, hi, *_ in parts]
    n = 0
    for (lo, hi, *_), who in zip(parts, identify(seen)):
        for a, b in ((1, 2), (3, 4)):
            if not who["turned"] and side[a] not in who["unsure"] and who["map"].get(a) == b and who["map"].get(b) == a:
                _swap(trk, worn, a, b, lo, hi)
                n += 1
    return n


def _swap(trk, worn: dict, a: int, b: int, lo: int, hi: int):
    """第 lo 到 hi 格之間，a 和 b 對調。"""
    for q in (trk.feet, trk.boxes):
        if a in q and b in q:
            q[a][lo:hi], q[b][lo:hi] = q[b][lo:hi].copy(), q[a][lo:hi].copy()
    inside = lambda q, yes: {f: v for f, v in q.items() if (lo <= f < hi) == yes}
    x, y = trk.kps.get(a, {}), trk.kps.get(b, {})
    trk.kps[a], trk.kps[b] = dict(sorted({**inside(x, False), **inside(y, True)}.items())), dict(sorted({**inside(y, False), **inside(x, True)}.items()))
    x, y = worn.get(a, []), worn.get(b, [])
    worn[a], worn[b] = ([q for q in u if not lo <= q[0] < hi] + [q for q in v if lo <= q[0] < hi] for u, v in ((x, y), (y, x)))
    if trk.skeletons and a in trk.skeletons and b in trk.skeletons:
        x, y = trk.skeletons[a], trk.skeletons[b]
        i, j = ((lo <= q.frame) & (q.frame < hi) for q in (x, y))
        order = [np.argsort(np.r_[u.frame[~k], v.frame[m]]) for u, k, v, m in ((x, i, y, j), (y, j, x, i))]
        both = lambda u, k, v, m, o: pose.RawPose(*(np.concatenate([getattr(u, f)[~k], getattr(v, f)[m]])[o] for f in ("frame", "lm", "world", "score")))
        trk.skeletons[a], trk.skeletons[b] = both(x, i, y, j, order[0]), both(y, j, x, i, order[1])


# ---------------------------------------------------------------- 3. 合併
def merge(results: list[dict], at: list[float] | None = None, order: list[int] | None = None, title: str = "", found: int | None = None, ids: list[str] | None = None) -> dict:
    """幾段分析結果 → 一份。

    at：每一段從整支影片的第幾秒開始（預設用各自的 meta.source.start_s；分段下載的影片要另外給）。
    order：每一段是影片裡找到的第幾個回合（用來判斷中間有沒有漏掉的回合）。found：影片裡總共找到幾個回合。
    ids：每一段的代號，原樣寫進 meta.match.parts[k].id（合併後照時間排，沒有回合的段落會去掉）。
    """
    at = [r["meta"]["source"]["start_s"] for r in results] if at is None else list(at)
    order = [None] * len(results) if order is None else list(order)
    todo = sorted((k for k in range(len(results)) if results[k]["rallies"]), key=lambda k: at[k] + results[k]["rallies"][0]["start_t"])
    if not todo:
        return {**copy.deepcopy(results[0]), "meta": {**copy.deepcopy(results[0]["meta"]), "title": title or results[0]["meta"]["title"]}} if results else {}
    ids = [ids[k] if ids else None for k in todo]
    parts, at, order = [copy.deepcopy(results[k]) for k in todo], [float(at[k]) for k in todo], [order[k] for k in todo]
    who = identify(parts)
    seen = [(_Seen(r, p), w["map"].get(p["id"])) for r, w in zip(parts, who) for p in r["players"]]
    _listen_again(parts, at)
    for r, w in zip(parts, who):
        if w["turned"]:
            turn(r)
    _keep_once(parts, at)
    fps = float(np.median([r["meta"]["fps"] for r in parts]))
    teams = {i: NEAR if i < 3 else FAR for w in who for i in w["map"].values() if i}
    out = {"rallies": [], "ball": [], "player_tracks": {str(i): [] for i in sorted(teams)}}
    bodies, cams, cuts, shown, moves, jumps, info = {i: {"hand": {}, "scale": [], "parts": []} for i in teams}, [], [], [], [], [], []
    shaky, base = any(r["meta"].get("moves") for r in parts), parts[0]["meta"]
    for r, w, t0, nth, tag in zip(parts, who, at, order, ids):
        m, name, own = r["meta"], w["map"], r["meta"]["fps"]
        if not r["rallies"]:
            continue
        first, when = len(out["rallies"]), lambda t: None if t is None else round(t + t0, 3)
        frame = lambda t: int(round((t + t0) * fps))
        cam = [_camera(cams, c, m, base) for c in m["cameras"]]
        spans = [(max(0.0, q["start_t"] - PAD), q["end_t"] + PAD) for q in r["rallies"]]
        # 球員：每個回合前後各留一點
        for pid, track in r["player_tracks"].items():
            if name.get(int(pid)):
                into = out["player_tracks"][str(name[int(pid)])]
                for a, b in spans:
                    into += [[round((f / own + t0) * fps, 1), x, y] for f, x, y in track if a <= f / own <= b and (not into or (f / own + t0) * fps > into[-1][0] + 0.5)]
        for pid, q in ((r.get("poses") or {}).get("players") or {}).items():
            if not name.get(int(pid)):
                continue
            b, hz = bodies[name[int(pid)]], r["poses"]["hz"]
            hits = sum(s["player"] == int(pid) for z in r["rallies"] for s in z["shots"])
            b["hand"][q["hand"]] = b["hand"].get(q["hand"], 0) + hits + 0.1
            b["scale"].append((q["scale"], hits + 1))  # (體型, 權重)
            for a, z in spans:
                i, j = int(a * hz), min(q["n"], int(np.ceil(z * hz)) + 1)
                if j - i > 1:
                    b["parts"].append({"t0": round(t0 + i / hz, 4), "n": j - i, "data": _packed(_joints(q["data"])[i:j])})
        # 鏡頭
        lo, hi = spans[0][0], spans[-1][1]
        cuts += _windows(m.get("cuts") or [[0.0, 0]], lo, hi, t0, cam)
        late = [c["delay_s"] for c in m["cameras"]]
        shown += _windows(m.get("shown") or [[0.0, 0]], max(0.0, lo + min(late)), hi + max(late), t0, cam)
        jumps += [round(t + t0, 3) for t in m.get("jumps") or [] if lo + min(late) <= t <= hi + max(late)]
        if shaky:
            a, b = (lo + min(late)) * own, (hi + max(late)) * own
            q = [v for v in m.get("moves") or [] if a - 24 <= v[0] <= b + 24] or [[a, *[0] * 8], [b, *[0] * 8]]
            moves += [[round((v[0] / own + t0) * fps, 2), *v[1:]] for v in q if not moves or (v[0] / own + t0) * fps > moves[-1][0]]
        # 每個回合
        for q in r["rallies"]:
            _shift(q, when, frame, name)
            if q.get("sound"):
                q["sound"] = {**(m.get("sound") and {"lag_ms": m["sound"]["lag_ms"]} or {}), **q["sound"], "t0": round(q["sound"]["t0"] + t0, 2)}
            out["rallies"].append(q)
        out["ball"] += [{**b, "rally": b["rally"] + first, "t0": round(b["t0"] + t0, 4), "t1": round(b["t1"] + t0, 4)} for b in r["ball"]]
        src = m["source"]
        info.append({"at": round(t0, 3), "rallies": [first, len(r["rallies"])], "turned": w["turned"], "unsure": w["unsure"],
                     **({} if nth is None else {"order": nth}), **({} if tag is None else {"id": tag}), **({} if abs(src["start_s"] - t0) < 1e-3 else {"file_s": round(src["start_s"], 3)})})
    rallies = out["rallies"]
    _score(rallies, info)
    looks = {i: _Known([s for s, j in seen if j == i], [np.zeros(3)] * len(seen)).wear for i in teams}
    feet = _feet(out["player_tracks"], rallies, fps)
    stats = analytics.player_stats(rallies, feet, fps)
    for i, s in stats.items():
        s["team"] = teams[i]
    ranked, posed = sorted(teams), [r["poses"] for r in parts if r.get("poses")]
    fit = {"fit": 1} if posed and all(q.get("fit") for q in posed) else {}  # 有一段是舊版分析的，整場就照舊版的方式擺
    names = {i: f"Player {c}" for i, c in zip(ranked, "ABCD")}
    span = [q["end_t"] - q["start_t"] for q in rallies]
    share = lambda key: round(float(np.average([r["meta"].get(key) or 0.0 for r in parts], weights=[max(1, len(r["rallies"])) for r in parts])), 3)
    heard = [r["meta"]["sound"] for r in parts if r["meta"].get("sound")]
    asked = [s for q in rallies if q.get("sound") for s in q["shots"]]  # 用錄音核對過的
    err = [r["meta"]["calibration"]["error_px"] for r in parts if (r["meta"].get("calibration") or {}).get("error_px") is not None]
    return {
        "players": [{"id": i, "name": names[i], "team": teams[i], "color": TEAM_COLORS[teams[i]], **({"wear": [pose.swatch(q) for q in looks[i]]} if np.isfinite(looks[i]).any() else {})} for i in ranked],
        "rallies": rallies,
        "player_stats": {str(i): stats[i] for i in ranked if i in stats},
        "team_stats": analytics.team_stats(rallies),
        "tactics": analytics.tactics(rallies),
        "summary": analytics.summary(rallies),
        "ball": out["ball"],
        "player_tracks": out["player_tracks"],
        "poses": {**{k: v for k, v in posed[0].items() if k not in ("fit", "players")}, **fit, "players": {
            str(i): {"hand": max(b["hand"], key=b["hand"].get), "scale": round(sum(s * h for s, h in b["scale"]) / sum(h for _, h in b["scale"]), 3), "parts": b["parts"]} for i, b in sorted(bodies.items()) if b["parts"]}} if posed else None,
        "meta": {**{k: copy.deepcopy(v) for k, v in base.items() if k not in ("cameras", "cuts", "shown", "moves", "jumps", "sound")},
                 "title": title or base["title"], "fps": round(fps, 3), "frames": int(round(max(q["end_t"] for q in rallies) * fps)) + 1,
                 "source": {**base["source"], "start_s": 0.0}, "cameras": cams, "cuts": cuts, "shown": shown, "moves": moves if shaky else None, **({"jumps": jumps} if jumps else {}),
                 "ball_visible": share("ball_visible"), "live_view": share("live_view"), "camera_moves": any(r["meta"].get("camera_moves") for r in parts), "animated": all(r["meta"].get("animated", True) for r in parts),
                 "calibration": {"lines_matched": round(float(np.mean([r["meta"]["calibration"]["lines_matched"] for r in parts])), 3), "error_px": round(float(np.mean(err)), 2) if err else None},
                 "sound": {"heard": sum(s["sound_ms"] is not None for s in asked), "of": len(asked), "rest": sum(len(q["shots"]) for q in rallies) - len(asked), "chance": round(float(np.average([s["chance"] for s in heard], weights=[s["of"] for s in heard])), 3),
                           "lag_ms": int(np.median([s["lag_ms"] for s in heard]))} if heard else None,
                 "processing_s": round(sum(r["meta"].get("processing_s") or 0.0 for r in parts), 1),
                 "match": {"parts": info, "found": found, "played_s": round(sum(span), 1)}},
    }


def _listen_again(parts: list[dict], at: list[float]):
    """拍數太少、單獨聽不出來的回合，用別的回合量到的錄音時間差再核對一次。
    轉播的每個機位延遲都不同，所以錄音比畫面晚多少要看是哪個機位。同一個機位的都沒有，才拿時間最近的來用（手持拍攝時位置本來就一直變）。"""
    known = [(np.array(c["center_ft"], float), h["lag_ms"] - 1000 * c["delay_s"], h.get("loud", 1.2), t) for r, t in zip(parts, at) if (h := r["meta"].get("sound"))
             for i, c in enumerate(r["meta"]["cameras"]) if c.get("synced", i == 0 or bool(c["delay_s"]))]  # 時間差沒量出來的機位不算
    for r, t in zip(parts, at):
        m = r["meta"]
        for q in r["rallies"]:
            if known and not m.get("sound") and q["shots"]:
                seen = [[c for s, c in m.get("cuts") or [[0.0, 0]] if s <= x["t"] and c >= 0][-1:] or [0] for x in q["shots"]]
                same = {i: [k for k in known if sync.same_spot(k[0], m["cameras"][i]["center_ft"])] for i, in seen}
                close = {i: sorted(v or known, key=lambda k: abs(k[3] - t))[:3] for i, v in same.items()}
                lag = {i: float(np.median([k[1] for k in v])) + 1000 * m["cameras"][i]["delay_s"] for i, v in close.items()}
                sound.borrow(q, np.array([lag[i] for i, in seen]), float(np.median([k[2] for v in close.values() for k in v])))
            q.pop("echo", None)


def _keep_once(parts: list[dict], at: list[float]):
    """兩段的範圍有重疊時，同一個回合只留一次（留拍數多的）。"""
    kept = []
    for k, r in enumerate(parts):
        for q in list(r["rallies"]):
            a, b = at[k] + q["start_t"], at[k] + q["end_t"]
            twin = next((v for v in kept if min(b, v[1]) - max(a, v[0]) > 0.5 * min(b - a, v[1] - v[0])), None)
            if twin is None:
                kept.append((a, b, k, q))
                continue
            weak = (k, q) if len(q["shots"]) <= len(twin[3]["shots"]) else twin[2:]
            _drop(parts[weak[0]], weak[1])
            if weak[1] is not q:
                kept[kept.index(twin)] = (a, b, k, q)


def _drop(r: dict, q: dict):
    i = next(i for i, v in enumerate(r["rallies"]) if v is q)
    del r["rallies"][i]
    r["ball"] = [{**b, "rally": b["rally"] - (b["rally"] > i)} for b in r["ball"] if b["rally"] != i]


def _camera(cams: list[dict], c: dict, m: dict, base: dict) -> int:
    """→ 這個機位在合併後是第幾個。和已經有的幾乎一樣就共用。"""
    frame = {"image_size": m["image_size"], "size": m["source"]["size"], "crop": m["source"]["crop"]}
    same = all(frame[k] == (base["image_size"] if k == "image_size" else base["source"][k]) for k in frame)
    c = {**c, **({} if same else {"frame": frame})}  # 這一段的畫面大小或黑邊和別段不同
    P = np.array(c["P"], float)
    X = np.array([[x, y, z, 1.0] for x in (0, 20) for y in (0, 22, 44) for z in (0, 6)]).T
    look = lambda M: (M @ X)[:2] / (M @ X)[2]
    for i, q in enumerate(cams):
        if q.get("frame") == c.get("frame") and abs(q["delay_s"] - c["delay_s"]) < 1e-4 and abs(q["k1"] - c["k1"]) < 1e-3 and np.abs(look(np.array(q["P"], float)) - look(P)).max() < 0.35:
            q["share"] = round(q["share"] + c["share"], 3)
            return i
    cams.append(c)
    return len(cams) - 1


def _windows(marks: list, lo: float, hi: float, t0: float, cam: list[int]) -> list[list]:
    """[時刻, 機位] 的清單只留 lo–hi 這一段，換成整場的時間和機位；之後是空檔（−1）。"""
    k, out = marks[0][1], []
    for t, c in marks:
        if t <= lo:
            k = c
        elif t < hi:
            out.append([round(t + t0, 4), cam[c] if c >= 0 else -1])
    return [[round(lo + t0, 4), cam[k] if k >= 0 else -1], *out, [round(hi + t0, 4), -1]]


def _shift(q: dict, when, frame, name: dict):
    """一個回合的時刻、幀和球員編號換成整場的。"""
    who = lambda p: None if p is None else name.get(p)
    for s in q["shots"]:
        s["frame"] = frame(s["t"])
        for k in ("t", "landing_t", "net_cord"):
            s[k] = when(s[k])
        s["player"] = who(s["player"])
    for b in q["bounces"]:
        b["frame"], b["t"] = frame(b["t"]), when(b["t"])
    for n in q["nets"]:
        n["t"] = when(n["t"])
    q["start_frame"], q["end_frame"] = frame(q["start_t"]), frame(q["end_t"])
    q["start_t"], q["end_t"], q["server"] = when(q["start_t"]), when(q["end_t"]), who(q["server"])
    for f in q["faults"]:
        f["player"] = who(f["player"])


def _score(rallies: list[dict], info: list[dict]):
    """比分只在一段連續的回合裡有意義：中間可能漏了回合，就不能用「下一球是誰發」推回去。這裡只補得出來的結果，不假裝知道正式比分。"""
    part = [k for k, p in enumerate(info) for _ in range(p["rallies"][1])]
    for q in rallies:
        if q.pop("inferred", None):  # 單獨分析時推出來的，重新推
            q["winner"] = None
    runs, start = [], 0
    for i in range(1, len(rallies) + 1):
        if i < len(rallies):
            a, b, gap = info[part[i - 1]], info[part[i]], rallies[i]["start_t"] - rallies[i - 1]["end_t"]
            joined = a is b or ("order" in a and "order" in b and b["order"] == a["order"] + 1 and gap < 45)
            clear = rallies[i - 1]["serving"] != rallies[i]["serving"] or not {rallies[i]["serving"]} & {*a["unsure"], *b["unsure"]}
            if joined and clear:  # 同一隊繼續發的時候，要分得出是同一個人還是搭檔
                continue
        runs.append(rallies[start:i])
        start = i
    for run in runs:
        analytics.score_match(run)
    pts = {NEAR: 0, FAR: 0}
    for q in rallies:  # 分數接起來
        q["score_before"] = dict(pts)
        if q["point_scored"]:
            pts[q["winner"]] += 1
        q["score_after"] = dict(pts)


def _feet(tracks: dict, rallies: list[dict], fps: float) -> dict[int, np.ndarray]:
    """回合裡每一幀的位置（其他時候是 NaN），給統計用。"""
    n = int(round(max(q["end_t"] + PAD for q in rallies) * fps)) + 2
    out = {}
    for p, track in tracks.items():
        xy = np.full((n, 2), np.nan)
        if track:
            t = np.array(track, float)
            for run in np.split(t, np.where(np.diff(t[:, 0]) > 0.3 * fps)[0] + 1):
                f = np.arange(int(np.ceil(run[0, 0])), min(n - 1, int(run[-1, 0])) + 1)
                xy[f] = np.column_stack([np.interp(f, run[:, 0], run[:, k]) for k in (1, 2)])
        out[int(p)] = xy
    return out
