"""切出每一分：整場比賽有哪幾分、各從第幾秒打到第幾秒。

計分板每打完一分剛好變一次（見 board.py），所以總共幾分、誰發球、誰得分由計分板決定，和聲音完全獨立。
每一分的起點、終點聽擊球聲：兩次變動之間，挑一串最像來回的擊球聲。所有的分一起挑，才不會把前一分的最後幾拍算進下一分。
讀不到計分板時只聽聲音，信心一律是「低」。

這裡只求快（整場約一兩分鐘），時間差個一兩秒沒關係；之後逐分細看畫面（study.py）再修準。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import board, rallies
from .marks import TEAMS, UNSURE

LATE = 3.0  # 計分板最晚在下一分開始之後幾秒才變
REST = 2.0  # 上一分的最後一拍到下一分發球，最少隔幾秒
UNSEEN = 5.0  # 計分板看不出來的那一分（board.Point.hidden）和下一分之間，沒有計分板可以分，只能靠安靜幾秒
DEAF = 2.5  # 這一分一拍都沒聽到的代價
EARLY, TAIL = 8.5, 1.0  # 聽到的第一拍之前、最後一拍之後，至少留幾秒
REACH, AFTER = 25.0, 8.0  # 聲音可能只聽到後面的雜音：計分板變之前這麼多秒都要看；最後一拍之後最多再看幾秒
OVER = 0.9  # 最後一拍之後，大約幾秒球才死
STEADY = 0.6  # 計分板有這麼多時間都在畫面上，才能說「不在的時候就是重播」
BEGUN = 4.0  # 影片開始不到幾秒計分板就變了：那是影片開始之前打完的一分
GONE = 40.0  # 秒：最後一分打完，計分板這麼久都沒有再出現，才當作比賽結束了
ONE = 60.0  # 計分板從頭到尾都沒有變：影片不到這麼長，或聽起來也只有一分，才相信真的只有一分


@dataclass
class Span:
    """一分在哪裡。hits：聽到的每一拍。"""

    first: float
    last: float
    hits: list[float]
    score: float
    play: tuple[float, float]  # 播放時從哪裡到哪裡
    room: tuple[float, float] = (0.0, 0.0)  # 這一分最早、最晚可能在哪裡：前一次到這一次計分板變動之間


def _gain(c: np.ndarray, frames, cuts: np.ndarray) -> np.ndarray:
    """每一聲像不像擊球（對數機率）。同 rallies._search 的看法。"""
    t, q, db = c[:, 0] / 1000, c[:, 1], c[:, 2]
    sure = np.sort(db[q > 1.5])
    loud = sure[-max(1, len(sure) // 5)] if len(sure) else db.max()
    g = 1.3 * np.clip((q - 1.15) / 0.5, 0, 1) - np.clip((loud - 22 - db) / 6, 0, 1.5)
    if len(cuts):
        _, share = rallies.look(*frames)
        g = g - 0.5 * (share[np.maximum(np.searchsorted(frames[0], t, "right") - 1, 0)] < 0.04)
    return g


def spans(points: list, c: np.ndarray, frames=None, end: float = float("inf"), start: float = 0.0) -> list[Span | None]:
    """points：計分板說的每一分（board.Point）。c：每一聲 [毫秒, 分數, 響度]。start：第一分之前，計分板最後一次變的時候。→ 每一分在哪裡；一拍都沒聽到的是 None。"""
    n, m = len(points), len(c)
    if not n or not m:
        return [None] * n
    cuts = rallies.look(*frames)[0] if frames is not None and len(frames[0]) > 3 else np.zeros((0, 2))
    t, gain = c[:, 0] / 1000, _gain(c, frames, cuts)

    def crossed(a: float, b: float) -> float:
        if not len(cuts):
            return 0.0
        return float(min(1.0, (np.clip(np.minimum(cuts[:, 1], b) - np.maximum(cuts[:, 0], a), 0, None) / np.maximum(cuts[:, 1] - cuts[:, 0], 1e-3)).max()))

    # done[i][j]：前 i 分都放好了，而且最後一拍不晚於第 j 聲之前 → 最好的分數
    done = np.zeros((n + 1, m + 1))
    best, back, close = [np.full(m, -np.inf) for _ in range(n)], [np.full(m, -1) for _ in range(n)], [np.full(m, -np.inf) for _ in range(n)]
    for i, p in enumerate(points):
        a = (points[i - 1].before if i else start) - LATE
        b = p.after if np.isfinite(p.after) else end
        after = points[i - 1].after if i and not points[i - 1].hidden else -9.0
        for j in np.where((t > a) & (t < b - 0.1))[0]:
            k = int(np.searchsorted(t, t[j] - (UNSEEN if i and points[i - 1].hidden else REST)))  # 上一分最晚結束在哪一聲之前
            rested = t[j] - after  # 計分板變了之後過了多久才發球
            v, w = done[i][k] - 1.2 * float(np.clip((2.0 - rested) / 3.0, 0, 1)), -1
            for h in range(j - 1, -1, -1):
                g = t[j] - t[h]
                if g > rallies.LONGEST or t[h] <= a:
                    break
                if g < 0.28:
                    continue
                z = np.log(g / rallies.RHYTHM) / (rallies.FAST if g < rallies.RHYTHM else rallies.SLOW)
                u = best[i][h] - 0.5 * z * z
                if u > v:
                    u -= rallies.SWITCH * crossed(t[h], t[j]) if g > 0.5 else 0.0
                    if u > v:
                        v, w = u, h
            best[i][j], back[i][j] = v + gain[j], w
            close[i][j] = best[i][j] - 0.15 * max(0.0, b - t[j] - 6.0 if np.isfinite(p.after) and not p.hidden else 0.0)
        done[i + 1] = done[i] - DEAF
        run = np.maximum.accumulate(np.r_[-np.inf, close[i]])
        done[i + 1] = np.maximum(done[i + 1], run)
    out, j = [None] * n, m
    for i in range(n - 1, -1, -1):
        if done[i + 1][j] <= done[i][j] - DEAF + 1e-9:
            continue
        k = int(np.argmax(close[i][:j]))
        hits = [k]
        while back[i][hits[-1]] >= 0:
            hits.append(int(back[i][hits[-1]]))
        hits.reverse()
        first = float(t[hits[0]])
        j = int(np.searchsorted(t, first - REST))
        out[i] = Span(first, float(t[k]), [float(x) for x in t[hits]], float(best[i][k] - done[i][j]), (0.0, 0.0))
    for i, s in enumerate(out):
        p = points[i]
        lo = max((points[i - 1].before if i else 0.0) - LATE, (out[i - 1].last + 0.5) if i and out[i - 1] else 0.0, 0.0)
        hi = min(p.after if np.isfinite(p.after) else end, end)
        if p.hidden and i + 1 < n and out[i + 1]:
            hi = min(hi, max(out[i + 1].first - 1.0, s.last + 0.5 if s else 0.0))
        if s is None:
            continue
        # 發球那一聲常常聽不到（實測有四成晚了 2 秒以上，也有整分都沒聽到、只聽到打完之後的雜音），所以寧可多看幾秒，也不要漏掉發球
        s.room, s.play = (lo, hi), (max(lo, min(s.first - EARLY, hi - REACH)), min(max(hi, s.last + TAIL), s.last + AFTER, end))
    return out


def unseen(points: list, c: np.ndarray, frames=None, end: float = float("inf")) -> list:
    """計分板只標哪一隊發球、沒標第幾位：第一位發球員輸掉的那一分，計分板完全沒有變。規則說每一輪一定有這一分，可是不知道夾在哪兩次變動之間。
    看兩件事：哪裡聽得出多打了一分；哪兩次變動隔得特別久。

    一局的最後一輪可能根本沒換過人，看起來真的多打一分才算有。"""
    if not len(c):
        return points
    ends = lambda p: p.after if np.isfinite(p.after) else end
    shown = [p for p in points if not p.hidden]
    idle = [b.after - a.after - (s.last - s.first) for a, b, s in zip(shown, shown[1:], spans(shown, c, frames, end)[1:]) if s and np.isfinite(b.after)]
    alone = max(0.2, 1 - (len(points) - len(shown)) / max(len(idle), 1))  # 這些空檔裡，有幾成真的只打了一分：比較短的那幾成
    usual = float(np.quantile(idle, alone / 2)) if idle else 12.0  # 兩分之間，平常有幾秒沒在打

    def worth(turn: list, last: float) -> float:
        """這樣排說不說得通：聽到的擊球聲，加上每一段沒在打的時間像不像平常。"""
        t = c[:, 0] / 1000
        got = spans(turn, c[(t > last - LATE - 1) & (t < ends(turn[-1]) + 1)], frames, end, last)
        v, since, n, play = 0.0, last, 0, 0.0
        for p, s in zip(turn, got):
            v, n, play = v + (s.score if s else -DEAF), n + 1, play + (s.last - s.first if s else 0.0)
            if not p.hidden:
                v -= 0.15 * abs(ends(p) - since - play - n * usual)
                since, n, play = ends(p), 0, 0.0
        return v

    turns, out, last = [], [], 0.0  # last：這一輪開始之前，計分板最後一次變的時候
    for p in points:
        if turns and turns[-1][-1].row == p.row and not p.new_game:
            turns[-1].append(p)
        else:
            turns.append([p])
    for g, turn in enumerate(turns):
        known, lost = [p for p in turn if not p.hidden], [p for p in turn if p.hidden]
        fresh = turn[0].new_game or (g == 0 and turn[0].server == 2)  # 一局的第一輪只有一位發球員
        best = turn
        if known and not fresh:
            what = lost[0] if lost else replace(known[0], server=1, won=1 - turn[0].row, hidden=True, sure="低", why="計分板沒有標第幾位發球員，這一分只是聽起來多打了一分，請確認")
            before = [last] + [p.after for p in known]
            more = [known[:i] + [replace(what, before=before[i], after=known[i].after, points=known[i].points)] + known[i:] for i in range(len(known))]
            score = [worth(v, last) for v in more]
            best = more[int(np.argmax(score))] if lost or max(score) > worth(known, last) + 2.0 else known
        second = fresh  # 看不出來的那一分之後，都是第二位發球員
        for p in best:
            out.append(p if p.hidden else replace(p, server=2 if second or p.won == 1 - p.row else 1))
            second = second or p.hidden
        last = next((p.after for p in reversed(known) if np.isfinite(p.after)), last)
    return out


def _cell(v, c: str, why: str = "") -> dict:
    return {"v": v, "c": c, **({"why": why} if why else {})}


def _row(k: int, p, s: Span | None, lo: float, hi: float) -> dict:
    """一分 → 標記表的一列（只有這一步知道的欄位）。"""
    if s is None:  # 整段都放給人看
        start, end, play, room = _cell(round(lo, 2), "低", "這一分沒有聽到擊球聲，先給整段"), _cell(round(hi, 2), "低", "這一分沒有聽到擊球聲，先給整段"), (lo, hi), (lo, hi)
    else:
        c = "中" if s.score >= 0.55 * len(s.hits) and len(s.hits) >= 4 else "低"
        why = "用擊球聲找的，還沒有細看畫面"
        start, end, play, room = _cell(round(s.first, 2), c, why), _cell(round(s.last + OVER, 2), c, why), s.play, s.room
    auto = {"start": start, "end": end}
    if p is not None:
        auto["serve"] = _cell(TEAMS[p.row], p.sure, p.why if p.sure != "高" else "") if p.row >= 0 else _cell(UNSURE, "低", p.why)
        auto["winner"] = _cell(TEAMS[p.won], p.sure, p.why) if p.won >= 0 else _cell(UNSURE, "低", p.why or "計分板沒有更新")
        auto["new_game"] = _cell(bool(p.new_game), p.sure)
    else:
        auto["serve"] = auto["winner"] = _cell(UNSURE, "低", "計分板看不出來")
    return {"id": f"r{round(10 * (s.first if s else lo)):06d}", "auto": auto, "shots": [], "play": [round(v, 2) for v in play], "room": [round(v, 2) for v in room], "heard": [round(h, 2) for h in s.hits] if s else []}


def closing(p, length: float) -> bool:
    """這是不是比賽的最後一分：發球隊再得 1 分就贏，而且打完之後計分板就收掉了，一直到影片最後都沒有再出現。

    換邊計分的一局只會在發球隊得分的時候結束，所以這一分是發球隊得分。"""
    mine, his = p.points[p.row] + 1, p.points[1 - p.row]
    return p.won < 0 <= p.row and mine >= 11 and mine - his >= 2 and length - p.before > GONE


def edge(play: list[float], length: float) -> list[bool]:
    """這一段是不是一直到影片的最前面、最後面：可能只拍到半分。"""
    return [play[0] < 0.05, play[1] > length - 0.5]


def cut(path: str, box=None, tell=None, face: str | None = None) -> dict:
    """影片 → {"rallies": 每一分, "board": 計分板在哪裡或 None, "length": 秒, "note": 要告訴人的話, "clicks": 每一聲像擊球的聲音在第幾秒}。

    tell(0–1)：做到哪裡。face：計分板平常的樣子存到這個檔案（細看的時候，用它認出重播）；沒有計分板，或它常常不在，就不存。"""
    say = (lambda a, b: lambda f: tell(a + (b - a) * min(max(f, 0.0), 1.0))) if tell else (lambda a, b: None)
    e = rallies.energy(path)
    frames = rallies.shots(path)
    length = max(len(e) / 1000 if e is not None else 0.0, float(frames[0][-1]) if frames else 0.0)
    step = say(0.15, 0.85)
    b = board.read(path, box, (lambda k, t: step((k + t / max(length, 1.0)) / 2)) if step else None)
    points = board.decode(b.looks, b.dots) if b else []
    steady = bool(b) and np.mean([q.seen for q in b.looks]) >= STEADY
    if face and steady:
        b.face.save(face)
    if points:
        board.sharpen(path, b, points)
    if tell:
        tell(0.95)
    c = rallies.clicks(e) if e is not None else np.zeros((0, 3))
    note, rows, heard = [], [], rallies.find(e, frames) if e is not None else []
    only = len(points) == 1 and b.dots and (length < ONE or len(heard) < 2)  # 計分板從頭到尾都沒有變，可是看得到誰發球：這段影片裡只有一分，還沒打完
    if len(points) > 1 or only:
        real = [p for p in points if p.row >= 0]  # 規則不允許的跳動：不是一分
        if b.single:
            real = unseen(real, c, frames, length)
        got = spans(real, c, frames, length)
        for i, (p, s) in enumerate(zip(real, got)):
            lo, hi = real[i - 1].after if i else 0.0, min(p.after, length)
            if i == 0 and p.after < BEGUN:
                note.append("影片一開始計分板就變了：那一分在影片開始之前就打完，所以沒有列進來。")
                continue
            if p.won < 0 and (s is None or s.score < 2.0):  # 影片最後：計分板還沒變，也聽不出在打球
                continue
            rows.append(_row(i, p, s, lo, hi))
            if closing(p, length):
                rows[-1]["auto"]["winner"] = _cell(TEAMS[p.row], "中", "打完這一分，計分板就沒有再出現。發球隊再得 1 分就贏，一局只會在發球隊得分的時候結束")
            if only:
                rows[-1]["auto"]["serve"].update(c="中", why="這段影片裡發球的記號一直沒有變，沒辦法核對")
        if len(real) < len(points):
            note.append(f"計分板有 {len(points) - len(real)} 次跳到規則不允許的樣子（可能是裁判改分），請檢查前後那幾分。")
        if b.single:
            note.append("這個計分板只標哪一隊發球，沒有標第幾位發球員：第一位發球員輸掉的那一分，計分板看不出來，是照規則和擊球聲補上的。每一局最後一輪可能少一分，請留意。")
        if b.dots and b.odd > 0.03 and not only:
            note.append(f"計分板的發球記號有 {100 * b.odd:.0f}% 的時候和換邊計分的規則對不起來，可能有幾分讀錯，請多留意發球隊。")
        if not b.dots:
            note.append("計分板上找不到發球的圓點：換發球、沒有得分的那幾分看不出來，很可能漏掉幾分，發球隊也只是用分數推的，請從頭檢查。")
        if len(heard) > 1.3 * len(rows) + 3:  # 只聽聲音本來就會漏掉一些，所以聽到的還比較多，就是計分板漏了
            note.append(f"只聽擊球聲就像有 {len(heard)} 分，計分板只看出 {len(rows)} 分，很可能漏掉幾分，請從頭檢查。")
        if not steady:
            note.append("計分板常常不在畫面上，所以分不出哪些是重播：重播也可能被當成這一分，看的時候請留意。")
    else:
        note.append(("計分板從頭到尾都沒有變，看不出是誰發球、誰得分" if points else "讀不到計分板") + "：只用擊球聲切，發球隊和得分隊要自己標。")
        for i, r in enumerate(heard):
            rows.append(_row(i, None, Span(r["first"], r["last"], [], 0.0, (r["start"], r["end"])), r["start"], r["end"]))
        for i, r in enumerate(rows):  # 沒有計分板：到前後那兩分為止
            r["room"] = [rows[i - 1]["play"][1] if i else 0.0, rows[i + 1]["play"][0] if i + 1 < len(rows) else round(length, 2)]
    if e is None:
        note.append("這支影片沒有聲音，每一分的起點、終點只能看計分板。")
    for r in rows:
        r["edge"] = edge(r["play"], length)
    return {"rallies": rows, "length": round(length, 2), "note": note,
            "board": {"box": [round(v / board.WIDE, 4) if k % 2 == 0 else round(v / (board.WIDE * board.H / board.W), 4) for k, v in enumerate(b.box)], "dots": b.dots} if b else None,
            "changes": [[round(p.before, 2), round(p.after, 2) if np.isfinite(p.after) else None] for p in points],
            "clicks": [round(float(x) / 1000, 3) for x in c[:, 0]]}
