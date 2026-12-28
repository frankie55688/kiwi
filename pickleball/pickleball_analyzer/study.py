"""一場比賽 → 標記表。先切出每一分（快），再一分一分細看畫面。

  1. cut.py：計分板和擊球聲 → 有哪幾分、誰發球、誰得分、大約從第幾秒到第幾秒。
  2. look.py：每一分的畫面 → 鏡頭、球的候選、場上的人（最花時間；結果存在 look 資料夾，之後改了判斷方法也不用重看）。
     在另一個行程做（ahead.py），這邊同時做第 3 步。
     整場比賽會先平均挑幾十分看一次，用這一場自己的畫面把認球的網路多練一下（learn.py），再看全部。
  3. solve.py → cells.py：球路 → 每一拍、總拍數、開始、結束。鏡頭的方向、聲音比畫面晚多少、哪一隊在哪一邊，都用整場一起決定，
     所以每多看一分，前面幾分的答案可能更準；全部看完再統一算一次。

做到哪裡都存在 found.json：中斷了再執行一次會接著做，已經細看過的不重看；程式版本或模型變了才重來。
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import shutil
import time
import traceback
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import __version__, cells, solve
from .ahead import Ahead, Broken
from .cut import cut, edge
from .decoder import NEVER
from .fetch import fetch, is_link, video_id
from .marks import UNSURE
from .stamp import code

STAGES = ("cut", "look")  # 目前做到哪些階段；多一個階段，舊的結果就會重算
LOOK = 5  # 細看畫面的做法改了就加一：以前存的要重看
SHARP = 1000  # 畫面的高度不到這麼多：提醒畫質會影響答案
BOARD = "board.npz"  # 這一場的計分板平常長什麼樣子（board.Face）
ROOM = 2.0  # 細看之後，播放時前後各留幾秒
PLENTY, FIRST, HELD = 40, 30, 5  # 有這麼多分才先練習認球；先看幾分；每幾分留一分不拿來練，考新的和舊的
OWN = "own"  # 先看的那幾分、練好的權重放在這個資料夾
WIDER = (20.0, 40.0)  # 看完才發現這一分被切斷了：前面或後面多看幾秒，再看一次（最多兩次）


def _save(path: str, value: dict):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(path + ".tmp", path)


def _versions() -> dict:
    """推算用到的套件版本（論文要寫）。看畫面用什麼跑，記在每一分的結果裡（Raw.by）。"""
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("numpy", "opencv-python", "opencv-python-headless"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def _models() -> dict:
    """細看畫面用的模型；這台電腦還不能細看就是空的。"""
    from . import eye, look

    if not look.available():
        return {}
    with open(eye.weights(), "rb") as f:
        return {"找球": f"{eye.NAME}（自己訓練的，識別碼 {hashlib.sha256(f.read()).hexdigest()[:12]}）", "球員姿勢": look.POSE}


# ---------------------------------------------------------------- 細看
@dataclass
class Seen:
    """細看過的一分。"""

    raw: object
    cut: list  # solve.shots
    proof: list  # solve.evidence
    scene: solve.Scene | None = None
    plays: list = field(default_factory=list)
    deaf: list = field(default_factory=list)  # 完全不用聲音再算一次的 plays：量聲音晚多少、核對答案用
    used: tuple = ()  # 算的時候用的（鏡頭方向, 聲音晚多少）


def _solve(w: Seen, where: solve.Stand, lag: float | None, clicks: np.ndarray):
    """球路。鏡頭方向或聲音差和上次不一樣才重算。"""
    turns = tuple(bool(where.turn[j]) if (j := where.of(s.spot)) >= 0 else None for s in w.cut)
    if w.scene is not None:
        w.scene.where = where
    if w.used and w.used[0] == turns and (w.used[1] is None) == (lag is None) and abs((w.used[1] or 0) - (lag or 0)) <= 0.021:
        return
    if not w.used or w.used[0] != turns:
        w.scene, w.deaf = solve.scene(w.raw, where), []
        if w.scene is not None:
            w.deaf = _plays(w.scene)
    w.plays, w.used = w.deaf if w.scene is None or lag is None else _plays(w.scene, clicks, lag), (turns, lag)


def _plays(s: solve.Scene, *sound) -> list:
    solve.decode(s, *sound, sure=True)
    return [cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies]


def _together(seen: list[Seen], clicks: np.ndarray, more: tuple | list = ()) -> tuple[solve.Stand, float | None]:
    """整場一起決定的兩件事：場邊鏡頭的方向、聲音比畫面晚幾秒。more：另外找到的方向證據（_aim）。"""
    where = solve.stand([(s.spot, len(s.rows)) for w in seen for s in w.cut], [*(e for w in seen for e in w.proof), *more])
    hits = [q["at"] for w in seen for p in w.deaf if not p.raw.forced for q in p.shots]
    lag = solve.lag_of(np.sort(hits), clicks) if hits else None
    return where, None if lag is None else round(lag, 2)


def _failed(r: dict):
    """這一分算的時候程式出錯：只有這一分填「無法判斷」，不能連累別的分。"""
    traceback.print_exc()
    r["auto"].update({f: {"v": UNSURE, "c": "低", "why": "細看這一分的時候程式出錯了"} for f in cells.SHOTS})
    r["shots"] = []


def _serve(w: Seen | None) -> tuple[str, int] | None:
    """看到的發球 → (近端還是遠端, 用哪一台拍的：solve.Stand 的第幾台)"""
    p = max((p for p in w.plays if p.served and p.shots and not p.raw.forced), key=lambda p: len(p.shots), default=None) if w else None
    while p and (q := cells.near(w.plays, p, -1)):  # 被拆成兩段的時候，前面那一段的第一拍才是發球
        p = q if q.served else None
    if not p:
        return None
    s = w.scene
    live = np.where(s.cam >= 0)[0]
    return p.shots[0]["side"], s.where.of(s.shots[s.cam[live[np.argmin(np.abs(s.t[live] - p.shots[0]["at"]))]]].spot)


def _ends(rows: list[dict], seen: dict[str, Seen], but: int = -1) -> list[tuple[str | None, float]]:
    """每一分，A 隊在畫面的哪一邊（cells.ends）：由看得到的發球一起決定。方向還不確定的鏡頭不算（近端可能其實是遠端），第 but 台也不算。"""
    first = []
    for r in rows:
        w, get = seen.get(r["id"]), lambda f: r["auto"].get(f, {}).get("v")  # noqa: B023
        side, k = _serve(w) or (None, -1)
        first.append({"serve": get("serve"), "side": side if side and k != but and w.scene.where.sure(k) >= cells.AIMED else None, "new_game": bool(get("new_game"))})
    return cells.ends(first)


def _aim(rows: list[dict], seen: dict[str, Seen], where: solve.Stand, again) -> solve.Stand:
    """看球員站的位置還分不出方向的鏡頭，另外找兩種證據，找到就用 again(證據) 重算：

    切過去（或切回來）的那一下，兩個方向各解一次球路，看哪一個說得通；看到的發球，是不是計分板說的那一隊。"""
    link: dict = {}  # 哪兩台 → 證據
    for w in seen.values():
        for a, b, v in w.proof:
            link.setdefault(frozenset((where.of(a), where.of(b))), []).append(v)
    ball: list[tuple] = []
    for _ in range(3):  # 方向修好一台，重算之後，別的線索才看得出來
        say = lambda a, b, v: (where.spots[a], where.spots[b], float(np.clip(v if where.turn[a] == where.turn[b] else -v, -8, 8)))  # noqa: B023, E731
        new = []
        for w in seen.values():
            on, t = [where.of(s.spot) for s in w.cut], w.raw.t
            for a, b, s, z in zip(on, on[1:], w.cut, w.cut[1:]):
                got, gap = link.setdefault(frozenset((a, b)), []), (t[s.rows[-1]], t[z.rows[0]])
                if a != b and min(a, b) >= 0 and gap[1] - gap[0] <= 0.7 and abs(sum(got)) < cells.AIMED:
                    new.append(say(a, b, 0.5 * solve.rival(w.raw, where, max(a, b), sum(gap) / 2)))
                    got.append(new[-1][2])
        serve = []
        for k in range(1, len(where.spots)):
            for r, (end, _) in zip(rows, _ends(rows, seen, but=k)):
                team, (side, on) = r["auto"].get("serve", {}).get("v"), _serve(seen.get(r["id"])) or (None, -1)
                if on == k and end and team in ("A", "B"):
                    serve.append(say(0, k, 2.0 if (side == end) == (team == "A") else -2.0))
        if not new and not any(where.sure(k) < cells.AIMED for k in range(1, len(where.spots))):
            break
        ball += new
        where, old = again(ball + serve), where
        if not new and where.turn == old.turn:
            break
    return where


def _settle(rows: list[dict], seen: dict[str, Seen], lag: float | None, clicks: np.ndarray):
    """球路和計分板說的不一樣的那幾分：照計分板的得分隊，再挑一次結尾。挑不出說得通的，就維持原來的。"""
    for r, end in zip(rows, _ends(rows, seen)):
        w, (serve, winner) = seen.get(r["id"]), cells.sides(r, end)
        p, later = cells.parts(w.plays, serve, w.scene) if w is not None else (None, None)
        if p is None or winner is None or (later or p).winner in (None, winner):
            continue
        s, old, n = w.scene, (w.scene.rallies, w.plays), len(p.shots) + (len(later.shots) if later else 0)
        try:
            w.plays = _plays(s, clicks, lag, cells.judge(winner, s.feet, s.fps, s.t, s.ball))
            p, later = cells.parts(w.plays, serve, s)
        except Exception:  # noqa: BLE001 — 留著原來的答案
            traceback.print_exc()
            p = None
        last = later or p
        if p is None or last.raw.extra >= NEVER or last.winner not in (None, winner) or abs(len(p.shots) + (len(later.shots) if later else 0) - n) > 2:
            s.rallies, w.plays = old  # 只能換最後怎麼結束：前面看到的好幾拍不能為了對上計分板就不要了
        else:
            last.raw.extra = max(last.raw.extra, 1.0)  # 不管差多少，都是照計分板挑的：信心最高只到「中」


def _fill(rows: list[dict], seen: dict[str, Seen]) -> dict[str, tuple[bool, bool]]:
    """把細看過的每一分填進表裡。→ 哪幾分的前面、後面看得不夠。"""
    short = {}
    for r, end in zip(rows, _ends(rows, seen)):
        w = seen.get(r["id"])
        if w is None:
            continue
        try:
            got, r["shots"] = cells.fill(r, w.plays, end, w.scene)
            if w.deaf and w.deaf is not w.plays:
                cells.twice(got, cells.fill(r, w.deaf, end, w.scene)[0])
            short[r["id"]] = cells.short(r, w.plays, end, w.scene)
        except Exception:  # noqa: BLE001
            _failed(r)
            short[r["id"]] = (False, False)
            continue
        r["auto"].pop("note", None)
        r["auto"].update({f: r["cut"][f] for f in ("start", "end")})
        r["auto"].update(got)
        a, b = r["window"]
        if "start" in got and got["start"]["c"] != "低":
            a, b = max(a, got["start"]["v"] - ROOM), min(b, got["end"]["v"] + ROOM)
        r["play"] = [round(a, 2), round(b, 2)]
    return short


def _wider(r: dict, short: tuple[bool, bool], length: float) -> bool:
    """這一分的前面或後面看得不夠，又還有地方可以看：把要看的範圍放大。"""
    (a, b), (lo, hi), n = r["window"], r.get("room") or r["window"], r.get("again", 0)
    if n >= len(WIDER):
        return False
    new = [max(lo, a - WIDER[n]) if short[0] and a > lo + 1 else a, min(hi, b + WIDER[n]) if short[1] and b < hi - 1 else b]
    if new == [a, b]:
        return False
    r["window"], r["again"], r["edge"] = [round(v, 2) for v in new], n + 1, edge(new, length)
    return True


def _keep(where: str, key: str):
    """看過的存在 where。換了模型或做法（key 不一樣）：以前看的不能用。"""
    os.makedirs(where, exist_ok=True)
    stamp = os.path.join(where, "key.json")
    try:
        with open(stamp, encoding="utf-8") as f:
            if f.read() == key:
                return
    except OSError:
        pass
    for f in (f for kind in ("*.npz", "*.onnx", "result.json") for f in glob.glob(os.path.join(where, kind))):
        os.remove(f)
    with open(stamp, "w", encoding="utf-8") as f:
        f.write(key)


def _practice(path: str, folder: str, found: dict, models: dict, progress) -> dict:
    """先平均挑幾十分看一次、算一次，用球路和畫面對得上的地方當教材，把認球的網路多練一下（learn.py；不用人工標記）。

    → {"file": 練好的權重（沒有比較好就沒有這一項）, "say": 寫在紀錄裡的話}。做好的存著，中斷了不用重來。"""
    from . import eye, fast, learn
    from .look import Raw

    where, rows, clicks = os.path.join(folder, OWN), found["rallies"], np.array(found["clicks"], float)
    _keep(where, json.dumps([LOOK, models, learn.settings()], ensure_ascii=False))
    note, mine = os.path.join(where, "result.json"), os.path.abspath(os.path.join(where, eye.NAME))
    try:
        with open(note, encoding="utf-8") as f:
            done = json.load(f)
        if not done["better"] or fast.ready(mine):
            return {"say": done["say"], **({"file": mine} if done["better"] else {})}
    except (OSError, ValueError, KeyError):
        pass
    pick = [rows[int((k + 0.5) * len(rows) / FIRST)] for k in range(FIRST)]
    jobs = {n: _job(path, folder, found, r, where) for n, r in enumerate(pick)}
    eyes, seen = Ahead({n: j for n, j in jobs.items() if not os.path.isfile(j["file"])}), {}
    part = len(jobs) - len(eyes.jobs)
    try:
        for n, r in enumerate(pick):
            try:
                eyes.wait(n, lambda: progress(0.7 * (part + len(eyes.done) + eyes.part) / FIRST)) if n in eyes.jobs else None  # noqa: B023
                raw = Raw.load(jobs[n]["file"])
                shots = solve.shots(raw)
                w = Seen(raw, shots, solve.evidence(raw, shots))
                _solve(w, *_together([*seen.values(), w], clicks), clicks)
                seen[n] = w
            except Broken:
                raise
            except Exception:  # noqa: BLE001 — 少一分教材沒關係
                traceback.print_exc()
    finally:
        eyes.close()
    done = learn.learn({n: (w.raw, w.scene.fps, w.plays) for n, w in seen.items() if w.scene is not None}, [n for n in seen if n % HELD == HELD // 2], path, found["size"], found["fps"], mine, lambda f: progress(0.7 + 0.3 * f))
    _save(note, done)
    return {"say": done["say"], **({"file": mine} if done["better"] else {})}


def _job(path: str, folder: str, found: dict, r: dict, where: str) -> dict:
    """看這一分要交代的事；看好的存成 where 裡的哪一個檔。"""
    (a, b), board = r.get("window") or r["play"], os.path.abspath(os.path.join(folder, BOARD))
    return {"path": path, "a": a, "b": b, "fps": found["fps"], "size": found["size"], "file": os.path.join(where, f"{r['id']}_{a:.2f}_{b:.2f}.npz"), "board": board if os.path.isfile(board) else None}


def _look(path: str, folder: str, found: dict, models: dict, only: list[int] | None, progress, tell):
    """一分一分細看。每看完一分就存檔、告訴畫面。"""
    from . import fast, learn
    from .look import Raw

    rows, seen, clicks, own = found["rallies"], {}, np.array(found["clicks"], float), {}
    if only is None and len(rows) >= PLENTY and learn.possible():
        try:
            own = _practice(path, folder, found, models, progress("learn"))
        except Broken:
            raise
        except Exception:  # noqa: BLE001 — 練習不成，就用原來的
            traceback.print_exc()
            own = {"say": "練習的時候程式出錯，用原來的模型"}
    progress, mine = progress("look"), own.get("file")
    where, before = os.path.join(folder, "look"), os.path.join(folder, OWN)
    _keep(where, json.dumps([LOOK, models, *([fast.mark(mine)] if mine else [])], ensure_ascii=False))
    todo, files = [r for i, r in enumerate(rows, 1) if only is None or i in only or r.get("looked")], []

    def job(r: dict) -> dict:
        j = _job(path, folder, found, r, where)
        files.append(j["file"])
        old = os.path.join(before, os.path.basename(j["file"]))  # 練習之前就看過的：換了權重只要重新找球，沒換就直接用
        old = old if own and os.path.isfile(old) else None
        if old and not mine and not os.path.isfile(files[-1]):
            shutil.copy(old, files[-1])
        return {} if os.path.isfile(files[-1]) else {len(files) - 1: {**j, "own": mine, "old": old}}

    jobs = {}
    for r in todo:
        r.setdefault("window", list(r["play"]))
        r.setdefault("cut", {f: r["auto"][f] for f in ("start", "end")})
        jobs.update(job(r))
    eyes = Ahead(jobs)
    step = lambda n: progress((n + len(todo) - len(jobs) + len(eyes.done) + eyes.part) / 2 / max(len(todo), 1))  # 推算好幾分、看好幾分，各算一半
    try:
        for n, r in enumerate(todo):  # 做到一半，後面還可能再多排幾件
            step(n)
            short = (False, False)
            try:
                if n in jobs:
                    eyes.wait(n, lambda n=n: step(n))
                raw = Raw.load(files[n])
                shots = solve.shots(raw)
                w = Seen(raw, shots, solve.evidence(raw, shots))
                _solve(w, *_together([*seen.values(), w], clicks), clicks)
                seen[r["id"]] = w
                short = _fill(rows, seen)[r["id"]]
            except Broken:
                raise
            except Exception:  # noqa: BLE001
                seen.pop(r["id"], None)
                _failed(r)
            r["looked"] = not _wider(r, short, found["length"])
            if not r["looked"]:
                todo.append(r)
                [eyes.add(k, j) for k, j in job(r).items()]
            tell()
    finally:
        eyes.close()

    lag = None

    def again(more=()):
        nonlocal lag
        stand, lag = _together(list(seen.values()), clicks, more)
        for r in rows:
            try:
                r["id"] in seen and _solve(seen[r["id"]], stand, lag, clicks)
            except Exception:  # noqa: BLE001
                seen.pop(r["id"])
                _failed(r)
        return stand

    if seen:  # 前面幾分算的時候，還不知道整場的鏡頭方向和聲音差
        stand = again()
        try:
            stand = _aim(rows, seen, stand, again)
        except Exception:  # noqa: BLE001 — 方向就維持原來的
            traceback.print_exc()
        _settle(rows, seen, lag, clicks)
        _fill(rows, seen)
        found["about"]["measured"] = {"聲音比畫面晚": "聽不出來，沒有用聲音" if lag is None else f"{lag:.2f} 秒", "鏡頭": f"{len(stand.spots)} 個位置",
                                      "看畫面用": "、".join(sorted({w.raw.by for w in seen.values() if w.raw.by})) or "沒有記錄", **({"認球先練習": own["say"]} if own else {})}
        tell()


def _ready(folder: str, link: str, path: str) -> dict | None:
    """別台電腦已經算好、只差影片的一場（windows/pack.py --later）：下載到的是同一部、一樣長，就直接用，不用重算。"""
    try:
        with open(os.path.join(folder, "found.json"), encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        return None
    cap = cv2.VideoCapture(path)
    length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 1.0)
    cap.release()
    same = found["about"]["video"].get("link") == video_id(link) and found["about"].get("code") == code() and abs(length - found["length"]) < 1.0
    return found if same else None


def study(source: str, folder: str, tell=None, cookies: str | None = None, only: list[int] | None = None) -> dict:
    """source：影片檔或連結。tell(dict)：做到哪裡、有新的結果了。only：只細看第幾分（試做用）。"""
    os.makedirs(folder, exist_ok=True)
    note = tell or (lambda d: None)
    path, last = source, {}

    def progress(stage):
        def f(x):
            if stage != last.get("stage") or x - last["f"] >= 0.002:
                last.update(stage=stage, f=x)
                note({"stage": stage, "f": round(float(x), 4)})
        return f

    if is_link(source):
        progress("download")(0.0)
        clip = fetch(source, os.path.join(folder, "video"), 0.0, None, cookies=cookies, progress=progress("download"))
        path = clip.path
        note({"file": os.path.abspath(path), "title": clip.title})
        if done := _ready(folder, source, path):
            note({"found": 1})
            return done
    if not os.path.isfile(path):
        raise ValueError(f"找不到影片檔：{path}")
    store, models = os.path.join(folder, "found.json"), _models()
    about = {"version": __version__, "code": code(), "stages": list(STAGES if models else STAGES[:1]), "packages": _versions(), "models": models, "settings": cells.settings() if models else {},
             "video": {"name": os.path.basename(path), "bytes": os.path.getsize(path)}}
    try:
        with open(store, encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        found = None
    if found is None or {k: v for k, v in found["about"].items() if k not in ("date", "measured")} != about:
        cap = cv2.VideoCapture(path)
        fps, size = cap.get(cv2.CAP_PROP_FPS), [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        cap.release()
        if not size[0]:
            raise ValueError("讀不到這支影片。請確認檔案是完整的 mp4、mov 或 mkv。")
        progress("cut")(0.0)
        if os.path.isfile(os.path.join(folder, BOARD)):
            os.remove(os.path.join(folder, BOARD))
        found = {"about": {**about, "date": time.strftime("%Y-%m-%d %H:%M")}, "fps": round(fps, 3), "size": size, **cut(path, tell=progress("cut"), face=os.path.join(folder, BOARD))}
        found["teams"] = {"A": {"where": "計分板上面那一隊"}, "B": {"where": "計分板下面那一隊"}} if found["board"] else {"A": {"where": "第一分在畫面近端的那一隊"}, "B": {"where": "第一分在畫面遠端的那一隊"}}
        if not models:
            found["note"].append("這台電腦還沒有裝好細看畫面要用的東西（onnxruntime 和兩個模型檔），所以只切出每一分，每一拍要自己找。")
        elif min(size) < SHARP:
            found["note"].append(f"這支影片的畫質是 {min(size)}p，球在畫面上比較小、比較容易跟丟，總拍數和球種會比較常錯。有 1080p 的版本，請改用那一版。")
        _save(store, found)
    note({"found": 1})

    def saved():
        _save(store, found)
        note({"found": 1})

    if models and not all(r.get("looked") for r in found["rallies"]):
        _look(path, folder, found, models, only, progress, saved)
    return found
