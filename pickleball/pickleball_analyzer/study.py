"""一場比賽 → 標記表。先切出每一分（快），再一分一分細看畫面。

  1. cut.py：計分板和擊球聲 → 有哪幾分、誰發球、誰得分、大約從第幾秒到第幾秒。
  2. look.py：每一分的畫面 → 鏡頭、球的候選、場上的人（最花時間；結果存在 look 資料夾，之後改了判斷方法也不用重看）。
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
import time
import traceback
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import __version__, cells, solve
from .cut import cut
from .fetch import fetch, is_link
from .marks import UNSURE

STAGES = ("cut", "look")  # 目前做到哪些階段；多一個階段，舊的結果就會重算
LOOK = 1  # 細看畫面的做法改了就加一：以前存的要重看
ROOM = 2.0  # 細看之後，播放時前後各留幾秒
JUDGES = ("analytics", "ball", "board", "calibrate", "camera", "cells", "court", "cut", "decoder", "events", "eye", "follow", "look", "physics", "players", "rallies", "solve", "sound", "study")


def _save(path: str, value: dict):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(path + ".tmp", path)


def _versions() -> dict:
    """用到的套件版本（論文要寫）。"""
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("numpy", "opencv-python", "opencv-python-headless", "ultralytics", "torch"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def _code() -> str:
    """判斷用到的程式的識別碼。改了任何一個判斷，舊的答案就會重算（看過的畫面不重看）；也查得到論文裡的答案是哪一版算的。"""
    h = hashlib.sha256()
    for name in JUDGES:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:8]


def _models() -> dict:
    """細看畫面用的模型；這台電腦還不能細看就是空的。"""
    from importlib.util import find_spec

    from . import eye
    from .look import POSE

    if not eye.available() or find_spec("ultralytics") is None:
        return {}
    with open(eye.weights(), "rb") as f:
        return {"找球": f"{eye.NAME}（自己訓練的，識別碼 {hashlib.sha256(f.read()).hexdigest()[:12]}）", "球員姿勢": POSE}


# ---------------------------------------------------------------- 細看
@dataclass
class Seen:
    """細看過的一分。"""

    raw: object
    cut: list  # solve.shots
    proof: list  # solve.evidence
    scene: solve.Scene | None = None
    plays: list = field(default_factory=list)
    used: tuple = ()  # 算的時候用的（鏡頭方向, 聲音晚多少）


def _solve(w: Seen, where: solve.Stand, clicks: np.ndarray, lag: float | None):
    """球路。鏡頭方向或聲音差和上次不一樣才重算。"""
    turns = tuple(bool(where.turn[j]) if (j := where.of(s.spot)) >= 0 else None for s in w.cut)
    if w.used and w.used[0] == turns and (w.used[1] is None) == (lag is None) and abs((w.used[1] or 0) - (lag or 0)) <= 0.021:
        return
    w.scene, w.plays, w.used = solve.scene(w.raw, where), [], (turns, lag)
    if w.scene is not None:
        s = w.scene
        solve.decode(s, clicks, lag)
        w.plays = [cells.play(q, s.feet, s.fps, s.t, s.ball) for q in s.rallies]


def _together(seen: list[Seen], clicks: np.ndarray) -> tuple[solve.Stand, float | None]:
    """整場一起決定的兩件事：場邊鏡頭的方向、聲音比畫面晚幾秒。"""
    where = solve.stand([(s.spot, len(s.rows)) for w in seen for s in w.cut], [e for w in seen for e in w.proof])
    hits = [q["at"] for w in seen for p in w.plays for q in p.shots]
    lag = solve.lag_of(np.sort(hits), clicks) if hits else None
    return where, None if lag is None else round(lag, 2)


def _fill(rows: list[dict], seen: dict[str, Seen]):
    """把細看過的每一分填進表裡。"""
    first = []
    for r in rows:
        w, get = seen.get(r["id"]), lambda f: r["auto"].get(f, {}).get("v")
        p = max((p for p in w.plays if p.served and p.shots), key=lambda p: len(p.shots), default=None) if w else None
        first.append({"serve": get("serve"), "side": p.shots[0]["side"] if p else None, "new_game": bool(get("new_game"))})
    for r, end in zip(rows, cells.ends(first)):
        w = seen.get(r["id"])
        if w is None:
            continue
        got, r["shots"] = cells.fill(r, w.plays, end, w.scene)
        r["auto"].update({f: r["cut"][f] for f in ("start", "end")})
        r["auto"].update(got)
        a, b = r["window"]
        if "start" in got and got["start"]["c"] != "低":
            a, b = max(a, got["start"]["v"] - ROOM), min(b, got["end"]["v"] + ROOM)
        r["play"] = [round(a, 2), round(b, 2)]


def _watch(looker, *what):
    """看一分 → (看到的, 之後要用的 Looker)。顯卡算到一半不行了（記憶體不夠、驅動程式出錯）就改用處理器：慢，但看得完。"""
    from .look import Looker

    try:
        return looker(*what), looker
    except Exception:  # noqa: BLE001
        if getattr(looker, "dev", "cpu") == "cpu":
            raise
        traceback.print_exc()
        slow = Looker("cpu")
        return slow(*what), slow  # 處理器也出錯：不是顯卡的問題，下一分還是用顯卡


def _look(path: str, folder: str, found: dict, models: dict, only: list[int] | None, progress, tell):
    """一分一分細看。每看完一分就存檔、告訴畫面。"""
    from .look import Looker, Raw

    rows, looker, seen, clicks = found["rallies"], None, {}, np.array(found["clicks"], float)
    where = os.path.join(folder, "look")
    os.makedirs(where, exist_ok=True)
    key, stamp = json.dumps([LOOK, models], ensure_ascii=False), os.path.join(where, "key.json")
    try:
        with open(stamp, encoding="utf-8") as f:
            same = f.read() == key
    except OSError:
        same = False
    if not same:  # 換了模型或做法：以前看的不能用
        for f in glob.glob(os.path.join(where, "*.npz")):
            os.remove(f)
        with open(stamp, "w", encoding="utf-8") as f:
            f.write(key)
    todo = [r for i, r in enumerate(rows, 1) if only is None or i in only or r.get("looked")]
    stand, lag = solve.Stand(), None
    for n, r in enumerate(todo):
        step = lambda x, n=n: progress((n + min(max(x, 0.0), 1.0)) / len(todo))
        step(0.0)
        r.setdefault("window", list(r["play"]))
        r.setdefault("cut", {f: r["auto"][f] for f in ("start", "end")})
        a, b = r["window"]
        file = os.path.join(where, f"{r['id']}_{a:.2f}_{b:.2f}.npz")
        try:
            try:
                raw = Raw.load(file)
            except (OSError, ValueError, KeyError):
                looker = looker or Looker()
                raw, looker = _watch(looker, path, a, b, found["fps"], tuple(found["size"]), step)
                raw.save(file)
            shots = solve.shots(raw)
            w = Seen(raw, shots, solve.evidence(raw, shots))
            stand, lag = _together([*seen.values(), w], clicks)
            _solve(w, stand, clicks, lag)
            seen[r["id"]] = w
            _fill(rows, seen)
        except Exception:  # noqa: BLE001 — 一分看不出來，不能讓整場停下來
            traceback.print_exc()
            r["auto"].update({f: {"v": UNSURE, "c": "低", "why": "細看這一分的時候程式出錯了"} for f in cells.SHOTS})
        r["looked"] = True
        tell()
    if seen:  # 前面幾分算的時候，還不知道整場的鏡頭方向和聲音差
        stand, lag = _together(list(seen.values()), clicks)
        for w in seen.values():
            _solve(w, stand, clicks, lag)
        _fill(rows, seen)
        found["about"]["measured"] = {"聲音比畫面晚": "聽不出來，沒有用聲音" if lag is None else f"{lag:.2f} 秒", "鏡頭": f"{len(stand.spots)} 個位置",
                                      "看畫面用": "、".join(sorted({w.raw.by for w in seen.values() if w.raw.by})) or "沒有記錄"}
        tell()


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
    if not os.path.isfile(path):
        raise ValueError(f"找不到影片檔：{path}")
    store, models = os.path.join(folder, "found.json"), _models()
    about = {"version": __version__, "code": _code(), "stages": list(STAGES if models else STAGES[:1]), "packages": _versions(), "models": models, "settings": cells.settings() if models else {},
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
        found = {"about": {**about, "date": time.strftime("%Y-%m-%d %H:%M")}, "fps": round(fps, 3), "size": size, **cut(path, tell=progress("cut"))}
        found["teams"] = {"A": {"where": "計分板上面那一隊"}, "B": {"where": "計分板下面那一隊"}} if found["board"] else {"A": {"where": "第一分在畫面近端的那一隊"}, "B": {"where": "第一分在畫面遠端的那一隊"}}
        if not models:
            found["note"].append("這台電腦還沒有裝好細看畫面要用的東西（torch、ultralytics 和找球的模型檔），所以只切出每一分，每一拍要自己找。")
        _save(store, found)
    note({"found": 1})

    def saved():
        _save(store, found)
        note({"found": 1})

    if models and not all(r.get("looked") for r in found["rallies"]):
        _look(path, folder, found, models, only, progress("look"), saved)
    return found
