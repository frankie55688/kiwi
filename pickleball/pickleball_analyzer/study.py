"""一場比賽 → 標記表。先切出每一分（快），再一分一分細看畫面。

做到哪裡都存在 found.json：中斷了再執行一次會接著做，已經細看過的不重做；程式版本或設定變了才全部重來。
"""
from __future__ import annotations

import json
import os
import platform
import time

import cv2

from . import __version__
from .cut import cut
from .fetch import fetch, is_link

STAGES = ("cut",)  # 目前做到哪些階段；多一個階段，舊的結果就會重算


def _save(path: str, value: dict):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(path + ".tmp", path)


def _versions() -> dict:
    """用到的套件版本（論文要寫）。"""
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("numpy", "opencv-python-headless", "ultralytics", "torch"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def study(source: str, folder: str, tell=None, cookies: str | None = None, only: list[int] | None = None) -> dict:
    """source：影片檔或連結。tell(dict)：做到哪裡、有新的結果了。"""
    os.makedirs(folder, exist_ok=True)
    note = tell or (lambda d: None)
    path, last = source, {}

    def progress(stage):
        def f(x):
            if stage != last.get("stage") or x - last["f"] >= 0.005:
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
    store = os.path.join(folder, "found.json")
    about = {"version": __version__, "stages": list(STAGES), "packages": _versions(), "video": {"name": os.path.basename(path), "bytes": os.path.getsize(path)}}
    try:
        with open(store, encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        found = None
    if found is None or {k: v for k, v in found["about"].items() if k != "date"} != about:
        cap = cv2.VideoCapture(path)
        fps, size = cap.get(cv2.CAP_PROP_FPS), [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        cap.release()
        if not size[0]:
            raise ValueError("讀不到這支影片。請確認檔案是完整的 mp4、mov 或 mkv。")
        progress("cut")(0.0)
        found = {"about": {**about, "date": time.strftime("%Y-%m-%d %H:%M")}, "fps": round(fps, 3), "size": size, **cut(path, tell=progress("cut"))}
        found["teams"] = {"A": {"where": "計分板上面那一隊"}, "B": {"where": "計分板下面那一隊"}} if found["board"] else {"A": {"where": "第一分在畫面近端的那一隊"}, "B": {"where": "第一分在畫面遠端的那一隊"}}
        _save(store, found)
    note({"found": 1})
    return found
