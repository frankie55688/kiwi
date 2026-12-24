"""把影片拿到手：檔案或連結。太長的影片先聽擊球聲，列出每個回合在哪裡，再決定要分析哪一段。"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field

import cv2

from . import rallies
from .fetch import Clip, about, fetch, is_link, link_start, sketch


@dataclass
class Found:
    """一支長影片裡的回合。"""

    clip: Clip
    length: float  # 影片有幾秒
    rallies: list[dict] = field(default_factory=list)  # 見 rallies.Ear.rallies()
    deaf: str = ""  # 為什麼聽不到："silent" 影片沒有聲音；"ffmpeg" 這台電腦沒有 ffmpeg
    at: float | None = None  # 連結（或使用者）指定從第幾秒開始

    def pick(self, which: str) -> dict:
        """第幾個回合（從 1 開始），或 "longest"。"""
        if not self.rallies:
            raise ValueError("這支影片裡沒有找到回合。" if not self.deaf else "聽不到這支影片的聲音，沒辦法找回合。請用 --start、--end 指定。")
        if which == "longest":
            return max(self.rallies, key=lambda r: r["hits"])
        if not which.isdigit() or not 1 <= int(which) <= len(self.rallies):
            raise ValueError(f"只找到 {len(self.rallies)} 個回合，--rally 請用 1 到 {len(self.rallies)}，或 longest、all。")
        return self.rallies[int(which) - 1]


def seconds(path: str) -> float:
    """影片檔有幾秒。讀不出來：0。"""
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return max(0.0, n / fps) if fps > 0 else 0.0


def survey(source: str, folder: str, start: float | None = None, cookies: str | None = None, progress=None, always: bool = False, know=None) -> tuple[Clip | None, Found | None]:
    """影片比 rallies.LONG 長（或 always）就找回合：(手上的檔案, 找到的回合)。不長就不找：(檔案或 None, None)。

    連結只抓一份小的。progress(階段, 0–1)：階段是 "download" 或 "listen"。know(標題, 長度)：一知道就說。"""
    tell = (lambda stage: lambda f: progress(stage, f)) if progress else (lambda stage: None)
    if is_link(source):
        info = about(source, cookies)
        n, start = info["length"], start if start is not None else link_start(source) or None
        if n and not always and n - (start or 0.0) <= rallies.LONG:
            return None, None
        if know:
            know(info["title"], n)
        clip = sketch(source, os.path.join(folder, "video"), cookies, tell("download"))
        n = seconds(clip.path) or n or 0.0
    else:
        clip, n = Clip(source, "", source, 0.0), seconds(source)
    if not always and n - (start or 0.0) <= rallies.LONG:
        return clip, None
    if know:
        know(clip.title, n)
    if progress:
        progress("listen", 0.0)
    got = rallies.scan(clip.path, n, tell("listen"))
    return clip, Found(clip, round(n, 2), got or [], "" if got is not None else "silent" if shutil.which("ffmpeg") else "ffmpeg", start)


def take(source: str, folder: str, start: float | None, end: float | None, cookies: str | None = None, progress=None) -> Clip:
    """要分析的那一段。連結只下載那一段，用最好的畫質。"""
    if is_link(source):
        return fetch(source, os.path.join(folder, "video"), start, end, cookies=cookies, progress=(lambda f: progress("download", f)) if progress else None)
    return Clip(source, "", source, 0.0, start or 0.0, end)
