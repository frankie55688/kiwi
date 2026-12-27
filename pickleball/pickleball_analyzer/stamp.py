"""判斷用到的程式的識別碼：論文裡的答案是哪一版算的，看這個。獨立成一個小檔，標記畫面不必為了它載入整套分析。"""
from __future__ import annotations

import hashlib
import os

JUDGES = ("analytics", "ball", "board", "calibrate", "camera", "cells", "court", "cut", "decoder", "events", "eye", "fast", "finder", "follow", "learn", "look", "physics", "players", "rallies", "sift", "solve", "study")


def code() -> str:
    """改了任何一個判斷，這個就會變，舊的答案就會重算（看過的畫面不重看）。"""
    h = hashlib.sha256()
    for name in JUDGES:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"), "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:8]
