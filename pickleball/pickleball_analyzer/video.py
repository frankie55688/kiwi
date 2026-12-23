"""讀取影片：真實時間軸、重複幀、取樣。

手機影片常是可變幀率、螢幕錄影常有重複幀。這裡把每一幀對應到「等間隔的時間格」，
之後所有計算都用格子編號，時間就是 編號 / fps。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float  # 時間格的頻率
    n: int  # 時間格總數
    size: tuple[int, int]  # 分析用的影像大小（可能比原始影片小）
    scale: float  # 分析用影像 / 原始影像
    grid: np.ndarray = field(repr=False, default=None)  # 第 i 個解碼出的幀 → 時間格編號


def probe(path: str, fps: float | None = None, max_width: int = 1920) -> VideoInfo:
    """掃過整支影片的時間戳（不解碼影像，很快）。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{path}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ts = []
    while cap.grab():
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    container = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if len(ts) < 3:
        raise RuntimeError("影片太短或無法讀取")
    ts = np.array(ts)
    d = np.diff(ts)
    good = d[d > 1e-4]
    real = 1.0 / float(np.median(good)) if len(good) > 0.5 * len(d) else (container or 30.0)
    if fps is not None or len(good) <= 0.5 * len(d):  # 指定幀率，或時間戳不可用
        real = fps or real
        grid = np.arange(len(ts))
    else:
        grid = np.round((ts - ts[0]) * real).astype(int)
        if np.abs(grid - np.arange(len(ts))).max() <= 1:  # 幾乎等間隔
            grid = np.arange(len(ts))
    scale = min(1.0, max_width / max(W, H))
    return VideoInfo(path, float(real), int(grid[-1]) + 1, (int(round(W * scale)), int(round(H * scale))), scale, grid)


def frames(info: VideoInfo, keep=None):
    """依序產生 (時間格編號, 影像, 是否為重複幀)。keep：只解碼需要的時間格（布林陣列）。"""
    cap = cv2.VideoCapture(info.path)
    prev, last = None, -1
    for g in info.grid:
        if not cap.grab():
            break
        if g == last or (keep is not None and not keep[g]):
            prev = None if g != last else prev
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        if info.scale < 1:
            f = cv2.resize(f, info.size, interpolation=cv2.INTER_AREA)
        dup = prev is not None and same_frame(f, prev)
        prev, last = f, g
        yield int(g), f, dup
    cap.release()


def same_frame(a: np.ndarray, b: np.ndarray) -> bool:
    """畫面完全沒動（轉檔產生的重複幀），只差壓縮雜訊。"""
    step = max(1, a.shape[1] // 480)
    d = cv2.absdiff(a[::step, ::step], b[::step, ::step])
    return bool(d.max() < 14 and d.mean() < 0.6)


def sample(info: VideoInfo, count: int = 48, start: float = 0.0, stop: float = 1.0) -> list[np.ndarray]:
    """平均取樣幾幀，用來建立背景。"""
    want = np.unique(np.linspace(start * (len(info.grid) - 1), stop * (len(info.grid) - 1), count).astype(int))
    cap, out, pos = cv2.VideoCapture(info.path), [], 0
    n = len(info.grid)
    for i in want:
        if i - pos > 200 and n > 2000:  # 長影片用跳躍的，背景不需要精準的幀編號
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            pos = int(i)
        while pos < i and cap.grab():
            pos += 1
        ok, f = cap.read()
        pos += 1
        if ok:
            out.append(cv2.resize(f, info.size, interpolation=cv2.INTER_AREA) if info.scale < 1 else f)
    cap.release()
    return out


def bursts(info: VideoInfo, count: int = 6, length: int = 40, pad: int = 4) -> list[list[tuple[np.ndarray, bool]]]:
    """幾小段連續的幀（用來學球的顏色）。"""
    n = len(info.grid)
    length = min(length, n)
    starts = np.unique(np.linspace(0.03 * n, max(0.03 * n, 0.97 * n - length), count).astype(int))
    keep = np.zeros(info.n, bool)
    for s in starts:
        keep[info.grid[s:s + length]] = True
    out, cur, last = [], [], None
    for g, f, dup in frames(info, keep):
        if last is not None and g - last > 5:
            out.append(cur)
            cur = []
        if not dup:
            cur.append(f)
        last = g
    return [b for b in out + [cur] if len(b) > 2 * pad]
