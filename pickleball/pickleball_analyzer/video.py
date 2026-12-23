"""讀取影片：真實時間軸、重複幀、取樣。

時間對了，物理才會對。會遇到的狀況：
  * 手機影片常是可變幀率 → 用每一幀的時間戳對應到等間隔的時間格。
  * 轉播、螢幕錄影、社群平台轉檔常把 50 fps 的片源用重複幀塞成 60 fps（25→30、24→60…也一樣）
    → 找出重複的節奏，還原片源真正的幀率；第 k 張「不重複」的畫面就是 k / 片源幀率 秒。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SOURCE_FPS = (23.976, 24, 25, 29.97, 30, 47.952, 48, 50, 59.94, 60, 100, 119.88, 120)


@dataclass
class VideoInfo:
    path: str
    fps: float  # 時間格的頻率（片源的真實幀率）
    size: tuple[int, int]  # 分析用的影像大小（可能比原始影片小）
    scale: float  # 分析用影像 / 原始影像
    count: int  # 容器裡的幀數（估計值）
    file_fps: float  # 容器的幀率
    ratio: float = 1.0  # 片源幀率 / 容器幀率；1 = 沒有塞重複幀
    change: float = 0.0  # 兩張不同畫面之間通常有多少像素在變（用來判斷重複幀）
    timed: bool = True  # 時間戳可用

    @property
    def n(self) -> int:
        """時間格總數（估計值）。"""
        return int(np.ceil(self.count * self.ratio))


def _open(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{path}")
    return cap


def _thumb(f: np.ndarray) -> np.ndarray:
    k = max(1, round(f.shape[1] / 640))
    return cv2.resize(f, (f.shape[1] // k, f.shape[0] // k), interpolation=cv2.INTER_AREA)


def _changed(a: np.ndarray, b: np.ndarray) -> float:
    """縮圖上明顯變化的像素數；重複幀只剩壓縮雜訊，幾乎是 0；只有一顆小球在動也有十幾個。"""
    d = cv2.absdiff(a, b)
    return float(np.count_nonzero(cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2]) > 20))


def probe(path: str, fps: float | None = None, max_width: int = 1920, windows: int = 3, seconds: float = 4.0) -> VideoInfo:
    """讀幾個小片段，判斷幀率、大小與重複幀的節奏。fps：強制指定片源幀率。"""
    cap = _open(path)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    nominal = cap.get(cv2.CAP_PROP_FPS) or 30.0
    length = max(48, int(seconds * nominal))
    starts = [0] if count <= windows * length else [int(k * (count - length) / (windows - 1)) for k in range(windows)]
    if starts == [0]:
        length = max(length * windows, count)
    ts, series = [], []
    for s in starts:
        if s:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s)
        prev, c = None, []
        for _ in range(length):
            ok, f = cap.read()
            if not ok:
                break
            t = _thumb(f)
            ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            c.append(np.nan if prev is None else _changed(t, prev))
            prev = t
        if len(c) > 2:
            series.append(np.array(c))
    cap.release()
    if not series:
        raise RuntimeError("影片太短或無法讀取")
    d = np.diff(ts)
    good = d[(d > 1e-4) & (d < 0.5)]
    timed = len(good) > 0.5 * len(d)
    file_fps = 1.0 / float(np.median(good)) if timed else nominal
    real = np.concatenate(series)
    real = real[np.isfinite(real)]
    moved = real[real >= 3]
    change = float(np.median(moved[moved > 0.1 * np.median(moved)])) if len(moved) else 0.0
    ratio, src = 1.0, fps or file_fps
    if fps is None:
        ratio, src = cadence([c < _dup_level(change) for c in series], file_fps)
    elif abs(fps / file_fps - 1) > 0.03 and fps < file_fps:
        ratio = fps / file_fps
    scale = min(1.0, max_width / max(W, H))
    return VideoInfo(path, float(src), (int(round(W * scale)), int(round(H * scale))), scale, max(count, len(real)), float(file_fps),
                     float(ratio), change, timed)


def _dup_level(change: float) -> float:
    return float(np.clip(0.1 * change, 3.0, 40.0))


def cadence(dups: list[np.ndarray], fps: float) -> tuple[float, float]:
    """由重複幀出現的節奏推算片源幀率。回傳 (片源/容器, 片源幀率)；沒有規律就回傳 (1, fps)。"""
    total = sum(len(d) for d in dups)
    if sum(d.sum() for d in dups) < 0.03 * total:
        return 1.0, fps
    best = (np.inf, 1.0, fps)
    for src in SOURCE_FPS:
        r = src / fps
        if not 0.15 < r < 0.97:
            continue
        miss = 0.0
        for d in dups:
            for s in range(0, len(d), 90):  # 錄影偶爾會打亂相位，所以分段對
                w = d[s:s + 90]
                i = np.arange(len(w) + 1)
                k = np.floor(i[None] * r + np.linspace(0, 1, 24, endpoint=False)[:, None])
                miss += ((np.diff(k, axis=1) == 0) != w).sum(1).min()
        # 24 與 23.976 幾乎無法區分，偏好常見的整數倍率
        best = min(best, (miss / total + 1e-4 * (src % 1 > 0), r, src))
    expect = 1 - best[1]
    return (best[1], best[2]) if best[0] < 0.3 * expect else (1.0, fps)


def frames(info: VideoInfo):
    """依序產生 (時間格編號, 影像, 是否為重複幀)。時間 = 編號 / info.fps。"""
    cap = _open(info.path)
    prev, level, i, k, last = None, _dup_level(info.change), -1, -1, -1
    t0, offset = None, 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        t = _thumb(f)
        dup = prev is not None and info.change > 0 and _changed(t, prev) < level
        prev = t
        if info.ratio < 1:  # 片源節奏：第 k 張不重複的畫面。用平均進度鎖住相位，漏判或多判都會自動修正
            want = i * info.ratio + offset
            if not dup:
                if k >= 0 and k + 1 - want > 0.95:
                    dup = True  # 關鍵幀重新編碼造成的假變化
                else:
                    k = k + 1 if k < 0 or want - k < 1.9 else int(round(want))
                    offset += 0.08 * (k - want) if k > 5 else (k - want) / (k + 1)
            g = k
            if dup:
                continue  # 內容與上一張完全相同
        else:
            if info.timed:
                ms = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                t0 = ms if t0 is None else t0
                g = int(round((ms - t0) * info.fps))
                g = g if g > last else last + 1
            else:
                g = i
        last = g
        if info.scale < 1:
            f = cv2.resize(f, info.size, interpolation=cv2.INTER_AREA)
        yield g, f, dup
    cap.release()


def _read_at(info: VideoInfo, cap, start: int, length: int, pos: int) -> tuple[list[np.ndarray], int]:
    if start - pos > 240 or start < pos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        pos = start
    while pos < start and cap.grab():
        pos += 1
    out = []
    for _ in range(length):
        ok, f = cap.read()
        if not ok:
            break
        pos += 1
        out.append(cv2.resize(f, info.size, interpolation=cv2.INTER_AREA) if info.scale < 1 else f)
    return out, pos


def sample(info: VideoInfo, count: int = 48, start: float = 0.0, stop: float = 1.0) -> list[np.ndarray]:
    """平均取樣幾幀，用來建立背景。"""
    cap, out, pos = _open(info.path), [], 0
    for i in np.unique(np.linspace(start * (info.count - 1), stop * (info.count - 1), count).astype(int)):
        got, pos = _read_at(info, cap, int(i), 1, pos)
        out += got
    cap.release()
    if not out:
        raise RuntimeError("影片無法讀取")
    return out


def bursts(info: VideoInfo, count: int = 6, length: int = 40) -> list[list[np.ndarray]]:
    """幾小段連續、不重複的幀（用來學球的顏色）。"""
    length = min(int(length / info.ratio), info.count)
    cap, out, pos = _open(info.path), [], 0
    for s in np.unique(np.linspace(0.03 * info.count, max(0.03 * info.count, 0.97 * info.count - length), count).astype(int)):
        got, pos = _read_at(info, cap, int(s), length, pos)
        keep, prev = [], None
        for f in got:
            t = _thumb(f)
            if prev is None or info.change == 0 or _changed(t, prev) >= _dup_level(info.change):
                keep.append(f)
            prev = t
        if len(keep) > 8:
            out.append(keep)
    cap.release()
    return out
