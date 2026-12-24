"""讀取影片：真實時間軸、重複幀、取樣。

時間對了，物理才會對。會遇到的狀況：
  * 手機影片常是可變幀率 → 用每一幀的時間戳對應到等間隔的時間格。
  * 轉播、螢幕錄影、社群平台轉檔常把 50 fps 的片源用重複幀塞成 60 fps（25→30、24→60…也一樣）
    → 找出重複的節奏，還原片源真正的幀率；第 k 張「不重複」的畫面就是 k / 片源幀率 秒。
  * 螢幕錄影四周常有黑邊 → 自動裁掉（之後所有座標都以裁切、縮放後的畫面為準）。
  * 手機的 HDR 影片（iPhone 的預設）轉成一般影像會暗一大截，昏暗的球館也是 → 補曝光，球的顏色才認得出來。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

BRIGHT, DIM = 235.0, 200.0  # 白線、白衣服通常有多亮；最亮的東西連 DIM 都不到，才需要補曝光
SOURCE_FPS = (23.976, 24, 25, 29.97, 30, 47.952, 48, 50, 59.94, 60, 100, 119.88, 120)


@dataclass
class VideoInfo:
    path: str
    fps: float  # 片源的真實幀率（重複幀不算）
    size: tuple[int, int]  # 分析用的影像大小（可能比原始影片小）
    scale: float  # 分析用影像 / 原始影像
    count: int  # 容器裡的幀數（估計值）
    file_fps: float  # 容器的幀率
    ratio: float = 1.0  # 片源幀率 / 容器幀率；1 = 沒有塞重複幀
    change: float = 0.0  # 兩張不同畫面之間通常有多少像素在變（用來判斷重複幀）
    timed: bool = True  # 時間戳可用
    first: int = 0  # 從檔案的第幾幀開始分析
    crop: tuple[int, int, int, int] | None = None  # 黑邊以內的範圍 (x0, y0, x1, y1)，原始影片的像素
    source: tuple[int, int] | None = None  # 原始影片的大小
    start_s: float = 0.0  # 時間格 0 是檔案的第幾秒
    gain: float = 1.0  # 補曝光：亮度乘幾倍
    end_s: float | None = None  # 只看到檔案的第幾秒；None = 到底，或是沒有時間戳、只能數張數
    skip: int = 1  # 每幾張看一張，見 pace()

    def prepare(self, f: np.ndarray) -> np.ndarray:
        """原始影片的一幀 → 分析用的影像（裁掉黑邊、縮放、補曝光）。"""
        if self.crop:
            x0, y0, x1, y1 = self.crop
            f = f[y0:y1, x0:x1]
        f = cv2.resize(f, self.size, interpolation=cv2.INTER_AREA) if self.scale < 1 else f
        return cv2.convertScaleAbs(f, alpha=self.gain) if self.gain > 1 else f

    def to_analysis(self, pts) -> np.ndarray:
        """原始影片的像素座標 → 分析用影像的座標。"""
        return (np.asarray(pts, float) - (self.crop[:2] if self.crop else (0, 0))) * self.scale

    @property
    def n(self) -> int:
        """時間格總數（估計值）。"""
        return int(np.ceil(self.count * self.ratio / self.skip))

    @property
    def rate(self) -> float:
        """時間格的頻率：每秒分析幾張。"""
        return self.fps / self.skip


def pace(fps: float) -> int:
    """每幾張看一張就夠了：每秒看 25～30 張。球的飛行只有幾個未知數，實測 50 fps 只看一半，每一拍是誰打的、什麼球都一樣，球速差 1～2 km/h，時間卻省一半。"""
    return max(1, int(round(fps / 30)))


def _open(path: str, first: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{path}")
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    return cap


def shrink(width: int) -> int:
    """縮圖是原圖的幾分之一（寬約 640）。"""
    return max(1, round(width / 640))


def thumb(f: np.ndarray) -> np.ndarray:
    k = shrink(f.shape[1])
    return cv2.resize(f, (f.shape[1] // k, f.shape[0] // k), interpolation=cv2.INTER_AREA) if k > 1 else f


class Motion:
    """每張畫面和上一張差多少：縮圖上明顯變化的像素數（第一張是 None）。

    重複幀只剩壓縮雜訊，幾乎是 0；只有一顆小球在動也有十幾個。
    """

    def __init__(self):
        self.prev = None

    def __call__(self, f: np.ndarray) -> float | None:
        a, b = thumb(f), self.prev
        self.prev = a
        if b is None:
            return None
        d = cv2.absdiff(a, b)
        return float(np.count_nonzero(cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2]) > 20))


CELL = 8  # 看「哪裡變了」時，縮圖切成幾像素見方的小格


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """兩張縮圖哪裡不一樣：每個小格裡有幾個明顯變化的像素。"""
    d = np.abs(a.astype(np.int16) - b).max(2) > 20
    h, w = d.shape[0] // CELL, d.shape[1] // CELL
    return d[:h * CELL, :w * CELL].reshape(h, CELL, w, CELL).sum((1, 3)).astype(np.uint8)


def _borders(looks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int, int, int, int] | None:
    """大部分時間都是全黑的上下左右邊框以內的範圍；沒有黑邊就回傳 None。looks：每張畫面各直行、橫列是不是黑的。"""
    edge = []
    for black in (np.mean([c for c, _ in looks], 0) > 0.75, np.mean([r for _, r in looks], 0) > 0.75):
        lit, n = np.where(~black)[0], len(black)
        if len(lit) < 0.3 * n:  # 幾乎整支影片都是黑的，不是黑邊
            return None
        a, b = int(lit[0]), int(lit[-1]) + 1
        a, b = a if a > 0.012 * n else 0, b if n - b > 0.012 * n else n
        edge += [a + a % 2, b - b % 2, n]
    x0, x1, W, y0, y1, H = edge
    return None if x1 - x0 >= W - 2 and y1 - y0 >= H - 2 else (x0, y0, x1, y1)


class Look:
    """一小段連續畫面的觀察：每張和上一張差多少、時間戳、四周是不是黑的、最亮的東西多亮。"""

    def __init__(self):
        self.ts, self.change, self.dark, self.white = [], [], [], []

    @property
    def wants(self) -> bool:
        """下一張要不要看畫面。其他的只看時間戳和變化。"""
        return len(self.ts) % 48 == 0

    def add(self, f: np.ndarray | None, change: float | None, seconds: float):
        """change：Motion 的結果；seconds：時間戳。"""
        if self.wants:
            g = f.max(2)
            self.dark.append((np.percentile(g[::4], 97, axis=0) < 26, np.percentile(g[:, ::4], 97, axis=1) < 26))
            self.white.append(float(np.percentile(g[::4, ::4], 99.5)))
        self.ts.append(seconds)
        self.change.append(np.nan if change is None else change)


def spread(count: int, nominal: float, windows: int = 3, seconds: float = 4.0) -> list[tuple[int, int]]:
    """要看哪幾段才能判斷節奏：(從第幾幀開始, 幾幀)。

    避開頭尾：螢幕錄影的開頭是選單、結尾是停格，節奏是亂的。最前面幾幀只用來知道從第幾秒開始。
    """
    length = max(48, int(seconds * nominal))
    if count <= 1.25 * windows * length:
        return [(0, max(length * windows, count))]
    return [(0, 4)] + [(int(k * count - length / 2), length) for k in np.linspace(0.18, 0.82, windows)]


def conclude(looks: list[Look], path: str, source: tuple[int, int], count: int, nominal: float, first: int = 0, end: float | None = None,
             fps: float | None = None, max_width: int = 1920) -> VideoInfo:
    """由幾小段畫面判斷幀率、重複幀的節奏、黑邊。count：要分析幾幀；end：只看到第幾秒。"""
    head = next((q.ts[0] for q in looks if q.ts), 0.0)  # 影片從第幾秒開始。要在丟掉太短的片段之前看：螢幕錄影的第一格常常停住一下，最前面那段只讀得到一格
    looks = [q for q in looks if len(q.ts) > 2]
    if not looks:
        raise RuntimeError("影片太短或無法讀取")
    crop = _borders([d for q in looks for d in q.dark])
    ts = np.concatenate([q.ts for q in looks])
    d = np.diff(ts)
    good = d[(d > 1e-4) & (d < 0.5)]
    timed = len(good) > 0.5 * len(d)
    file_fps = nominal
    if timed:  # 有些格式的時間戳只精確到毫秒（17、17、16…），所以取「正常間隔」的平均，不能只看中位數
        mid = float(np.median(good))
        file_fps = 1.0 / float(np.mean(good[np.abs(good - mid) < 0.2 * mid + 0.0012]))
    series = [np.array(q.change) for q in looks]
    real = np.concatenate(series)
    real = real[np.isfinite(real)]
    moved = real[real >= 3]
    change = float(np.median(moved[moved > 0.1 * np.median(moved)])) if len(moved) else 0.0
    ratio, src = 1.0, fps or file_fps
    if fps is None:
        ratio, src = cadence([c < _dup_level(change) for c in series], file_fps)
    elif abs(fps / file_fps - 1) > 0.03 and fps < file_fps:
        ratio = fps / file_fps
    white = max(1.0, float(np.median([w for q in looks for w in q.white])))
    W, H = (crop[2] - crop[0], crop[3] - crop[1]) if crop else source
    scale = min(1.0, max_width / max(W, H))
    return VideoInfo(path, float(src), (int(round(W * scale)), int(round(H * scale))), scale, max(count, len(real)) if end is None else count, float(file_fps),
                     float(ratio), change, timed, first, crop, tuple(source), float(head) if timed else first / nominal,
                     1.0 if white >= DIM else min(BRIGHT / white, 3.5), end if timed else None, pace(src))


def _index(cap: cv2.VideoCapture, seconds: float, nominal: float, count: int) -> int:
    """第 seconds 秒是第幾張。OpenCV 用平均幀率換算，但手機影片的幀率會變（暗處自動降低），差幾秒都有可能 → 看時間戳修正。"""
    if seconds <= 0:
        return 0
    (a, ta), (b, tb) = (0, 0.0), (count, count / nominal)
    for _ in range(12):
        i = int(np.clip(round(a + (seconds - ta) / max(tb - ta, 1e-6) * (b - a)), a, b))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok = cap.grab()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if ok and i and not t:  # 沒有時間戳：只能相信平均幀率
            return min(int(seconds * nominal), max(0, count - 2))
        if ok and abs(t - seconds) < 1.01 / nominal or b - a < 2:
            break
        a, ta, b, tb = (i, t, b, tb) if ok and t < seconds else (a, ta, i, t if ok else tb)
    return min(i, max(0, count - 2))


def probe(path: str, fps: float | None = None, max_width: int = 1920, windows: int = 3, seconds: float = 4.0,
          start: float = 0.0, end: float | None = None) -> VideoInfo:
    """讀幾個小片段，判斷幀率、大小與重複幀的節奏。fps：強制指定片源幀率。start、end：只看這一段（秒）。"""
    cap = _open(path)
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    nominal = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = _index(cap, start, nominal, count)
    count = max(2, min(count - first, int(np.ceil((end - max(0.0, start)) * nominal)) if end else count))
    looks = []
    for s, length in spread(count, nominal, windows, seconds):
        if s + first or looks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s + first)
        q, moved = Look(), Motion()
        for _ in range(length):
            ok, f = cap.read()
            if not ok:
                break
            q.add(f, moved(f), cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        looks.append(q)
    cap.release()
    return conclude(looks, path, size, count, nominal, first, end or None, fps, max_width)


def _dup_level(change: float) -> float:
    return float(np.clip(0.1 * change, 3.0, 40.0))


def cadence(dups: list[np.ndarray], fps: float) -> tuple[float, float]:
    """由重複幀出現的節奏推算片源幀率。回傳 (片源/容器, 片源幀率)；沒有規律就回傳 (1, fps)。"""
    parts = [d[s:s + 90] for d in dups for s in range(0, len(d), 90)]  # 錄影偶爾會打亂相位，所以分段對
    parts = [w for w in parts if len(w) >= 24 and w.mean() < 0.9]  # 暫停、靜止畫面沒有節奏可言
    if not parts or np.concatenate(parts).mean() < 0.03:
        return 1.0, fps
    best = (np.inf, 1.0, fps)
    for src in SOURCE_FPS:
        r = src / fps
        if not 0.15 < r < 0.97:
            continue
        miss = []
        for w in parts:
            i = np.arange(len(w) + 1)
            k = np.floor(i[None] * r + np.linspace(0, 1, 24, endpoint=False)[:, None])
            miss.append(((np.diff(k, axis=1) == 0) != w).mean(1).min())
        # 片頭片尾可能混有選單、暫停，看節奏最清楚的七成；24 與 23.976 幾乎無法區分，偏好常見的整數倍率
        bad = np.mean(np.sort(miss)[:max(1, int(np.ceil(0.7 * len(miss))))])
        best = min(best, (bad + 1e-4 * (src % 1 > 0), r, src))
    return (best[1], best[2]) if best[0] < 0.3 * (1 - best[1]) else (1.0, fps)


class Timeline:
    """把依序讀到的每一幀放進時間格。"""

    def __init__(self, info: VideoInfo):
        self.info, self.level = info, _dup_level(info.change)
        self.i, self.k, self.last, self.t0, self.offset = -1, -1, -1, None, 0.0
        self.moved: dict[int, float] = {}  # 時間格 → 和上一張差多少（重複幀不算），用來找跳接
        self.where: dict[int, np.ndarray] = {}  # 畫面突然大變的時間格 → 變的是哪些地方（changed）
        self.recent, self.real, self.was = deque(maxlen=8), 0.0, False  # 最近幾張各差多少；上一張真的新畫面差多少；上一張是不是重複幀
        self.small = None  # 上一張的縮圖
        self.slot, self.fresh = -1, False  # 最近一個時間格；那之後有沒有新的畫面
        self.at: dict[int, tuple[int, float]] = {}  # 時間格 → 讀到的第幾張、第幾秒；之後要回去看某一格時用（pick）
        self.hole, self.late = -9, False  # 最近空著的時間格；最近看的那一張是不是比時間格晚

    def _same(self, change: float | None, usual: float) -> bool:
        """這一張只是把上一張再放一次。壓縮過的影片，重複幀也會有一點雜訊，所以還要和最近的動作比：比平常、也比上一張新畫面小很多，而且不會連續兩張（可能是動作真的變小）。"""
        if change is None or self.info.change <= 0:
            return False
        self.was = change < self.level or (change < 0.08 * min(usual, self.real) and not self.was)
        self.real = self.real if self.was else change
        return self.was

    def place(self, change: float | None, seconds: float, small: np.ndarray | None = None) -> tuple[int, bool] | None:
        """→ (時間格編號, 是否為重複幀)；None = 不用分析：內容和上一張相同，或是這個時間格已經有了（或要空著）。change：和上一張差多少（Motion）；seconds：這一幀的時間戳；small：分析範圍的縮圖。"""
        info, before = self.info, self.small
        self.i += 1
        q = sorted(self.recent, reverse=True)
        usual = q[round(4 * info.ratio)] if len(q) == 8 else 0.0  # 最近不重複的那幾張通常差多少
        dup, self.small = self._same(change, usual), small
        self.recent.append(change or 0.0)
        sudden = change is not None and usual > 0 and change > 2 * usual
        self.t0 = seconds if self.t0 is None else self.t0
        if info.ratio < 1:  # 片源節奏：第 k 張不重複的畫面。用平均進度鎖住相位，漏判或多判都會自動修正
            want = ((seconds - self.t0) * info.fps if info.timed else self.i * info.ratio) + self.offset
            if not dup:
                if self.k >= 0 and self.k + 1 - want > 0.95 and not (sudden and change > 5 * usual):
                    dup = True  # 關鍵幀重新編碼造成的假變化
                else:
                    self.k = self.k + 1 if self.k < 0 or want - self.k < 1.9 else int(round(want))
                    self.offset += 0.08 * (self.k - want) if self.k > 5 else (self.k - want) / (self.k + 1)
            if dup:
                return None
            g = self.k
        elif info.timed:
            g = max(int(round((seconds - self.t0) * info.fps)), self.last + 1)
        else:
            g = self.i
        self.last, s = g, g // info.skip
        if change is not None and not dup:
            at = -(-g // info.skip)  # 沒看的那幾張之間變了多少，算在下一個時間格上
            self.moved[at] = max(change, self.moved.get(at, 0.0))
            if sudden and small is not None and before is not None:
                self.where[at] = changed(before, small)
        self.fresh |= not dup
        if s == self.slot or s == self.hole:
            return None
        late = g % info.skip > 0
        if late and not self.late and s - 1 != self.hole:  # 該看的那一張掉了：這一格空著。拿晚一點的來頂替，時間會差，球速就不準
            self.hole = s
            return None
        self.late = late  # 連續兩格都這樣，是幀率變低了（手機在暗處），之後每一張都一樣晚，那就沒關係
        self.slot, dup, self.fresh = s, not self.fresh, False
        self.at[s] = self.i, seconds
        return s, dup


def frames(info: VideoInfo, line: Timeline | None = None):
    """依序產生 (時間格編號, 影像, 是否為重複幀)。時間 = 編號 / info.rate。line：想在讀完之後看 Timeline 記下的東西，就自己給一個。"""
    cap, line, moved, k = _open(info.path, info.first), line or Timeline(info), Motion(), 0
    whole = info.first + info.count >= int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    while whole or info.end_s or line.i + 1 < info.count:
        ok, f = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or (info.end_s and t > info.end_s - 0.5 / info.file_fps):  # 手機在暗處會自動降低幀率，數張數會不準
            break
        k = k or shrink(f.shape[1])
        x0, y0, x1, y1 = [q // k for q in info.crop or (0, 0, f.shape[1], f.shape[0])]
        at = line.place(moved(f), t, moved.prev[y0:y1, x0:x1])
        if at:
            yield at[0], info.prepare(f), at[1]
    cap.release()


def pick(info: VideoInfo, at: dict[int, tuple[int, float]], slots):
    """只回去看幾個時間格，由前往後：產生的東西和 frames() 一樣。at：Timeline.at。離得遠就直接跳過去；跳得不準（時間對不上）就從頭一張一張數。"""
    cap, pos = _open(info.path, info.first), 0
    for g in slots:
        i, t = at.get(g, (-1, 0.0))
        for jump in (i - pos > 240, False) if i >= 0 else ():
            if jump:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i + info.first)
                pos = i
            elif i < pos:
                cap.release()
                cap, pos = _open(info.path, info.first), 0
            while pos < i and cap.grab():
                pos += 1
            ok, f = cap.read()
            pos += 1
            if ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - t) < 0.4 / info.file_fps:
                yield g, info.prepare(f), False
                break
    cap.release()


def _read_at(info: VideoInfo, cap, start: int, length: int, pos: int) -> tuple[list[np.ndarray], int]:
    if start - pos > 240 or start < pos or (pos == 0 and info.first):
        cap.set(cv2.CAP_PROP_POS_FRAMES, start + info.first)
        pos = start
    while pos < start and cap.grab():
        pos += 1
    out = []
    for _ in range(length):
        ok, f = cap.read()
        if not ok:
            break
        pos += 1
        out.append(info.prepare(f))
    return out, pos


def sample_at(info: VideoInfo, count: int = 48) -> np.ndarray:
    """平均取樣時要讀第幾幀。"""
    return np.unique(np.linspace(0, info.count - 1, count).astype(int))


def sample(info: VideoInfo, count: int = 48) -> list[np.ndarray]:
    """平均取樣幾幀，用來建立背景。"""
    cap, out, pos = _open(info.path), [], 0
    for i in sample_at(info, count):
        got, pos = _read_at(info, cap, int(i), 1, pos)
        out += got
    cap.release()
    if not out:
        raise RuntimeError("影片無法讀取")
    return out


def bursts_at(info: VideoInfo, count: int = 6, length: int = 40) -> tuple[list[int], int]:
    """學球的顏色時要看哪幾小段：(各段從第幾幀開始, 每段幾幀)。"""
    length = min(int(length / info.ratio), info.count)
    return [int(s) for s in np.unique(np.linspace(0.03 * info.count, max(0.03 * info.count, 0.97 * info.count - length), count).astype(int))], length


def is_new(info: VideoInfo, change: float | None) -> bool:
    """不是重複幀。"""
    return change is None or info.change == 0 or change >= _dup_level(info.change)


def bursts(info: VideoInfo, count: int = 6, length: int = 40) -> list[list[np.ndarray]]:
    """幾小段連續、不重複的幀（用來學球的顏色）。"""
    cap, out, pos = _open(info.path), [], 0
    starts, length = bursts_at(info, count, length)
    for s in starts:
        got, pos = _read_at(info, cap, s, length, pos)
        moved = Motion()
        keep = [f for f in got if is_new(info, moved(f))]
        if len(keep) > 8:
            out.append(keep)
    cap.release()
    return out
