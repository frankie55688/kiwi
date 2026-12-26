"""讀轉播的計分板：哪一隊發球、第幾位發球員、現在幾比幾 → 這場打了哪幾分、每一分誰發球、誰得分。

雙打換邊計分有一個很好用的性質：每打完一分，計分板一定剛好變一次——發球隊加一分，或換第二位發球員，或換邊。
所以把計分板的變化照規則串起來，就知道總共幾分、有沒有漏掉，而且和「聽擊球聲」完全獨立，可以互相核對。

  1. 只解關鍵幀。鏡頭怎麼切都不動的那一塊就是計分板（locate）。
  2. 圓點：一位發球員一個點。數字：很小的卷積網路，用很多種字型訓練的，沒看過任何一場比賽（digits.npz）。
  3. 每一張讀到的東西都可能錯，所以用規則找最合理的一串（decode）。規則不允許的變化代價很高，但不是不可能（裁判會改分）。

讀不到就回傳 None，不硬猜。row 0 是計分板上面那一隊，row 1 是下面那一隊。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

W, H = 480, 270  # 找計分板用的小圖
WIDE = 1920  # 讀字的時候，把畫面當成這麼寬
OTHER = 0.6  # 兩張小圖的相關係數低於這個，就是不同的鏡頭
NEXT = 7.0  # 兩分之間最少隔幾秒


# ---------------------------------------------------------------- 讀關鍵幀
def _run(path: str, vf: str, w: int, h: int, gray: bool, keys: bool = True, a: float = 0.0, b: float | None = None, tell=None) -> tuple[np.ndarray, np.ndarray]:
    """影片 → (秒數, 畫面)。keys：只解關鍵幀。a、b：只要這一段。"""
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-v", "info", "-nostdin", "-nostats", *(["-skip_frame", "nokey"] if keys else []), *(["-ss", f"{a:.3f}"] if a else []), *(["-t", f"{b - a:.3f}"] if b else []),
           "-i", path, "-an", "-vf", vf + ",showinfo", "-fps_mode", "passthrough", "-pix_fmt", "gray" if gray else "bgr24", "-f", "rawvideo", "-"]
    at: list[float] = []

    def times(stream):
        for line in stream:
            if m := re.search(rb"pts_time:\s*([-\d.]+)", line):
                at.append(float(m[1]) + a)
                if tell:
                    tell(at[-1])

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        side = threading.Thread(target=times, args=(p.stderr,))
        side.start()
        raw = p.stdout.read()
        side.join()
    size = w * h * (1 if gray else 3)
    x = np.frombuffer(raw[: len(raw) // size * size], np.uint8).reshape(-1, h, w, *(() if gray else (3,)))
    n = min(len(at), len(x))
    return np.array(at[:n]), x[:n]


def _tiny(x: np.ndarray) -> np.ndarray:
    """小圖 → 可以直接相乘算相關係數的向量。"""
    y = np.stack([cv2.resize(g, (48, 27), interpolation=cv2.INTER_AREA).ravel() for g in x]).astype(np.float32)
    y -= y.mean(1, keepdims=True)
    return y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-3)


def locate(x: np.ndarray, most: int = 160) -> list[tuple[int, int, int, int]]:
    """灰階小圖 (N, H, W) → 不管哪個鏡頭都長一樣的幾塊，最像計分板的在前面。"""
    x = x[np.unique(np.linspace(0, len(x) - 1, min(most, len(x))).astype(int))].astype(np.float32)
    tiny, same, n = _tiny(x), np.zeros(x.shape[1:], np.float32), 0
    grad = np.stack([np.stack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)], -1) for g in x]) if len(x) else None
    size = np.linalg.norm(grad, axis=3) if len(x) else None
    for d in (1, 2, 3, 5, 8):
        for i in range(len(x) - d):
            if tiny[i] @ tiny[i + d] < OTHER:
                same += (size[i] > 60) & (np.linalg.norm(grad[i] - grad[i + d], axis=2) < 0.35 * size[i])
                n += 1
    if n < 8 or same.max() < 0.4 * n:  # 沒有切鏡頭，或沒有一直留在畫面上的字
        return []
    level = np.quantile(same, 0.999)
    m = cv2.morphologyEx((same > 0.5 * level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 15), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(m)
    order = sorted(range(1, k), key=lambda c: -same[lab == c].sum())
    return _joined([(int(a), int(b), int(a + w), int(b + h)) for a, b, w, h, _ in st[order[:6]] if w >= 12 and h >= 10])[:4]


def _joined(boxes: list[tuple]) -> list[tuple]:
    """隊名、圓點、分數之間常有空隙，會被當成好幾塊：並排而且很近的合成一塊。"""
    out = list(boxes)
    while True:
        for i, j in ((i, j) for i in range(len(out)) for j in range(i + 1, len(out))):
            a, b = out[i], out[j]
            tall = min(a[3], b[3]) - max(a[1], b[1])
            if max(a[0], b[0]) - min(a[2], b[2]) <= 40 and tall > 0.6 * min(a[3] - a[1], b[3] - b[1]) and max(a[3] - a[1], b[3] - b[1]) < 2.5 * min(a[3] - a[1], b[3] - b[1]):
                out[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                del out[j]
                break
        else:
            return [b for b in out if b[2] - b[0] >= 24]


# ---------------------------------------------------------------- 認數字
class Reader:
    """一個字的小圖 → 0–9，或不是數字（10）。"""

    SIZE = (20, 24)

    def __init__(self):
        d = np.load(os.path.join(os.path.dirname(__file__), "digits.npz"))
        self.w = {k: d[k].astype(np.float32) for k in d.files}

    def __call__(self, g: np.ndarray) -> np.ndarray:
        """g：(N, 24, 20)，0–1，亮字暗底 → (N, 11) 機率。"""
        if not len(g):
            return np.zeros((0, 11), np.float32)
        y = g[:, None].astype(np.float32)
        for k in ("0", "3"):
            y = np.maximum(self._conv(y, self.w[k + ".weight"], self.w[k + ".bias"]), 0)
            n, c, h, w = y.shape
            y = y.reshape(n, c, h // 2, 2, w // 2, 2).max((3, 5))
        y = np.maximum(y.reshape(len(y), -1) @ self.w["7.weight"].T + self.w["7.bias"], 0) @ self.w["10.weight"].T + self.w["10.bias"]
        y = np.exp(y - y.max(1, keepdims=True))
        return y / y.sum(1, keepdims=True)

    @staticmethod
    def _conv(y: np.ndarray, k: np.ndarray, b: np.ndarray) -> np.ndarray:
        p = np.pad(y, ((0, 0), (0, 0), (1, 1), (1, 1)))
        v = np.lib.stride_tricks.sliding_window_view(p, (3, 3), axis=(2, 3))
        return np.einsum("nchwij,ocij->nohw", v, k, optimize=True) + b[None, :, None, None]


def _fit(g: np.ndarray) -> np.ndarray:
    """剛好框住一個字的小圖 → 24 高、20 寬，字放中間。"""
    w, h = Reader.SIZE
    k = h / g.shape[0]
    ww = max(1, min(w, int(round(g.shape[1] * k))))
    out = np.zeros((h, w), np.float32)
    a = (w - ww) // 2
    out[:, a: a + ww] = cv2.resize(g.astype(np.float32), (ww, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return out


@dataclass
class Mark:
    """計分板上的一個小東西：字或圓點。座標以 1920 寬的畫面計，從計分板的左上角算起。"""

    x0: int
    y0: int
    x1: int
    y1: int
    img: np.ndarray = field(repr=False)
    fill: float = 0.0
    level: float = 0.0
    light: bool = True  # 亮的字，還是暗的字

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2

    @property
    def h(self):
        return self.y1 - self.y0

    @property
    def w(self):
        return self.x1 - self.x0


def marks_in(c: np.ndarray) -> list[Mark]:
    """計分板的彩色小圖 → 上面每一個細小的亮的（或暗的）東西。"""
    out = []
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27))
    for light in (True, False):
        g = c.max(2) if light else 255 - c.min(2)
        top = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
        n, lab, st, _ = cv2.connectedComponentsWithStats((top > 55).astype(np.uint8), connectivity=4)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not (6 <= h <= 60 and 3 <= w <= 90 and a >= 20):
                continue
            q = np.where(lab[y:y + h, x:x + w] == i, top[y:y + h, x:x + w], 0).astype(np.float32)
            level = float(np.percentile(q[q > 0], 90))
            m, part, _, _ = cv2.connectedComponentsWithStats((q > 0.5 * level).astype(np.uint8), connectivity=4)
            for j in range(1, m):  # 靠很近的兩個點、兩個字，用比較高的門檻就分開了
                on = part == j
                ys, xs = np.where(on)
                if len(ys) < 12:
                    continue
                a0, b0, a1, b1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                g = np.where(on | (part == 0), q, 0)[b0:b1, a0:a1]  # 半亮的邊緣留著，字才不會變瘦
                out.append(Mark(int(x + a0), int(y + b0), int(x + a1), int(y + b1), np.clip(g / level, 0, 1), float(on[b0:b1, a0:a1].mean()), level, light))
    return out


def dots_in(ms: list[Mark]) -> list[Mark]:
    """實心的小圓點。"""
    return [m for m in ms if 7 <= m.h <= 22 and 7 <= m.w <= 22 and abs(m.w - m.h) <= 0.25 * max(m.w, m.h) + 1 and 0.68 <= m.fill <= 0.92 and _round(m)]


def _round(m: Mark) -> bool:
    """四個角是空的，中間是滿的。"""
    g = cv2.resize(m.img, (12, 12), interpolation=cv2.INTER_AREA)
    corner = np.mean([g[0, 0], g[0, -1], g[-1, 0], g[-1, -1]])
    return corner < 0.45 and g[3:9, 3:9].min() > 0.6 and g[5:7, 1].mean() > 0.4 and g[5:7, -2].mean() > 0.4


def _numbers(ms: list[Mark], read: Reader) -> list[tuple[float, float, float, int, float]]:
    """字 → 一個一個的數（0–99）：[(中心 x, 中心 y, 字高, 數值, 把握)]。"""
    ms = [m for m in ms if 12 <= m.h <= 52 and m.w <= 2.4 * m.h]
    parts = []
    for m in ms:
        if m.w > 1.05 * m.h:  # 兩個字黏在一起：從中間最細的地方切開
            cols = m.img.sum(0)
            a, b = int(0.3 * m.w), int(0.7 * m.w) + 1
            s = a + int(np.argmin(cols[a:b]))
            for l, r in ((0, s), (s, m.w)):
                q = m.img[:, l:r]
                xs, ys = np.where(q.max(0) > 0.5)[0], np.where(q.max(1) > 0.5)[0]
                if len(xs) and len(ys):
                    parts.append(Mark(m.x0 + l + int(xs[0]), m.y0 + int(ys[0]), m.x0 + l + int(xs[-1]) + 1, m.y0 + int(ys[-1]) + 1, q[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], level=m.level, light=m.light))
        else:
            parts.append(m)
    if not parts:
        return []
    p = read(np.stack([_fit(m.img) for m in parts]))
    got = [(m, int(v.argmax()), float(v.max())) for m, v in zip(parts, p)]
    out, used = [], set()
    got.sort(key=lambda q: q[0].x0)
    for i, (m, v, s) in enumerate(got):
        if i in used:
            continue
        run = [i]
        for j in range(i + 1, len(got)):  # 右邊緊接著、一樣高的：同一個數
            q, last = got[j][0], got[run[-1]][0]
            if q.x0 - last.x1 > 0.55 * m.h:
                break
            if q.light == m.light and q.x0 >= last.x1 - 2 and abs(q.cy - last.cy) < 0.15 * m.h and abs(q.h - last.h) <= 0.15 * m.h + 1:
                run.append(j)
        used.update(run)
        if len(run) > 2 or any(got[j][1] == 10 for j in run) or (len(run) == 2 and v == 0):
            continue  # 一長串或有字母：是名字，不是分數
        a, b = got[run[0]][0], got[run[-1]][0]
        out.append(((a.x0 + b.x1) / 2, (min(a.y0, b.y0) + max(a.y1, b.y1)) / 2, float(m.h), int("".join(str(got[j][1]) for j in run)), min(got[j][2] for j in run)))
    return out


def _pairs(nums: list[tuple]) -> list[tuple[float, float, float, float, int, int, float]]:
    """上下對齊的兩個數：[(x, 上面的 y, 下面的 y, 字高, 上面的數, 下面的數, 把握)]。"""
    out = []
    for a in nums:
        for b in nums:
            if 1.1 * a[2] < b[1] - a[1] < 4.5 * a[2] and abs(a[0] - b[0]) < 0.45 * a[2] and abs(a[2] - b[2]) < 0.2 * a[2] + 1:
                out.append(((a[0] + b[0]) / 2, a[1], b[1], a[2], a[3], b[3], min(a[4], b[4])))
    return out


# ---------------------------------------------------------------- 每一張讀到什麼
@dataclass
class Look:
    """一張畫面上的計分板。None：沒讀到。"""

    t: float
    seen: bool = False  # 計分板在畫面上
    row: int | None = None  # 哪一隊發球
    server: int | None = None  # 第幾位發球員
    points: tuple[int, int] | None = None
    sure: float = 0.0  # 數字的把握


@dataclass
class Board:
    box: tuple[int, int, int, int]  # 在 1920 寬的畫面上
    rows: tuple[float, float]  # 兩隊的 y（從計分板上緣算起）
    column: float  # 分數的 x
    looks: list[Look]
    dots: bool  # 有沒有看到發球的圓點
    lanes: tuple = (None, None)  # 兩隊的圓點在哪裡（最左邊那一點的 x）
    high: float = 20.0  # 分數的字高


def _group(v: list[float], near: float) -> list[tuple[float, int]]:
    """相近的數值分成一組：[(中位數, 幾個)]。"""
    out, v = [], sorted(v)
    for x in v:
        if out and x - out[-1][-1] <= near:
            out[-1].append(x)
        else:
            out.append([x])
    return [(float(np.median(g)), len(g)) for g in out]


def _crop(path: str, box: tuple, keys: bool = True, a: float = 0.0, b: float | None = None, fps: float = 0.0, tell=None) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = box
    return _run(path, (f"fps={fps}," if fps else "") + f"scale={WIDE}:-2:flags=bicubic,crop={x1 - x0}:{y1 - y0}:{x0}:{y0}", x1 - x0, y1 - y0, False, keys, a, b, tell)


def _shown(c: np.ndarray) -> np.ndarray:
    """計分板是不是真的在畫面上（不是重播、過場）：和大多數時候的樣子像不像。"""
    g = np.stack([cv2.resize(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) for q in c]).astype(np.float32)
    med = np.median(g[np.unique(np.linspace(0, len(g) - 1, min(200, len(g))).astype(int))], 0)
    a, b = g - g.mean((1, 2), keepdims=True), med - med.mean()
    return (a * b).sum((1, 2)) / (np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b) + 1e-3) > 0.6


def _legal(p: tuple[int, int], q: tuple[int, int]) -> bool:
    """分數從 p 變成 q 合不合理：一邊加一分，或新的一局。"""
    return q == (0, 0) or (q[0] - p[0], q[1] - p[1]) in ((0, 1), (1, 0))


def _look(t: np.ndarray, c: np.ndarray, read: Reader) -> tuple | None:
    """一塊計分板的每一張 → (兩列的 y, 分數的 x, 有沒有圓點, 每張的 Look)。不是計分板：None。"""
    seen = _shown(c)
    if seen.sum() < 5:
        return None
    work = [k for k in range(len(c)) if seen[k]]
    ms = dict(zip(work, map(marks_in, (c[k] for k in work))))
    pairs = {k: _pairs(_numbers(ms[k], read)) for k in work}
    cols = [g for g in _group([p[0] for v in pairs.values() for p in v if p[6] > 0.5], 7) if g[1] >= 0.3 * len(work)]
    if not cols:
        return None

    def track(x):  # 這一欄的分數怎麼變
        v = []
        for k in work:
            q = max((p for p in pairs[k] if abs(p[0] - x) < 9 and p[6] > 0.5), key=lambda p: p[6], default=None)
            if q and (not v or v[-1] != q[4:6]):
                v.append(q[4:6])
        ok = sum(_legal(a, b) for a, b in zip(v, v[1:]))
        return ok - 2 * (len(v) - 1 - ok)

    # 會照規則變的那一欄就是這一局的分數；都沒變就用最右邊的
    column = max(cols, key=lambda g: (round(track(g[0]), 1), g[0]))[0]
    near = [p for v in pairs.values() for p in v if abs(p[0] - column) < 9]
    rows = float(np.median([p[1] for p in near])), float(np.median([p[2] for p in near]))
    high = float(np.median([p[3] for p in near]))
    lit, lanes = _serving({k: dots_in(ms[k]) for k in work}, rows, high)
    looks = []
    for k in range(len(c)):
        q = Look(float(t[k]), bool(seen[k]))
        if q.seen:
            best = max((p for p in pairs[k] if abs(p[0] - column) < 9), key=lambda p: p[6], default=None)
            if best and best[6] > 0.5:
                q.points, q.sure = best[4:6], best[6]
            q.row, q.server = lit.get(k, (None, None))
        looks.append(q)
    return rows, column, looks, len(lit) > 0.4 * len(work), lanes, high


def _serving(found: dict[int, list[Mark]], rows: tuple[float, float], high: float) -> tuple[dict[int, tuple[int, int]], tuple]:
    """每一張上的圓點 → {第幾張: (哪一隊, 幾個點)}，和兩隊的圓點在哪裡。圓點不管排成直的、橫的，在名字的哪一邊：正好只有一隊亮著的那兩個位置就是。"""
    groups = {}  # 靠在一起的一兩個點算一組：(哪一列, 最左邊的 x, 幾個)
    for k, ds in found.items():
        out, left = [], sorted(ds, key=lambda m: (m.cx, m.cy))
        while left:
            g = [left.pop(0)]
            for m in list(left):
                if len(g) < 2 and abs(m.h - g[0].h) <= 2 and np.hypot(m.cx - g[0].cx, m.cy - g[0].cy) < 2.4 * g[0].h and min(abs(m.cx - g[0].cx), abs(m.cy - g[0].cy)) <= 2:
                    g.append(m)
                    left.remove(m)
            y = float(np.mean([m.cy for m in g]))
            r = int(abs(y - rows[1]) < abs(y - rows[0]))
            if abs(y - rows[r]) < 0.35 * high:
                out.append((r, g[0].cx, len(g)))
        groups[k] = out
    spots = [[(None, 0)] + _group([x for v in groups.values() for q, x, _ in v if q == r], 12) for r in (0, 1)]
    n, best = max(len(found), 1), (0.0, None)
    lit = lambda k, r, x: next((c for q, z, c in groups[k] if q == r and x is not None and abs(z - x) <= 12), 0)
    for a, _ in spots[0]:
        for b, _ in spots[1]:
            v = sum((lit(k, 0, a) > 0) != (lit(k, 1, b) > 0) for k in groups) / n
            still = max((sum(lit(k, r, x) > 0 for k in groups) / n for r, x in ((0, a), (1, b)) if x is not None), default=1.0)
            if still > 0.97 and n > 20:  # 從頭到尾都亮著的是商標或名字裡的點
                continue
            if v > best[0] + 1e-9:
                best = v, (a, b)
    if best[1] is None or best[0] < 0.4:
        return {}, (None, None)
    out = {}
    for k in groups:
        c = [lit(k, r, best[1][r]) for r in (0, 1)]
        if (c[0] > 0) != (c[1] > 0):
            out[k] = (0, c[0]) if c[0] else (1, c[1])
    return out, best[1]


def read(path: str, box: tuple[float, float, float, float] | None = None, tell=None) -> Board | None:
    """影片 → 計分板和每一張關鍵幀讀到的東西。找不到或讀不到：None。box：自己指定計分板在哪裡（0–1，左上右下）。"""
    if shutil.which("ffmpeg") is None:
        return None
    say = lambda a, b: (lambda t: tell(a, t)) if tell and b else None
    t, x = _run(path, f"scale={W}:{H}:flags=area", W, H, True, tell=say(0, True))
    if len(x) < 8:
        return None
    boxes = [tuple(int(v * s) for v, s in zip(box, (W, H, W, H)))] if box else locate(x)
    k, reader, best = WIDE / W, Reader(), None
    for b in boxes:
        m = (0, 0) if box else (10, 5)  # 自動找到的只有字的範圍，往外留一點
        crop = [max(0, int((b[0] - m[0]) * k)), max(0, int((b[1] - m[1]) * k)), min(WIDE, int((b[2] + m[0]) * k)), min(int(WIDE * H / W), int((b[3] + m[1]) * k))]
        crop = tuple(v - v % 2 for v in crop)
        got = _look(*_crop(path, crop, tell=say(1, True)), reader)
        if got is None:
            continue
        b = Board(crop, *got)
        good = sum(q.points is not None for q in b.looks) + (sum(q.row is not None for q in b.looks) if b.dots else 0)
        if best is None or good > best[0]:
            best = good, b
    return best[1] if best else None


# ---------------------------------------------------------------- 照規則串起來
@dataclass
class Point:
    """一分。照計分板，它在 before 到 after 之間打完（那時候計分板變了）。"""

    before: float  # 還是舊的樣子的最後一刻
    after: float  # 已經變成新的樣子的最早一刻
    row: int  # 哪一隊發球
    server: int  # 第幾位發球員
    points: tuple[int, int]  # 打之前的分數
    won: int  # 哪一隊得分
    new_game: bool = False  # 這一局的第一分
    sure: str = "高"
    why: str = ""


TOP = 26  # 分數最多算到幾分
STAY, RALLY, HIDDEN, GAME, JUMP = 0.0, 1.0, 4.0, 1.5, 9.0


def _states() -> np.ndarray:
    return np.stack(np.meshgrid(range(2), (1, 2), range(TOP), range(TOP), indexing="ij"), -1).reshape(-1, 4)


def _steps(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每個狀態打完一分之後變成哪個狀態：(發球隊贏, 發球隊輸, 可以是一局的最後一分)。-1：不可能。"""
    code = lambda r, k, a, b: ((r * 2 + (k - 1)) * TOP + a) * TOP + b
    r, k, a, b = s.T
    a1, b1 = a + (r == 0), b + (r == 1)
    win = np.where((a1 < TOP) & (b1 < TOP), code(r, k, np.minimum(a1, TOP - 1), np.minimum(b1, TOP - 1)), -1)
    lose = np.where(k == 1, code(r, 2, a, b), code(1 - r, 1, a, b))
    mine, his = np.where(r == 0, a1, b1), np.where(r == 0, b1, a1)
    return win, lose, (mine >= 11) & (mine - his >= 2)


def decode(looks: list[Look], dots: bool = True) -> list[Point]:
    """每一張讀到的東西 → 一分一分。用動態規劃找最符合規則的那一串。"""
    seen = [q for q in looks if q.seen and (q.points is not None or q.row is not None)]
    if len(seen) < 3:
        return []
    s = _states()
    win, lose, over = _steps(s)
    n = len(s)
    fresh = np.where((s[:, 2] == 0) & (s[:, 3] == 0) & (s[:, 1] == 2))[0]  # 新的一局：0 比 0，第二位發球員開始

    def misfit(q: Look) -> np.ndarray:
        c = np.zeros(n)
        if q.points is not None:
            c += 3.0 * q.sure * ((s[:, 2] != q.points[0]).astype(float) + (s[:, 3] != q.points[1]))
        if q.row is not None:
            c += 3.0 * (s[:, 0] != q.row) + 2.0 * ((s[:, 0] == q.row) & (s[:, 1] != q.server))
        return c

    def one(cost, price):  # 再打一分：(代價, 從哪個狀態來, 這一分怎麼結束 0 贏 1 輸 2 贏了一局)
        c, src, how = np.full(n, np.inf), np.full(n, -1), np.zeros(n, int)
        for k, to in enumerate((win, lose)):
            ok = (to >= 0) & np.isfinite(cost)
            v = cost[ok] + price
            i = np.where(ok)[0]
            order = np.argsort(-v, kind="stable")  # 同一個目的地留最便宜的
            t = to[ok][order]
            better = v[order] < c[t]
            t, w, i = t[better], v[order][better], i[order][better]
            c[t], src[t], how[t] = w, i, k
        i = np.where(over)[0]
        j = i[int(np.argmin(cost[i]))]
        v = cost[j] + price + GAME
        for f in fresh:
            if v < c[f]:
                c[f], src[f], how[f] = v, j, 2
        return c, src, how

    cost, back, last = misfit(seen[0]), [], seen[0].t
    for q in seen[1:]:
        gap = q.t - last
        last = q.t
        layers, c, best, pick = [], cost, cost + STAY, np.zeros(n, int)
        for m in range(1, 5):  # 這兩張之間打了 m 分
            price = RALLY if m <= max(1, gap / NEXT) else HIDDEN
            c, src, how = one(c, price)
            layers.append((src, how))
            better = c < best
            best, pick = np.where(better, c, best), np.where(better, m, pick)
            if m >= max(2, gap / NEXT + 1):
                break
        j = int(np.argmin(cost))  # 裁判改分、重打：什麼都可能
        jump = cost[j] + JUMP < best
        best, pick = np.where(jump, cost[j] + JUMP, best), np.where(jump, -1, pick)
        back.append((layers, pick, j))
        cost = best + misfit(q)
    at = int(np.argmin(cost))
    out: list[Point] = []
    for k in range(len(back) - 1, -1, -1):
        layers, pick, j = back[k]
        m = int(pick[at])
        a, b = seen[k], seen[k + 1]
        if m < 0:
            out.append(Point(a.t, b.t, -1, 0, (0, 0), -1, sure="低", why="計分板跳到規則不允許的樣子"))
            at = j
            continue
        for i in range(m, 0, -1):
            src, how = layers[i - 1]
            p, h = int(src[at]), int(how[at])
            r = int(s[p, 0])
            crowded = m > max(1, (b.t - a.t) / NEXT)
            # 兩邊都直接讀到，而且和串出來的一樣，才算有把握
            read_ok = all(_agrees(q, s[z]) for q, z in ((a, p if i == 1 else None), (b, at if i == m else None)) if z is not None)
            out.append(Point(a.t, b.t, r, int(s[p, 1]), (int(s[p, 2]), int(s[p, 3])), r if h in (0, 2) else 1 - r, h == 2,
                             "高" if m == 1 and read_ok and dots else "中" if not crowded and dots else "低",
                             "" if m == 1 and read_ok and dots else "看不到發球的圓點，只用分數推" if not dots else f"計分板有 {b.t - a.t:.0f} 秒沒更新或看不到，這段時間裡有 {m} 分" if m > 1 else "計分板有一格讀不清楚，用規則推的"))
            at = p
    out.reverse()
    ends = [p.new_game for p in out]  # 前面記的是「這一分結束了一局」，改成「下一分是新的一局」
    for k, p in enumerate(out):
        p.new_game = k == 0 and p.points == (0, 0) or k > 0 and ends[k - 1]
    tail = s[int(np.argmin(cost))]
    out.append(Point(seen[-1].t, float("inf"), int(tail[0]), int(tail[1]), (int(tail[2]), int(tail[3])), -1, bool(ends and ends[-1]), "高" if _agrees(seen[-1], tail) and dots else "中", "影片到這裡為止，計分板還沒變"))
    return out


def sharpen(path: str, board: Board, points: list[Point], fps: float = 10.0) -> None:
    """關鍵幀隔好幾秒才一張：回去看兩張之間的畫面，把計分板「哪一刻變的」找到 0.1 秒。直接改 points。"""
    x0, y0, _, _ = board.box
    wide = 1.2 * board.high  # 只看分數和圓點那幾格：再寬就會碰到計分板外面，切鏡頭也會被當成變化
    cells = [(board.column - wide, board.column + wide)] + [(x - 0.5 * wide, x + 1.4 * wide) for x in board.lanes if x is not None]

    def cell(c):  # 只留分數和圓點那幾格
        m = np.zeros(c.shape[:2], bool)
        for a, b in cells:
            for y in board.rows:
                m[max(0, int(y - 0.8 * board.high)):int(y + 0.8 * board.high) + 1, max(0, int(a)):int(b) + 1] = True
        return m

    def one(p: Point):
        if not np.isfinite(p.after) or p.after - p.before > 40:
            return
        t, c = _crop(path, board.box, False, p.before, p.after + 0.15, fps)
        if len(t) < 3:
            return
        g = c.astype(np.int16)
        far = (np.abs(g[0] - g[-1]).max(2) > 45) & cell(g[0])
        if far.sum() < 12:
            return
        a, b = (np.abs(g[:, far] - g[k][far]).mean((1, 2)) for k in (0, -1))
        full = a[-1]  # 新、舊兩種樣子差多少。壓縮過的影片，小小的變化會分好幾張慢慢補上去：a + b 還是差不多等於 full；計分板被蓋掉的時候就大很多
        on = (a > 0.25 * full) & (a + b < 1.35 * full)
        i = next((k for k in range(1, len(t)) if on[k:k + 3].all()), None)
        if i is not None:
            off = np.where(a[:i] < 0.25 * full)[0]
            p.before, p.after = float(t[off[-1]]) if len(off) else p.before, float(t[i])

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, points))


def _agrees(q: Look, z: np.ndarray) -> bool:
    return q.row == int(z[0]) and q.server == int(z[1]) and q.points == (int(z[2]), int(z[3]))
