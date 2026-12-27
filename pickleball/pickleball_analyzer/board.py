"""讀轉播的計分板：哪一隊發球、第幾位發球員、現在幾比幾 → 這場打了哪幾分、每一分誰發球、誰得分。

雙打換邊計分有一個很好用的性質：每打完一分，計分板一定剛好變一次——發球隊加一分，或換第二位發球員，或換邊。
所以把計分板的變化照規則串起來，就知道總共幾分、有沒有漏掉，而且和「聽擊球聲」完全獨立，可以互相核對。

  1. 只解關鍵幀。鏡頭怎麼切都不動的那一塊就是計分板（locate）。
  2. 誰發球：先找圓點（一位發球員一個點）。圓點不合規則，就找「跟著發球隊亮起來的那一塊」（Lamp），三角形、數字、色塊都可以。
     分數：很小的卷積網路，用很多種字型訓練的，沒看過任何一場比賽（digits.npz）。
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
MORE = 60, 320  # 找到的計分板，左邊、右邊再多看幾個像素：每局多一欄的話，五局要多四欄
UNFIT = 0.08  # 發球記號和規則對不起來的超過這個比例：讀到的不是發球記號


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
    light: int = True  # 亮的字，還是暗的字（2、3：鮮豔底色上的）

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


def marks_in(c: np.ndarray, vivid: bool = False) -> list[Mark]:
    """計分板的彩色小圖 → 上面每一個細小的亮的（或暗的）東西。vivid：鮮豔的底色（橘、黃）上的白字、黑字也要找。"""
    out = []
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27))
    for light in (True, False, 2, 3) if vivid else (True, False):
        g = c.max(2) if light is True else 255 - c.min(2) if light is False else c.min(2) if light == 2 else 255 - c.max(2)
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
    column: float = 0.0  # 分數在哪一欄讀到的（x）


@dataclass
class Board:
    box: tuple[int, int, int, int]  # 在 1920 寬的畫面上
    rows: tuple[float, float]  # 兩隊的 y（從計分板上緣算起）
    columns: list[float]  # 這一局的分數可能在哪幾欄（x）。通常只有一欄；有的轉播每打完一局就往右多一欄
    looks: list[Look]
    dots: bool  # 有沒有看到發球的圓點
    lanes: tuple = ((), ())  # 兩隊的圓點可能在哪裡（最左邊那一點的 x）
    high: float = 20.0  # 分數的字高
    face: Face | None = None
    lamp: "Lamp | None" = None  # 發球記號是用「哪一塊跟著亮」找到的，才有
    vivid: bool = False  # 分數印在鮮豔的底色上
    odd: float = 0.0  # 讀到的發球記號，有幾成和換邊計分的規則對不起來

    @property
    def single(self) -> bool:
        """只標哪一隊發球，沒有標第幾位發球員。"""
        return self.lamp is not None and self.lamp.single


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


@dataclass
class Face:
    """計分板平常的樣子。重播、廣告、過場的時候計分板會不見，看這個最準。"""

    box: tuple[float, float, float, float]  # 在畫面的哪裡（0–1，左上右下）
    look: np.ndarray  # 灰階小圖 (h, w)
    keep: np.ndarray  # 從頭到尾幾乎不變的像素：計分板四周和後面是會動的畫面，不能算進來

    @classmethod
    def of(cls, g: np.ndarray, box=(0.0, 0.0, 1.0, 1.0)) -> "Face":
        """g：很多張灰階小圖 (n, h, w)，大多數有計分板。"""
        g = g[np.unique(np.linspace(0, len(g) - 1, min(200, len(g))).astype(int))]
        look = np.median(g, 0)
        move = np.median(np.abs(g - look), 0)
        return cls(tuple(box), look, move <= max(8.0, float(np.quantile(move, 0.2))))

    def on(self, g: np.ndarray) -> np.ndarray:
        """每一張上有沒有計分板。實測：有的時候相關係數 0.9 左右，沒有的時候 0.2 以下。"""
        a, b = g[:, self.keep], self.look[self.keep]
        a, b = a - a.mean(1, keepdims=True), b - b.mean()
        return a @ b / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-3) > 0.4

    def there(self, frame: np.ndarray) -> bool:
        """整張彩色畫面上有沒有計分板。"""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(self.box, (w, h, w, h)))
        return bool(self.on(_small(frame[None, y0:y1, x0:x1], self.look.shape[::-1]))[0])

    def save(self, path: str):
        with open(path, "wb") as f:
            np.savez_compressed(f, box=np.array(self.box), look=self.look.astype(np.float32), keep=self.keep)

    @classmethod
    def load(cls, path: str) -> "Face":
        with np.load(path) as d:
            return cls(tuple(float(v) for v in d["box"]), d["look"], d["keep"])


def _small(c: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """彩色小圖 (n, h, w, 3) → 灰階、四分之一大小（或指定的寬、高）。"""
    size = size or (max(1, c.shape[2] // 4), max(1, c.shape[1] // 4))
    return np.stack([cv2.resize(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA) for q in c]).astype(np.float32)


def _legal(p: tuple[int, int], q: tuple[int, int]) -> bool:
    """分數從 p 變成 q 合不合理：一邊加一分，或新的一局。"""
    return q == (0, 0) or (q[0] - p[0], q[1] - p[1]) in ((0, 1), (1, 0))


def _best(v: list[tuple], x: float) -> tuple | None:
    """這一欄讀到的兩個分數（_pairs 的一個）。沒把握就是 None。"""
    return max((p for p in v if abs(p[0] - x) < 9 and p[6] > 0.5), key=lambda p: p[6], default=None)


def _scores(pairs: dict[int, list], columns: list[float]) -> dict[int, tuple]:
    """每一張上這一局的分數。columns 有好幾欄的話，是每打完一局就往右多一欄：新的一欄出現以後就只看它，左邊的是打完的那幾局。"""
    out, count, left = {}, dict.fromkeys(columns, 0), 0.0
    for k in sorted(pairs):
        for x in sorted((x for x in columns if x >= left), reverse=True):
            if q := _best(pairs[k], x):
                out[k], count[x] = q, count[x] + 1
                left = x if count[x] >= 3 else left
                break
    return out


def _track(got: dict[int, tuple], columns: list[float]) -> float:
    """分數照規則變了幾次；不照規則的一次扣兩次。換到右邊那一欄的時候，左邊那一欄要剛好打完一局（最後那一分可能和換欄同時出現）。"""
    v = [(min(range(len(columns)), key=lambda i: abs(columns[i] - q[0])), q[4:6]) for q in got.values()]
    v = [a for a, b in zip(v, [None] + v) if a != b]
    ok = [(max(p) >= 10 and sum(q) <= 2 if i != j else _legal(p, q)) + 0.5 * (i != j) for (i, p), (j, q) in zip(v, v[1:])]
    return sum(k if k >= 1 else -2 for k in ok)


def _look(t: np.ndarray, c: np.ndarray, read: Reader, core: slice = slice(None)) -> dict | None:
    """一塊計分板的每一張 → Board 的內容。不是計分板：None。core：計分板本身在小圖的哪幾欄（兩邊多留的不算）。"""
    g = _small(c[:, :, core])
    face = Face.of(g)
    seen = face.on(g)
    if seen.sum() < 5:
        return None
    work, best = [k for k in range(len(c)) if seen[k]], None
    for vivid in (False, True):  # 鮮豔底色上的字要多看一次：原本的看法已經讀得到會變的分數，就不必
        with ThreadPoolExecutor(4) as ex:
            ms = list(ex.map(lambda q: marks_in(q, vivid), c))
        pairs = {k: _pairs(_numbers(m, read)) for k, m in enumerate(ms)}
        cols = [g for g in _group([p[0] for k in work for p in pairs[k] if p[6] > 0.5], 7) if g[1] >= max(5, 0.04 * len(work))][-8:]
        # 會照規則變的那一欄就是這一局的分數；都沒變就用最右邊的。每局往右多一欄的計分板：連著的幾欄接起來，才會一直照規則變
        tries = [[g[0]] for g in cols if g[1] >= 0.3 * len(work)] + [[g[0] for g in cols[i:j]] for i in range(len(cols)) for j in range(i + 2, len(cols) + 1)]
        tries = [(x, got) for x in tries if len(got := _scores(pairs, x)) >= 0.3 * len(work)]
        if tries:
            columns, got = max(tries, key=lambda q: (_track(q[1], q[0]), -len(q[0]), q[0][-1]))
            v = _track(got, columns), len(got)
            if best is None or v > best[0]:
                best = v, vivid, ms, columns, got
        if best and best[0][0] >= 2 and best[0][1] >= 0.8 * len(work):
            break
    if best is None:
        return None
    _, vivid, ms, columns, got = best
    rows = float(np.median([p[1] for p in got.values()])), float(np.median([p[2] for p in got.values()]))
    high = float(np.median([p[3] for p in got.values()]))
    work = sorted({*work, *got})  # 樣子變了很多（例如多了一欄），可是分數還讀得到：也算有看到
    right = max(core.indices(c.shape[2])[1], max(columns) + high) + 3 * high  # 發球記號一定緊跟著計分板：再右邊的是球場和觀眾席
    found = {k: [m for m in dots_in(ms[k]) if m.cx < right] for k in work}
    lit, lanes, _ = _serving(found, rows, high, got)
    lanes = [[x] if x is not None else [] for x in lanes]
    for run in _dark(work, lit):  # 有的計分板多了一欄之後，圓點會跟著搬家：很久都沒看到圓點的那幾段，再找一次
        more, at, sure = _serving({k: found[k] for k in run}, rows, high, got)
        if sure:
            lit.update(more)
            lanes = [v + [x] for v, x in zip(lanes, at)]
    if len({r for r, _ in lit.values()}) < 2:  # 沒看過兩隊輪流亮（影片很短，或根本不是圓點）：要更小心
        lit, lanes = _always({k: [m for m in found[k] if _alone(m, ms[k], high)] for k in work}, rows, high)

    def told(lit: dict) -> list[Look]:
        out = []
        for k in range(len(c)):
            q = Look(float(t[k]), bool(seen[k]) or k in got)
            if k in got:
                q.points, q.sure, q.column = got[k][4:6], got[k][6], got[k][0]
            q.row, q.server = lit.get(k, (None, None))
            out.append(q)
        return out

    looks, dots, lamp = told(lit), len(lit) > 0.4 * len(work), None
    _, points, path = _solve(looks, True)
    odd = bad = _odd(points, path) if dots else UNFIT
    if bad:  # 沒有圓點，或圓點和規則有出入：看是哪一塊跟著發球隊亮起來。一樣合規則的話，常常換邊的那個才是（只變過一兩次的，多半是計分板換了樣子）
        half, k = Lamp.fine(rows)
        best, x = bad, [_strip(c, y, half, k)[work] for y in rows]
        for v in x:
            v[:, Lamp.place(v.shape[1] // 4, c.shape[2] // k, k) > right] = 0
        for q in Lamp.find(t[work], x, c.shape[2], [got.get(k) for k in work], rows, high, columns):
            lit = {k: (int(b > 0), None if q.single else int(max(a, b))) for k, (a, b) in zip(work, q.tell(x)) if (a > 0) != (b > 0) and min(a, b) == 0}
            other = told(lit)
            _, points, path = _solve(other, True)
            v = _odd(points, path)
            turns = sum(a.row != b.row for a, b in zip(points, points[1:]))
            cost = v - 0.004 * min(turns, 10) + 0.03 * q.doubt
            if len(lit) > 0.6 * len(work) and v < min(bad, UNFIT) and cost < best and _proved(points, turns):
                best, looks, dots, lamp, odd = cost, other, True, q, v
        if odd > UNFIT:  # 讀到的「記號」跟規則常常對不起來：那不是發球記號，不能拿來用
            dots = False
    if not dots:
        looks, lanes = told({}), [[], []]
    return dict(rows=rows, columns=columns, looks=looks, dots=dots, lanes=tuple(map(tuple, lanes)), high=high, face=face, lamp=lamp, vivid=vivid, odd=float(odd) if dots else 0.0)


def _proved(points: list["Point"], turns: int) -> bool:
    """「跟著發球隊亮的那一塊」看它換過夠多次邊、都對得上規則，才相信。影片短的時候，切一次鏡頭，背景也會剛好像那樣變。"""
    scored = [p.row for p in points if p.won == p.row >= 0]  # 兩隊都在自己發球的時候得過分，也算證據
    return turns >= 4 or turns >= 2 and (len(points) >= 10 or len(scored) >= 3 and len(set(scored)) == 2)


def _dark(work: list[int], lit: dict) -> list[list[int]]:
    """計分板看得到，但是連續很多張都沒有圓點的那幾段。"""
    runs, run = [], []
    for k in [*work, None]:
        if k is not None and k not in lit:
            run.append(k)
        else:
            runs, run = runs + [run] * (len(run) >= 12), []
    return runs


def _lamps(ds: list[Mark], rows: tuple[float, float], high: float) -> list[tuple[int, float, int]]:
    """靠在一起的一兩個圓點算一組：[(哪一列, 最左邊的 x, 幾個)]。"""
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
    return out


def _serving(found: dict[int, list[Mark]], rows: tuple[float, float], high: float, clear=None) -> tuple[dict[int, tuple[int, int]], tuple, bool]:
    """每一張上的圓點 → {第幾張: (哪一隊, 幾個點)}、兩隊的圓點在哪裡、是不是很確定。圓點不管排成直的、橫的，在名字的哪一邊：正好只有一隊亮著的那兩個位置就是。
    clear：分數也讀得到的那幾張。位置只從這些看：計分板被別的字蓋住的時候，字裡也會有像圓點的東西。"""
    every = {k: _lamps(ds, rows, high) for k, ds in found.items()}
    groups = {k: v for k, v in every.items() if clear is None or k in clear}
    spots = [[(None, 0)] + _group([x for v in groups.values() for q, x, _ in v if q == r], 12) for r in (0, 1)]
    n, best = max(len(groups), 1), (0.0, None, False)
    lit = lambda k, r, x: next((c for q, z, c in every[k] if q == r and x is not None and abs(z - x) <= 12), 0)
    for a, _ in spots[0]:
        for b, _ in spots[1]:
            many = np.array([(lit(k, 0, a), lit(k, 1, b)) for k in groups]).reshape(-1, 2)
            on = many > 0
            v = float((on[:, 0] != on[:, 1]).sum()) / n
            if any(on[:, r].sum() / n > 0.97 and not _second(many[:, r]) for r in (0, 1)):  # 從頭到尾都亮著的是商標或名字裡的點。（一小段影片裡只有一隊發球時也會這樣：分不出來，就當作沒看到）
                continue
            turns = bool((on[:, 0] & ~on[:, 1]).sum() >= 2 and (on[:, 1] & ~on[:, 0]).sum() >= 2)
            v += 0.02 * turns  # 一樣好的話，兩隊輪流亮過的才是
            if v > best[0] + 1e-9:
                best = v, (a, b), turns
    if best[1] is None or best[0] < 0.4:
        return {}, (None, None), False
    out = {}
    for k in every:
        c = [lit(k, r, best[1][r]) for r in (0, 1)]
        if (c[0] > 0) != (c[1] > 0):
            out[k] = (0, c[0]) if c[0] else (1, c[1])
    return out, best[1], best[2] and best[0] > 0.8


def _always(found: dict[int, list[Mark]], rows: tuple[float, float], high: float) -> tuple[dict, list]:
    """整段影片都是同一隊發球：圓點從頭亮到尾，和商標、隊名裡的點分不出來。整個計分板只有一個地方像，才當成是它。回傳同 _serving 的前兩個。"""
    groups = {k: _lamps(ds, rows, high) for k, ds in found.items()}
    on = []
    for r in (0, 1):
        for x, _ in _group([x for v in groups.values() for q, x, _ in v if q == r], 12):
            lit = {k: (r, c) for k, v in groups.items() if (c := next((c for q, z, c in v if q == r and abs(z - x) <= 12), 0))}
            if len(lit) > 0.8 * len(groups):
                on.append((lit, [[x] if q == r else [] for q in (0, 1)]))
    return on[0] if len(on) == 1 else ({}, [[], []])


def _alone(d: Mark, ms: list[Mark], high: float) -> bool:
    """圓點旁邊是空的。隊名裡的字（O、D 中間的洞，或糊掉的 o）也會像圓點，可是緊貼著別的字，或在別的字裡面。"""
    for m in ms:
        if m is d or min(m.y1, d.y1) <= max(m.y0, d.y0):
            continue
        if m.light != d.light:
            if m.x0 <= d.x0 and m.x1 >= d.x1 and m.y0 <= d.y0 and m.y1 >= d.y1:
                return False
        elif max(m.x0 - d.x1, d.x0 - m.x1) < 0.3 * high and max(abs(m.w - d.w), abs(m.h - d.h)) > 2:
            return False
    return True


def _second(many: np.ndarray) -> bool:
    """一直亮著的圓點，中途從一個變成兩個：換第二位發球員了，所以真的是發球的圓點。"""
    d = many[many > 0]
    return (d == 1).sum() >= 2 and (d == 2).sum() >= 2 and bool((np.diff(d) >= 0).all())


def _strip(c: np.ndarray, y: float, half: int, k: int) -> np.ndarray:
    """計分板的其中一列 (n, h, w, 3) → 縮小 k 倍，攤平成 (n, 特徵)：每個點的顏色，還有「這附近有沒有東西」（1 和 2 長得不一樣，可是都算有東西）。"""
    n, h, w = c.shape[:3]
    y0, H, W = int(round(y)) - half, 2 * half // k, w // k
    a, b = max(0, y0), min(h, y0 + 2 * half)
    out = np.zeros((n, H * W * 4), np.float32)
    for i in range(n):  # 一張一張縮：整場有一千多張，全部攤開很吃記憶體
        s = np.zeros((2 * half, w, 3), np.uint8)
        s[a - y0:b - y0] = c[i, a:b]
        g = s[:H * k, :W * k].reshape(H, k, W, k, 3).mean((1, 3), dtype=np.float32)
        m = cv2.blur(g, (5, 5))
        out[i, :H * W * 3] = g.ravel()
        out[i, H * W * 3:] = 255 * np.minimum(np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - m * m, 0).max(2)) / 20, 1).ravel()
    return out


def _halves(u: np.ndarray) -> tuple[np.ndarray, float]:
    """一排數字分成兩堆，兩堆各自最集中：(是不是大的那一堆, 兩堆離多遠：是各自散開程度的幾倍)。"""
    v = np.sort(u)
    n, s, q = len(v), np.cumsum(v), np.cumsum(v * v)
    i = np.arange(1, n)
    inside = (q[i - 1] - s[i - 1] ** 2 / i) + (q[-1] - q[i - 1] - (s[-1] - s[i - 1]) ** 2 / (n - i))
    k = int(np.argmin(inside)) + 1
    big = u >= (v[k - 1] + v[k]) / 2
    return big, float((v[k:].mean() - v[:k].mean()) / (np.sqrt(max(inside[k - 1], 0.0) / n) + 1e-3))


@dataclass
class Lamp:
    """發球記號。跟著發球隊亮起來的那一塊就是：圓點、三角形、數字、色塊都可以，不必先知道它長什麼樣子。"""

    rows: tuple[float, float]
    half: int
    k: int
    spot: list[np.ndarray]  # 兩列各看哪幾個點
    dark: list[np.ndarray]  # 沒亮的時候
    lit: list[list[np.ndarray]]  # 亮的時候：第 1、2 位發球員各長什麼樣子
    rough: list[np.ndarray]  # 平常會晃多少
    single: bool  # 只標哪一隊發球，沒有標第幾位
    doubt: bool = False  # 本來看得出第幾位，這是當作看不出來的讀法：另一種讀法不合規則的時候才用

    def read(self, c: np.ndarray) -> np.ndarray:
        """(n, h, w, 3) → (n, 2)：兩列各亮著第幾位發球員。0：沒亮。-1：看不清楚。"""
        return self.tell([_strip(c, y, self.half, self.k) for y in self.rows])

    def tell(self, x: list[np.ndarray]) -> np.ndarray:
        """同 read，可是兩列的小圖（_strip）已經做好了。"""
        out = np.zeros((len(x[0]), 2), int)
        for r in (0, 1):
            d = np.stack([(((x[r][:, self.spot[r]] - v) / self.rough[r]) ** 2).mean(1) for v in (self.dark[r], *self.lit[r])], 1)
            near = np.sort(d, 1)
            out[:, r] = np.where(near[:, 0] < 0.7 * near[:, 1], d.argmin(1), -1)
        return out

    @staticmethod
    def fine(rows: tuple[float, float]) -> tuple[int, int]:
        """一列看上下各幾個像素、縮小幾倍。"""
        return int(0.47 * (rows[1] - rows[0])), max(1, int(round((rows[1] - rows[0]) / 13)))

    @staticmethod
    def place(m: int, W: int, k: int) -> np.ndarray:
        """_strip 的每個特徵在哪個 x。"""
        return np.r_[np.arange(3 * m) // 3, np.arange(m)] % W * k + k / 2

    @classmethod
    def find(cls, t: np.ndarray, x: list, wide: int, got: list, rows: tuple[float, float], high: float, columns: list[float]):
        """一個一個拿出可能的發球記號（Lamp），最可能的在前面；是不是真的，要看它合不合規則。
        t：看得到計分板的每一張是第幾秒。x：那幾張的兩列（_strip，大小照 fine）。wide：原本多寬。got：每一張的分數（_pairs 的一個，沒讀到是 None）。

        一、這一列亮、那一列就暗，永遠相反的兩塊。二、雙打換邊計分，得分的一定是發球隊：分數剛變的那兩張，就知道是誰在發球。"""
        have, at, who = [k for k, q in enumerate(got) if q is not None], [], []
        for i, j in zip(have, have[1:]):
            step = got[j][4] - got[i][4], got[j][5] - got[i][5]
            if step in ((1, 0), (0, 1)) and abs(got[j][0] - got[i][0]) < 9 and t[j] - t[i] < 12:
                at, who = at + [i, j], who + 2 * [int(step == (0, 1))]
        at, who = np.array(at, int), np.array(who, int)
        half, k = cls.fine(rows)
        for lab in _opposite(x):
            if len(at):
                same = (lab[at] == who).mean()
                if max(same, 1 - same) < 0.85:
                    continue
                lab = lab if same > 0.5 else 1 - lab
            for lab in (lab,) if len(at) else (lab, 1 - lab):
                for _ in range(3):
                    fit = _follow(x, lab)
                    if fit is None:
                        break
                    g = np.stack([(x[r][:, use] - mid) @ w for r, (use, w, mid) in enumerate(fit)], 1)  # 兩列亮不亮：+1 亮，-1 沒亮
                    lab = np.where((g[:, 0] > 0.2) & (g[:, 1] < -0.2), 0, np.where((g[:, 1] > 0.2) & (g[:, 0] < -0.2), 1, -1))
                if fit is not None and (lab >= 0).mean() > 0.6 and min((lab == 0).sum(), (lab == 1).sum()) >= 2 and (not len(at) or (lab[at] == who).mean() > 0.85):
                    args = x, lab, [f[0] for f in fit], got, rows, half, k, wide // k, high, columns
                    lamp = cls._of(*args)
                    yield lamp
                    if not lamp.single:
                        yield cls._of(*args, split=False)

    @classmethod
    def _of(cls, x: list, lab: np.ndarray, seeds: list, got: list, rows, half: int, k: int, W: int, high: float, columns: list[float], split: bool = True) -> "Lamp":
        """知道每一張是誰發球了 → 兩列沒亮、亮的時候各長什麼樣子。亮的時候又分成兩種樣子的話，就是第一位、第二位發球員。"""
        at = np.where(lab >= 0)[0]
        m = x[0].shape[1] // 4  # 幾個點：前面每個點有三個顏色，後面每個點一個「有沒有東西」
        place = cls.place(m, W, k)
        clear = np.all([np.abs(place - q) > 1.4 * high for q in columns], axis=0)
        turns = np.where(np.diff(lab[at]) != 0)[0]  # 換邊：at[i] 是上一隊的最後一張，at[i + 1] 是下一隊的第一張
        score = lambda ks: next((got[k][4:6] for k in ks if got[k] is not None), None)
        fresh = [score(range(at[i + 1], len(got))) == (0, 0) != score(range(at[i], -1, -1)) for i in turns]  # 新的一局是第二位先發球
        spot, dark, lit, rough = [], [], [], []
        for r in (0, 1):
            on, off, use = at[lab[at] == r], at[lab[at] != r], seeds[r]
            base, sway = np.median(x[r][off], 0), x[r][off].var(0)
            now = x[r][on] - base
            around = clear & (place > place[use].min() - 2.4 * high) & (place < place[use].max() + 2.4 * high)
            more = np.where((now.var(0) > 3 * sway + 40) & around)[0]
            looks = [np.median(now, 0)]
            if split and len(more) >= 3 and len(on) >= 6:
                m = now[:, more] - now[:, more].mean(0)
                for i, v in enumerate(np.linalg.svd(m, full_matrices=False)[2][:4]):  # 旁邊可能還有別的東西在變（新的一局多一欄比分），一個一個試
                    big, far = _halves(m @ v)
                    swaps = (np.diff(big.astype(int)) != 0)[np.diff(on) <= 2]
                    if far < 8 or min(big.sum(), (~big).sum()) < max(2, 0.03 * len(on)) or swaps.mean() > 0.35:
                        continue
                    where = dict(zip(on.tolist(), big.tolist()))
                    first = [where[int(at[k + 1])] == (not f) for k, f in zip(turns, fresh) if lab[at[k + 1]] == r]  # 是 True：big 是第一位
                    last = [not where[int(at[k])] for k, f in zip(turns, fresh) if lab[at[k]] == r and not f]
                    vote = sum(2 * q - 1 for q in first + last)
                    if abs(vote) < 0.75 * len(first + last) or i and not (first and last):  # 換邊之後一定是第一位，換邊之前一定是第二位：和這個對不起來的，是別的東西在變
                        continue
                    looks = [np.median(now[big == q], 0) for q in (False, True)]
                    if vote > 0 or vote == 0 and np.abs(looks[0]).sum() > np.abs(looks[1]).sum():  # 沒有換過邊：亮得比較多的是第二位
                        looks.reverse()
                    break
            near = around & (np.max([np.abs(q) for q in looks], 0) > 12)
            near[use] = True
            spot.append(np.where(near)[0])
            dark.append(base[near])
            lit.append([(base + q)[near] for q in looks])
            rough.append(np.sqrt(sway[near] + 25.0))
        single = len(lit[0]) == len(lit[1]) == 1
        if not single and min(map(len, lit)) == 1:  # 有一隊只看到一種樣子：照規則，換邊之後的第一張是第一位，換邊之前的最後一張是第二位
            r = int(len(lit[1]) == 1)
            vote = sum((1 if f else -1) for i, f in zip(turns, fresh) if lab[at[i + 1]] == r) + sum(1 for i, f in zip(turns, fresh) if lab[at[i]] == r and not f)
            never = np.full(len(spot[r]), 1e6)
            lit[r] = [never, lit[r][0]] if vote > 0 else [lit[r][0], never]
        return cls(rows, half, k, spot, dark, lit, rough, single, not split)


def _opposite(x: list[np.ndarray], most: int = 8):
    """兩列各找一個點，一個亮、另一個就暗，從頭到尾都相反：發球記號就是這樣。→ 每一張比較像上面那一列亮（0）還是下面那一列亮（1）。最像的在前面。"""
    z, some = [], np.unique(np.linspace(0, len(x[0]) - 1, 600).astype(int))
    for q in x:
        sway = q[some].std(0)
        use = np.argsort(-sway)[:4000]
        use = use[sway[use] > 10]
        z.append((q[:, use] - q[some][:, use].mean(0)) / (sway[use] + 5))
    if not z[0].shape[1] or not z[1].shape[1]:
        return
    a, b = z[0][some], z[1][some]
    c = a.T @ b / len(some)
    for _ in range(most):
        i, j = np.unravel_index(int(c.argmin()), c.shape)
        if c[i, j] > -0.6:
            return
        up, _ = _halves(z[0][:, i] - z[1][:, j])
        yield np.where(up, 0, 1)
        c[np.abs(a.T @ a[:, i]) > 0.6 * len(some)] = 0  # 和這一對一樣的都不必再試
        c[:, np.abs(b.T @ b[:, j]) > 0.6 * len(some)] = 0


def _follow(x: list[np.ndarray], lab: np.ndarray):
    """已經猜了每一張是誰發球 → 每一列看哪幾個點、各占多少、亮和暗的中間值。沒有跟著變的點：None。"""
    out = []
    for r in (0, 1):
        on, off = x[r][lab == r], x[r][lab == 1 - r]
        if len(on) < 2 or len(off) < 2:
            return None
        a, b = on.mean(0), off.mean(0)
        v = (on.var(0) * len(on) + off.var(0) * len(off)) / (len(on) + len(off)) + 16.0
        z = np.abs(a - b) / np.sqrt(v) * (np.abs(a - b) > 12)
        use = np.where(z > max(1.5, 0.4 * min(float(z.max()), 20.0)))[0]
        if len(use) < 3:
            return None
        w = (a - b)[use] / v[use]
        out.append((use, 2 * w / (w * (a - b)[use]).sum(), (a + b)[use] / 2))
    return out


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
        core = crop[0], crop[2]
        if not box:  # 有的計分板每打完一局就多一欄：兩邊再多留一些，後面幾局的分數才不會切掉
            crop[0], crop[2] = max(0, crop[0] - MORE[0]), min(WIDE, crop[2] + MORE[1])
        crop = tuple(v - v % 2 for v in crop)
        at, seen = _crop(path, crop, tell=say(1, True))
        if len(at):  # 最後一張關鍵幀之後還有幾秒：最後一分的計分板可能就在那時候變
            more, tail = _crop(path, crop, False, float(at[-1]) + 0.05, fps=2.0)
            at, seen = np.concatenate([at, more]), np.concatenate([seen, tail])
        got = _look(at, seen, reader, slice(core[0] - crop[0], core[1] - crop[0]))
        if got is None:
            continue
        b = Board(crop, **got)
        b.face.box = core[0] / WIDE, crop[1] / (WIDE * H / W), core[1] / WIDE, crop[3] / (WIDE * H / W)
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
    hidden: bool = False  # 計分板看不出這一分：在前後兩次變動之間的某個時候打的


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


def _finished(a, b):
    """這個比分是不是一局打完了：先到 11 分，而且贏 2 分。"""
    return (np.maximum(a, b) >= 11) & (np.abs(a - b) >= 2)


def decode(looks: list[Look], dots: bool = True) -> list[Point]:
    """每一張讀到的東西 → 一分一分。用動態規劃找最符合規則的那一串。"""
    return _solve(looks, dots)[1]


def _clash(path: list[tuple[Look, np.ndarray]]) -> float:
    """讀到的發球記號，有多少張和照規則串出來的不一樣。"""
    told = [(q, z) for q, z in path if q.row is not None]
    return float(np.mean([q.row != z[0] or q.server not in (None, z[1]) for q, z in told])) if told else 1.0


def _odd(points: list[Point], path: list) -> float:
    """這樣讀，有多不合理：記號和規則對不起來的比例，加上不允許的跳動、隔不到幾秒又打完一分（整場比賽裡有一兩次不算什麼，所以看每二十分有幾次）。平均不到 9 秒就打完一分的，不可能。"""
    done = [p for p in points if np.isfinite(p.after) and not p.hidden]
    if len(points) > 5 and path[0][0].t - path[-1][0].t < 9 * len(points):
        return 1.0
    wrong = sum(p.row < 0 for p in done) + sum(b.after - a.before < 0.8 * NEXT for a, b in zip(done, done[1:]))
    return _clash(path) + 0.05 * wrong * min(1.0, 20 / max(len(done), 1))


def _solve(looks: list[Look], dots: bool) -> tuple[float, list[Point], list[tuple[Look, np.ndarray]]]:
    """→ (代價, 每一分, 每一張讀到的和串出來的狀態)。"""
    seen = [q for q in looks if q.seen and (q.points is not None or q.row is not None)]
    if len(seen) < 3:
        return float("inf"), [], []
    s = _states()
    win, lose, over = _steps(s)
    n = len(s)
    fresh = np.where((s[:, 2] == 0) & (s[:, 3] == 0) & (s[:, 1] == 2))[0]  # 新的一局：0 比 0，第二位發球員開始
    done = np.where(_finished(s[:, 2], s[:, 3]))[0]  # 一局打完了，計分板停在最後的比分

    def misfit(q: Look) -> np.ndarray:
        c = np.zeros(n)
        if q.points is not None:
            c += 3.0 * q.sure * ((s[:, 2] != q.points[0]).astype(float) + (s[:, 3] != q.points[1]))
        if q.row is not None:
            c += 3.0 * (s[:, 0] != q.row) + 2.0 * ((s[:, 0] == q.row) & (s[:, 1] != q.server) & (q.server is not None))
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

    def clear(cost):  # 計分板從最後的比分歸零：這中間沒有打球，不能多算一分
        c, src = cost.copy(), np.full(n, -1)
        j = int(done[np.argmin(cost[done])])
        f = fresh[cost[j] + GAME < cost[fresh]]
        c[f], src[f] = cost[j] + GAME, j
        return c, src

    cost, back, last = misfit(seen[0]), [], seen[0].t
    for q in seen[1:]:
        gap = q.t - last
        last = q.t
        c, zero = clear(cost)
        layers, best, pick = [], c + STAY, np.zeros(n, int)
        if gap < NEXT:  # 歸零之後，不可能幾秒內又打完一分
            c = cost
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
        back.append((zero, layers, pick, j))
        cost = best + misfit(q)
    at = int(np.argmin(cost))
    out: list[Point] = []
    path = [(seen[-1], s[at])]
    closed = False  # 剛剛倒著走過「歸零」：再往前一分就是那一局的最後一分
    for k in range(len(back) - 1, -1, -1):
        zero, layers, pick, j = back[k]
        m = int(pick[at])
        a, b = seen[k], seen[k + 1]
        if m < 0:
            out.append(Point(a.t, b.t, -1, 0, (0, 0), -1, sure="低", why="計分板跳到規則不允許的樣子"))
            at = j
            path.append((a, s[at]))
            continue
        for i in range(m, 0, -1):
            src, how = layers[i - 1]
            p, h = int(src[at]), int(how[at])
            r = int(s[p, 0])
            crowded = m > max(1, (b.t - a.t) / NEXT)
            # 兩邊都直接讀到，而且和串出來的一樣，才算有把握
            read_ok = all(_agrees(q, s[z]) for q, z in ((a, p if i == 1 else None), (b, at if i == m else None)) if z is not None)
            out.append(Point(a.t, b.t, r, int(s[p, 1]), (int(s[p, 2]), int(s[p, 3])), r if h in (0, 2) else 1 - r, h == 2 or closed,
                             "高" if m == 1 and read_ok and dots else "中" if not crowded and dots else "低",
                             "" if m == 1 and read_ok and dots else "看不到發球的圓點，只用分數推" if not dots else f"計分板有 {b.t - a.t:.0f} 秒沒更新或看不到，這段時間裡有 {m} 分" if m > 1 else "計分板有一格讀不清楚，用規則推的"))
            at, closed = p, False
        if zero[at] >= 0 and (m == 0 or b.t - a.t >= NEXT):
            at, closed = int(zero[at]), True
        path.append((a, s[at]))
    out.reverse()
    ends = [p.new_game for p in out]  # 前面記的是「這一分結束了一局」，改成「下一分是新的一局」
    for k, p in enumerate(out):
        p.new_game = k == 0 and p.points == (0, 0) or k > 0 and ends[k - 1]
    tail = s[int(np.argmin(cost))]
    price = float(cost.min())
    if any(q.row is not None and q.server is None for q in seen):  # 只標哪一隊發球：第一位發球員輸掉的那一分，計分板完全沒有變
        for p in out:
            if p.row >= 0 and p.server == 1 and p.won != p.row:
                p.hidden, p.sure, p.why = True, "中", "計分板沒有標第幾位發球員，這一分是照規則推出來的（換第二位發球），時間用擊球聲找"
    if _finished(tail[2], tail[3]):  # 這一局打完了，後面沒有打到一半的
        return price, out, path
    out.append(Point(seen[-1].t, float("inf"), int(tail[0]), int(tail[1]), (int(tail[2]), int(tail[3])), -1, bool(ends[-1] if ends else tail[2] == tail[3] == 0), "高" if _agrees(seen[-1], tail) and dots else "中", "影片到這裡為止，計分板還沒變"))
    return price, out, path


def _peek(c: np.ndarray, b: Board, read: Reader, left: float = 0.0) -> tuple[list[int], tuple[int, int] | None]:
    """只看圓點和分數那幾格（快很多）：(兩隊各亮幾個點, 這一局的分數)。left：只看這一欄和它右邊的。"""
    h, dots = b.high, [max(0, int(n)) for n in b.lamp.read(c[None])[0]] if b.lamp else []
    for y, lanes in zip(b.rows, () if b.lamp else b.lanes):
        n, y0 = 0, max(0, int(y - h))
        for x in lanes:
            x0 = max(0, int(x - h))
            g = _lamps(dots_in(marks_in(c[y0:int(y + h) + 1, x0:int(x + 2.2 * h)])), (y - y0, 1e9), h)
            n = max([n] + [k for _, cx, k in g if abs(cx + x0 - x) <= 12])
        dots.append(n)
    y0 = max(0, int(b.rows[0] - 1.1 * h))
    for x in sorted((x for x in b.columns if x >= left - 9), reverse=True):
        x0 = max(0, int(x - 1.6 * h))
        if q := _best(_pairs(_numbers(marks_in(c[y0:int(b.rows[1] + 1.1 * h), x0:int(x + 1.6 * h)], b.vivid), read)), x - x0):
            return dots, q[4:6]
    return dots, None


def _next(p: Point) -> tuple[int, int, tuple]:
    """這一分打完之後，計分板該有的樣子：(哪一隊發球, 第幾位, 可能的比分)。"""
    if p.won == p.row:
        q = (p.points[0] + (p.row == 0), p.points[1] + (p.row == 1))
        return p.row, p.server, (q, (0, 0)) if _finished(*q) else (q,)  # 贏了一局：有的計分板會直接歸零
    return (p.row, 2, (p.points,)) if p.server == 1 else (1 - p.row, 1, (p.points,))


def sharpen(path: str, board: Board, points: list[Point], fps: float = 10.0) -> None:
    """關鍵幀隔好幾秒才一張：回去看兩張之間的畫面，把計分板「哪一刻變的」找到 0.1 秒。直接改 points。

    要讀圓點和分數，不能只比畫面有沒有變：計分板有一點透明，切鏡頭的時候後面的畫面也會跟著變。
    """
    read, face = Reader(), board.face
    wide = [int(round(v * WIDE)) - board.box[0] for v in face.box[::2]] if face else []

    def lean(c, p: Point, left: float) -> int:  # 這一張比較像打之前（負的）還是打之後（正的）。看不出來、計分板不在畫面上：0
        if face and not face.on(_small(c[None, :, slice(*wide)], face.look.shape[::-1]))[0]:
            return 0
        dots, got = _peek(c, board, read, left)
        row, server, after = _next(p)
        v = 0
        for r in (0, 1):
            old, new = (int(q == r) if board.single else n * (q == r) for q, n in ((p.row, p.server), (row, server)))
            v += 0 if old == new else (dots[r] == new) - (dots[r] == old)
        if got and p.points not in after:
            v += 2 * ((got in after) - (got == p.points))
        return v

    def split(v: dict[int, int]) -> tuple[int | None, int | None]:  # 前面都像舊的、後面都像新的：(舊的最後一張, 新的第一張)
        ks = sorted(v)
        wrong = [sum(max(0, v[k]) for k in ks[:i]) + sum(max(0, -v[k]) for k in ks[i:]) for i in range(len(ks) + 1)]
        i = int(np.argmin(wrong))
        return next((k for k in reversed(ks[:i]) if v[k] < 0), None), next((k for k in ks[i:] if v[k] > 0), None)

    def one(p: Point):
        if p.row < 0 or p.hidden or not np.isfinite(p.after) or p.after - p.before > 40:
            return
        t, c = _crop(path, board.box, False, p.before, p.after + 0.15, fps)
        if len(t) < 3:
            return
        left = next((q.column for q in reversed(board.looks) if q.t <= p.before + 0.01 and q.points), 0.0)
        v = {k: lean(c[k], p, left) for k in {*range(0, len(t), 5), len(t) - 1}}  # 先隔半秒看一張
        a, b = split(v)
        for k in range((a if a is not None else -1) + 1, b if b is not None else len(t)):  # 再把變的那半秒一張一張看
            if k not in v:
                v[k] = lean(c[k], p, left)
        a, b = split(v)
        p.before, p.after = float(t[a]) if a is not None else p.before, float(t[b]) if b is not None else p.after

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, points))


def _agrees(q: Look, z: np.ndarray) -> bool:
    if q.row is None and _finished(z[2], z[3]):  # 一局打完，圓點可以先熄掉
        return q.points == (int(z[2]), int(z[3]))
    return q.row == int(z[0]) and q.server in (None, int(z[1])) and q.points == (int(z[2]), int(z[3]))
