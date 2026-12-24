"""機位：從整支影片裡找出所有「拍得到整個球場」的鏡頭，並把每一幀對齊到所屬機位的參考畫面。

轉播影片會在好幾台攝影機之間切換，也會切到特寫、重播、觀眾席；手機影片會被風吹得晃動，或被人碰到。作法：
  1. 取樣整支影片，把長得像的畫面分成一群一群。
  2. 每一群對齊之後取中位數 → 沒有人的乾淨畫面 → 自動校正球場；校正得出來的就是一個機位。
  3. 不同機位之間「同一個位置、長得一樣」的東西就是計分板圖層；計分板不見了就是重播或過場，不分析。
  4. 逐幀判斷屬於哪個機位；相機會動的話，再追蹤背景上的特徵點，算出和參考畫面之間的單應變換。
     （相機只要是原地轉動或變焦，這個變換對空中的球也完全成立。）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibrate import Calibration, line_image, refine
from .camera import Camera
from .court import COURT_CORNERS, NET_Y, Court
from .finder import NoCourt, detect
from .video import thumb

_WORK = 960  # 對齊時使用的影像寬度


def _tiny(f: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


@dataclass
class View:
    """參考畫面。align() 回傳這一幀 → 參考畫面的 3×3 變換；None = 不是這個鏡頭。"""

    clean: np.ndarray  # 沒有人的乾淨畫面
    static: bool = True  # 相機完全不動：不必逐幀對齊
    share: float = 1.0  # 取樣畫面中屬於這個鏡頭的比例
    cal: Calibration = field(default=None, repr=False)
    samples: list = field(default_factory=list, repr=False)  # 幾張對齊後的畫面（有人）
    pts: np.ndarray = field(default=None, repr=False)
    _ref: np.ndarray = field(default=None, repr=False)
    _tiny: np.ndarray = field(default=None, repr=False)
    gfx: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.scale = min(1.0, _WORK / self.clean.shape[1])
        self._ref = self._small(self.clean)
        self._tiny, self.gfx = _tiny(thumb(self.clean)), _gfx(thumb(self.clean))
        if self.pts is None:
            p = cv2.goodFeaturesToTrack(self._ref, 260, 0.01, 14, blockSize=5)
            self.pts = np.zeros((0, 1, 2), np.float32) if p is None else p

    def __getstate__(self):  # 傳給工作行程時不帶取樣畫面
        return {**self.__dict__, "samples": []}

    def warp(self, frame: np.ndarray, H: np.ndarray) -> np.ndarray:
        """把畫面轉到參考畫面的座標。"""
        if np.array_equal(H, np.eye(3)):
            return frame
        return cv2.warpPerspective(frame, H, self.clean.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _small(self, f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA) if self.scale < 1 else g

    def shift(self, H: np.ndarray) -> float:
        """這個變換讓畫面四角最多移動幾個（縮小後的）像素。"""
        h, w = self.clean.shape[:2]
        c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]])
        q = c @ H.T
        return float(np.abs(q[:, :2] / q[:, 2:] - c[:, :2]).max() * self.scale)

    def drift(self, frame: np.ndarray) -> float:
        """背景特徵點的位移（像素）；相機不動時幾乎是 0。取第 30 百分位：有些特徵點在會動的人身上。"""
        if len(self.pts) < 12:
            return 0.0
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self._ref, self._small(frame), self.pts, None, winSize=(19, 19), maxLevel=3)
        d = np.linalg.norm(q - self.pts, axis=2)[ok[:, 0] > 0]
        return float(np.quantile(d, 0.3)) if len(d) else 99.0

    def similar(self, tiny: np.ndarray) -> float:
        return float((self._tiny * tiny).sum())

    def align(self, frame: np.ndarray, guess: np.ndarray | None = None, sim: float | None = None) -> np.ndarray | None:
        if self.static or len(self.pts) < 12:
            sim = self.similar(_tiny(thumb(frame))) if sim is None else sim
            return np.eye(3) if sim > 0.6 else None
        cur = self._small(frame)
        S = np.diag([self.scale, self.scale, 1.0])
        G = np.eye(3) if guess is None else S @ guess @ np.linalg.inv(S)
        H = self._track(cur, G)
        if H is None and guess is not None:
            H = self._track(cur, np.eye(3))
        if H is None:  # 位移太大，追蹤不到：先用相位相關找大概的平移
            (dx, dy), r = cv2.phaseCorrelate(self._ref.astype(np.float32), cur.astype(np.float32),
                                             cv2.createHanningWindow(self._ref.shape[::-1], cv2.CV_32F))
            if r > 0.05 and np.hypot(dx, dy) > 2:
                H = self._track(cur, np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.0]]))
        if H is None:
            return None
        H = np.linalg.inv(S) @ H @ S
        return np.eye(3) if self.shift(H) < 0.45 else H  # 比雜訊還小，當成沒有移動

    def _track(self, cur, G) -> np.ndarray | None:
        """G：目前影像 → 參考畫面的初始猜測。"""
        init = cv2.perspectiveTransform(self.pts, np.linalg.inv(G)).astype(np.float32)
        q, ok, err = cv2.calcOpticalFlowPyrLK(self._ref, cur, self.pts, init.copy(), winSize=(19, 19), maxLevel=3,
                                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        h, w = cur.shape
        ins = (q[:, 0, 0] > 2) & (q[:, 0, 0] < w - 3) & (q[:, 0, 1] > 2) & (q[:, 0, 1] < h - 3)
        ok = (ok[:, 0] > 0) & ins & (err[:, 0] < 22)
        if ok.sum() < max(10, 0.2 * len(self.pts)):
            return None
        a, b = q[ok], self.pts[ok]
        # 先用相似變換（穩定），內點夠多再放寬成單應變換
        A, m = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=500)
        if A is None or m.sum() < max(10, 0.3 * ok.sum()):
            return None
        H = np.vstack([A, [0, 0, 1]])
        z = np.hypot(A[0, 0], A[1, 0])
        if not 0.4 < z < 2.5:
            return None
        if m.sum() > 40:
            H2, m2 = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
            if H2 is not None and m2.sum() > max(40, 0.9 * m.sum()):
                H = H2 / H2[2, 2]
        return H


def _clusters(tiny: np.ndarray, thr: float = 0.72) -> list[np.ndarray]:
    """依相似度分群（每次取鄰居最多的畫面當中心）。"""
    sim = tiny.reshape(len(tiny), -1) @ tiny.reshape(len(tiny), -1).T
    left, out = np.ones(len(tiny), bool), []
    while left.any() and len(out) < 8:
        n = ((sim > thr) & left).sum(1) * left
        k = int(np.argmax(n))
        idx = np.where((sim[k] > thr) & left)[0]
        idx = idx[np.argsort(-sim[k, idx])]
        out.append(np.r_[k, idx[idx != k]])
        left[idx] = False
        left[k] = False
    return out


def _median(frames: list[np.ndarray]) -> np.ndarray:
    a = np.stack(frames)
    h = a.shape[1]
    return np.concatenate([np.median(a[:, y:y + 90], axis=0).astype(np.uint8) for y in range(0, h, 90)])


@dataclass
class Badge:
    """一直顯示在畫面上的圖層（計分板）。重播、過場時它會消失。"""

    box: tuple[int, int, int, int]  # (x0, y0, x1, y1)，在 _GFX 寬的縮圖上
    patch: np.ndarray = field(repr=False)

    def shown(self, small: np.ndarray) -> bool:
        x0, y0, x1, y1 = self.box
        a, b = small[y0:y1, x0:x1].astype(np.float32), self.patch.astype(np.float32)
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum()) > 0.55 * float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-3

    def veiled(self, small: np.ndarray, clean: np.ndarray) -> bool:
        """圖層旁邊的背景還在，只是變暗了：播放器的標題、按鈕蓋在上面（錄手機螢幕時常見），不是重播。clean：這個機位的乾淨畫面。"""
        x0, y0, x1, y1 = self.box
        a, b = (np.delete(f[y0:y1], np.s_[max(0, x0 - 4):x1 + 4], axis=1).astype(np.float32) for f in (small, clean))
        lit = b > 25
        if lit.sum() < 400:
            return False
        a, b = a[lit], b[lit]
        k = float(np.median(a / b))
        return k < 0.85 and float(np.median(np.abs(a - k * b))) < 0.12 * k * float(np.median(b)) + 2.0


_GFX = 480  # 找圖層時使用的影像寬度


def _gfx(f: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(f, (_GFX, round(_GFX * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def _find_badge(small: np.ndarray, tiny: np.ndarray, groups: list[np.ndarray]) -> Badge | None:
    """不同鏡頭的中位數畫面裡，位置和樣子都相同的區塊。small：取樣畫面的縮圖 (N, h, w)。"""
    groups = [g for g in groups if len(g) >= 3]
    med = [np.median(small[g], axis=0).astype(np.float32) for g in groups]
    grad = [np.stack([cv2.Sobel(m, cv2.CV_32F, 1, 0), cv2.Sobel(m, cv2.CV_32F, 0, 1)], -1) for m in med]
    best = None
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            if float((tiny[groups[a][0]] * tiny[groups[b][0]]).sum()) > 0.55:  # 同一個鏡頭，整張都會一樣
                continue
            size = np.linalg.norm(grad[a], axis=2)  # 花樣（邊緣）也要相同，才不是碰巧顏色一樣
            same = (np.abs(med[a] - med[b]) < 9) & (size > 50) & (np.linalg.norm(grad[a] - grad[b], axis=2) < 0.35 * size)
            m = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 13), np.uint8))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            _, _, st, _ = cv2.connectedComponentsWithStats(m)
            for x, y, w, h, area in st[1:]:
                if area < 0.003 * m.size or area < 0.45 * w * h or w * h > 0.25 * m.size:
                    continue
                score = float(area) * min(len(groups[a]), len(groups[b]))
                if best is None or score > best[0]:
                    best = (score, Badge((int(x), int(y), int(x + w), int(y + h)), med[a][y:y + h, x:x + w].copy()))
    if best is None:
        return None
    on = np.mean([best[1].shown(f) for g in groups[:4] for f in small[g]])
    return best[1] if on > 0.5 else None  # 偶爾才出現的圖層不能當作「現場」的依據


@dataclass
class Scene:
    """整支影片裡能用的機位。views[0] 是主鏡頭，由它決定哪一邊是近端。"""

    views: list[View]
    others: np.ndarray = field(repr=False, default=None)  # (M, 54, 96)：特寫、片頭等其他畫面
    badge: Badge | None = None

    def locate(self, frame: np.ndarray, last: tuple[int, np.ndarray] | None = None, small: np.ndarray | None = None) -> tuple[int, np.ndarray | None]:
        """這一幀屬於第幾個機位，以及對齊到參考畫面的變換；(-1, None) = 不是現場的球場畫面。last：上一幀的結果；small：這一幀的縮圖。"""
        small = thumb(frame) if small is None else small
        t = _tiny(small)
        sim = np.array([v.similar(t) for v in self.views])
        if self.badge is not None and not self.badge.shown(g := _gfx(small)) and not (
                sim.max() > 0.5 and self.badge.veiled(g, self.views[int(np.argmax(sim))].gfx)):
            return -1, None
        if self.others is not None and len(self.others) and float((self.others * t).sum((1, 2)).max()) > max(0.6, sim.max()):
            return -1, None
        order = list(np.argsort(-sim))
        if last is not None and last[0] >= 0 and not self.views[last[0]].static:  # 會動的鏡頭可能離參考畫面很遠，先試上一幀的
            order.sort(key=lambda k: k != last[0])
        for k in order:
            guess = last[1] if last is not None and last[0] == k else None
            H = self.views[k].align(frame, guess, sim[k])
            if H is not None:
                return int(k), H
        return -1, None


def _plate(group: list[np.ndarray], share: float) -> View:
    """一群長得一樣的畫面 → 機位（還沒有校正）。"""
    # 先用沒對齊的中位數當參考，看看相機有沒有動
    v = View(group[0], static=False)
    Hs = [v.align(f) for f in group]
    ok = [k for k, H in enumerate(Hs) if H is not None]
    moving = bool(ok) and np.quantile([v.drift(group[k]) for k in ok], 0.75) > 0.6
    if moving:
        size = group[0].shape[1::-1]
        group = [cv2.warpPerspective(group[k], Hs[k], size, borderMode=cv2.BORDER_REPLICATE) for k in ok]
    clean = _median(group)
    return View(clean, static=not moving, share=share, samples=group[:32])


def find_views(samples: list[np.ndarray], court: Court | None = None, focal: float | None = None,
               fixed: tuple[np.ndarray, Calibration] | None = None) -> Scene:
    """samples：平均取樣自整支影片的畫面。找不到球場會丟出 NoCourt（附上找的那張乾淨畫面）。

    court：手動指定的角點（會再用球場線微調），屬於線對得上的那個機位；其他機位照樣自動找。
    fixed：(乾淨畫面, 校正)：使用者已經在這張畫面上指好球場，直接採用。
    """
    n = len(samples)
    small = [thumb(f) for f in samples]
    tiny = np.stack([_tiny(f) for f in small])
    groups = _clusters(tiny)
    small = np.stack([_gfx(f) for f in small])
    badge = _find_badge(small, tiny, groups)
    live = np.array([badge is None or badge.shown(f) for f in small])
    plates, others = [], []
    for idx in groups:
        good = idx[live[idx]]
        if len(good) >= max(2, 0.04 * n):
            plates.append((_plate([samples[i] for i in good[:40]], len(good) / n), tiny[idx[0]]))
        elif len(good) >= max(2, 0.3 * len(idx)):  # 太少的是重播、過場：和現場同一個機位，不能當成「其他畫面」
            others.append(tiny[idx[0]])
    mine = None  # 使用者指定球場的那個機位
    if plates and fixed is not None:
        look = _tiny(thumb(fixed[0]))
        mine = max((v for v, _ in plates), key=lambda v: v.similar(look))
        mine.cal = fixed[1]
    elif plates and court is not None:
        tries = [(calibrate(v.clean, court, focal), v) for v, _ in plates]
        cal, mine = max(tries, key=lambda q: (q[0].reliable, q[1].share))
        mine.cal = cal
    views, problem = [], None
    for v, look in plates:
        try:
            if len(views) >= 4:
                raise NoCourt()
            if v is not mine:
                v.cal = detect(v.clean)
        except NoCourt as e:
            e.clean, problem = v.clean, problem or e
            others.append(look)
            continue
        views.append(v)
    if not views:
        raise problem or RuntimeError("找不到拍到整個球場的鏡頭")
    sure = [v for v in views if v is mine or v.cal.reliable]
    if sure:  # 有可靠的機位，就不要用沒把握的；都沒把握時只留最常出現的那個
        others += [_tiny(thumb(v.clean)) for v in views if not (v is mine or v.cal.reliable)]
    views = sure or views[:1]
    # 主鏡頭：使用者指的那個；不然優先用底線後方的機位，再看佔的時間
    views.sort(key=lambda v: (v is not mine, -(v.share * (0.3 + v.cal.support) * (2.0 if abs(v.cal.camera.center[1] - NET_Y) > 26 else 1.0))))
    return Scene(views, np.array(others) if others else None, badge)


def calibrate(clean: np.ndarray, court: Court | None = None, focal: float | None = None) -> Calibration:
    """乾淨畫面 → 球場校正。court：手動指定的角點，用球場線微調；None = 全自動。"""
    if court is None:
        return detect(clean)
    size = (clean.shape[1], clean.shape[0])
    camera = Camera(court, size, focal=focal)
    if focal is None:
        cal = refine(line_image(clean), camera)
        moved = np.abs(cal.court.to_image(COURT_CORNERS) - court.to_image(COURT_CORNERS)).max()
        if cal.reliable and moved < 0.03 * size[0]:  # 線夠清楚、又沒有跑掉，就相信微調的結果
            return cal
    return Calibration(court, camera, float("nan"), 0.0)
