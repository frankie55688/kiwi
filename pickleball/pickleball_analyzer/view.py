"""主鏡頭：從整支影片裡找出「拍球場的那個鏡頭」，並把每一幀對齊到同一個參考畫面。

轉播影片會切到特寫、重播、觀眾席；手機影片會被風吹得晃動，或被人碰到。作法：
  1. 取樣整支影片，把長得像的畫面分成一群一群，選出看得到球場的那一群。
  2. 對齊之後取中位數 → 沒有人的乾淨畫面 → 自動校正球場。
  3. 逐幀追蹤背景上的特徵點，算出這一幀和參考畫面之間的單應變換；對不上的就是別的鏡頭，跳過。
     （相機只要是原地轉動或變焦，這個變換對空中的球也完全成立。）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibrate import Calibration, detect, line_image, refine
from .camera import Camera
from .court import COURT_CORNERS, Court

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
    samples: list = field(default_factory=list, repr=False)  # 幾張對齊後的畫面（有人）
    pts: np.ndarray = field(default=None, repr=False)
    _ref: np.ndarray = field(default=None, repr=False)
    _tiny: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.scale = min(1.0, _WORK / self.clean.shape[1])
        self._ref = self._small(self.clean)
        self._tiny = _tiny(self.clean)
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

    def similar(self, frame: np.ndarray) -> float:
        return float((self._tiny * _tiny(frame)).sum())

    def align(self, frame: np.ndarray, guess: np.ndarray | None = None) -> np.ndarray | None:
        sim = self.similar(frame)
        if self.static:
            return np.eye(3) if sim > 0.6 else None
        if len(self.pts) < 12:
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


def find_view(samples: list[np.ndarray], court: Court | None = None, focal: float | None = None) -> tuple[View, Calibration]:
    """samples：平均取樣自整支影片的畫面。court：手動指定的角點（會再用球場線微調）。"""
    tiny = np.stack([_tiny(f) for f in samples])
    best, problem = None, None
    for idx in _clusters(tiny)[:5]:
        if len(idx) < max(2, 0.05 * len(samples)):
            continue
        group = [samples[i] for i in idx[:40]]
        # 先用沒對齊的中位數當參考，看看相機有沒有動
        v = View(group[0], static=False)
        Hs = [v.align(f) for f in group]
        ok = [k for k, H in enumerate(Hs) if H is not None]
        moving = bool(ok) and np.quantile([v.drift(group[k]) for k in ok], 0.75) > 0.6
        if moving:
            size = group[0].shape[1::-1]
            group = [cv2.warpPerspective(group[k], Hs[k], size, borderMode=cv2.BORDER_REPLICATE) for k in ok]
        clean = _median(group)
        try:
            cal = calibrate(clean, court, focal)
        except RuntimeError as e:
            problem = e
            continue
        share = len(idx) / len(samples)
        score = share * (0.3 + cal.support)
        if best is None or score > best[0]:
            best = (score, View(clean, static=not moving, share=share, samples=group[:32]), cal)
    if best is None:
        raise RuntimeError(str(problem or "找不到拍到整個球場的鏡頭"))
    return best[1], best[2]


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
