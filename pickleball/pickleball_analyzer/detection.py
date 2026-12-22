"""球員與球的偵測。

預設使用「靜態背景模型」（固定機位）：取整段影片多幀的中位數當背景，
前景 = 與背景差異大的像素。球 = 前景 ∩ 球色 (HSV) 的小圓形斑點；
球員 = 前景中的大斑點。若安裝了 ultralytics，可改用 YOLO 偵測球員。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .court import Court


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def foot(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, self.y2)

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_list(self):
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)]


def sample_frames(video_path: str, n_samples: int = 48) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, max(n - 1, 0), min(n_samples, max(n, 1))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"無法讀取影片 {video_path}")
    return frames


class SurfaceModel:
    """球場表面顏色模型。

    匹克球員大部分時間站在廚房線附近不動，多幀中位數背景會把人「學」進去，
    因此球員偵測改用：像素顏色不像場地表面 → 前景；
    但在 90% 以上取樣幀都不像表面的像素（球場線、logo、網子）屬於靜態結構，排除。
    """

    def __init__(self, samples: list[np.ndarray], court: Court, k: int = 4, thresh: float = 22.0,
                 margin_ft: float = 8.0):
        h, w = samples[0].shape[:2]
        self.roi = np.zeros((h, w), np.uint8)
        cv2.fillPoly(self.roi, [court.polygon_image(margin_ft).astype(np.int32)], 255)
        med = np.median(np.stack(samples), axis=0).astype(np.uint8)
        lab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        pix = lab[self.roi.reshape(-1) > 0]
        pix = pix[np.random.default_rng(0).choice(len(pix), min(len(pix), 40000), replace=False)]
        _, labels, centers = cv2.kmeans(pix, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                                        3, cv2.KMEANS_PP_CENTERS)
        share = np.bincount(labels.ravel(), minlength=k) / len(labels)
        self.centers = centers[share > 0.08]
        self.thresh = thresh
        frac = np.mean([self.nonsurface(f, use_static=False) > 0 for f in samples], axis=0)
        self.static = ((frac > 0.9) * 255).astype(np.uint8)
        self.static = cv2.dilate(self.static, np.ones((3, 3), np.uint8))

    def nonsurface(self, frame: np.ndarray, use_static: bool = True) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        d = np.min(np.stack([np.linalg.norm(lab - c, axis=2) for c in self.centers]), axis=0)
        m = ((d > self.thresh) * 255).astype(np.uint8)
        m = cv2.bitwise_and(m, self.roi)
        if use_static:
            m[self.static > 0] = 0
        return m


def median_background(video_path: str, n_samples: int = 48) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, max(n - 1, 0), min(n_samples, max(n, 1))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"無法讀取影片 {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def foreground_mask(frame: np.ndarray, background: np.ndarray, thresh: int = 28) -> np.ndarray:
    diff = cv2.absdiff(frame, background).max(axis=2)
    return (diff > thresh).astype(np.uint8) * 255


@dataclass
class BallDetector:
    hsv_low: tuple = (20, 70, 110)  # 黃色～萊姆綠的球
    hsv_high: tuple = (50, 255, 255)
    min_area: float = 3
    max_area: float = 600

    def mask(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, self.hsv_low, self.hsv_high)

    def detect(self, frame: np.ndarray, fg: np.ndarray | None) -> tuple[list, np.ndarray]:
        m = self.mask(frame)
        if fg is not None:
            m = cv2.bitwise_and(m, cv2.dilate(fg, np.ones((3, 3), np.uint8)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, _, stats, cents = cv2.connectedComponentsWithStats(m)
        out = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if not (self.min_area <= area <= self.max_area):
                continue
            if max(w, h) > 4 * max(1, min(w, h)):  # 太細長的不是球
                continue
            out.append((float(cents[i, 0]), float(cents[i, 1]), float(area)))
        return out, m


def edge_energy(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


class MotionPlayerDetector:
    """前景斑點 → 球員框（只保留腳點落在球場附近的）。

    背景是多幀中位數；若球員長時間站在同一點，背景會「記住」他，球員離開後
    原地會出現幽靈 (ghost) 前景。判別方式：真球員讓畫面「多出」邊緣，
    幽靈則是畫面比背景「少了」邊緣。
    """

    def __init__(self, court: Court, min_area: float = 350, court_margin_ft: float = 10.0,
                 background: np.ndarray | None = None, surface: SurfaceModel | None = None):
        self.court = court
        self.min_area = min_area
        self.margin = court_margin_ft
        self.surface = surface
        self.bg_edges = edge_energy(background) if background is not None and surface is None else None

    def detect(self, frame: np.ndarray, fg: np.ndarray, ball_mask: np.ndarray | None = None) -> list[Detection]:
        if self.surface is not None:
            m = self.surface.nonsurface(frame)
            # 被靜態結構（球場線、網子）切斷的身體用前景補回
            m = cv2.bitwise_or(m, cv2.bitwise_and(fg, cv2.bitwise_not(self.surface.static)))
        else:
            m = fg.copy()
        if ball_mask is not None:
            m[ball_mask > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        n_raw = 0 if self.bg_edges is None else n
        stats = _merge_stacked(stats, n)
        n = len(stats)
        fr_edges = edge_energy(frame) if self.bg_edges is not None else None
        dets = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area or h < 1.2 * w * 0.6:
                continue
            if fr_edges is not None and i < n_raw:
                sel = labels[y:y + h, x:x + w] == i
                e_now = float(fr_edges[y:y + h, x:x + w][sel].mean())
                e_bg = float(self.bg_edges[y:y + h, x:x + w][sel].mean())
                if e_now < 0.8 * e_bg:  # 幽靈
                    continue
            d = Detection(x, y, x + w, y + h)
            cx, cy = self.court.to_court([d.foot])[0]
            if -self.margin <= cx <= 20 + self.margin and -self.margin <= cy <= 44 + self.margin:
                dets.append(d)
        return dets


def _merge_stacked(stats: np.ndarray, n: int) -> np.ndarray:
    """把上下相疊的斑點合併（例如被網子切成兩半的遠端球員）。第 0 列保留為背景。"""
    boxes = [list(map(int, stats[i])) for i in range(1, n) if stats[i][4] >= 30]
    changed = True
    while changed:
        changed = False
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                xa, ya, wa, ha, aa = boxes[a]
                xb, yb, wb, hb, ab = boxes[b]
                overlap = min(xa + wa, xb + wb) - max(xa, xb)
                gap = max(ya, yb) - min(ya + ha, yb + hb)
                if overlap > 0.5 * min(wa, wb) and gap < 0.35 * max(ha, hb):
                    x0, y0 = min(xa, xb), min(ya, yb)
                    x1, y1 = max(xa + wa, xb + wb), max(ya + ha, yb + hb)
                    boxes[a] = [x0, y0, x1 - x0, y1 - y0, aa + ab]
                    del boxes[b]
                    changed = True
                    break
            if changed:
                break
    return np.array([[0, 0, 0, 0, 0]] + boxes, dtype=np.int64)


class YoloPlayerDetector:
    """使用 ultralytics YOLO（person 類別）。需 `pip install ultralytics`。"""

    def __init__(self, court: Court, weights: str = "yolo11m.pt", conf: float = 0.25,
                 court_margin_ft: float = 10.0):
        from ultralytics import YOLO  # 延遲匯入：沒裝也能使用其他功能

        self.model = YOLO(weights)
        self.court, self.conf, self.margin = court, conf, court_margin_ft

    def detect(self, frame: np.ndarray, fg=None, ball_mask=None) -> list[Detection]:
        res = self.model.predict(frame, classes=[0], conf=self.conf, imgsz=960, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            d = Detection(float(x1), float(y1), float(x2), float(y2), float(s))
            cx, cy = self.court.to_court([d.foot])[0]
            if -self.margin <= cx <= 20 + self.margin and -self.margin <= cy <= 44 + self.margin:
                dets.append(d)
        # 只保留分數最高的 6 個（4 位球員 + 容錯），避免觀眾、裁判
        return sorted(dets, key=lambda d: -d.score)[:6]


def make_player_detector(kind: str, court: Court, background: np.ndarray | None = None,
                         surface: SurfaceModel | None = None):
    if kind == "yolo":
        return YoloPlayerDetector(court)
    if kind == "auto":
        try:
            return YoloPlayerDetector(court)
        except Exception:
            pass
    return MotionPlayerDetector(court, background=background, surface=surface)
