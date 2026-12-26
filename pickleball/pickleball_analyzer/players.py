"""球員的偵測與追蹤。

偵測（每 0.1 秒一次）：優先用深度學習模型（YOLO 或 MediaPipe），都沒安裝時用「不像場地顏色的大斑點」。
追蹤：雙打時每側固定兩個人，球員不會在回合中跑到對面，所以兩側分開、每側固定人數來配對，
ID 從頭到尾不變；裁判、撿球員、觀眾不在場地範圍內，會被排除。
全程使用球場座標，所以轉播切換機位也不影響；從側面拍的機位分不出哪邊是近端，由切換前後球員的位置決定。
"""
from __future__ import annotations

import itertools
import os
import urllib.request
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Camera
from .court import COURT_LENGTH, COURT_WIDTH, FAR, NEAR, NET_Y, Court

CACHE = os.environ.get("PICKLEBALL_MODELS", os.path.join(os.path.expanduser("~"), ".cache", "pickleball_analyzer"))
MODEL_URLS = {
    "yolo26n-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt",
    "person_lite2.tflite": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/int8/latest/efficientdet_lite2.tflite",
    "pose_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_full.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_heavy.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


def model_file(name: str) -> str:
    """第一次使用時下載模型，之後從快取讀取。"""
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.part"
        urllib.request.urlretrieve(MODEL_URLS[name], tmp)
        os.replace(tmp, path)
    return path


def pose(path: str):
    """ultralytics 的姿勢模型。它預設會把使用情形回報給開發的公司，缺東西時會自己安裝：兩個都關掉。"""
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO  # 延遲匯入：沒裝也能使用其他偵測器

    return YOLO(path)


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    feet: tuple | None = None  # 兩腳中點的影像座標（有骨架時）
    kp: np.ndarray | None = None  # COCO 17 個關鍵點 (x, y, 信心)

    @property
    def foot(self) -> tuple[float, float]:
        return self.feet or ((self.x1 + self.x2) / 2, self.y2)


def on_court(court: Court, d: Detection, side_ft: float = 9.0, back_ft: float = 16.0) -> bool:
    x, y = court.to_court([d.foot])[0]
    return -side_ft <= x <= COURT_WIDTH + side_ft and -back_ft <= y <= COURT_LENGTH + back_ft


# ---------------------------------------------------------------- 偵測器
class YoloDetector:
    """ultralytics YOLO 姿勢模型：腳踝位置比外框底邊準。"""

    def __init__(self, court: Court, weights: str | None = None, model=None):
        if model is None:
            model = pose(weights or os.environ.get("PICKLEBALL_YOLO") or model_file("yolo26n-pose.pt"))
        self.model, self.court, self.size = model, court, None

    def _input_size(self, w: int, h: int) -> int:
        """模型的輸入大小：最遠的球員縮小後還有約 66 px 高就夠，太大只是浪費時間。"""
        cam = Camera(self.court, (w, h))
        ppf = [cam.pixels_per_foot(x, y) for x in (0.0, 20.0) for y in (0.0, 44.0)
               if 0 <= cam.project([[x, y, 0.0]])[0][0] <= w] or [cam.pixels_per_foot(10, 22)]
        return int(np.clip(np.ceil(max(w, h) * 66 / (5.8 * min(ppf)) / 32), 20, 40)) * 32

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        self.size = self.size or self._input_size(*frame.shape[1::-1])
        r = self.model.predict(frame, classes=[0], conf=0.2, imgsz=self.size, verbose=False)[0]
        kp = r.keypoints.data.cpu().numpy() if getattr(r, "keypoints", None) is not None else [None] * len(r.boxes)
        out = []
        for (x1, y1, x2, y2), s, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), kp):
            d = Detection(float(x1), float(y1), float(x2), float(y2), float(s))
            if k is not None and len(k) == 17:
                d.kp = np.asarray(k, np.float32)
            if d.kp is not None and min(k[15, 2], k[16, 2]) > 0.5:  # 腳踝離地約 0.3 ft
                d.feet = (float(k[15:17, 0].mean()), float(k[15:17, 1].mean() + 0.055 * (y2 - y1)))
            if on_court(self.court, d):
                out.append(d)
        return _nms(out)


def tiles(court: Court, size: tuple[int, int]) -> list[np.ndarray]:
    """給小模型看的兩塊畫面 (x0, y0, x1, y1)：球場連同球員的高度，分成左右兩半、重疊兩成多。

    不分遠近切，是因為那樣一定會切到網前的人；左右切的話，切到的人在重疊的地方還有一次完整的機會。
    """
    w, h = size
    cam = Camera(court, size)
    q = np.array([[x, y, z] for x in (-5.0, 25.0) for y in (-9.0, 53.0) for z in (0.0, 6.6)])
    depth = np.sign(cam.P[2] @ [10.0, NET_Y, 0.0, 1.0]) * (q @ cam.P[2, :3] + cam.P[2, 3])
    p = cam.project(q[depth > 6.0])  # 鏡頭後面的點不能投影
    x0, y0, x1, y1 = np.clip([*p.min(0), *p.max(0)], 0, [w, h, w, h])
    part = 0.62 * (x1 - x0)
    return [np.array([x0, y0, x0 + part, y1]), np.array([x1 - part, y0, x1, y1])]


def person_boxes(court: Court, boxes) -> list[Detection]:
    """模型在各塊畫面找到的人 (x0, y0, x1, y1, 信心)，換成整張影像的座標 → 場上的球員（不重複）。"""
    d = [Detection(*map(float, b)) for b in boxes]
    return _nms([q for q in d if q.y2 - q.y1 > 0.9 * (q.x2 - q.x1) and on_court(court, q)])


class MediaPipeDetector:
    """EfficientDet-Lite2（Apache-2.0）人物偵測。"""

    def __init__(self, court: Court):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.court, self.tiles = mp, court, None
        self.net = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_file("person_lite2.tflite")), score_threshold=0.2,
            category_allowlist=["person"], max_results=16))

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        self.tiles = self.tiles or tiles(self.court, frame.shape[1::-1])
        out = []
        for x0, y0, x1, y1 in np.round(self.tiles).astype(int):
            crop = np.ascontiguousarray(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            for q in self.net.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop)).detections:
                b = q.bounding_box
                out.append((b.origin_x + x0, b.origin_y + y0, b.origin_x + b.width + x0, b.origin_y + b.height + y0, q.categories[0].score))
        return person_boxes(self.court, out)


class SurfaceDetector:
    """不需要任何模型的備援：像素顏色不像場地表面 → 前景 → 夠大的斑點就是人。

    球員大部分時間站著不動，用多幀中位數當背景會把人也「學」進去，所以改比對場地顏色。
    球場線與網子的位置由幾何投影得知，直接忽略；腳被網子擋住時，用頭頂的位置與身高反推腳點。
    """

    HEIGHT_FT = 5.7

    def __init__(self, court: Court, samples: list[np.ndarray], thresh: float = 22.0, margin_ft: float = 8.0):
        self.scale = min(1.0, 640 / samples[0].shape[1])
        samples = [self._small(f) for f in samples]
        h, w = samples[0].shape[:2]
        self.court, self.thresh, self.size = court, thresh, (w, h)
        self.cam = Camera(court, (w / self.scale, h / self.scale))
        m0 = margin_ft
        tall = self.cam.project([[x, -m0, z] for x in (-m0, COURT_WIDTH + m0) for z in (0, 7.0)])  # 遠端球員的身高也在範圍內
        self.roi = np.zeros((h, w), np.uint8)
        hull = cv2.convexHull(np.vstack([court.polygon_image(m0), tall]).astype(np.float32) * self.scale)
        cv2.fillPoly(self.roi, [hull.astype(np.int32)], 255)
        med = np.median(np.stack(samples), axis=0).astype(np.uint8)
        lines, self.net = self._structure()
        lab = cv2.cvtColor(med, cv2.COLOR_BGR2LAB).astype(np.float32)[(self.roi > 0) & (lines == 0)]  # 網子的深色不是場地
        lab = lab[np.random.default_rng(0).choice(len(lab), min(len(lab), 20000), replace=False)]
        cv2.setRNGSeed(0)
        _, labels, centers = cv2.kmeans(lab, 5, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                                        cv2.KMEANS_PP_CENTERS)
        self.centers = centers[np.bincount(labels.ravel(), minlength=5) / len(labels) > 0.06]
        frac = np.mean([self._mask(f) > 0 for f in samples], axis=0)  # 幾乎每一幀都不像場地 → 球場線、網子、商標
        still = cv2.dilate(((frac > 0.85) * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
        self.static = cv2.bitwise_or(cv2.bitwise_and(still, lines), self.net)  # 網子一律不看：不然網前與網後的人會黏成一團
        rest = cv2.bitwise_and(still, cv2.bitwise_not(lines))
        n, lab_, st, _ = cv2.connectedComponentsWithStats(rest)
        for k in range(1, n):  # 其他不會動的東西；但一直站在同一個位置的球員不是背景
            if self._person(*map(int, st[k])) is None:
                self.static[lab_ == k] = 255

    def _small(self, f):
        return f if self.scale == 1 else cv2.resize(f, self.size if hasattr(self, "size") else None, fx=self.scale, fy=self.scale,
                                                    interpolation=cv2.INTER_AREA)

    def _mask(self, small):
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        d = np.min([((lab - c) ** 2).sum(2) for c in self.centers], axis=0)
        return cv2.bitwise_and(((d > self.thresh**2) * 255).astype(np.uint8), self.roi)

    def _structure(self) -> tuple[np.ndarray, np.ndarray]:
        """球場線與網子在影像中的位置（由幾何投影得到）。"""
        W, L, K = COURT_WIDTH, COURT_LENGTH, 7.0
        m, net = np.zeros((2, self.size[1], self.size[0]), np.uint8)
        for a, b in (((0, 0), (W, 0)), ((W, 0), (W, L)), ((W, L), (0, L)), ((0, L), (0, 0)), ((0, NET_Y - K), (W, NET_Y - K)),
                     ((0, NET_Y + K), (W, NET_Y + K)), ((W / 2, 0), (W / 2, NET_Y - K)), ((W / 2, NET_Y + K), (W / 2, L))):
            p = self.cam.project([[*a, 0], [*b, 0]]) * self.scale
            cv2.line(m, *[tuple(int(round(float(v))) for v in q) for q in p], 255, 4)
        q = self.cam.project([[-1.2, NET_Y, 0], [W + 1.2, NET_Y, 0], [W + 1.2, NET_Y, 3.15], [-1.2, NET_Y, 3.15]]) * self.scale
        cv2.fillPoly(net, [np.round(q).astype(np.int32)], 255)
        net = cv2.dilate(net, np.ones((3, 3), np.uint8))
        return cv2.bitwise_or(cv2.dilate(m, np.ones((3, 3), np.uint8)), net), net

    def _person(self, x, y, w, h, area) -> Detection | None:
        """斑點的大小與位置像不像站在場上的人。"""
        x1, y1, x2, y2 = np.array([x, y, x + w, y + h]) / self.scale
        d = Detection(float(x1), float(y1), float(x2), float(y2), 0.6)
        below = self.net[min(y + h + 1, self.size[1] - 1), x:x + w]
        if (below > 0).mean() > 0.5 or y + h >= self.size[1] - 2:  # 腳被網子擋住或在畫面外：由頭頂反推
            p = self.cam.on_plane(((x1 + x2) / 2, y1), self.HEIGHT_FT)
            foot = self.cam.project([[p[0], p[1], 0.0]])[0]
            if foot[1] > y2 - 4:
                d.feet, d.y2 = (float(foot[0]), float(foot[1])), max(float(foot[1]), y2)
        fx, fy = self.court.to_court([d.foot])[0]
        if not (-10 <= fx <= 30 and -12 <= fy <= 56):
            return None
        if fy > NET_Y and (self.net[max(y - 2, 0), x:x + w] > 0).mean() > 0.5:  # 上半身在網子前面：由腳點往上推
            d.y1 = min(d.y1, float(self.cam.project([[fx, fy, self.HEIGHT_FT]])[0, 1]))
        tall = np.linalg.norm(np.diff(self.court.to_image([[fx, fy], [fx + 5.5, fy]]), axis=0))  # 5.5 ft 在這個距離的像素
        ok = 0.55 * tall < d.y2 - d.y1 < 1.7 * tall and area / self.scale**2 > 0.08 * tall**2 and x2 - x1 < 1.2 * tall
        return d if ok else None

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        m = self._mask(self._small(frame))
        m[self.static > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        return [d for b in _merge_stacked(st, n) if (d := self._person(*b)) is not None]


def _nms(d: list[Detection], thr: float = 0.55) -> list[Detection]:
    out: list[Detection] = []
    for q in sorted(d, key=lambda q: -q.score * (q.y2 - q.y1) ** 0.5):
        for o in out:
            iw, ih = min(q.x2, o.x2) - max(q.x1, o.x1), min(q.y2, o.y2) - max(q.y1, o.y1)
            if iw > 0 and ih > 0 and iw * ih > thr * min((q.x2 - q.x1) * (q.y2 - q.y1), (o.x2 - o.x1) * (o.y2 - o.y1)):
                break
        else:
            out.append(q)
    return out


def _merge_stacked(stats: np.ndarray, n: int) -> list[list[int]]:
    """把上下相疊的斑點合併（例如被網子切成兩半的遠端球員）。"""
    boxes = [list(map(int, stats[i])) for i in range(1, n) if stats[i][4] >= 8]
    changed = True
    while changed:
        changed = False
        for a, b in itertools.combinations(range(len(boxes)), 2):
            (xa, ya, wa, ha, aa), (xb, yb, wb, hb, ab) = boxes[a], boxes[b]
            overlap = min(xa + wa, xb + wb) - max(xa, xb)
            gap = max(ya, yb) - min(ya + ha, yb + hb)
            if overlap > 0.5 * min(wa, wb) and gap < 0.35 * max(ha, hb):
                x0, y0, x1, y1 = min(xa, xb), min(ya, yb), max(xa + wa, xb + wb), max(ya + ha, yb + hb)
                boxes[a] = [x0, y0, x1 - x0, y1 - y0, aa + ab]
                del boxes[b]
                changed = True
                break
    return boxes


def make_detector(kind: str, court: Court, samples: list[np.ndarray], share=None):
    """kind："auto" | "yolo" | "mediapipe" | "motion"。auto 依序嘗試。share：另一個機位的偵測器，模型可以共用。"""
    if kind == "motion":
        return SurfaceDetector(court, samples)
    if isinstance(share, YoloDetector):
        return YoloDetector(court, model=share.model)
    for name, cls in (("yolo", YoloDetector), ("mediapipe", MediaPipeDetector)):
        if kind not in (name, "auto"):
            continue
        try:
            return cls(court)
        except Exception:
            if kind == name:
                raise
    return SurfaceDetector(court, samples)


def prepare(kind: str) -> str:
    """決定要用哪個偵測器，並先把模型下載好（避免每個工作行程各下載一次）。"""
    if kind == "auto":
        kind = available_detector()
    if kind != "motion":
        try:
            model_file({"yolo": "yolo26n-pose.pt", "mediapipe": "person_lite2.tflite"}[kind])
        except OSError as e:
            raise RuntimeError(f"無法下載 {kind} 模型：{e}") from e
    return kind


def available_detector() -> str:
    """auto 會選到哪一個（只看有沒有安裝）。"""
    from importlib.util import find_spec

    return "yolo" if find_spec("ultralytics") else "mediapipe" if find_spec("mediapipe") else "motion"


# ---------------------------------------------------------------- 追蹤
@dataclass
class Slot:
    side: str
    pos: np.ndarray | None = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last: int = -1
    obs: dict = field(default_factory=dict)  # 幀 → (x, y, 外框, 關鍵點 | None)


def players_per_side(feet: dict[int, np.ndarray]) -> int:
    """單打或雙打：看每側在場地範圍內通常有幾個人。"""
    cnt = []
    for xy in feet.values():
        ok = (np.abs(xy[:, 0] - 10) < 14) & (np.abs(xy[:, 1] - 22) < 28) if len(xy) else np.zeros(0, bool)
        y = xy[ok, 1] if len(xy) else np.zeros(0)
        cnt.append([np.sum(y > NET_Y), np.sum(y < NET_Y)])
    if not cnt:
        return 2
    return 1 if np.mean(np.array(cnt).min(1) >= 2) < 0.12 and np.mean(np.array(cnt).max(1) >= 2) < 0.3 else 2


def feet_of(dets: list[Detection], court: Court) -> np.ndarray:
    return court.to_court([d.foot for d in dets]) if dets else np.zeros((0, 2))


def turned(court: Court) -> Court:
    """把球場座標轉 180°（遠端 ↔ 近端、左 ↔ 右）。"""
    return Court(court.image_corners[[2, 3, 0, 1]], court.lens)


def orient(dets: dict[int, list[Detection]], cam: np.ndarray, courts: list[Court], fps: float, hints: dict | None = None, jumps=()) -> tuple[list[bool], list[float]]:
    """各機位要不要轉 180° 才和 courts[0] 同一個方向 → (要不要轉, 每一台有多確定)。

    切換鏡頭的瞬間，球員不會瞬間移動。兩隊都在網前時，站的位置轉過去幾乎一樣，所以還要看別的線索。
    hints：{(i, j): 對數勝算}，正 = 這兩台現在就一致（見 sync.same_end、sync.layout）。jumps：這些切換其實跳到了別的時間，不能用。"""
    if len(courts) < 2:
        return [False] * len(courts), [np.inf] * len(courts)
    pairs, last = {}, None
    for g in sorted(dets):
        k, xy = int(cam[g]), feet_of(dets[g], courts[cam[g]])
        xy = xy[(np.abs(xy[:, 0] - 10) < 15) & (np.abs(xy[:, 1] - 22) < 30)]
        if last is not None and last[1] != k and g - last[0] < 0.7 * fps and len(xy) and len(last[2]) and not any(last[0] < q <= g for q in jumps):
            pairs.setdefault((last[1], k), []).append((last[2], xy))
        last = (g, k, xy)

    def far_apart(a, b):  # 兩組人最近距離的平均（上限 10 ft）
        d = np.minimum(np.linalg.norm(a[:, None] - b[None], axis=2), 10.0)
        return d.min(1).mean() + d.min(0).mean()

    odds = dict(hints or {})
    for (i, j), seen in pairs.items():  # 每差 1 ft 的對數勝算，用模擬的比賽量得
        key = min(i, j), max(i, j)
        odds[key] = odds.get(key, 0.0) + sum(float(np.clip(1.35 * (far_apart(a, [20.0, 44.0] - b) - far_apart(a, b)), -8, 8)) for a, b in seen)
    score = {f: sum(v if f[i] == f[j] else -v for (i, j), v in odds.items()) / 2 for f in itertools.product(*[(False,)] + [(False, True)] * (len(courts) - 1))}
    best = max(score, key=lambda f: (score[f], -sum(f)))
    return list(best), [np.inf] + [score[best] - max(s for f, s in score.items() if f[k] != best[k]) for k in range(1, len(courts))]


def associate(dets: dict[int, list[Detection]], courts: dict[int, Court], fps: float, per_side: int | None = None, jumps=()) -> dict[int, dict]:
    """逐幀偵測 → 固定 ID 的球員。courts：每一幀用哪個校正。jumps：跳接後的第一幀（見 vision.find_jumps）。

    回傳 id → {幀: (x, y, [x1, y1, x2, y2], 關鍵點)}；近端 1、2，遠端 3、4。"""
    frames = sorted(dets)
    feet = {f: feet_of(dets[f], courts[f]) for f in frames}
    per_side = per_side or players_per_side(feet)
    out, pid = {}, 0
    for side in (NEAR, FAR):
        idx = {f: [j for j, p in enumerate(feet[f]) if (p[1] > NET_Y) == (side == NEAR)] for f in frames}
        # 從「剛好看到該有的人數、又最靠近場內」的那一刻開始，往前往後追
        def quality(f):
            js = idx[f]
            inside = sum(-3 < feet[f][j][0] < 23 and -10 < feet[f][j][1] < 54 for j in js)
            return (min(inside, per_side) - 0.4 * max(0, len(js) - per_side), sum(dets[f][j].score for j in js))
        if not frames:
            break
        seed = max(range(len(frames)), key=lambda k: quality(frames[k]))
        slots = [Slot(side) for _ in range(per_side)]
        order = sorted(idx[frames[seed]], key=lambda j: (_outside(feet[frames[seed]][j]), -dets[frames[seed]][j].score))[:per_side]
        for s, j in zip(slots, sorted(order, key=lambda j: feet[frames[seed]][j][0])):
            _take(s, frames[seed], feet[frames[seed]][j], dets[frames[seed]][j], fps)
        start = [(None if s.pos is None else s.pos.copy(), s.last) for s in slots]
        for seq in (range(seed + 1, len(frames)), range(seed - 1, -1, -1)):
            for s, (p, last) in zip(slots, start):
                s.pos, s.vel, s.last = p, np.zeros(2), last
            before = frames[seed]
            for k in seq:
                f = frames[k]
                if any(min(before, f) < g <= max(before, f) for g in jumps):  # 跳接：中間隔了多久不知道，人可能站到別的地方去了
                    for s in slots:
                        s.vel, s.last = np.zeros(2), -10**9
                before = f
                _assign(slots, f, [(feet[f][j], dets[f][j]) for j in idx[f]], fps)
        for s in slots:
            pid += 1
            if len(s.obs) >= 3:
                out[pid] = dict(sorted(s.obs.items()))
    return out


def _outside(p) -> float:
    return max(0.0, -p[0], p[0] - COURT_WIDTH) + 0.5 * max(0.0, -8 - p[1], p[1] - COURT_LENGTH - 8)


def _take(s: Slot, f, p, d, fps):
    if s.pos is not None and f != s.last:
        dt = abs(f - s.last) / fps
        s.vel = 0.5 * s.vel + 0.5 * np.clip((p - s.pos) / max(dt, 1 / fps), -22, 22) if dt < 0.5 else np.zeros(2)
    s.pos, s.last = np.asarray(p, float), f
    s.obs[f] = (float(p[0]), float(p[1]), [round(v, 1) for v in (d.x1, d.y1, d.x2, d.y2)], d.kp)


def _assign(slots, f, cand, fps):
    if not cand:
        return
    C = np.zeros((len(slots), len(cand)))
    for a, s in enumerate(slots):
        for b, (p, d) in enumerate(cand):
            if s.pos is None:
                C[a, b] = 8 + _outside(p) ** 2
                continue
            dt = min(abs(f - s.last) / fps, 3.0)
            pred = s.pos + s.vel * min(dt, 0.15)
            r = np.hypot(*((p - pred) / [1.2 + 9 * dt, 1.8 + 9 * dt]))
            C[a, b] = r**2 + 0.5 * _outside(p) - 1.0 * d.score
    best, pick = 0.0, ()
    n = len(slots)
    for combo in itertools.product(range(-1, len(cand)), repeat=n):
        used = [c for c in combo if c >= 0]
        if len(set(used)) < len(used):
            continue
        cost = sum(C[a, c] - 14.0 for a, c in enumerate(combo) if c >= 0)
        if cost < best:
            best, pick = cost, combo
    for a, c in enumerate(pick):
        if c >= 0:
            _take(slots[a], f, *cand[c], fps)


def fill(track: dict, n: int, fps: float, cam: np.ndarray | None = None, jumps=()) -> tuple[np.ndarray, np.ndarray]:
    """稀疏的偵測 → 每個時間格的 (腳點 (n,2), 外框 (n,4))，已補洞並平滑。cam：每幀的機位（外框不能跨機位內插）。jumps：跳接後的第一幀，前後不能內插。"""
    xy, box = np.full((n, 2), np.nan), np.full((n, 4), np.nan)
    for f, (x, y, b, _) in track.items():
        xy[f], box[f] = (x, y), b
    cut = np.unique(np.r_[0, np.where(np.diff(cam))[0] + 1 if cam is not None else [], list(jumps), n]).astype(int)
    box = np.concatenate([_interp(box[a:b], int(1.0 * fps)) for a, b in zip(cut[:-1], cut[1:])])
    take = np.r_[0, sorted(jumps), n].astype(int)
    return np.concatenate([smooth_track(xy[a:b], fps) for a, b in zip(take[:-1], take[1:])]), box


def _interp(a: np.ndarray, max_gap: int) -> np.ndarray:
    idx = np.where(np.isfinite(a[:, 0]))[0]
    if len(idx) == 0:
        return a
    t = np.arange(len(a))
    out = np.column_stack([np.interp(t, idx, a[idx, k]) for k in range(a.shape[1])])
    pos = np.searchsorted(idx, t)
    lo, hi = idx[np.clip(pos - 1, 0, len(idx) - 1)], idx[np.clip(pos, 0, len(idx) - 1)]
    out[np.minimum(np.abs(t - lo), np.abs(t - hi)) > max_gap] = np.nan
    return out


def smooth_track(xy: np.ndarray, fps: float, window_s: float = 0.3, max_gap_s: float = 1.0) -> np.ndarray:
    """補短缺口後，用移動視窗的穩健二次擬合平滑：去掉偵測抖動，又不會拖慢急停急走。"""
    if np.isfinite(xy[:, 0]).sum() < 3:
        return xy
    out = _interp(xy, int(max_gap_s * fps))
    hole = ~np.isfinite(out[:, 0])
    n, idx = len(xy), np.where(np.isfinite(xy[:, 0]))[0]
    full = np.column_stack([np.interp(np.arange(n), idx, xy[idx, k]) for k in range(2)])
    w = max(2, int(round(window_s * fps)))
    t = np.arange(-w, w + 1) / w
    A = np.column_stack([np.ones_like(t), t, t**2])
    win = np.lib.stride_tricks.sliding_window_view(np.pad(full, ((w, w), (0, 0)), mode="edge"), 2 * w + 1, axis=0)
    base = (1 - np.abs(t) ** 3) ** 3 + 1e-3
    wt = np.broadcast_to(base, win.shape)
    for _ in range(3):
        M = np.einsum("nkt,ti,tj->nkij", wt, A, A)
        coef = np.linalg.solve(M + 1e-9 * np.eye(3), np.einsum("nkt,nkt,ti->nki", wt, win, A)[..., None])[..., 0]
        r = np.abs(win - coef @ A.T)
        s = np.maximum(1.4826 * np.median(r, axis=2, keepdims=True), 0.05)
        wt = base / (1 + (r / (2.5 * s)) ** 2)
    out = coef[..., 0].copy()
    out[hole] = np.nan
    return out
