"""球員的 3D 骨架。

每位球員各自裁切出來，用 BlazePose 的骨架模型（Apache-2.0，直接由 OpenCV 執行）得到 33 個關節的影像位置，
以及以骨盆為中心、公尺為單位的 3D 姿勢；再用相機參數和「腳踩在地上」這件事，換算成球場座標。
裁切範圍由追蹤結果決定，所以兩個人重疊時也不會看錯人。

用途：手（球拍）的位置決定誰在擊球、擊球點有多遠；影片上的骨架和 3D 動畫的人偶照著真人的動作動。
"""
from __future__ import annotations

import os
import zipfile
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import video
from .players import CACHE, model_file

SIZE = 256
# BlazePose 的關節編號
NOSE, L_EAR, R_EAR, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 0, 7, 8, 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 17, 18, 19, 20, 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32
PREVIEW = [NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK]  # 即時預覽畫的關節


def landmark_model(kind: str = "full") -> str:
    """骨架模型的路徑（從 MediaPipe 的模型包裡取出來）。"""
    path = os.path.join(CACHE, f"pose_landmarks_{kind}.tflite")
    if not os.path.exists(path):
        with zipfile.ZipFile(model_file(f"pose_{kind}.task")) as z:
            data = z.read("pose_landmarks_detector.tflite")
        tmp = f"{path}.{os.getpid()}.part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return path


class PoseNet:
    def __init__(self, kind: str = "full"):
        self.net = cv2.dnn.readNetFromTFLite(landmark_model(kind))
        self.names = self.net.getUnconnectedOutLayersNames()

    def __call__(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """crop：256×256 BGR → (33×4 [裁切圖座標 x, y, 可見度, 在畫面內], 33×3 骨架 [公尺，右、下、遠離鏡頭], 信心)。"""
        self.net.setInput(cv2.dnn.blobFromImage(crop, 1 / 255.0, swapRB=True))
        out = {a.size: a.ravel() for a in self.net.forward(self.names)}
        return read_pose(out[195], out[117], float(out[1][0]))


def read_pose(lm: np.ndarray, world: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray, float]:
    """模型的三個輸出（39×5 影像座標、39×3 公尺、信心）→ PoseNet 的回傳值。"""
    lm = lm.reshape(39, 5)[:33]
    sig = 1 / (1 + np.exp(-np.clip(lm[:, 3:], -30, 30)))
    return np.column_stack([lm[:, :2], sig]), world.reshape(39, 3)[:33].copy(), float(p if 0 <= p <= 1 else 1 / (1 + np.exp(-p)))


def crop_box(box: np.ndarray, kp: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """要看的範圍 (中心 x, 中心 y, 邊長, 旋轉角)：以骨盆為中心、軀幹朝上。kp：COCO 17 點 (x, y, 信心)。"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    c, ang = np.array([(x1 + x2) / 2, y1 + 0.53 * h]), 0.0
    if kp is not None and kp[[5, 6, 11, 12], 2].min() > 0.4:
        hip, sho = kp[[11, 12], :2].mean(0), kp[[5, 6], :2].mean(0)
        c = 0.7 * hip + 0.3 * c
        up = sho - hip
        if np.hypot(*up) > 0.12 * h:
            ang = float(np.clip(0.6 * np.arctan2(up[0], -up[1]), -0.5, 0.5))
    r = max(abs(c[0] - x1), abs(x2 - c[0]), abs(c[1] - y1), abs(y2 - c[1]), 0.5 * h)
    return float(c[0]), float(c[1]), float(2 * 1.18 * r), ang


def crop_matrix(cx: float, cy: float, side: float, ang: float) -> np.ndarray:
    """影像座標 → 裁切圖座標的 2×3 矩陣。"""
    s, ca, sa = SIZE / side, np.cos(ang), np.sin(ang)
    A = s * np.array([[ca, sa], [-sa, ca]])
    return np.column_stack([A, SIZE / 2 - A @ [cx, cy]])


def cut(frame: np.ndarray, M: np.ndarray) -> np.ndarray:
    shrink = np.sqrt(abs(np.linalg.det(M[:, :2])))
    if shrink < 0.6:  # 縮小很多時先降採樣，避免鋸齒
        f = max(shrink, 0.1)
        frame, M = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), np.column_stack([M[:, :2] / f, M[:, 2]])
    return cv2.warpAffine(frame, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def to_image(lm: np.ndarray, M: np.ndarray) -> np.ndarray:
    """裁切圖座標 → 影像座標。"""
    return (np.linalg.inv(M[:, :2]) @ (lm[:, :2] - M[:, 2]).T).T


# ---------------------------------------------------------------- 第二輪：逐人裁切
@dataclass
class RawPose:
    """一位球員的逐幀骨架（還沒換算到球場座標）。"""

    frame: np.ndarray  # (K,)
    lm: np.ndarray  # (K, 33, 4) 影像座標 x, y、可見度、在畫面內
    world: np.ndarray  # (K, 33, 3) 公尺；影像的右、下、遠離鏡頭；原點在骨盆
    score: np.ndarray  # (K,)
    wear: np.ndarray | None = None  # (S, 4, 3) 隔一陣子看一次：帽子或頭髮、上衣、褲子、鞋子的顏色 (Lab)，NaN = 看不清楚
    worn: np.ndarray | None = None  # (S,) 上面那幾次各是第幾幀


MIN_SCORE = 0.5  # 骨架信心的中位數低於這個就不採用（真人轉播約 1.0）
_NET: list = []


def _init_net(kind):
    cv2.setNumThreads(1)
    _NET[:] = [PoseNet(kind)]


def _run(crops: np.ndarray):
    return [_NET[0](c) for c in crops]


def _keypoints(kps: dict, keys: np.ndarray, g: int, cam: np.ndarray, reach: int) -> np.ndarray | None:
    """第 g 幀的關鍵點：前後兩次偵測內插（不跨機位）。"""
    j = int(np.searchsorted(keys, g))
    near = [int(keys[q]) for q in (j - 1, j) if 0 <= q < len(keys) and abs(keys[q] - g) <= reach and cam[keys[q]] == cam[g]]
    if not near:
        return None
    if len(near) == 1 or near[0] == g:
        return kps[near[0]]
    a, b = near
    u = (g - a) / (b - a)
    out = kps[a] * (1 - u) + kps[b] * u
    out[:, 2] = np.minimum(kps[a][:, 2], kps[b][:, 2])
    return out


def _near_ball(trk, boxes: np.ndarray, pad_s: float = 0.16) -> np.ndarray:
    """每一格：球是不是在這位球員附近（前後 pad_s 秒內）。擊球時球常被擋住，所以短的空檔用前後內插。"""
    n, ok = trk.n, np.isfinite(trk.ball[:, 0])
    near = np.zeros(n, bool)
    if ok.sum() < 2:
        return ~near
    g = np.arange(n)
    x, y = (np.interp(g, g[ok], trk.ball[ok, k]) for k in (0, 1))
    left = np.maximum.accumulate(np.where(ok, g, -10**9))
    right = np.minimum.accumulate(np.where(ok, g, 10**9)[::-1])[::-1]
    h = boxes[:, 3] - boxes[:, 1]
    with np.errstate(invalid="ignore"):
        near = (x > boxes[:, 0] - 0.35 * h) & (x < boxes[:, 2] + 0.35 * h) & (y > boxes[:, 1] - 0.5 * h) & (y < boxes[:, 3] + 0.15 * h)
    near |= right - left > 0.6 * trk.fps  # 很久沒看到球：不知道在誰附近
    k = int(pad_s * trk.fps)
    return np.convolve(near, np.ones(2 * k + 1), "same") > 0


def _lab(bgr: np.ndarray) -> np.ndarray:
    """0–255 的 BGR → CIE Lab。"""
    c = np.asarray(bgr, float)[..., ::-1] / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92) @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    f = c / [0.9505, 1.0, 1.089]
    f = np.where(f > 0.008856, np.cbrt(f), 7.787 * f + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def wear(crop: np.ndarray, lm: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """一張裁切圖裡這個人的帽子或頭髮、上衣、褲子、鞋子的顏色 (4, 3)，看不清楚的是 NaN。不同的回合靠這個認出同一個人。"""
    p, ok, out = lm[:, :2], (lm[:, 2] > 0.5) & ~hidden, np.full((4, 3), np.nan)
    sho, hip = p[[L_SHO, R_SHO]], p[[L_HIP, R_HIP]]
    up = sho.mean(0) - hip.mean(0)
    if np.hypot(*up) < 24:  # 蹲得太低、或太小
        return out
    spots = [None] * 4
    if ok[[NOSE, L_EAR, R_EAR]].sum() >= 2:
        spots[0] = [p[[L_EAR, R_EAR]].mean(0) + a * up + b * up[::-1] * [1, -1] for a in (0.11, 0.15, 0.19) for b in (-0.06, 0.0, 0.06)]
    if ok[[L_SHO, R_SHO, L_HIP, R_HIP]].all():
        spots[1] = [(1 - v) * (u * sho[0] + (1 - u) * sho[1]) + v * (u * hip[0] + (1 - u) * hip[1]) for u in (0.25, 0.4, 0.6, 0.75) for v in (0.2, 0.4, 0.6, 0.8)]
    legs = [(h, k) for h, k in ((L_HIP, L_KNE), (R_HIP, R_KNE)) if ok[h] and ok[k]]
    if legs:
        spots[2] = [p[h] + v * (p[k] - p[h]) for h, k in legs for v in (0.12, 0.22, 0.32, 0.42)]
    feet = [(h, t) for h, t in ((L_HEEL, L_TOE), (R_HEEL, R_TOE)) if ok[h] and ok[t]]
    if feet:
        spots[3] = [p[h] + v * (p[t] - p[h]) for h, t in feet for v in (0.3, 0.5, 0.7)]
    for k, q in enumerate(spots):
        if q is not None:
            x, y = np.round(q).astype(int).T
            x, y = (np.clip(v[:, None] + d, 0, SIZE - 1) for v, d in ((x, np.tile([-1, 0, 1], 3)), (y, np.repeat([-1, 0, 1], 3))))
            out[k] = _lab(np.median(crop[y, x].reshape(-1, 3), axis=0))
    return out


class Crops:
    """決定要看哪些瞬間、裁切出每位球員，再把模型的輸出換回影像座標。"""

    def __init__(self, trk, spans: list[tuple[int, int]], hz: float, ask: dict[int, list[int]] | None = None):
        """spans：幀的範圍；hz：每秒看幾次。ask：另外還要看哪幾幀的哪幾個人（見 hitter.moments）。"""
        self.trk, self.step, self.last = trk, max(1, int(round(trk.fps / hz))), -10**9
        self.want = np.zeros(trk.n, bool)
        for a, b in spans:
            self.want[max(0, a):b + 1] = True
        self.want &= trk.cam >= 0
        self.ask, self.all = ask or {}, set()  # all：每個人都要看的幀
        self.end = max(int(np.where(self.want)[0][-1]) if self.want.any() else -1, *self.ask, -1)
        self.keys = {p: np.array(sorted(k)) for p, k in trk.kps.items()}
        self.out, self.seen, self.turn = {p: [] for p in trk.boxes}, [], 0
        self.busy = {p: _near_ball(trk, b) for p, b in trk.boxes.items()}
        self.wear, self.peek, self.due = {p: [] for p in trk.boxes}, {}, dict.fromkeys(trk.boxes, 0)

    def needs(self, g: int) -> bool:
        """要不要看第 g 幀（要由前往後問）。"""
        if g >= self.trk.n or self.trk.dup[g] or self.trk.cam[g] < 0:
            return False
        if self.want[g] and g - self.last >= self.step:
            self.last = g
            self.all.add(g)
        return g in self.all or g in self.ask

    def of(self, g: int, frame: np.ndarray) -> tuple[list, list[np.ndarray]]:
        """第 g 幀 → (每張裁切圖是誰, 裁切圖)。離球很遠的球員只要一半的次數就夠了。"""
        trk, meta, crops, H = self.trk, [], [], self.trk.moves.get(g)
        self.turn += 1
        for p, boxes in trk.boxes.items():
            if not np.isfinite(boxes[g, 0]) or (p not in self.ask.get(g, ()) and (g not in self.all or (self.turn % 2 == 0 and not self.busy[p][g]))):
                continue
            kp = _keypoints(trk.kps[p], self.keys[p], g, trk.cam, int(0.25 * trk.fps)) if p in trk.kps and len(self.keys[p]) else None
            cx, cy, side, ang = crop_box(boxes[g], kp)
            M = crop_matrix(cx, cy, side, ang)
            meta.append((g, p, M, ang))
            crops.append(cut(frame, M) if H is None else
                         cv2.warpPerspective(frame, np.vstack([M, [0, 0, 1]]) @ H, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE))
            if g >= self.due[p]:  # 每 0.2 秒看一次穿什麼就夠了；要等骨架算好才知道衣服在哪裡
                self.due[p], self.peek[g, p] = g + 0.2 * trk.fps, crops[-1]
        return meta, crops

    def add(self, meta, results):
        for (g, p, M, ang), (lm, w, s) in zip(meta, results):
            ca, sa = np.cos(ang), np.sin(ang)  # 裁切時轉正的角度轉回來
            w = np.column_stack([ca * w[:, 0] - sa * w[:, 1], sa * w[:, 0] + ca * w[:, 1], w[:, 2]])
            uv = to_image(lm, M)
            self.out[p].append((g, np.column_stack([uv, lm[:, 2:]]), w, s))
            self.seen.append(s)
            crop = self.peek.pop((g, p), None)
            if crop is not None and s > 0.5:
                self.wear[p].append((g, wear(crop, lm, _hidden(self.trk.boxes, p, g, uv))))

    @property
    def hopeless(self) -> bool:
        """太小、太糊、或根本不是真人：骨架不可信。"""
        return len(self.seen) >= 200 and np.median(self.seen) < MIN_SCORE

    def looks(self) -> dict[tuple[int, int], np.ndarray]:
        """看得清楚的每一眼：(幀, 球員) → 關節在畫面上的位置。"""
        return {} if self.hopeless else {(g, p): uv for p, v in self.out.items() for g, uv, _, s in v if s > 0.5}

    def result(self) -> dict[int, RawPose]:
        rows = {} if self.hopeless else {p: sorted(v, key=lambda r: r[0]) for p, v in self.out.items() if len(v) >= 5}
        return {p: RawPose(np.array([r[0] for r in v]), np.array([r[1] for r in v], np.float32), np.array([r[2] for r in v], np.float32),
                           np.array([r[3] for r in v], np.float32), np.array([w for _, w in self.wear[p]], np.float32).reshape(-1, 4, 3),
                           np.array([g for g, _ in self.wear[p]], int)) for p, v in rows.items()}


def detect(info: video.VideoInfo, trk, spans: list[tuple[int, int]], hz: float = 25.0, kind: str = "full", workers: int | None = None,
           progress=None, watch=None, ask: dict[int, list[int]] | None = None) -> Crops:
    """在 spans（幀的範圍）裡，每秒 hz 次估計每位球員的骨架，加上 ask 指定的那幾眼。watch(幀編號, 影像)：每處理一幀呼叫一次（給預覽用）。"""
    from .vision import make_pool

    landmark_model(kind)  # 先下載好，避免每個工作行程各下載一次
    todo = Crops(trk, spans, hz, ask)
    if todo.end < 0:
        return todo
    workers = workers or min(8, os.cpu_count() or 1)
    pool, jobs = make_pool(workers, (kind,), _init_net), deque()
    meta, crops = [], []

    def collect(k):
        while len(jobs) > k:
            who, res = jobs.popleft()
            todo.add(who, res.result())
            if progress:
                progress(min(1.0, who[-1][0] / max(todo.end, 1)))

    try:
        for g, frame, dup in video.pick(info, trk.at, sorted(ask)) if ask and not spans and getattr(trk, "at", None) else video.frames(info):
            if g > todo.end:
                break
            if not todo.needs(g):
                continue
            if watch:
                watch(g, frame)
            m, c = todo.of(g, frame)
            meta += m
            crops += c
            if len(crops) >= 24:
                jobs.append((meta, pool.submit(_run, np.stack(crops))))
                meta, crops = [], []
                collect(3 * workers)
                if todo.hopeless:
                    break
        if crops:
            jobs.append((meta, pool.submit(_run, np.stack(crops))))
        collect(0)
    finally:
        pool.shutdown(cancel_futures=True)
    return todo


# ---------------------------------------------------------------- 換算到球場座標
JOINTS = ["nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hand", "r_hand",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe"]
_SRC = [NOSE, L_EAR, R_EAR, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, None, None,
        L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE]
_J = {n: i for i, n in enumerate(JOINTS)}
FT = 3.28084


@dataclass
class Body:
    """一位球員在球場座標的動作：每秒 hz 個樣本，從時刻 0 開始。"""

    hz: float
    joints: np.ndarray  # (T, 21, 3) 英尺；NaN = 沒有資料
    scale: float  # 體型（1 = 模型的平均身材）
    sd: np.ndarray | None = None  # (T, 3) 身體位置的標準差（腳被擋住時會變大）
    seen: tuple | None = None  # 每一筆觀測 (時刻, 機位, 影像座標 (K, 21, 2), 可見度 (K, 21), 骨盆 (K, 3), 各關節相對骨盆 (K, 21, 3))，給 motion.refine()

    def at(self, t: np.ndarray, j: int | list[int]) -> np.ndarray:
        """時刻 t（秒）某個關節的位置，線性內插。"""
        x = np.asarray(t, float) * self.hz
        i = np.clip(np.floor(x).astype(int), 0, len(self.joints) - 2)
        f = np.clip(x - i, 0, 1).reshape(np.shape(x) + (1,) * (self.joints.ndim - 1 - (0 if np.ndim(j) else 1)))
        q = self.joints[:, j]
        return q[i] * (1 - f) + q[i + 1] * f


def _joints(v: np.ndarray) -> np.ndarray:
    """33 個關節 → 我們用的 21 個（手 = 食指與小指根部的中點）。"""
    out = np.stack([v[..., k, :] if k is not None else v[..., 0, :] for k in _SRC], axis=-2)
    out[..., 9, :] = 0.5 * (v[..., L_PINKY, :] + v[..., L_INDEX, :])
    out[..., 10, :] = 0.5 * (v[..., R_PINKY, :] + v[..., R_INDEX, :])
    return out


_USE = np.array([NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE])
_FEET = np.array([L_HEEL, R_HEEL, L_TOE, R_TOE])


def place(P: np.ndarray, uv: np.ndarray, vis: np.ndarray, world: np.ndarray, height_px: float, s0: float, s_sd: float):
    """一個瞬間：骨架 + 相機 → (骨盆的球場座標, 各關節相對骨盆的位移 (33, 3) ft, 體型, 位置的共變異數)。uv：去除鏡頭變形的影像座標。

    未知數是骨盆位置與體型：每個關節的投影要對上影像，最低的腳要踩在地面上。
    """
    P = P / np.linalg.norm(P[2, :3])
    r3 = P[2, :3]
    d = np.linalg.solve(P[:, :3], np.array([*uv[[L_HIP, R_HIP]].mean(0), 1.0]))
    d /= np.linalg.norm(d)
    x = P[0, :3] - (P[0, :3] @ r3) * r3
    x -= (x @ d) * d
    x /= np.linalg.norm(x)
    y = P[1, :3] - (P[1, :3] @ r3) * r3
    y -= (y @ d) * d + (y @ x) * x
    y /= np.linalg.norm(y)
    V = FT * (world[:, :1] * x + world[:, 1:2] * y + world[:, 2:3] * d)
    low = V[_FEET, 2].min()
    sig = 0.02 * height_px + 1.0
    u, V1, w = uv[_USE], V[_USE], np.clip(vis[_USE], 0.02, 1.0) / sig
    C, s = None, s0
    ground = 0.12 + 0.7 * float(1 - np.clip(vis[_FEET].max(), 0, 1))  # 看不到腳時，腿的姿勢是猜的
    for _ in range(4):
        dep = np.full(len(u), 60.0) if C is None else np.maximum((C + s * V1) @ r3 + P[2, 3], 3.0)
        rows, rhs = [], []
        for k in range(2):
            a = P[k, :3] - u[:, k:k + 1] * r3
            q = w / dep
            rows.append(np.column_stack([a * q[:, None], (a * V1).sum(1) * q]))
            rhs.append((u[:, k] * P[2, 3] - P[k, 3]) * q)
        rows += [np.array([[0, 0, 1.0, low]]) / ground, np.array([[0, 0, 0, 1.0]]) / s_sd]
        rhs += [np.array([0.06 / ground]), np.array([s0 / s_sd])]
        A, b = np.vstack(rows), np.concatenate(rhs)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        C, s = sol[:3], float(np.clip(sol[3], 0.6, 1.5))
        n = len(u)
        r = (A @ sol - b)[:2 * n].reshape(2, n)
        w = np.clip(vis[_USE], 0.02, 1.0) / sig / np.sqrt(1 + (r**2).sum(0) / 6.0)  # 對不上的關節降低權重
    return C, s * V, s, np.linalg.inv(A.T @ A + 1e-9 * np.eye(4))[:3, :3] + 0.1**2 * np.eye(3)


def _hidden(boxes: dict, p: int, f: int, uv: np.ndarray) -> np.ndarray:
    """哪些關節被別的球員擋住：落在更靠近鏡頭（框的底邊更低）的人身上。"""
    out, own = np.zeros(len(uv), bool), boxes[p][f]
    for q, b in boxes.items():
        x0, y0, x1, y1 = b[f]
        if q == p or not np.isfinite(x0) or y1 < own[3] + 0.08 * (own[3] - own[1]):
            continue
        m = 0.06 * (x1 - x0)
        out |= (uv[:, 0] > x0 + m) & (uv[:, 0] < x1 - m) & (uv[:, 1] > y0) & (uv[:, 1] < y1)
    return out


def _track(t: np.ndarray, z: np.ndarray, R: np.ndarray, at: np.ndarray, q: float, max_gap: float):
    """等速模型的 RTS 平滑：量測 z (N, 3) ± R (N, 3, 3) → 在 at 這些時刻的位置與標準差。看不清楚時由前後的時刻接起來。"""
    n, I = len(t), np.eye(3)
    x, S = np.r_[z[0], np.zeros(3)], np.diag([4.0] * 3 + [36.0] * 3)
    xs, Ss, xp, Sp, Fs = [], [], [], [], []
    for i in range(n):
        dt = max(t[i] - t[i - 1], 1e-4) if i else 1e-4
        F = np.block([[I, dt * I], [0 * I, I]])
        x, S = F @ x, F @ S @ F.T + q * np.block([[dt**3 / 3 * I, dt**2 / 2 * I], [dt**2 / 2 * I, dt * I]])
        xp.append(x), Sp.append(S), Fs.append(F)
        K = np.linalg.solve(S[:3, :3] + R[i], S[:3]).T
        x, S = x + K @ (z[i] - x[:3]), S - K @ S[:3]
        xs.append(x), Ss.append(0.5 * (S + S.T))
    for i in range(n - 2, -1, -1):
        G = np.linalg.solve(Sp[i + 1], Fs[i + 1] @ Ss[i]).T
        xs[i] = xs[i] + G @ (xs[i + 1] - xp[i + 1])
        Ss[i] = Ss[i] + G @ (Ss[i + 1] - Sp[i + 1]) @ G.T
    xs, var = np.array(xs), np.array([np.diag(S)[:3] for S in Ss])
    j = np.clip(np.searchsorted(t, at), 1, n - 1)
    a, b = j - 1, j
    T = np.maximum(t[b] - t[a], 1e-4)[:, None]
    u = np.clip((at - t[a])[:, None] / T, 0, 1)
    pos = ((1 + 2 * u) * (1 - u) ** 2 * xs[a, :3] + u * (1 - u) ** 2 * T * xs[a, 3:] + u**2 * (3 - 2 * u) * xs[b, :3] - u**2 * (1 - u) * T * xs[b, 3:])
    sd = np.sqrt(np.maximum((1 - u) * var[a] + u * var[b] + q * (u * (1 - u) * T) ** 2 * T / 3, 1e-4))
    pos[np.minimum(np.abs(at - t[a]), np.abs(at - t[b])) > max_gap] = np.nan
    return pos, sd


def _smooth(t: np.ndarray, v: np.ndarray, w: np.ndarray, at: np.ndarray, h: float) -> np.ndarray:
    """不等間隔樣本 (t, v (N, J, 3))、權重 w (N, J) → 在 at 這些時刻的局部加權二次擬合 (T, J, 3)。"""
    a, b = np.searchsorted(t, at - 3 * h), np.searchsorted(t, at + 3 * h)
    near = np.clip(np.searchsorted(t, at), 0, len(t) - 1)
    a, b = np.minimum(a, np.maximum(near - 1, 0)), np.maximum(b, np.minimum(near + 1, len(t)))
    W = int((b - a).max())
    idx = np.minimum(a[:, None] + np.arange(W), len(t) - 1)  # (T, W)
    x = (t[idx] - at[:, None]) / h
    k = np.where(np.arange(W) < (b - a)[:, None], np.exp(-0.5 * np.minimum(np.abs(x), 5.0) ** 2), 0.0)[..., None] * w[idx]  # (T, W, J)
    A = np.stack([np.ones_like(x), x, x**2], -1)  # (T, W, 3)
    M = np.einsum("twj,twa,twb->tjab", k, A, A) + np.diag([1e-9, 1e-2, 1e-2])
    y = np.einsum("twj,twa,twjc->tjac", k, A, v[idx])
    return np.linalg.solve(M, y)[:, :, 0]


def _plant(J: np.ndarray, hz: float) -> np.ndarray:
    """站定的腳釘在地上，不要滑步；腳不會陷進地裡。"""
    J = J.copy()
    n = len(J)
    for side in "lr":
        idx = [_J[f"{side}_{k}"] for k in ("ankle", "heel", "toe")]
        c = J[:, idx].mean(1)
        lowest = J[:, idx[1:], 2].min(1)
        v = np.full(n, np.inf)
        w = max(1, int(round(0.06 * hz)))
        v[w:-w] = np.linalg.norm(c[2 * w:, :2] - c[:-2 * w, :2], axis=1) * hz / (2 * w)
        still = np.nan_to_num(v, nan=np.inf) < 1.8
        still &= np.nan_to_num(lowest, nan=9.0) < 0.35
        fix, known = np.zeros((n, 3)), np.zeros(n, bool)
        for run in np.split(np.where(still)[0], np.where(np.diff(np.where(still)[0]) > 1)[0] + 1):
            if len(run) < max(3, int(0.1 * hz)):
                continue
            fix[run, :2] = np.median(c[run, :2], axis=0) - c[run, :2]
            fix[run, 2] = -lowest[run]
            known[run] = True
        t = np.where(known)[0]
        if len(t):
            every = np.arange(n)
            gap = np.abs(every[:, None] - t[np.clip(np.searchsorted(t, every)[:, None] + [-1, 0], 0, len(t) - 1)]).min(1) / hz
            fade = np.clip(1 - gap / 0.25, 0, 1)
            fix = np.column_stack([np.interp(every, t, fix[t, k]) for k in range(3)]) * np.where(known, 1.0, fade)[:, None]
            J[:, idx] += fix[:, None]
            J[:, _J[f"{side}_knee"]] += 0.5 * fix
        sink = np.minimum(np.nan_to_num(J[:, idx[1:], 2].min(1)), 0.0)
        J[:, idx, 2] -= sink[:, None]
    return J


def lift(raw: dict[int, RawPose], cams: list, courts: list, cam: np.ndarray, boxes: dict[int, np.ndarray], fps: float,
         delays: np.ndarray | None = None, seconds: float | None = None, hz: float = 25.0, jumps=()) -> dict[int, Body]:
    """逐幀骨架 → 球場座標的連續動作（各機位的延遲已經對齊、已平滑）。cam：原始影片每一幀的機位。jumps：跳接後的第一幀，動作不跨過去接。"""
    delays = np.zeros(len(cams)) if delays is None else delays
    out = {}
    for p, r in raw.items():
        k = cam[r.frame]
        t = (r.frame - delays[k]) / fps
        good = np.where((r.score > 0.5) & (k >= 0))[0]
        if len(good) < 5 or np.median(r.score) < MIN_SCORE:
            continue
        uv = np.stack([courts[k[i]].undistort(r.lm[i, :, :2]) for i in good])
        vis = np.stack([r.lm[i, :, 2] * np.where(_hidden(boxes, p, r.frame[i], r.lm[i, :, :2]), 0.03, 1.0) for i in good])
        h = np.array([np.ptp(boxes[p][r.frame[i], 1::2]) for i in good])
        s0, sd = 1.0, 0.25
        for _ in range(2):  # 第一輪估計體型，第二輪固定下來
            fit = [place(cams[k[i]].P, uv[m], vis[m], r.world[i].astype(float), h[m], s0, sd) for m, i in enumerate(good)]
            s0, sd = float(np.median([f[2] for f in fit])), 0.03
        o = np.argsort(t[good], kind="stable")
        tt, C, R = t[good][o], np.array([f[0] for f in fit])[o], np.array([f[3] for f in fit])[o]
        V, vj, uv = _joints(np.array([f[1] for f in fit]))[o], _joints(vis[..., None])[o, :, 0], _joints(uv)[o]
        med = np.array([np.median(C[max(0, i - 6):i + 7], axis=0) for i in range(len(C))])
        R = R * np.where(np.linalg.norm((C - med)[:, :2], axis=1) > 3.0, 100.0, 1.0)[:, None, None]  # 跳到別的地方去的：多半看錯人
        at = np.arange(0, int(np.ceil((seconds or tt[-1]) * hz)) + 1) / hz
        J, dev = np.full((len(at), len(JOINTS), 3), np.nan), np.full((len(at), 3), 9.0)
        edge = np.r_[-np.inf, [(g - delays[max(cam[g], 0)]) / fps for g in sorted(jumps)], np.inf]
        for a, b in zip(edge[:-1], edge[1:]):  # 一段一段來；跳接的地方空一格，之後的步驟就知道兩邊不相連
            m, w = (tt >= a) & (tt < b), (at >= a + (0.5 / hz if np.isfinite(a) else 0)) & (at < b - (0.5 / hz if np.isfinite(b) else 0))
            if m.sum() < 2 or not w.any():
                continue
            root, dev[w] = _track(tt[m], C[m], R[m], at[w], 80.0, 0.6)
            J[w] = _plant(root[:, None] + _smooth(tt[m], V[m], np.clip(vj[m], 0.02, 1.0), at[w], 0.045), hz)
        out[p] = Body(hz, J, s0, dev, (tt, k[good][o], uv, vj, C, V))
    return out


def paddle(body: Body, side: str) -> np.ndarray:
    """拿拍時拍面中心大概的位置 (T, 3)：手腕往手掌與前臂的方向再伸出去。"""
    wri, elb, hand = (body.joints[:, _J[f"{side}_{k}"]] for k in ("wrist", "elbow", "hand"))
    a, b = wri - elb, hand - wri
    a, b = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-3) for q in (a, b))
    q = 0.55 * a + 0.45 * b
    return wri + 0.95 * q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-3)


# ---------------------------------------------------------------- 給 3D 解碼器用的線索
def feet_on_grid(body: Body, n: int, fps: float) -> np.ndarray:
    """每個時間格兩腳中點的球場座標 (n, 2)。"""
    idx = [_J[k] for k in ("l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe")]
    return body.at(np.arange(n) / fps, idx)[:, :, :2].mean(1)


def front_toe(body: Body, n: int, fps: float, near: bool) -> tuple[np.ndarray, np.ndarray]:
    """每個時間格，踩在地上的腳最靠近網子的那一點的 y 與標準差（判斷離廚房線多遠、有沒有踩線）。"""
    q = body.joints[:, [_J[k] for k in ("l_toe", "r_toe", "l_heel", "r_heel")]]
    s = 1.0 if near else -1.0
    low = q[..., 2] - np.nanmin(np.where(np.isfinite(q[..., 2]), q[..., 2], 9.0), axis=1, keepdims=True) < 0.3
    y = np.min(np.where(low & np.isfinite(q[..., 1]), s * q[..., 1], np.inf), axis=1)
    y = np.where(np.isfinite(y), s * (y - 0.06), np.nan)  # 關節點在腳趾根部附近，鞋尖再往前一點
    x = np.arange(n) / fps * body.hz
    return np.interp(x, np.arange(len(y)), y), np.hypot(np.interp(x, np.arange(len(y)), body.sd[:, 1]), 0.2)


def paddle_hands(bodies: dict[int, Body], P: np.ndarray, cam: np.ndarray, traj: np.ndarray, kink: np.ndarray, fps: float) -> dict[int, str]:
    """每位球員哪隻手拿拍：球在手邊轉向時，離哪隻手近。kink：每一幀的折點強度。"""
    f = np.where(np.isfinite(traj[:, 0]) & (cam >= 0) & (kink > 8))[0]
    f = np.array([g for g in f if kink[g] >= kink[max(0, g - 2):g + 3].max()], int)
    out = {}
    for p, b in bodies.items():
        votes = {}
        for h in "lr":
            pad = Body(b.hz, paddle(b, h)[:, None], b.scale).at(f / fps, 0) if len(f) else np.zeros((0, 3))
            v = 0.0
            for g, q in zip(f, pad):
                if np.isfinite(q[0]):
                    M = P[cam[g]]
                    o = -np.linalg.solve(M[:, :3], M[:, 3])
                    d = np.linalg.solve(M[:, :3], np.array([*traj[g], 1.0]))
                    d /= np.linalg.norm(d)
                    v += np.exp(-0.5 * np.linalg.norm((q - o) - ((q - o) @ d) * d) ** 2 / 0.8**2)
            votes[h] = v
        out[p] = "l" if votes["l"] > 1.25 * votes["r"] + 0.5 else "r"
    return out


def swing(body: Body, hand: str, n: int, fps: float, P: np.ndarray, cam: np.ndarray) -> dict[str, np.ndarray]:
    """每個時間格球拍的位置 (n, 3)、標準差 (n, 3)，以及「看起來正在揮拍嗎」的代價 (n,)。"""
    pad = paddle(body, hand)
    t = np.arange(n) / fps
    pos = Body(body.hz, pad[:, None], body.scale).at(t, 0)
    v = np.full(len(pad), np.nan)
    v[1:-1] = np.linalg.norm(pad[2:] - pad[:-2], axis=1) * body.hz / 2
    v = np.nanmax(np.stack([np.r_[v[1:], np.nan], v, np.r_[np.nan, v[:-1]]] + [np.zeros(len(v))]), axis=0)
    v = np.interp(t * body.hz, np.arange(len(v)), v)
    # 真實轉播量到的手速：擊球瞬間約 18 ft/s，沒在打的人約 4.5 ft/s（對數常態）
    lv = np.log(np.maximum(v, 0.5))
    llr = (0.22 - 0.0) + 0.47 - (lv - 2.89) ** 2 / 0.5 + (lv - 1.5) ** 2 / 1.28
    cost = 0.7 * (2.0 - np.clip(np.where(lv > 2.89, 2.0, llr), -3.5, 2.0))
    sd = np.full((n, 3), 0.9)
    for k in range(len(P)):  # 沿著視線方向（深度）比較不準
        o = -np.linalg.solve(P[k][:, :3], P[k][:, 3])
        m = (cam == k) & np.isfinite(pos[:, 0])
        d = pos[m] - o
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        sd[m] = np.sqrt(0.9**2 + (1.5 * d) ** 2)
    return {"pos": pos, "sd": sd, "cost": cost}


def outfit(w) -> list | None:
    """看了好幾次的穿著 (S, 4, 3) → 帽子或頭髮、上衣、褲子、鞋子各一組 [L, a, b, 分散程度, 看了幾次]，看不清楚的是 None。"""
    if w is None or not len(w):
        return None
    out = []
    for q in np.asarray(w, float).transpose(1, 0, 2):
        q = q[np.isfinite(q[:, 0])]
        mid = np.median(q, axis=0) if len(q) >= 4 else None
        out.append(None if mid is None else [*np.round(mid, 1).tolist(), round(float(1.4826 * np.median(np.linalg.norm(q - mid, axis=1))), 1), len(q)])
    return out if any(out) else None


def swatch(lab) -> str | None:
    """[L, a, b, …] → #rrggbb，畫小人圖示用；None 就是 None。"""
    if lab is None or not np.isfinite(lab[0]):
        return None
    y = (lab[0] + 16) / 116
    f = np.array([y + lab[1] / 500, y, y - lab[2] / 200])
    xyz = np.where(f > 6 / 29, f**3, (f - 16 / 116) / 7.787) * [0.9505, 1.0, 1.089]
    c = np.clip(xyz @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.2040], [-0.4986, 0.0415, 1.0570]]), 0, 1)
    c = np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    return "#%02x%02x%02x" % tuple(int(round(255 * v)) for v in c)


def pack(bodies: dict[int, Body], hands: dict[int, str], fitted: bool = False) -> dict:
    """存進 replay.json 的格式：int16（0.01 ft），NaN = −32768。fitted：是 motion.refine() 解出來的動作（骨頭長度固定、腳不滑），動畫可以照著擺。"""
    import base64

    out = {"hz": next(iter(bodies.values())).hz if bodies else 25.0, "joints": JOINTS, "unit_ft": 0.01, **({"fit": 1} if fitted else {}), "players": {}}
    for p, b in bodies.items():
        q = np.where(np.isfinite(b.joints), np.clip(np.round(b.joints * 100), -32000, 32000), -32768).astype("<i2")
        out["players"][str(p)] = {"hand": hands.get(p, "r"), "scale": round(b.scale, 3), "n": len(q), "data": base64.b64encode(q.tobytes()).decode()}
    return out
