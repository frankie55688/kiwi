"""球員的 3D 骨架。

每位球員各自裁切出來，用 BlazePose 的骨架模型（Apache-2.0，直接由 OpenCV 執行）得到 33 個關節的影像位置，
以及以骨盆為中心、公尺為單位的 3D 姿勢；再用相機參數和「腳踩在地上」這件事，換算成球場座標。
裁切範圍由追蹤結果決定，所以兩個人重疊時也不會看錯人。

用途：手（球拍）的位置決定誰在擊球、擊球點有多遠；3D 回放裡的人偶照著真人的動作動。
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
        lm = out[195].reshape(39, 5)[:33]
        p = out[1][0]
        sig = 1 / (1 + np.exp(-np.clip(lm[:, 3:], -30, 30)))
        return np.column_stack([lm[:, :2], sig]), out[117].reshape(39, 3)[:33].copy(), float(p if 0 <= p <= 1 else 1 / (1 + np.exp(-p)))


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


def detect(info: video.VideoInfo, trk, spans: list[tuple[int, int]], hz: float = 25.0, kind: str = "full", workers: int | None = None,
           progress=None) -> dict[int, RawPose]:
    """在 spans（幀的範圍）裡，每秒 hz 次估計每位球員的骨架。"""
    from .vision import make_pool

    landmark_model(kind)  # 先下載好，避免每個工作行程各下載一次
    step = max(1, int(round(trk.fps / hz)))
    want = np.zeros(trk.n, bool)
    for a, b in spans:
        want[max(0, a):b + 1] = True
    want &= trk.cam >= 0
    due = np.where(want)[0]
    out = {p: [] for p in trk.boxes}
    if len(due) == 0:
        return {}
    keys = {p: np.array(sorted(k)) for p, k in trk.kps.items()}
    workers = workers or min(8, os.cpu_count() or 1)
    pool, jobs, last = make_pool(workers, (kind,), _init_net), deque(), -10**9
    tell = progress or (lambda f: None)
    meta, crops = [], []

    def collect(k):
        while len(jobs) > k:
            who, res = jobs.popleft()
            for (g, p, M, ang), (lm, w, s) in zip(who, res.result()):
                ca, sa = np.cos(ang), np.sin(ang)  # 裁切時轉正的角度轉回來
                w = np.column_stack([ca * w[:, 0] - sa * w[:, 1], sa * w[:, 0] + ca * w[:, 1], w[:, 2]])
                out[p].append((g, np.column_stack([to_image(lm, M), lm[:, 2:]]), w, s))
            tell(min(1.0, who[-1][0] / max(due[-1], 1)))

    try:
        for g, frame, dup in video.frames(info):
            if g > due[-1]:
                break
            if g >= trk.n or not want[g] or trk.dup[g] or g - last < step:
                continue
            last = g
            H = trk.moves.get(g)
            for p, boxes in trk.boxes.items():
                if not np.isfinite(boxes[g, 0]):
                    continue
                kp = _keypoints(trk.kps[p], keys[p], g, trk.cam, int(0.25 * trk.fps)) if p in trk.kps and len(keys[p]) else None
                cx, cy, side, ang = crop_box(boxes[g], kp)
                M = crop_matrix(cx, cy, side, ang)
                if H is None:
                    crop = cut(frame, M)
                else:
                    crop = cv2.warpPerspective(frame, np.vstack([M, [0, 0, 1]]) @ H, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
                meta.append((g, p, M, ang)), crops.append(crop)
            if len(crops) >= 24:
                jobs.append((meta, pool.submit(_run, np.stack(crops))))
                meta, crops = [], []
                collect(3 * workers)
        if crops:
            jobs.append((meta, pool.submit(_run, np.stack(crops))))
        collect(0)
    finally:
        pool.shutdown(cancel_futures=True)
    return {p: RawPose(np.array([r[0] for r in v]), np.array([r[1] for r in v], np.float32), np.array([r[2] for r in v], np.float32),
                       np.array([r[3] for r in v], np.float32)) for p, v in out.items() if len(v) >= 5}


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
    """一個瞬間：骨架 + 相機 → (骨盆的球場座標, 各關節相對骨盆的位移 (33, 3) ft, 體型)。uv：去除鏡頭變形的影像座標。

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
    for _ in range(4):
        dep = np.full(len(u), 60.0) if C is None else np.maximum((C + s * V1) @ r3 + P[2, 3], 3.0)
        rows, rhs = [], []
        for k in range(2):
            a = P[k, :3] - u[:, k:k + 1] * r3
            q = w / dep
            rows.append(np.column_stack([a * q[:, None], (a * V1).sum(1) * q]))
            rhs.append((u[:, k] * P[2, 3] - P[k, 3]) * q)
        rows += [np.array([[0, 0, 1.0, low]]) / 0.12, np.array([[0, 0, 0, 1.0]]) / s_sd]
        rhs += [np.array([0.06 / 0.12]), np.array([s0 / s_sd])]
        A, b = np.vstack(rows), np.concatenate(rhs)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        C, s = sol[:3], float(np.clip(sol[3], 0.6, 1.5))
        n = len(u)
        r = (A @ sol - b)[:2 * n].reshape(2, n)
        w = np.clip(vis[_USE], 0.02, 1.0) / sig / np.sqrt(1 + (r**2).sum(0) / 6.0)  # 對不上的關節降低權重
    return C, s * V, s


def _smooth(t: np.ndarray, v: np.ndarray, w: np.ndarray, at: np.ndarray, h: float, order: int, max_gap: float) -> np.ndarray:
    """不等間隔樣本 (t, v) → 在 at 這些時刻的局部加權多項式擬合；離最近的樣本太遠就是 NaN。"""
    out = np.full((len(at),) + v.shape[1:], np.nan)
    flat = v.reshape(len(v), -1)
    for m, tau in enumerate(at):
        a, b = np.searchsorted(t, [tau - 3 * h, tau + 3 * h])
        near = np.abs(t[a:b] - tau)
        if b - a < 2 or near.min() > max_gap:
            continue
        x = (t[a:b] - tau) / h
        k = w[a:b] * np.exp(-0.5 * x**2)
        A = np.vander(x, order + 1, increasing=True) if b - a > order + 2 and np.ptp(x) > 1.5 else np.ones((b - a, 1))
        M = (A * k[:, None]).T @ A + 1e-6 * np.eye(A.shape[1])
        out[m] = np.linalg.solve(M, (A * k[:, None]).T @ flat[a:b])[0].reshape(v.shape[1:])
    return out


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
         delays: np.ndarray | None = None, seconds: float | None = None, hz: float = 25.0) -> dict[int, Body]:
    """逐幀骨架 → 球場座標的連續動作（各機位的延遲已經對齊、已平滑）。cam：原始影片每一幀的機位。"""
    delays = np.zeros(len(cams)) if delays is None else delays
    out = {}
    for p, r in raw.items():
        k = cam[r.frame]
        t = (r.frame - delays[k]) / fps
        good = np.where((r.score > 0.5) & (k >= 0))[0]
        if len(good) < 5:
            continue
        uv = np.stack([courts[k[i]].undistort(r.lm[i, :, :2]) for i in good])
        h = np.array([np.ptp(boxes[p][r.frame[i], 1::2]) for i in good])
        C, V, s0, sd = None, None, 1.0, 0.25
        for _ in range(2):  # 第一輪估計體型，第二輪固定下來
            fit = [place(cams[k[i]].P, uv[m], r.lm[i, :, 2], r.world[i].astype(float), h[m], s0, sd) for m, i in enumerate(good)]
            s0, sd = float(np.median([f[2] for f in fit])), 0.03
        C, V = np.array([f[0] for f in fit]), _joints(np.array([f[1] for f in fit]))
        o = np.argsort(t[good], kind="stable")
        tt, C, V, w = t[good][o], C[o], V[o], np.clip(r.score[good][o], 0.05, 1.0)
        med = np.array([np.median(C[max(0, i - 6):i + 7], axis=0) for i in range(len(C))])
        w = w * np.where(np.linalg.norm((C - med)[:, :2], axis=1) > 3.0, 0.02, 1.0)  # 跳到別的地方去的：多半看錯人
        at = np.arange(0, int(np.ceil((seconds or tt[-1]) * hz)) + 1) / hz
        root = _smooth(tt, C, w, at, 0.09, 2, 0.35)
        J = root[:, None] + _smooth(tt, V, w, at, 0.045, 2, 0.35)
        out[p] = Body(hz, _plant(J, hz), s0)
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


def pack(bodies: dict[int, Body], hands: dict[int, str]) -> dict:
    """存進 replay.json 的格式：int16（0.01 ft），NaN = −32768。"""
    import base64

    out = {"hz": next(iter(bodies.values())).hz if bodies else 25.0, "joints": JOINTS, "unit_ft": 0.01, "players": {}}
    for p, b in bodies.items():
        q = np.where(np.isfinite(b.joints), np.clip(np.round(b.joints * 100), -32000, 32000), -32768).astype("<i2")
        out["players"][str(p)] = {"hand": hands.get(p, "r"), "scale": round(b.scale, 3), "n": len(q), "data": base64.b64encode(q.tobytes()).decode()}
    return out
