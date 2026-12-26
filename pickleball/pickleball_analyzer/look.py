"""細看一分：每一張畫面的鏡頭參數、球可能在哪裡、場上的人在哪裡。這是最花時間的一步，結果存起來，之後怎麼判斷可以重算。

  1. 每秒看約 30 張，縮成寬 960。
  2. follow.py：鏡頭在哪裡、朝哪裡、拉多近。每秒 10 次，中間的內插（鏡頭轉得很平順）；切鏡頭的那一刻是每一張都看。
  3. eye.py：球的候選，每一張。
  4. 姿勢模型：場上的人和關節，每秒 10 次。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from . import follow
from .calibrate import _FLIP, _project
from .players import Detection, _nms

EVERY = 3  # 鏡頭和人：每幾張看一次
FULL, TALL = 1920, 100.0  # 讀進來的畫面最寬多少；給姿勢模型看的人至少多高（像素）
POSE = "yolo26n-pose.pt"
BATCH = {"cpu": 4, "mps": 8, "cuda": 16}


@dataclass
class Raw:
    """一段影片看到的東西。座標都是寬 960 的畫面。"""

    t: np.ndarray  # (n,) 每一張是影片的第幾秒
    size: tuple[int, int]
    th: np.ndarray  # (n, 8) 鏡頭參數；NaN = 看不到球場
    support: np.ndarray  # (n,) 球場線對得上幾成
    take: np.ndarray  # (n,) 第幾個連續鏡頭
    ball: np.ndarray  # (m, 4) 第幾張、x、y、分數
    people: np.ndarray  # (k, 57) 第幾張、外框 4、分數、17 個關節 × 3
    by: str = ""  # 用什麼看的：處理器或哪一張顯卡

    @property
    def fps(self) -> float:
        return 1.0 / float(np.median(np.diff(self.t))) if len(self.t) > 2 else 30.0

    def save(self, path: str):
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in self.__dict__.items()})

    @classmethod
    def load(cls, path: str) -> "Raw":
        with np.load(path) as d:
            q = {k: d[k] for k in d.files}
        return cls(**{**q, "size": tuple(int(v) for v in q["size"]), "by": str(q.get("by", ""))})


def frames(path: str, a: float, b: float, skip: int, shape: tuple[int, int]):
    """影片 a 到 b 秒，每 skip 張給一張：(第幾秒, 原始大小的畫面，最寬 FULL)。一邊解一邊給，不會佔滿記憶體。"""
    w, h = full(shape)
    cmd = [shutil.which("ffmpeg") or "ffmpeg", "-v", "info", "-nostdin", "-nostats", "-ss", f"{max(a, 0):.3f}", "-t", f"{b - max(a, 0):.3f}", "-i", path, "-an",
           "-vf", (f"select='not(mod(n,{skip}))'," if skip > 1 else "") + ("" if (w, h) == tuple(shape) else f"scale={w}:{h}:flags=area,") + "showinfo",
           "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    at: deque = deque()

    def times(stream):
        for line in stream:
            if m := re.search(rb"pts_time:\s*([-\d.]+)", line):
                at.append(float(m[1]) + max(a, 0))

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 22) as p:
        side = threading.Thread(target=times, args=(p.stderr,), daemon=True)
        side.start()
        try:
            while len(raw := p.stdout.read(w * h * 3)) == w * h * 3:
                while not at and side.is_alive():  # 時間和畫面走不同的管線，等它一下
                    side.join(0.001)
                if not at:
                    break
                yield at.popleft(), np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        finally:
            p.kill()
            side.join(2)


def full(shape: tuple[int, int]) -> tuple[int, int]:
    """讀進來的畫面多大：1920 寬以內照原來的。"""
    k = min(1.0, FULL / shape[0])
    return tuple(int(round(v * k / 2)) * 2 for v in shape) if k < 1 else tuple(shape)


def halves(th: np.ndarray, size: tuple[int, int], most: float) -> list[tuple[np.ndarray, float]]:
    """球場的兩個半場各在畫面的哪裡、要放大幾倍，讓那一半最遠的人也有 TALL 像素高：[(x0, y0, x1, y1), 倍率]。

    整張畫面縮小給模型看，遠端的人只剩五六十像素，常常漏掉；分兩半、遠的那一半用原始解析度看，就不會漏。"""
    R, out = cv2.Rodrigues(th[1:4])[0], []
    for y0, y1 in ((-9.0, 22.0), (22.0, 53.0)):
        X = np.array([[x, y, z] for x in np.linspace(-7, 27, 5) for y in np.linspace(y0, y1, 7) for z in (0.0, 7.5)])
        deep = ((X * _FLIP) @ R.T + th[4:7])[:, 2]
        uv = _project(th, X, size)[deep > 4.0]
        if len(uv) < 4:
            continue
        x0, x1 = np.clip([uv[:, 0].min() - 8, uv[:, 0].max() + 8], 0, size[0])
        y0, y1 = np.clip([uv[:, 1].min() - 8, uv[:, 1].max() + 8], 0, size[1])
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        tall = np.exp(th[0]) * 5.8 / float(np.quantile(deep[deep > 4.0], 0.9))
        out.append((np.array([x0, y0, x1, y1]), float(np.clip(TALL / tall, 0.5, most))))
    return out


class People:
    """姿勢模型：場上的人。"""

    def __init__(self, dev: str = "cpu"):
        from .players import model_file, pose

        self.net, self.dev = pose(model_file(POSE)), dev

    def __call__(self, frame: np.ndarray, th: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """frame：原始大小的畫面；th、size：小畫面的相機參數和大小。→ (k, 56)：外框 4、分數、17 個關節 × 3，小畫面的座標。"""
        most, out = frame.shape[1] / size[0], []
        for box, k in halves(th, size, most):
            x0, y0, x1, y1 = np.round(box * most).astype(int)
            im = frame[y0:y1, x0:x1]
            if k < 0.95 * most:
                im = cv2.resize(im, None, fx=k / most, fy=k / most, interpolation=cv2.INTER_AREA)
            r = self.net.predict(np.ascontiguousarray(im), classes=[0], conf=0.15, imgsz=int(np.ceil(max(im.shape[:2]) / 32)) * 32, verbose=False,
                                 device=self.dev)[0]
            if not len(r.boxes):
                continue
            z, off = im.shape[1] / (x1 - x0) * most, np.array([x0, y0]) / most
            kp = r.keypoints.data.cpu().numpy().reshape(-1, 17, 3).copy()
            kp[..., :2] = kp[..., :2] / z + off
            out.append(np.column_stack([r.boxes.xyxy.cpu().numpy() / z + np.r_[off, off], r.boxes.conf.cpu().numpy(), kp.reshape(len(kp), -1)]))
        return np.vstack(out).astype(np.float32) if out else np.zeros((0, 56), np.float32)


def detections(rows: np.ndarray) -> list[Detection]:
    """People 的一張 → 球員偵測（腳的位置用兩個腳踝的中間，離地約 0.3 呎）。"""
    out = []
    for q in rows:
        x1, y1, x2, y2, s = map(float, q[:5])
        d, k = Detection(x1, y1, x2, y2, s), q[5:].reshape(17, 3)
        d.kp = k
        if min(k[15, 2], k[16, 2]) > 0.5:
            d.feet = (float(k[15:17, 0].mean()), float(k[15:17, 1].mean() + 0.055 * (y2 - y1)))
        out.append(d)
    return _nms(out)


class Looker:
    """模型只載入一次，一分一分看。"""

    def __init__(self, dev: str | None = None):
        from . import eye

        self.dev = dev or eye.device()
        self.by = eye.named(self.dev)
        self.eye, self.people, self.library = eye.Eye(dev=self.dev), People(self.dev), follow.Library()

    def __call__(self, path: str, a: float, b: float, fps: float, shape: tuple[int, int], tell=None) -> Raw:
        """a–b：影片的第幾秒。fps、shape：影片的幀率和大小。"""
        skip, size = max(1, round(fps / 30)), (follow.WIDTH, int(round(follow.WIDTH * shape[1] / shape[0] / 2)) * 2)
        many, cam = BATCH.get(self.dev, 4), follow.Follower(self.library)
        t, balls, crowd, hold = [], [], [], []

        def ball(least: int):  # hold 前後兩張只是陪襯
            if len(hold) >= least:
                for i, q in enumerate(self.eye(hold), len(t) - len(hold) + 1):
                    balls.append(np.column_stack([np.full(len(q), i), q]))
                del hold[:-2]

        for n, (at, big) in enumerate(frames(path, a, b, skip, shape)):
            f = cv2.resize(big, size, interpolation=cv2.INTER_AREA) if big.shape[1] != size[0] else big
            cam.feed(f, n % EVERY == 0)
            if n % EVERY == 0 and cam.th[-1] is not None:
                q = self.people(big, cam.th[-1], size)
                crowd.append(np.column_stack([np.full(len(q), n), q]))
            hold += [f, f] if n == 0 else [f]
            t.append(at)
            ball(many + 2)
            if tell and n % 15 == 0:
                tell((at - a) / max(b - a, 0.1))
        if hold:
            hold.append(hold[-1])
            t.append(0.0)
            ball(3)
            t.pop()
        th, sup, take = cam.result()
        return Raw(np.array(t), size, th, sup, take, np.vstack(balls).astype(np.float32) if balls else np.zeros((0, 4), np.float32), np.vstack(crowd).astype(np.float32) if crowd else np.zeros((0, 57), np.float32), self.by)
