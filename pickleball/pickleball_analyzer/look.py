"""細看一分：每一張畫面的鏡頭參數、球可能在哪裡、場上的人在哪裡。這是最花時間的一步，結果存起來，之後怎麼判斷可以重算。

  1. 每秒看約 30 張，縮成寬 960。
  2. follow.py：鏡頭在哪裡、朝哪裡、拉多近。每秒 10 次，中間的內插（鏡頭轉得很平順）；切鏡頭的那一刻是每一張都看。
  3. eye.py：球的候選，看得到球場的每一張。
  4. 姿勢模型：場上的人和關節，每秒 10 次。

2、3、4 同時做：主要的執行緒讀影片、對球場線，其他的執行緒跑兩個神經網路。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import fast, follow
from .board import Face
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
    support: np.ndarray  # (n,) 球場線對得上幾成（橫過球場的線不夠多，就打折）
    take: np.ndarray  # (n,) 第幾個連續鏡頭
    ball: np.ndarray  # (m, 4) 第幾張、x、y、分數
    people: np.ndarray  # (k, 57) 第幾張、外框 4、分數、17 個關節 × 3
    by: str = ""  # 用什麼看的：處理器或哪一張顯卡
    off: np.ndarray | None = None  # (n,) 計分板不在畫面上

    @property
    def fps(self) -> float:
        return 1.0 / float(np.median(np.diff(self.t))) if len(self.t) > 2 else 30.0

    def live(self) -> np.ndarray:
        """每一張是不是現場畫面。重播、廣告、過場一定會切鏡頭，所以整個鏡頭一起看：幾乎從頭到尾都沒有計分板的才是。"""
        if self.off is None or self.off.mean() > 0.7:  # 這一分從頭到尾都沒有：是這一段沒有顯示計分板，不是重播
            return np.ones(len(self.t), bool)
        return (np.bincount(self.take, self.off) / np.maximum(np.bincount(self.take), 1) < 0.8)[self.take]

    def save(self, path: str):
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(f, **{k: np.asarray(v) for k, v in self.__dict__.items() if v is not None})
        os.replace(path + ".tmp", path)  # 存到一半被關掉，不會留下壞的檔案

    @classmethod
    def load(cls, path: str) -> "Raw":
        with np.load(path) as d:
            q = {k: d[k] for k in d.files}
        return cls(**{**q, "size": tuple(int(v) for v in q["size"]), "by": str(q.get("by", ""))})


def available() -> bool:
    """這台電腦能不能細看：找球的權重檔要在，兩個網路也要有辦法跑（fast.py，或 PyTorch 和 ultralytics）。"""
    from importlib.util import find_spec

    from . import eye
    from .players import CACHE

    ball = eye.weights()
    return ball is not None and (fast.ready(ball) and fast.ready(os.path.join(CACHE, POSE)) or all(find_spec(p) for p in ("torch", "ultralytics")))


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

    def __init__(self, dev: str = "cpu", plain: bool = False):
        """plain：一定用 PyTorch。"""
        from .players import CACHE, model_file, pose

        self.dev = dev
        self.quick = fast.load(os.path.join(CACHE, POSE)) if dev == "cpu" and not plain else None
        self.net = None if self.quick else pose(model_file(POSE))

    def find(self, im: np.ndarray) -> np.ndarray:
        """一張畫面 → (k, 56)：外框 4、分數、17 個關節 × 3，這張畫面的座標。"""
        if self.quick:
            x, was = fast.fit(im)
            return fast.people(self.quick(x)[0], was, im.shape[1::-1])
        r = self.net.predict(np.ascontiguousarray(im), classes=[0], conf=fast.SCORE, iou=fast.OVERLAP, imgsz=int(np.ceil(max(im.shape[:2]) / 32)) * 32, verbose=False,
                             device=self.dev)[0]
        return np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy().reshape(-1, 51)]) if len(r.boxes) else np.zeros((0, 56))

    def __call__(self, frame: np.ndarray, th: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """frame：原始大小的畫面；th、size：小畫面的相機參數和大小。→ (k, 56)：外框 4、分數、17 個關節 × 3，小畫面的座標。"""
        most, out = frame.shape[1] / size[0], []
        for box, k in halves(th, size, most):
            x0, y0, x1, y1 = np.round(box * most).astype(int)
            im = frame[y0:y1, x0:x1]
            if k < 0.95 * most:
                im = cv2.resize(im, None, fx=k / most, fy=k / most, interpolation=cv2.INTER_AREA)
            q = self.find(im)
            z, off = im.shape[1] / (x1 - x0) * most, np.array([x0, y0]) / most
            kp = q[:, 5:].reshape(-1, 17, 3)
            kp[..., :2] = kp[..., :2] / z + off
            out.append(np.column_stack([q[:, :4] / z + np.r_[off, off], q[:, 4], kp.reshape(-1, 51)]))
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


class Helper:
    """在背景做一種工作。排隊的最多 most 件，再多就等（畫面很大，記憶體會爆）。結果照交代的順序。"""

    def __init__(self, do, most: int, pool: ThreadPoolExecutor):
        self.do, self.room, self.jobs, self.pool, self.bad = do, threading.Semaphore(most), [], pool, False

    def give(self, *what):
        self.room.acquire()
        if self.bad:
            self.results()  # 前面的出錯了：馬上停，不用等整分看完
        self.jobs.append(self.pool.submit(self._run, what))

    def _run(self, what):
        try:
            return self.do(*what)
        except BaseException:
            self.bad = True
            raise
        finally:
            self.room.release()

    def results(self) -> list:
        return [j.result() for j in self.jobs]


class Balls:
    """哪幾張要找球：看得到球場的。每一張要和前後各一張一起看，所以留著最近的幾張小畫面。"""

    def __init__(self, cam: follow.Follower, eye: Helper, many: int):
        self.cam, self.eye, self.many = cam, eye, many
        self.near: dict[int, np.ndarray] = {}  # 第幾張 → 小畫面
        self.wait: deque = deque()  # 還不知道看不看得到球場的：(第幾張, 照哪一張的鏡頭)
        self.run: list[int] = []  # 要找球、還沒交出去的，連續的幾張
        self.n = 0

    def feed(self, frame: np.ndarray):
        self.near[self.n] = frame
        self.wait.append((self.n, self.cam.keys[-1]))
        self.n += 1
        self._sort(self.n - 2)

    def _sort(self, last: int):
        while self.wait and self.wait[0][0] <= last and self.cam.settled(self.wait[0][1]):
            i, key = self.wait.popleft()
            if self.run and (self.cam.th[key] is None or self.run[-1] != i - 1):
                self._give()
            if self.cam.th[key] is not None:
                self.run.append(i)
                if len(self.run) == self.many:
                    self._give()
        first = min([*self.run[:1], *(i for i, _ in list(self.wait)[:1]), self.n]) - 1
        for i in [i for i in self.near if i < first]:
            del self.near[i]

    def _give(self):
        a, b = self.run[0], self.run[-1]
        self.eye.give(a, [self.near[min(max(i, 0), self.n - 1)] for i in range(a - 1, b + 2)])
        self.run = []

    def end(self):
        self.cam._soft = []  # 影片沒有了，不會再往回補
        self._sort(self.n - 1)
        if self.run:
            self._give()


class _Known:
    """已經知道鏡頭在哪裡：和 follow.Follower 一樣給 Balls 用。"""

    def __init__(self, th: np.ndarray):
        self.th, self.keys, self._soft = [q if np.isfinite(q[0]) else None for q in th], [], []

    def settled(self, key: int) -> bool:
        return True


class Looker:
    """模型只載入一次，一分一分看。"""

    def __init__(self, dev: str | None = None, own: str | None = None):
        """own：用這一場自己練過的認球權重（learn.py），不用原來的。"""
        from . import eye

        self.dev, self.own = dev or eye.device(), own
        self.eye, self.people, self.library = eye.Eye(own, self.dev), People(self.dev), follow.Library()
        quick = bool(self.eye.quick and self.people.quick)
        self.by = eye.named(self.dev, quick)
        self.hands = max(os.cpu_count() or 1, 2) if quick else 0  # 幾個執行緒一起跑網路

    def _balls(self, first: int, frames: list[np.ndarray]) -> list[np.ndarray]:
        return [np.column_stack([np.full(len(q), first + k), q]) for k, q in enumerate(self.eye(frames))]

    def _crowd(self, n: int, big: np.ndarray, th: np.ndarray, size) -> np.ndarray:
        q = self.people(big, th, size)
        return np.column_stack([np.full(len(q), n), q])

    def again(self, old: Raw, path: str, a: float, b: float, fps: float, shape: tuple[int, int], tell=None) -> Raw:
        """看過的一分只重新找球（換了認球的權重）；鏡頭、球員照用。"""
        pool, n = ThreadPoolExecutor(self.hands or 1), 0
        eye = Helper(self._balls, 3 + self.hands, pool)
        near = Balls(_Known(old.th), eye, BATCH.get(self.dev, 4))
        try:
            for n, (at, big) in enumerate(frames(path, a, b, max(1, round(fps / 30)), shape), 1):
                if n > len(old.t):
                    break
                near.cam.keys.append(n - 1)
                near.feed(cv2.resize(big, old.size, interpolation=cv2.INTER_AREA) if big.shape[1] != old.size[0] else big)
                if tell and n % 15 == 0:
                    tell((at - a) / max(b - a, 0.1))
            near.end()
            if n < len(old.t):
                raise ValueError("影片和上次看的時候不一樣長")
            return replace(old, ball=np.vstack([np.zeros((0, 4)), *(q for r in eye.results() for q in r)]).astype(np.float32), by=self.by)
        finally:
            pool.shutdown(cancel_futures=True)

    def __call__(self, path: str, a: float, b: float, fps: float, shape: tuple[int, int], tell=None, board: str | None = None) -> Raw:
        """a–b：影片的第幾秒。fps、shape：影片的幀率和大小。board：計分板平常的樣子（board.Face 的檔案），用來認出重播。"""
        skip, size = max(1, round(fps / 30)), (follow.WIDTH, int(round(follow.WIDTH * shape[1] / shape[0] / 2)) * 2)
        cam, t = follow.Follower(self.library), []
        pools = [ThreadPoolExecutor(self.hands)] * 2 if self.hands else [ThreadPoolExecutor(1), ThreadPoolExecutor(1)]  # PyTorch：一個網路一次只能一個執行緒用
        eye, crowd = Helper(self._balls, 3 + self.hands, pools[0]), Helper(self._crowd, 6 + self.hands, pools[1])
        balls = Balls(cam, eye, BATCH.get(self.dev, 4))
        face, off = Face.load(board) if board else None, []
        try:
            for n, (at, big) in enumerate(frames(path, a, b, skip, shape)):
                f = cv2.resize(big, size, interpolation=cv2.INTER_AREA) if big.shape[1] != size[0] else big
                cam.feed(f, n % EVERY == 0)
                if face:
                    off.append(not face.there(big) if n % EVERY == 0 else off[-1])
                if n % EVERY == 0 and cam.th[-1] is not None:
                    crowd.give(n, big, cam.th[-1], size)
                balls.feed(f)
                t.append(at)
                if tell and n % 15 == 0:
                    tell((at - a) / max(b - a, 0.1))
            balls.end()
            seen = lambda q, k: np.vstack([np.zeros((0, k)), *q]).astype(np.float32)  # noqa: E731
            return Raw(np.array(t), size, *cam.result(), seen([q for r in eye.results() for q in r], 4), seen(crowd.results(), 57), self.by, np.array(off, bool) if face else None)
        finally:
            for p in pools:
                p.shutdown(cancel_futures=True)
