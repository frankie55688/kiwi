"""影像 → 球的軌跡 + 球員位置（多核心平行）。

主行程依序解碼影片並分批送出，工作行程各自偵測（每幀找球、每 0.1 秒找人），
最後在主行程用整段影片的資訊一次決定球的軌跡與球員 ID。
"""
from __future__ import annotations

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import video
from .ball import DEFAULT_COLOR, BallColor, BallFinder, learn_color, link, refine_color, scores
from .camera import Camera
from .court import Court
from .players import associate, fill, make_detector, prepare

BALL_FT = 0.243  # 球直徑 74 mm


@dataclass
class Tracks:
    fps: float
    n: int
    size: tuple[int, int]
    ball: np.ndarray  # (n, 2) 原始影像座標，NaN = 沒看到
    feet: dict[int, np.ndarray]  # 球員 → (n, 2) 球場座標
    boxes: dict[int, np.ndarray]  # 球員 → (n, 4) 影像外框
    dup: np.ndarray = field(repr=False, default=None)
    color: BallColor | None = None
    detector: str = ""


_S: dict = {}  # 工作行程自己的狀態


def _init(court, background, ball_px, detector, samples):
    cv2.setNumThreads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _S.update(bg=background, finder=BallFinder(ball_px), det=None, spec=(detector, court, samples))


def _learn(burst, gap):
    n, fd = len(burst), _S["finder"]
    return [fd.moving(burst[i], _S["bg"], burst[max(i - gap, 0)], burst[min(i + gap, n - 1)]) for i in range(n)]


def _detect(batch, color):
    out = []
    for g, frame, people in batch:
        dets = None
        if people:
            if _S["det"] is None:
                kind, court, samples = _S["spec"]
                if kind != "motion":
                    try:
                        import torch

                        torch.set_num_threads(1)
                    except ImportError:
                        pass
                _S["det"] = make_detector(kind, court, samples)
            dets = _S["det"](frame)
        out.append((g, _S["finder"](frame, _S["bg"], color), dets))
    return out


class _Serial:
    """不能開子行程時（瀏覽器、受限環境）的替代品。"""

    def __init__(self, init):
        _init(*init)

    def submit(self, fn, *a):
        r = fn(*a)
        return type("Done", (), {"result": lambda self: r})()

    def shutdown(self, **_):
        pass


def make_pool(workers: int, init):
    if workers > 1 and not mp.current_process().daemon:
        try:
            return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=init)
        except (OSError, ValueError, ImportError):
            pass
    return _Serial(init)


def track(info: video.VideoInfo, court: Court, detector: str = "auto", workers: int | None = None, progress=None,
          people_hz: float = 10.0) -> Tracks:
    """court：已縮放到 info.size 的球場。"""
    workers = workers or min(8, os.cpu_count() or 1)
    detector = prepare(detector)
    cam = Camera(court, info.size)
    ppf = [cam.pixels_per_foot(10, y) for y in (0.0, 44.0)]
    ball_px = (BALL_FT * min(ppf), BALL_FT * max(ppf))
    samples = video.sample(info)
    background = np.median(np.stack(samples), axis=0).astype(np.uint8)
    init = (court, background, ball_px, detector, samples if detector == "motion" else None)
    pool = make_pool(workers, init)
    tell = progress or (lambda f: None)
    try:
        gap = max(2, int(round(info.fps / 15)))
        learned = [pool.submit(_learn, b, gap) for b in video.bursts(info)]
        color = learn_color([j.result() for j in learned], ball_px) or DEFAULT_COLOR
        tell(0.05)
        every = max(1, int(round(info.fps / people_hz)))
        balls, people, seen = {}, {}, set()
        jobs, batch, last_people = deque(), [], -10**9

        def collect(k):
            while len(jobs) > k:
                for g, c, d in jobs.popleft().result():
                    balls[g] = c
                    if d is not None:
                        people[g] = d
                    tell(min(0.95, 0.05 + 0.9 * g / info.n))

        for g, frame, dup in video.frames(info):
            last = g
            if not dup:
                seen.add(g)
            who = g - last_people >= every
            if dup and not who:
                continue
            last_people = g if who else last_people
            batch.append((g, frame, who))
            if len(batch) == 6:
                jobs.append(pool.submit(_detect, batch, color))
                batch = []
                collect(3 * workers)
        if batch:
            jobs.append(pool.submit(_detect, batch, color))
        collect(0)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    n, none = last + 1, np.zeros((0, 10), np.float32)
    missing = np.array([g not in seen for g in range(n)])
    balls = [balls[g] if g in seen and g in balls else none for g in range(n)]
    vmax = 5.2 * max(ppf)  # 近端約 105 mph，以 30 fps 計的每幀位移
    pick = link(balls, [scores(c, color, ball_px) for c in balls], info.fps, vmax, skip=missing)
    color = refine_color(balls, pick, color)
    pick = link(balls, [scores(c, color, ball_px) for c in balls], info.fps, vmax, skip=missing)
    ball = np.full((n, 2), np.nan)
    ok = pick >= 0
    ball[ok] = [balls[g][pick[g], :2] for g in np.where(ok)[0]]
    found = associate(people, court, info.fps)
    filled = {p: fill(t, n, info.fps) for p, t in found.items()}
    tell(1.0)
    return Tracks(info.fps, n, info.size, ball, {p: a for p, (a, _) in filled.items()}, {p: b for p, (_, b) in filled.items()},
                  missing, color, detector)
