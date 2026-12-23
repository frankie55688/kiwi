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
from .view import View

BALL_FT = 0.243  # 球直徑 74 mm


@dataclass
class Tracks:
    fps: float
    n: int
    size: tuple[int, int]
    ball: np.ndarray  # (n, 2) 參考畫面的影像座標，NaN = 沒看到
    feet: dict[int, np.ndarray]  # 球員 → (n, 2) 球場座標
    boxes: dict[int, np.ndarray]  # 球員 → (n, 4) 影像外框
    dup: np.ndarray = field(repr=False, default=None)  # 沒有新畫面的時間格
    view: np.ndarray = field(repr=False, default=None)  # 這一幀是不是主鏡頭
    moves: dict = field(repr=False, default_factory=dict)  # 相機有移動的幀 → 對齊到參考畫面的 3×3 變換
    color: BallColor | None = None
    detector: str = ""


_S: dict = {}  # 工作行程自己的狀態


def _init(court, view, ball_px, detector, samples):
    cv2.setNumThreads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _S.update(view=view, finder=BallFinder(ball_px), det=None, spec=(detector, court, samples), last=None)


def _learn(burst, gap):
    v, fd, kept, H = _S["view"], _S["finder"], [], None
    for f in burst:
        H = v.align(f, H)
        if H is None and kept:  # 切到別的鏡頭了
            break
        if H is not None:
            kept.append(v.warp(f, H))
    n = len(kept)
    return [fd.moving(kept[i], v.clean, kept[max(i - gap, 0)], kept[min(i + gap, n - 1)]) for i in range(n)] if n > 2 * gap else []


def _detect(batch, color):
    out, v = [], _S["view"]
    for g, frame, people in batch:
        dets, H = None, v.align(frame, _S["last"])
        _S["last"] = H
        if H is None:
            out.append((g, None, None, None))
            continue
        frame = v.warp(frame, H)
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
        out.append((g, _S["finder"](frame, v.clean, color), dets, None if np.array_equal(H, np.eye(3)) else H.astype(np.float32)))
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


def track(info: video.VideoInfo, court: Court, view: View, detector: str = "auto", workers: int | None = None, progress=None,
          people_hz: float = 10.0) -> Tracks:
    """court、view：來自 view.find_view()，座標是縮放到 info.size 的參考畫面。"""
    workers = workers or min(8, os.cpu_count() or 1)
    detector = prepare(detector)
    cam = Camera(court, info.size)
    ppf = [cam.pixels_per_foot(10, y) for y in (0.0, 44.0)]
    ball_px = (BALL_FT * min(ppf), BALL_FT * max(ppf))
    init = (court, view, ball_px, detector, view.samples if detector == "motion" else None)
    pool = make_pool(workers, init)
    tell = progress or (lambda f: None)
    try:
        gap = max(2, int(round(info.fps / 15)))
        learned = [pool.submit(_learn, b, gap) for b in video.bursts(info)]
        color = learn_color([r for j in learned if (r := j.result())], ball_px) or DEFAULT_COLOR
        tell(0.05)
        every = max(1, int(round(info.fps / people_hz)))
        balls, people, repeats, moves = {}, {}, [], {}
        jobs, batch, last_people = deque(), [], -10**9

        def collect(k):
            while len(jobs) > k:
                for g, c, d, H in jobs.popleft().result():
                    if c is None:
                        continue
                    balls[g] = c
                    if H is not None:
                        moves[g] = H
                    if d is not None:
                        people[g] = d
                    tell(min(0.95, 0.05 + 0.9 * g / info.n))

        for g, frame, dup in video.frames(info):
            last = g
            if dup:
                repeats.append(g)
            who = g - last_people >= every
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
    ours = np.array([g in balls for g in range(n)])
    missing = ~ours
    for run in np.split(repeats, np.where(np.diff(repeats) > 1)[0] + 1) if repeats else []:
        if len(run) <= 2:  # 前後都在動，中間卻沒變 → 重複幀，球的位置是舊的；一直沒變則是場上真的沒有東西在動
            missing[run] = True
    if n > 1:  # 重複幀、沒解到的格子：看前後的畫面是不是主鏡頭
        idx = np.where(ours)[0]
        ours |= np.isin(np.arange(n) - 1, idx) & np.isin(np.arange(n) + 1, idx)
    balls = [balls[g] if not missing[g] else none for g in range(n)]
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
                  missing, ours, moves, color, detector)
