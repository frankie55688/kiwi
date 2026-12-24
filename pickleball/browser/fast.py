"""把最花時間的幾步換成合併過的 C++ 版本（cvlite.cpp）：計算方法和原本相同，但整張影像只掃一次，
也不必在 Python 與 WebAssembly 之間來回複製。import 之後呼叫 install()。"""
import cv2
import numpy as np

from pickleball_analyzer import ball, view


def find_ball(self, frame, background, color):
    """= BallFinder.__call__"""
    has = color.floor is not None
    return cv2._call(39, (frame, background), *color.mean, *color.sd, *(color.floor if has else (0, 0, 0)), color.far, self.max_side, self.limit, 1.5 * self.hi, 0, 0, has)[0][0]


def find_moving(self, frame, background, before, after):
    """= BallFinder.moving"""
    return cv2._call(40, (frame, background, before, after, self.kernel), *[0] * 10, self.max_side, self.limit)[0][0]


def median(frames):
    """= view._median"""
    h, w, c = frames[0].shape
    return np.concatenate([cv2._call(41, (np.stack([f[y:y + 64] for f in frames]).reshape(len(frames), -1),))[0][0].reshape(-1, w, c) for y in range(0, h, 64)])


def grow(cands, score, clock, skip, sa, vmax, cfg):
    """= ball._grow"""
    size = np.array([len(c) for c in cands])
    f, k = np.repeat(np.arange(len(cands)), size), np.concatenate([np.arange(q) for q in size])
    s = np.concatenate(score).astype(float)
    keep = np.where((s > -4) & ~skip[f])[0]
    if len(keep) == 0:
        return np.zeros((0, 2)), *(np.zeros(0) for _ in range(4)), np.zeros(len(cands) + 1), np.full(len(cands) + 1, -1)
    rows = np.column_stack([f[keep], np.concatenate(cands)[keep][:, [ball.X, ball.Y]], s[keep]]).astype(float)
    nodes, idle = cv2._call(42, (rows, clock.astype(float)[:, None]), cfg.start, sa, vmax, cfg.max_gap, cfg.turn, cfg.miss, cfg.beam)[0]
    row = nodes[:, 3].astype(int)
    return nodes[:, :2], nodes[:, 2], k[keep][row], f[keep][row], nodes[:, 4].astype(int), idle[:, 0], idle[:, 1].astype(int)


def install():
    ball.BallFinder.__call__, ball.BallFinder.moving, view._median, ball._grow = find_ball, find_moving, median, grow
