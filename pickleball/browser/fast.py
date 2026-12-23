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


def install():
    ball.BallFinder.__call__, ball.BallFinder.moving, view._median = find_ball, find_moving, median
