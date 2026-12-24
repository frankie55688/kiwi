"""瀏覽器版的 cv2：把這個專案用到的函式轉給 cvlite.wasm（由 OpenCV 編譯而來）。

參數與回傳值和 opencv-python 相同，所以分析程式不必為瀏覽器改寫。
JavaScript 端要先放好 `_cvlite` 模組：run(編號, 輸入個數)、fetch(輸出個數)、text()，以及 desc／par 兩塊共用的緩衝區位址。
"""
import numpy as np

import _cvlite

_D, _P = np.zeros(32, np.int32), np.zeros(32, np.float64)  # 矩陣描述 (位址, 列, 行, 型別)、數值參數；兩邊共用
_cvlite.share(_D.__array_interface__["data"][0], _P.__array_interface__["data"][0])
_DEPTH = {"u1": 0, "i1": 1, "u2": 2, "i2": 3, "i4": 4, "f4": 5, "f8": 6}
_TYPE = [np.uint8, np.int8, np.uint16, np.int16, np.int32, np.float32, np.float64]

INTER_NEAREST, INTER_LINEAR, INTER_CUBIC, INTER_AREA, INTER_LANCZOS4 = range(5)
BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101 = range(5)
BORDER_DEFAULT = 4
COLOR_BGR2BGRA, COLOR_BGRA2BGR, COLOR_BGR2RGB, COLOR_RGB2BGR, COLOR_BGR2GRAY, COLOR_BGR2LAB = 0, 1, 4, 4, 6, 44
COLOR_RGBA2BGR = 3
CV_8U, CV_32S, CV_32F, CV_64F = 0, 4, 5, 6
MORPH_ERODE, MORPH_DILATE, MORPH_OPEN, MORPH_CLOSE, MORPH_GRADIENT, MORPH_TOPHAT, MORPH_BLACKHAT = range(7)
MORPH_RECT, MORPH_CROSS, MORPH_ELLIPSE = range(3)
CMP_EQ, CMP_GT, CMP_GE, CMP_LT, CMP_LE, CMP_NE = range(6)
DIST_L2 = 2
LSD_REFINE_NONE, LSD_REFINE_STD, LSD_REFINE_ADV = range(3)
RANSAC = 8
TERM_CRITERIA_COUNT, TERM_CRITERIA_MAX_ITER, TERM_CRITERIA_EPS = 1, 1, 2
KMEANS_RANDOM_CENTERS, KMEANS_USE_INITIAL_LABELS, KMEANS_PP_CENTERS = 0, 1, 2
OPTFLOW_USE_INITIAL_FLOW = 4


class error(Exception):
    pass


def _call(op, mats, *par):
    """→ (輸出陣列, 數值結果)"""
    keep = [m if m.flags.c_contiguous else np.ascontiguousarray(m) for m in map(np.asarray, mats)]
    for k, m in enumerate(keep):
        ch = m.shape[2] if m.ndim == 3 else 1
        _D[4 * k:4 * k + 4] = m.__array_interface__["data"][0], m.shape[0], m.shape[1] if m.ndim > 1 else 1, _DEPTH[m.dtype.str[1:]] + 8 * (ch - 1)
    if par:
        _P[:len(par)] = par
    n = _cvlite.run(op, len(keep))
    if n < 0:
        raise error(_cvlite.text())
    out = []
    for k in range(n):
        _, r, c, t = _D[4 * k:4 * k + 4].tolist()
        out.append(np.empty((r, c) if t < 8 else (r, c, (t >> 3) + 1), _TYPE[t & 7]))
    if n:
        for k, m in enumerate(out):
            _D[4 * k] = m.__array_interface__["data"][0]
        _cvlite.fetch(n)
    return out, _P


def _pts(p, dtype=np.float32):
    """點 (N, 2) 或 (N, 1, 2) → (N, 1, 2)"""
    return np.asarray(p, dtype).reshape(-1, 1, 2)


def _scalar(v):
    v = np.atleast_1d(np.asarray(v, float)).ravel()[:4]
    return [*v, *[0.0] * (4 - len(v))]


def setNumThreads(n):
    pass


def setRNGSeed(seed):
    _call(35, (), seed)


def resize(src, dsize, fx=0, fy=0, interpolation=INTER_LINEAR):
    w, h = dsize or (0, 0)
    return _call(0, (src,), w, h, fx, fy, interpolation)[0][0]


def cvtColor(src, code):
    return _call(1, (src,), code)[0][0]


def GaussianBlur(src, ksize, sigmaX):
    return _call(2, (src,), *ksize, sigmaX)[0][0]


def Sobel(src, ddepth, dx, dy, ksize=3):
    return _call(3, (src,), ddepth, dx, dy, ksize)[0][0]


def warpPerspective(src, M, dsize, flags=INTER_LINEAR, borderMode=BORDER_CONSTANT):
    return _call(4, (src,), *np.asarray(M, float).ravel(), *dsize, flags, borderMode)[0][0]


def warpAffine(src, M, dsize, flags=INTER_LINEAR, borderMode=BORDER_CONSTANT):
    return _call(5, (src,), *np.asarray(M, float).ravel(), *dsize, flags, borderMode)[0][0]


def remap(src, map1, map2, interpolation, borderMode=BORDER_CONSTANT):
    return _call(6, (src, map1, map2), interpolation, borderMode)[0][0]


def morphologyEx(src, op, kernel):
    return _call(7, (src, kernel), op)[0][0]


def dilate(src, kernel):
    return _call(8, (src, kernel))[0][0]


def connectedComponentsWithStats(image, connectivity=8):
    (labels, stats, centers), r = _call(9, (image,), connectivity)
    return int(r[0]), labels, stats, centers


def absdiff(a, b):
    return _call(10, (a, b))[0][0]


def max(a, b):
    return _call(11, (a, b))[0][0]


def min(a, b):
    return _call(12, (a, b))[0][0]


def compare(a, value, op):
    return _call(13, (a,), value, op)[0][0]


def inRange(src, lo, hi):
    return _call(14, (src,), *_scalar(lo), *_scalar(hi))[0][0]


def bitwise_and(a, b):
    return _call(15, (a, b))[0][0]


def bitwise_or(a, b):
    return _call(16, (a, b))[0][0]


def bitwise_not(a):
    return _call(17, (a,))[0][0]


def distanceTransform(src, distanceType, maskSize):
    return _call(19, (src,), distanceType, maskSize)[0][0]


class createLineSegmentDetector:
    def __init__(self, refine=LSD_REFINE_STD):
        self.refine = refine

    def detect(self, image):
        out = _call(20, (image,), self.refine)[0]
        return (out[0].reshape(-1, 1, 4) if out else None,)


def goodFeaturesToTrack(image, maxCorners, qualityLevel, minDistance, blockSize=3):
    out, _ = _call(21, (image,), maxCorners, qualityLevel, minDistance, blockSize)
    return out[0].reshape(-1, 1, 2) if out else None


def calcOpticalFlowPyrLK(prev, cur, pts, nextPts, winSize=(21, 21), maxLevel=3, criteria=(3, 30, 0.01), flags=0):
    mats = (prev, cur, _pts(pts)) + ((_pts(nextPts),) if nextPts is not None else ())
    (q, ok, err), _ = _call(22, mats, *winSize, maxLevel, *criteria, flags)
    return q.reshape(-1, 1, 2), ok.reshape(-1, 1), err.reshape(-1, 1)


def phaseCorrelate(a, b, window):
    _, r = _call(23, (a, b, window))
    return (float(r[0]), float(r[1])), float(r[2])


def createHanningWindow(winSize, type):
    return _call(24, (), *winSize, type)[0][0]


def estimateAffinePartial2D(src, dst, method=RANSAC, ransacReprojThreshold=3.0, maxIters=2000):
    out, _ = _call(25, (_pts(src), _pts(dst)), method, ransacReprojThreshold, maxIters)
    return (out[0], out[1]) if out else (None, None)


def findHomography(src, dst, method=0, ransacReprojThreshold=3.0):
    out, _ = _call(26, (_pts(src), _pts(dst)), method, ransacReprojThreshold)
    return (out[0], out[1]) if out else (None, None)


def perspectiveTransform(src, M):
    src = np.asarray(src)
    return _call(27, (src, np.asarray(M, float)))[0][0].reshape(src.shape)


def kmeans(data, K, bestLabels, criteria, attempts, flags):
    (labels, centers), r = _call(28, (data,), K, *criteria, attempts, flags)
    return float(r[0]), labels, centers


def convexHull(points):
    p = np.asarray(points)
    return _call(29, (_pts(p, np.int32 if p.dtype.kind == "i" else np.float32),))[0][0].reshape(-1, 1, 2)


def fillPoly(img, pts, color):
    img[...] = _call(30, (img, *[_pts(p, np.int32) for p in pts]), *_scalar(color))[0][0].reshape(img.shape)
    return img


def line(img, pt1, pt2, color, thickness=1):
    img[...] = _call(31, (img,), *pt1, *pt2, *_scalar(color), thickness)[0][0].reshape(img.shape)
    return img


def getStructuringElement(shape, ksize):
    return _call(32, (), shape, *ksize)[0][0]


def getPerspectiveTransform(src, dst):
    M = _call(33, (_pts(src), _pts(dst)))[0][0]
    return M / M[2, 2]


def Rodrigues(src):
    src = np.asarray(src, float)
    return _call(34, (src.reshape(-1, 1) if src.size == 3 else src,))[0][0], None


def nearest_color(image, centers):
    """每個像素到最近一個代表色的距離平方。opencv-python 沒有這個函式；瀏覽器裡用它代替 NumPy 會快很多。"""
    return _call(36, (image, np.asarray(centers, np.float32)))[0][0]


def max_difference(a, b):
    """三個通道中最大的差異 max(|a − b|)。同上。"""
    return _call(37, (a, b))[0][0]
