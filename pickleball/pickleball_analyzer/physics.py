"""把解碼出的球路轉成容易傳輸與重播的形式。

解碼器的飛行模型含二次空氣阻力與旋轉力，網頁端不需要重算物理：
每一段飛行用三次多項式近似（兩端點完全吻合，中間誤差通常小於 0.03 ft）。
"""
from __future__ import annotations

import numpy as np

G_FTPS2 = 32.174  # 重力加速度 (ft/s²)


def cubic(flight, n: int = 25) -> tuple[np.ndarray, float]:
    """回傳 (c, err)：pos(t) = c[0] + c[1]·s + c[2]·s² + c[3]·s³，s = t − t0；err 為最大誤差 (ft)。"""
    T = max(flight.t1 - flight.t0, 1e-3)
    s = np.linspace(0.0, 1.0, n)
    X = flight.pos(flight.t0 + s * T)
    a, d = X[0], X[-1]
    # X(s) = a + (d − a)s + s(1 − s)(α + βs)：兩端點自動成立，只解 α、β
    w = s * (1 - s)
    A = np.column_stack([w, w * s])
    ab, *_ = np.linalg.lstsq(A, X - a - (d - a) * s[:, None], rcond=None)
    err = float(np.abs(a + (d - a) * s[:, None] + A @ ab - X).max())
    c = np.array([a, d - a + ab[0], ab[1] - ab[0], -ab[1]])
    return c / T ** np.arange(4)[:, None], err


def cubic_pos(c, s):
    s = np.asarray(s, float)[..., None]
    c = np.asarray(c, float)
    return c[0] + s * (c[1] + s * (c[2] + s * c[3]))
