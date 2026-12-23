"""由球場單應矩陣推算 3D 針孔相機。

H ~ K [r1 r2 t]。假設主點在影像中心、像素為正方形，就能利用
r1 ⟂ r2、|r1| = |r2| 兩個條件解出焦距 f，再得到完整投影矩陣
P = K [r1 r2 r3 t]。世界座標的 z 軸定義為「離地高度」（向上為正）。
"""
from __future__ import annotations

import numpy as np

from .court import Court


class Camera:
    def __init__(self, court: Court, image_size: tuple[int, int], focal: float | None = None):
        w, h = image_size
        self.court = court
        self.cx, self.cy = w / 2.0, h / 2.0
        T = np.array([[1, 0, self.cx], [0, 1, self.cy], [0, 0, 1.0]])
        A = np.linalg.inv(T) @ court.H
        self.focal = focal if focal is not None else self._estimate_focal(A, w)
        f = self.focal
        M = np.diag([1 / f, 1 / f, 1.0]) @ A
        lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        M = M * lam
        if M[2, 2] < 0:  # 球場必須在相機前方 (t_z > 0)
            M = -M
        r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
        r3 = np.cross(r1, r2)
        r3 /= np.linalg.norm(r3)
        R = np.column_stack([r1, r2, r3])
        center = -np.linalg.solve(R, t)
        if center[2] < 0:  # 讓 z 指向「上方」：相機一定在地面之上
            r3 = -r3
            R = np.column_stack([r1, r2, r3])
            center = -np.linalg.solve(R, t)
        self.K = np.array([[f, 0, self.cx], [0, f, self.cy], [0, 0, 1.0]])
        self.R, self.t, self.center = R, t, center
        self.P = self.K @ np.column_stack([R, t])  # 不含鏡頭變形
        self.lens = court.lens

    @staticmethod
    def _estimate_focal(A: np.ndarray, width: int) -> float:
        a = A
        cands = []
        den1 = a[2, 0] * a[2, 1]
        if abs(den1) > 1e-12:
            f2 = -(a[0, 0] * a[0, 1] + a[1, 0] * a[1, 1]) / den1
            if f2 > 0:
                cands.append((abs(den1), np.sqrt(f2)))
        den2 = a[2, 1] ** 2 - a[2, 0] ** 2
        if abs(den2) > 1e-12:
            f2 = (a[0, 0] ** 2 + a[1, 0] ** 2 - a[0, 1] ** 2 - a[1, 1] ** 2) / den2
            if f2 > 0:
                cands.append((abs(den2), np.sqrt(f2)))
        if not cands:
            return float(width)  # 退而求其次：約 53° 水平視角
        # 以分母大小（數值穩定度）加權
        wts = np.array([c[0] for c in cands])
        fs = np.array([c[1] for c in cands])
        f = float(np.sum(wts * fs) / np.sum(wts))
        return float(np.clip(f, 0.2 * width, 10 * width))

    def project(self, pts3d) -> np.ndarray:
        X = np.asarray(pts3d, dtype=np.float64).reshape(-1, 3)
        Xh = np.hstack([X, np.ones((len(X), 1))]) @ self.P.T
        uv = Xh[:, :2] / Xh[:, 2:3]
        return self.lens.distort(uv) if self.lens else uv

    def on_plane(self, uv, z: float = 0.0) -> np.ndarray:
        """影像座標的視線與高度 z 的水平面的交點 (x, y)。uv 可以是一個點或 (N, 2)。"""
        uv = np.asarray(uv, float)
        q = uv.reshape(-1, 2)
        q = self.lens.undistort(q) if self.lens else q
        H = np.column_stack([self.P[:, 0], self.P[:, 1], self.P[:, 2] * z + self.P[:, 3]])
        h = np.linalg.solve(H, np.column_stack([q, np.ones(len(q))]).T).T
        xy = h[:, :2] / h[:, 2:3]
        return xy[0] if uv.ndim == 1 else xy

    def pixels_per_foot(self, x: float, y: float, z: float = 0.0) -> float:
        a, b = self.project([[x, y, z], [x, y, z + 1.0]])
        return float(np.linalg.norm(a - b))
