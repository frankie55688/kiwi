"""球場校正：粗略的相機 → 準確的相機位置、焦距、鏡頭變形。

沿著每一條球場線（和網子上緣）量測線中心的次像素位置，用最小平方法把相機參數調到最準。
完全不知道球場在哪裡的時候，先由 finder.py 從白線找出來。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Camera
from .court import COURT_CORNERS, COURT_LENGTH, COURT_WIDTH, NET_Y, NVZ_DEPTH, Court, Lens

LINE_FT = 2 / 12  # 線寬 2 英吋；球場尺寸量到線的外緣，所以線中心往內 1 英吋
_H = LINE_FT / 2
_W, _L, _N, _K = COURT_WIDTH, COURT_LENGTH, NET_Y, NVZ_DEPTH


@dataclass
class Calibration:
    court: Court
    camera: Camera
    error_px: float  # 球場線的殘差（中位數）
    support: float  # 看得到的球場線有多少比例對得上（0~1）；有整條線都對不上時會大幅扣分
    trust: float | None = None  # 自動找到的球場有多可信（0~1）；手動指定的沒有這個值

    @property
    def reliable(self) -> bool:
        return self.error_px < 2.0 and (self.support > 0.55 if self.trust is None else self.trust > 0.6 and self.support > 0.3)


def _model(step: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """球場線中心與網頂的取樣點 (N,3)、法線方向 (N,3)、是否為網頂。"""
    seg = [((_H, 0), (_H, _L)), ((_W - _H, 0), (_W - _H, _L)), ((_W / 2, 0), (_W / 2, _N - _K)), ((_W / 2, _N + _K), (_W / 2, _L)),
           ((0, _H), (_W, _H)), ((0, _L - _H), (_W, _L - _H)), ((0, _N - _K + _H), (_W, _N - _K + _H)),
           ((0, _N + _K - _H), (_W, _N + _K - _H))]
    pts, nor, net = [], [], []
    for (x0, y0), (x1, y1) in seg:
        n = max(3, int(np.hypot(x1 - x0, y1 - y0) / step))
        t = (np.arange(n) + 0.5) / n
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        along_y = x0 == x1
        if along_y:  # 避開與橫線的交叉點
            ok = np.min(np.abs(y[:, None] - [_H, _L - _H, _N - _K + _H, _N + _K - _H]), axis=1) > 0.4
        else:
            ok = np.min(np.abs(x[:, None] - [_H, _W - _H, _W / 2]), axis=1) > 0.4
        pts.append(np.column_stack([x, y, 0 * x])[ok])
        nor.append(np.tile([1.0, 0, 0] if along_y else [0, 1.0, 0], (ok.sum(), 1)))
        net.append(np.zeros(ok.sum(), bool))
    from .decoder import net_height

    x = np.arange(-0.75, _W + 0.76, step)
    pts.append(np.column_stack([x, np.full_like(x, _N), net_height(x) - 1 / 12]))
    nor.append(np.tile([0, 0, 1.0], (len(x), 1)))
    net.append(np.ones(len(x), bool))
    return np.vstack(pts), np.vstack(nor), np.concatenate(net)


def _line_id(X: np.ndarray, N: np.ndarray) -> np.ndarray:
    """每個取樣點屬於哪一條線（0..7，中線前後兩段分開算）。"""
    up = N[:, 0] > 0.5
    key = np.where(up, np.where(np.abs(X[:, 0] - _W / 2) < 1, 1000 + (X[:, 1] > _N), X[:, 0].round(1)), 100 + X[:, 1].round(1))
    return np.unique(key, return_inverse=True)[1].ravel()


# ---------------------------------------------------------------- 相機參數
_FLIP = np.array([1.0, -1.0, 1.0])  # 球場座標是左手系（y 朝向鏡頭），換成右手系才能用旋轉向量


def _project(th: np.ndarray, X: np.ndarray, size) -> np.ndarray:
    R = cv2.Rodrigues(th[1:4])[0]
    q = (X * _FLIP) @ R.T + th[4:7]
    z = np.where(np.abs(q[:, 2]) < 1e-3, 1e-3, q[:, 2])
    x, y = q[:, 0] / z, q[:, 1] / z
    d = 1 + th[7] * (x * x + y * y)
    f = np.exp(th[0])
    return np.column_stack([f * x * d + size[0] / 2, f * y * d + size[1] / 2])


def _slope(th: np.ndarray, Y: np.ndarray, t: np.ndarray, size) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """投影，和它對每個參數的變化率。Y：右手系的點，相機座標是 R Y + t。

    → 畫面上的點 (n, 2)、對 [ln 焦距, 旋轉 (3), 變形 k1] 的變化率 (n, 2, 5)、對相機座標的變化率 (n, 2, 3)"""
    R, D = cv2.Rodrigues(th[1:4])
    q = Y @ R.T + t
    z = np.where(np.abs(q[:, 2]) < 1e-3, 1e-3, q[:, 2])
    x, y, f, k = q[:, 0] / z, q[:, 1] / z, np.exp(th[0]), th[7]
    s = x * x + y * y
    d = 1 + k * s
    a, b, c = f * (d + 2 * k * x * x) / z, 2 * f * k * x * y / z, f * (d + 2 * k * y * y) / z
    Q = np.empty((len(Y), 2, 3))
    Q[:, 0, 0], Q[:, 0, 1], Q[:, 1, 0], Q[:, 1, 1] = a, b, b, c
    Q[:, 0, 2], Q[:, 1, 2] = -(a * x + b * y), -(b * x + c * y)
    J = np.empty((len(Y), 2, 5))
    J[:, 0, 0], J[:, 1, 0], J[:, 0, 4], J[:, 1, 4] = f * x * d, f * y * d, f * x * s, f * y * s
    turn = Y @ D.reshape(3, 3, 3).transpose(0, 2, 1)  # (3, n, 3)：對旋轉向量的每一個分量
    for m in range(3):
        J[:, :, 1 + m] = (Q * turn[m][:, None]).sum(2)
    return np.column_stack([J[:, 0, 0] + size[0] / 2, J[:, 1, 0] + size[1] / 2]), J, Q


def _theta(cam: Camera) -> np.ndarray:
    R = cam.R * _FLIP  # det = +1
    u, _, vt = np.linalg.svd(R)
    return np.r_[np.log(cam.focal), cv2.Rodrigues(u @ vt)[0].ravel(), cam.t, cam.lens.k1 if cam.lens else 0.0]


def _to_court(th: np.ndarray, size) -> tuple[Court, Camera]:
    lens = Lens(float(np.exp(th[0])), size[0] / 2, size[1] / 2, float(th[7])) if abs(th[7]) > 1e-4 else None
    ideal = th.copy()
    ideal[7] = 0.0
    c = _project(ideal, np.column_stack([COURT_CORNERS, np.zeros(4)]), size)
    court = Court(c, lens)
    return court, Camera(court, size, focal=float(np.exp(th[0])))


# ---------------------------------------------------------------- 量測與最佳化
def line_image(frame: np.ndarray) -> np.ndarray:
    """白線越亮、越沒有顏色，值越高。"""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[..., 0] - 0.5 * np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)


def _measure(img, uv, n, width, reach, thr=7.0):
    """沿法線方向 ±reach 內找最亮的細線。回傳 (相對偏移, 對比)；找不到時對比 = 0。"""
    st = 0.5
    ext = reach + 1.5 * float(np.max(width, initial=1.0)) + 3  # 線本身有寬度，還要和兩旁的地面比，所以取樣要再寬一點
    s = np.arange(-round(ext / st), round(ext / st) + 1, dtype=np.float32) * st
    mx = (uv[:, :1] + n[:, :1] * s).astype(np.float32)
    my = (uv[:, 1:] + n[:, 1:] * s).astype(np.float32)
    I = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c = np.concatenate([np.zeros((len(I), 1), np.float32), np.cumsum(I, axis=1)], axis=1)
    m = len(s)
    j = np.arange(m)[None]
    hw = np.maximum(1, np.round(width[:, None] / 2 / st)).astype(int)
    gap = hw + 1
    band = np.maximum(3, 2 * hw)

    def mean(a, b):  # [a, b) 的平均，超出範圍時縮短
        a, b = np.clip(a, 0, m), np.clip(b, 0, m)
        r = np.arange(len(I))[:, None]
        return (c[r, b] - c[r, a]) / np.maximum(b - a, 1), b - a

    mid, _ = mean(j - hw, j + hw + 1)
    lf, nl = mean(j - gap - band, j - gap)
    rt, nr = mean(j + gap + 1, j + gap + 1 + band)
    r = mid - np.maximum(lf, rt)
    r[(nl < 2) | (nr < 2) | (np.abs(s)[None] > reach + 1e-3)] = -1e3
    k = np.argmax(np.where(r > 0, r * (1 - 0.6 * np.abs(s) / (reach + 1e-6)), r) - 0.25 * np.abs(s)[None], axis=1)
    i = np.arange(len(I))
    best = r[i, k]
    k0 = np.clip(k, 1, m - 2)
    a, b, d = r[i, k0 - 1], r[i, k0], r[i, k0 + 1]
    den = a - 2 * b + d
    sub = np.where((np.abs(den) > 1e-6) & (a > -100) & (d > -100), 0.5 * (a - d) / np.where(np.abs(den) > 1e-6, den, 1), 0)
    off = s[k0] + np.clip(sub, -0.5, 0.5) * st
    h, w = img.shape
    inside = (uv[:, 0] > 2) & (uv[:, 0] < w - 3) & (uv[:, 1] > 2) & (uv[:, 1] < h - 3)
    return off, np.where((best > thr) & inside, best, 0.0), inside


def _normals(th, X, N, size, net):
    """每個取樣點在影像中垂直於線的方向，以及線寬（像素）。寬度 0 = 這條線在這個視角量不到。"""
    T = np.where(N[:, :1] > 0.5, [[0, 1.0, 0]], [[1.0, 0, 0]])  # 線的走向
    t = _project(th, X + 0.05 * T, size) - _project(th, X - 0.05 * T, size)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    d = _project(th, X + N * _H, size) - _project(th, X - N * _H, size)
    w = (d * n).sum(1)
    n *= np.where(w < 0, -1.0, 1.0)[:, None]
    w = np.abs(w)
    flat = net & (w < 0.5 * np.linalg.norm(d, axis=1))  # 從側面看，網頂那條線和「高度」同方向，量不到東西
    return n, np.where(flat, 0.0, np.clip(w, 1.2, 40))


def fit(soft: np.ndarray, th: np.ndarray, reach=(0.02, 0.01, 0.005, 0.004), lens: bool = True, steps: int = 6) -> np.ndarray:
    """由粗略的相機參數開始，量測球場線 → 調整參數，反覆幾次。soft：模糊過的 line_image()；reach：每一輪在多遠以內找線。"""
    size = (soft.shape[1], soft.shape[0])
    X, N, net = _model()
    f0 = np.log(size[0] * 1.3)
    for it, rc in enumerate(reach):
        rc_px = max(3.0, rc * size[0])
        free = np.array([0, 1, 2, 3, 4, 5, 6] + ([7] if lens and it >= 1 else []))
        for _ in range(3):
            uv = _project(th, X, size)
            n, w = _normals(th, X, N, size, net)
            off, con, _ = _measure(soft, uv, n, w, rc_px)
            ok = (con > 0) & (w > 0)
            if ok.sum() < 20:
                break
            m = uv + off[:, None] * n
            wt = np.sqrt(np.clip(con / 25, 0.3, 1)) * np.where(net, 0.5, 1.0) / 0.8  # 網子高度常有誤差，權重較低

            Y, goal, side, wt = X[ok] * _FLIP, m[ok], n[ok], wt[ok]
            for _ in range(steps):
                p, turn, move = _slope(th, Y, th[4:7], size)
                r = ((p - goal) * side).sum(1) * wt
                J = (np.concatenate([turn[..., :4], move, turn[..., 4:]], 2) * side[:, :, None]).sum(1)[:, free] * wt[:, None]
                c = max(1.0, 1.5 * 1.4826 * np.median(np.abs(r)), 0.25 * rc_px if it < len(reach) - 1 else 0.0)  # 先寬後嚴
                g = 1 / (1 + (r / c) ** 2) ** 2  # Geman–McClure：完全忽略離群點
                A = (J * g[:, None]).T @ J
                b = (J * g[:, None]).T @ r
                prior = np.zeros(len(free))
                prior[0] = 1 / 1.0**2
                b[0] += (th[0] - f0) * prior[0]
                if 7 in free:
                    prior[-1] = 1 / 0.05**2
                    b[-1] += th[7] * prior[-1]
                step = -np.linalg.solve(A + np.diag(prior + 1e-3 * np.diag(A) + 1e-12), b)
                th = th.copy()
                th[free] += step
                if np.abs(step).max() < 1e-7:
                    break
    return th


def grade(soft: np.ndarray, th: np.ndarray) -> Calibration:
    """相機參數 → 校正結果，附上球場線對得多準。"""
    size = (soft.shape[1], soft.shape[0])
    X, N, net = _model()
    uv = _project(th, X, size)
    n, w = _normals(th, X, N, size, net)
    off, con, inside = _measure(soft, uv, n, w, max(4.0, 0.006 * size[0]))
    vis = inside & ~net
    good = (con > 0) & (np.abs(off) < np.maximum(2.0, 0.5 * w)) & vis
    # 把近端半場誤認成整個球場時，大部分的線還是對得上，但一定有幾條線完全落空
    line = _line_id(X, N)
    n_vis, n_good = np.bincount(line, vis), np.bincount(line, good)
    seen = n_vis >= 8
    sup = float(good.sum() / vis.sum() * np.mean(n_good[seen] > 0.4 * n_vis[seen]) ** 2) if vis.sum() > 25 and seen.sum() > 2 else 0.0
    err = float(np.median(np.abs(off[good]))) if good.any() else 99.0
    court, cam = _to_court(th, size)
    return Calibration(court, cam, err, sup)


def soften(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(img, (3, 3), 0)


def refine(img: np.ndarray, camera: Camera, reach=(0.02, 0.01, 0.005, 0.004), lens: bool = True) -> Calibration:
    """粗略的相機 → 用球場線調到最準。img：line_image() 的結果。"""
    soft = soften(img)
    return grade(soft, fit(soft, _theta(camera), reach, lens))
