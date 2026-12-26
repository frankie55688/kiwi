"""自動找球場：一張（最好沒有人的）畫面 → 相機。不管站在底線後面、場邊還是角落拍都一樣。

1. 白線：一條白線有兩側邊緣，方向相反、離得很近。成對的邊緣 → 中心線（影子、色塊交界只有一側，自然被排除）。
2. 消失點：地面上同方向的線在畫面裡會交於一點，用它把線分成一組一組。
3. 假設：從兩組裡各拿兩條線，猜它們是哪兩條縱線、哪兩條橫線，全部列出來；
   不像「普通相機拍到的平面」的就丟掉。
4. 挑選：把整個球場和網子投影回去比對，最像的幾個用最小平方微調，再選出「主要的那個球場」。
   隔壁的球場、網球線、圍網的格子都會有線對得上，所以還要看：網子在不在、線有沒有在該停的地方停下來、
   球場夠不夠大、在不在畫面中間。權重是用隨機產生的場景學出來的（tests/scenes.py）。
"""
from __future__ import annotations

import functools

import cv2
import numpy as np

from .calibrate import (_H, _K, _L, _N, _W, Calibration, _line_id, _measure, _model, _normals, _project, _to_court, fit, grade,
                        line_image, soften)
from .camera import Camera
from .court import COURT_CORNERS, Court

WIDE = 960  # 在這個寬度上找；最後再回到原本的解析度微調
_XS = np.array([_H, _W / 2, _W - _H])  # 縱線（底線到底線）的 x
_YS = np.array([_H, _N - _K + _H, _N + _K - _H, _L - _H])  # 橫線的 y


class NoCourt(RuntimeError):
    """沒有找到球場。guess：最像的一個（遠左、遠右、近右、近左在畫面裡的位置），沒有就是 None；clean：找的是哪一張畫面。"""

    def __init__(self, guess: np.ndarray | None = None):
        super().__init__("找不到球場，請手動指定四個角點" if guess is None else "球場線不夠清楚，請手動指定四個角點")
        self.guess, self.clean = guess, None


# ---------------------------------------------------------------- 1. 白線
def strokes(img: np.ndarray) -> np.ndarray:
    """line_image() → 白線中心的線段 (N, 4)。"""
    h, w = img.shape
    s = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(np.clip(img, 0, 255).astype(np.uint8))[0]
    s = np.zeros((0, 4)) if s is None else np.asarray(s, float).reshape(-1, 4)
    ln = np.hypot(*(s[:, 2:] - s[:, :2]).T)
    s, ln = s[ln > 0.012 * w], ln[ln > 0.012 * w]
    if len(s) < 2:
        return np.zeros((0, 4))
    p, d = s[:, :2], (s[:, 2:] - s[:, :2]) / ln[:, None]
    n, mid = np.column_stack([-d[:, 1], d[:, 0]]), (s[:, :2] + s[:, 2:]) / 2
    gap = np.abs(mid @ n.T - (mid * n).sum(1)).T  # [i, j]：j 的中點離 i 這條線多遠
    a, b = (p @ d.T - (p * d).sum(1)).T, (s[:, 2:] @ d.T - (p * d).sum(1)).T  # j 的兩端落在 i 的哪裡
    lo, hi = np.maximum(np.minimum(a, b), 0), np.minimum(np.maximum(a, b), ln[:, None])
    both = hi - lo > np.maximum(0.35 * np.minimum(ln[:, None], ln[None]), 0.008 * w)
    i, j = np.where((d @ d.T < -0.996) & (gap < 0.02 * w) & (gap > 0.6) & both)
    i, j = i[i < j], j[i < j]

    def centre(t):  # 從 i 的邊往對面那條邊走一半
        q = p[i] + d[i] * t[i, j][:, None]
        return q - n[j] * ((q - p[j]) * n[j]).sum(1)[:, None] / 2

    def light(q):
        return img[np.clip(np.round(q[:, 1]).astype(int), 0, h - 1), np.clip(np.round(q[:, 0]).astype(int), 0, w - 1)]

    a, b = centre(lo), centre(hi)
    c, side = (a + b) / 2, n[i] * (gap[i, j] / 2 + 2.5)[:, None]
    return np.column_stack([a, b])[light(c) > np.maximum(light(c + side), light(c - side)) + 6]


def merge(seg: np.ndarray, w: int, limit: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """共線的線段合成一條 → (直線 (N,3), 看得到的長度, 中點)，長的在前。"""
    P = seg.reshape(-1, 2, 2)
    ln = np.hypot(*(P[:, 1] - P[:, 0]).T)
    D = (P[:, 1] - P[:, 0]) / ln[:, None]
    used, out = np.zeros(len(P), bool), []
    for i in np.argsort(-ln, kind="stable"):
        if used[i]:
            continue
        idx = np.array([i])
        for _ in range(3):
            q, wt = P[idx].reshape(-1, 2), np.repeat(ln[idx], 2)
            c = (q * wt[:, None]).sum(0) / wt.sum()
            d = np.linalg.svd((q - c) * np.sqrt(wt)[:, None], full_matrices=False)[2][0]
            n = np.array([-d[1], d[0]])
            new = np.union1d(np.where((np.abs((P - c) @ n).max(1) < 0.002 * w) & (np.abs(D @ d) > 0.9985) & ~used)[0], [i])
            if np.array_equal(new, idx):
                break
            idx = new
        used[idx] = True
        t = np.sort((P[idx] - c) @ d, axis=1)
        t = t[np.argsort(t[:, 0], kind="stable")]
        seen, end = 0.0, -np.inf
        for a, b in t:
            seen, end = seen + max(0.0, b - max(a, end)), max(end, b)
        out.append((seen, np.r_[n, -n @ c], c + d * (t[0, 0] + end) / 2))
    out = sorted(out, key=lambda q: -q[0])[:limit]
    return np.array([q[1] for q in out]), np.array([q[0] for q in out]), np.array([q[2] for q in out])


# ---------------------------------------------------------------- 2. 消失點（以下的座標：畫面中心是原點、寬度是 1）
def vanish(eq: np.ndarray, ln: np.ndarray, mid: np.ndarray, top: int = 8, tau: float = 0.025) -> np.ndarray:
    """→ (M, N)：每條線偏離第 m 個消失點多少（夾角的正弦）。

    任兩條線都會相交，所以第三條以後的線才算證據。先找一輪，已經有歸屬的線證據只算三成；
    萬一前面歸錯了，再不打折找一輪。"""
    i, j = np.triu_indices(len(eq), 1)
    V = np.cross(eq[i], eq[j])
    s = np.linalg.norm(V, axis=1)
    V = V[s > 1e-9] / s[s > 1e-9, None]

    def off(V):
        d = V[:, None, :2] - mid[None] * V[:, None, 2:]
        return np.abs((d * eq[None, :, :2]).sum(2)) / np.maximum(np.linalg.norm(d, axis=2), 1e-9)

    g, unit = np.minimum(ln, 0.25), eq / np.linalg.norm(eq, axis=1)[:, None]
    A = g * np.clip(1 - (off(V) / tau) ** 2, 0, None)
    dead, out = np.zeros(len(V), bool), []
    for fade in (0.3, 1.0):
        free = np.ones(len(eq))
        for _ in range(top if len(V) else 0):
            B = A * free
            S = np.where(dead, 0, B.sum(1) - np.partition(B, -2, axis=1)[:, -2:].sum(1))
            k = int(np.argmax(S))
            if S[k] < 0.004:
                break
            v = V[k]
            for r in (tau, 0.6 * tau, 0.4 * tau):  # 越收越緊，離群的線才不會把它拉歪
                wt = np.sqrt(g) * np.clip(1 - (off(v[None])[0] / r) ** 2, 0, None)
                v = np.linalg.svd(unit * wt[:, None], full_matrices=False)[2][-1]
            dead |= (A * (A[k] > 0)).sum(1) > 0.75 * A.sum(1)
            out.append(off(v[None])[0])
            free[out[-1] < 0.5 * tau] *= fade
    return np.array(out).reshape(-1, len(eq))


# ---------------------------------------------------------------- 3. 假設
def _pairs() -> np.ndarray:
    """「哪兩條縱線、哪兩條橫線」的 18 種可能：球場座標 → 以這四條線為邊的單位正方形。"""
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for c, d in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            dx, dy = _XS[b] - _XS[a], _YS[d] - _YS[c]
            out.append([[1 / dx, 0, -_XS[a] / dx], [0, 1 / dy, -_YS[c] / dy], [0, 0, 1]])
    return np.array(out)


def _points(H: np.ndarray, P: np.ndarray) -> np.ndarray:
    """很多個矩陣 (n, 3, 3) 乘很多個點 (m, 3) → (n, m, 3)。排成一次大的矩陣乘法，比 einsum 快很多。"""
    return (H.reshape(-1, 3) @ P.T).reshape(len(H), 3, len(P)).transpose(0, 2, 1)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    (ax, ay, az), (bx, by, bz) = np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0)
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], -1)


_PAIRS = _pairs()
_CORNERS = np.einsum("kij,cj->kci", _PAIRS, np.column_stack([COURT_CORNERS, np.ones(4)])).reshape(-1, 3)  # 每一種可能，球場四個角在單位正方形的哪裡
_FOCAL = np.array([0.4, 0.5, 0.63, 0.8, 1.0, 1.26, 1.6, 2.0, 2.6, 3.4, 4.5, 6.0, 8.0, 12.0])


def quads(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A、B 各取兩條線圍成的四邊形 → 單位正方形到畫面的單應矩陣 (N,3,3)。"""
    i, j = np.triu_indices(len(A), 1)
    k, l = np.triu_indices(len(B), 1)
    a1, a2 = np.repeat(A[i], len(k), 0), np.repeat(A[j], len(k), 0)
    b1, b2 = np.tile(B[k], (len(i), 1)), np.tile(B[l], (len(i), 1))
    p = np.stack([_cross(a1, b1), _cross(a2, b1), _cross(a1, b2), _cross(a2, b2)], 1)
    p = p[(np.abs(p[..., 2]) > 1e-9).all(1)]
    p = p / p[..., 2:]
    e, g = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    back = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0] < 0
    p[back] = p[back][:, [2, 3, 0, 1]]  # 相機在地面上方，四個角的順序就一定是順時針
    m = -p[:, 0], p[:, 1], p[:, 2]  # 解 [m0 m1 m2] q = 第四個角（克拉瑪公式）
    side = _cross(m[1], m[2]), _cross(m[2], m[0]), _cross(m[0], m[1])
    det = (m[0] * side[0]).sum(1)
    ok = np.abs(det) > 1e-6
    p = p[ok]
    if not len(p):
        return np.zeros((0, 3, 3))
    q = np.stack([(s[ok] * p[:, 3]).sum(1) for s in side], 1) / det[ok, None]
    ok = (q > 1e-3).all(1)  # 四個角都在鏡頭前面，而且是凸的
    o, x, y = (q[ok, m, None] * p[ok, m] for m in range(3))
    return np.stack([x - o, y - o, o], 2)


def metric(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """像不像普通相機（方形像素、主點在中央）拍到的平面 → (最小的誤差, 那時的焦距)。"""
    a, b, g = H[..., 0], H[..., 1], 1 / _FOCAL**2
    dot, aa, bb = (a[:, :2] * b[:, :2]).sum(1), (a[:, :2] ** 2).sum(1), (b[:, :2] ** 2).sum(1)
    la, lb = aa[:, None] * g + a[:, 2:] ** 2, bb[:, None] * g + b[:, 2:] ** 2
    e = np.hypot((dot[:, None] * g + a[:, 2:] * b[:, 2:]) / np.sqrt(la * lb), 0.5 * np.log(la / lb))
    k = np.argmin(e, 1)
    return e[np.arange(len(H)), k], _FOCAL[k]


_AT = np.array([[x, y, 0.0] for x in (0, _W / 2, _W) for y in (0, 15, 29, _L)])
_TURN = np.array([[-1, 0, _W], [0, -1, _L], [0, 0, 1.0]])


def pose(H: np.ndarray, f: float, size) -> tuple[np.ndarray, float]:
    """單應矩陣 → fit() 用的相機參數，以及兩者差多少像素。先掃焦距，再讓球場上的點投影得最接近。"""
    w, h = size
    a, b, t = H.T
    F = f * np.geomspace(0.8, 1.25, 41)
    la, lb = (a[:2] @ a[:2]) / F**2 + a[2] ** 2, (b[:2] @ b[:2]) / F**2 + b[2] ** 2
    f = F[np.argmin(np.hypot(((a[:2] @ b[:2]) / F**2 + a[2] * b[2]) / np.sqrt(la * lb), 0.5 * np.log(la / lb)))]
    a, b, t = (v * [1 / f, 1 / f, 1] for v in (a, b, t))
    z = 2 / (np.linalg.norm(a) + np.linalg.norm(b))
    u, _, vt = np.linalg.svd(np.column_stack([a * z, -b * z, np.cross(a, -b) * z * z]))
    R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    th = np.r_[np.log(f * w), cv2.Rodrigues(R)[0].ravel(), t * z, 0.0]
    q = np.column_stack([_AT[:, :2], np.ones(len(_AT))]) @ H.T
    goal = q[:, :2] / q[:, 2:] * w + [w / 2, h / 2]

    def off(th):
        return (_project(th, _AT, size) - goal).ravel()

    r, lam = off(th), 1e-3
    for _ in range(12):
        J = np.empty((len(r), 7))
        for k in range(7):
            d, p = 1e-5 * max(1.0, abs(th[k])), th.copy()
            p[k] += d
            J[:, k] = (off(p) - r) / d
        A, new = J.T @ J, th.copy()
        new[:7] -= np.linalg.solve(A + np.diag(lam * np.diag(A) + 1e-12), J.T @ r)
        rn = off(new)
        gain = r @ r - rn @ rn
        if gain > 0:
            th, r, lam = new, rn, lam * 0.3
        else:
            lam *= 5
        if 0 < gain < 1e-3 or lam > 1e4:
            break
    return th, float(np.sqrt(r @ r / len(_AT)))


def _backwards(C: np.ndarray) -> bool:
    """球場轉 180 度長得一樣，所以約定：鏡頭在近端（y 大的那邊）；正對著網子拍的，鏡頭在右邊。C 是鏡頭位置，不符合就要轉。"""
    return C[0] < _W / 2 if abs(C[1] - _N) < 0.7 * abs(C[0] - _W / 2) else C[1] < _N


# ---------------------------------------------------------------- 4. 挑選
def _rays(far=(0.5, 0.9, 1.3, 1.7)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每條線越過端點之後的延長線（16 段）：真正的球場線到這裡就該停了。→ 點、法線、屬於哪一段。"""
    P, N = [], []
    for y in _YS:
        P += [[-f, y, 0] for f in far] + [[_W + f, y, 0] for f in far]
        N += [[0, 1.0, 0]] * 2 * len(far)
    for x, y, s in ((_XS[0], 0, -1), (_XS[0], _L, 1), (_XS[2], 0, -1), (_XS[2], _L, 1),
                    (_XS[1], _N - _K, 1), (_XS[1], _N + _K, -1), (_XS[1], 0, -1), (_XS[1], _L, 1)):
        P += [[x, y + s * f, 0] for f in far]
        N += [[1.0, 0, 0]] * len(far)
    return np.array(P, float), np.array(N), np.repeat(np.arange(16), len(far))


_X, _NOR, _NET = _model()
_LINE = _line_id(_X[~_NET], _NOR[~_NET])
_RAY, _RNOR, _RID = _rays()
_DENSE, _DNOR, _DNET = _model(1.0)
_DENSE, _DNOR = _DENSE[~_DNET], _DNOR[~_DNET]
_DID = _line_id(_DENSE, _DNOR)
_ENDS = np.array([[_DENSE[_DID == k][0], _DENSE[_DID == k][-1]] for k in range(8)])
_RLINE = np.array([int(np.argmin([np.abs((_ENDS[k] - p) @ n).max() + (0 if abs((_ENDS[k, 1] - _ENDS[k, 0]) @ n) < 1e-6 else 99)
                                  + 0.01 * np.abs(_ENDS[k] - p).sum(1).min() for k in range(8)])) for p, n in zip(_RAY, _RNOR)])
_TAPE = np.column_stack([np.linspace(0.5, _W - 0.5, 20), np.full(20, _N), np.ones(20)])
_BINS = 9


def _flat(p: np.ndarray) -> np.ndarray:
    return np.column_stack([p[:, :2], np.ones(len(p))])


class Lines:
    """畫面上的白線，按方向分開（每格 20 度）→ 任何一點離最近的「同方向白線」多遠。"""

    def __init__(self, seg: np.ndarray, size):
        self.w, self.h = size
        d = seg[:, 2:] - seg[:, :2]
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
        self.dist = []
        for b in range(_BINS):
            m = np.full((self.h, self.w), 255, np.uint8)
            for s, v in zip(seg, np.abs((ang - (b + 0.5) * 180 / _BINS + 90) % 180 - 90) < 180 / _BINS):
                if v:
                    t = np.linspace(0, 1, int(np.abs(s[2:] - s[:2]).max()) + 2)[:, None]
                    q = np.round(s[:2] * (1 - t) + s[2:] * t).astype(int)
                    m[np.clip(q[:, 1], 0, self.h - 1), np.clip(q[:, 0], 0, self.w - 1)] = 0
            self.dist.append(np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 3), 60))  # 這個方向一條線都沒有時會是無限大
        self.dist = np.stack(self.dist)

    def _at(self, bins, p):
        """p：齊次座標 (n, m, 3) → (距離, 在不在畫面裡)。"""
        z = np.where(np.abs(p[..., 2]) < 1e-9, 1e-9, p[..., 2])
        x, y = p[..., 0] / z * self.w + self.w / 2, p[..., 1] / z * self.w + self.h / 2
        ins = (p[..., 2] > 0) & (x >= 0) & (x < self.w - 1) & (y >= 0) & (y < self.h - 1)
        return self.dist[bins, np.where(ins, y, 0).astype(int), np.where(ins, x, 0).astype(int)], ins

    @staticmethod
    def _ends(H):
        """八段線的兩端 (n, 8, 2, 3)。"""
        return _points(H, np.concatenate([_ENDS[..., :2], np.ones((8, 2, 1))], 2).reshape(-1, 3)).reshape(-1, 8, 2, 3)

    @staticmethod
    def _bin(a, b):
        d = b[..., :2] / b[..., 2:] - a[..., :2] / a[..., 2:]
        return np.minimum((np.degrees(np.arctan2(d[..., 1], d[..., 0])) % 180 / (180 / _BINS)).astype(int), _BINS - 1)

    def rough(self, H: np.ndarray) -> np.ndarray:
        """快速評分：只看線有沒有對上。"""
        e = self._ends(H)
        g = np.arange(0, len(_DENSE), 4)
        d, ins = self._at(self._bin(e[:, :, 0], e[:, :, 1])[:, _DID[g]], _points(H, _flat(_DENSE[g])))
        near, one = np.where(ins, np.exp(-0.5 * (d / 3.5) ** 2), 0), np.eye(8)[_DID[g]]
        per, vis, n = near @ one, ins @ one, ins.sum(1)
        full = ((per > 0.35 * vis) & (vis > 0)).sum(1) / np.maximum((vis > 0).sum(1), 1)
        return (1.35 * near.sum(1) - 0.35 * n) / len(g) * full * (n > 0.45 * len(g))

    def rank(self, H: np.ndarray, f: np.ndarray, off: np.ndarray) -> np.ndarray:
        """仔細評分：線、延長線、網子、大小、位置。"""
        e = self._ends(H)
        b = self._bin(e[:, :, 0], e[:, :, 1])
        d, ins = self._at(b[:, _DID], _points(H, _flat(_DENSE)))
        near, one = np.where(ins, np.exp(-0.5 * (d / 2.5) ** 2), 0), np.eye(8)[_DID]
        per, vis, n = near @ one, ins @ one, ins.sum(1)
        part = np.sort(np.where(vis > 3, per / np.maximum(vis, 1), np.inf), 1)[:, :2].mean(1)
        d, ins = self._at(b[:, _RLINE], _points(H, _flat(_RAY)))
        seen, hit = ins @ np.eye(16)[_RID], (ins & (d < 1.6)) @ np.eye(16)[_RID]
        over = ((seen >= 3) & (hit >= 0.7 * seen)).sum(1) / np.maximum((seen >= 3).sum(1), 1)
        K = np.stack([1 / f, 1 / f, np.ones(len(f))], 1)
        r1, r2 = H[:, :, 0] * K, H[:, :, 1] * K
        up = -np.cross(r1, r2) / K * (2 / (np.linalg.norm(r1, axis=1) + np.linalg.norm(r2, axis=1)))[:, None]  # 往上一呎
        t = _points(H, _TAPE) + 2.9 * up[:, None]
        d, ins = self._at(np.repeat(self._bin(t[:, 0], t[:, -1])[:, None], len(_TAPE), 1), t)
        tape = np.where(ins.sum(1) > 6, np.where(ins, np.exp(-0.5 * (d / 3) ** 2), 0).sum(1) / np.maximum(ins.sum(1), 1), 0.5)
        c = _points(H, _flat(COURT_CORNERS))
        half = np.array([0.5, self.h / self.w / 2])
        size = np.log(np.maximum(_area(np.clip(c[..., :2] / c[..., 2:], -half, half)) * self.w / self.h, 4e-4)) / 2
        m = H @ np.array([_W / 2, _N, 1.0])
        return np.column_stack([near.sum(1) / np.maximum(n, 1), np.where(np.isfinite(part), part, 0), over, tape, size,
                                np.abs(m[:, 0] / m[:, 2]), n / len(_DENSE), (off / 0.12) ** 2]) @ _RANK


_RANK = np.array([3.39, 4.15, -2.89, 3.76, 1.43, -2.69, 3.27, -0.89])
_JUDGE = np.array([2.52, 3.75, 2.13, -3.61, 1.94, -2.47, 2.64])
_TRUST = np.array([-0.88, 2.28, 2.22, 1.46, -6.04])


def _area(c: np.ndarray) -> np.ndarray:
    n = np.roll(c, -1, -2)
    return 0.5 * np.abs((c[..., 0] * n[..., 1] - c[..., 1] * n[..., 0]).sum(-1))


def clues(th: np.ndarray, img: np.ndarray) -> np.ndarray | None:
    """微調過的候選像不像主要的那個球場。img：模糊過的 line_image()。

    → 線對上的比例、最差的兩條線、網子、延長線上還有線的比例、大小、離畫面中央多遠、在畫面裡的比例"""
    size = w, h = img.shape[1], img.shape[0]

    def on(X, N, net, reach):  # 量得到、而且就在該在的位置
        n, wd = _normals(th, X, N, size, net)
        off, con, ins = _measure(img, _project(th, X, size), n, wd, reach)
        return (con > 0) & (np.abs(off) < np.where(net, 3.0, np.maximum(1.5, 0.35 * wd))) & ins, ins & (wd > 0)

    hit, ins = on(_X, _NOR, _NET, max(4.0, 0.006 * w))
    vis, good = np.bincount(_LINE, ins[~_NET], 8), np.bincount(_LINE, hit[~_NET], 8)
    if (vis >= 8).sum() < 5:  # 八段線至少要看得到五段
        return None
    worst = np.sort(good[vis >= 8] / vis[vis >= 8])[:2].mean()
    net = hit[_NET].sum() / ins[_NET].sum() if ins[_NET].sum() > 8 else 0.5
    hit, there = on(_RAY, _RNOR, np.zeros(len(_RAY), bool), max(3.0, 0.004 * w))
    seen, go = np.bincount(_RID, there, 16), np.bincount(_RID, hit, 16)
    over = (go >= 0.7 * seen)[seen >= 3].mean() if (seen >= 3).any() else 0.5
    c = np.clip(_project(th, np.column_stack([COURT_CORNERS, np.zeros(4)]), size), 0, [w, h])
    x = _project(th, np.array([[_W / 2, _N, 0.0]]), size)[0, 0]
    return np.array([good.sum() / vis.sum(), worst, net, over, np.log(max(_area(c) / (w * h), 4e-4)) / 2, abs(x / w - 0.5), ins.mean()])


def judge(c: np.ndarray) -> tuple[float, float]:
    """clues() → (分數, 可信度 0~1)。"""
    return float(_JUDGE @ c), float(1 / (1 + np.exp(-(_TRUST @ np.r_[1, c[:4]]))))


def candidates(img: np.ndarray, top: int = 8) -> list[tuple[float, float, np.ndarray]]:
    """line_image() → 可能的球場 [(分數, 可信度, 相機參數)]，最像的在前。"""
    size = w, h = img.shape[1], img.shape[0]
    soft = soften(img)
    seg = strokes(soft)
    if len(seg) < 4:
        return []
    L, ln, mid = merge(seg, w)
    eq = L @ np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1.0]])
    eq /= np.hypot(eq[:, 0], eq[:, 1])[:, None]
    groups = [g for g in (np.where(e < 0.04)[0][:12] for e in vanish(eq, ln / w, (mid - [w / 2, h / 2]) / w)) if len(g) > 1]
    lines, half, found = Lines(seg, size), np.array([0.5, h / w / 2]), []
    for a in range(len(groups)):
        for b in range(len(groups)):
            U = quads(eq[groups[a]], eq[groups[b]]) if a != b else np.zeros((0, 3, 3))
            if not len(U):
                continue
            x, y, z = (U.transpose(1, 0, 2).reshape(-1, 3) @ _CORNERS.T).reshape(3, -1, 4)  # 每一種可能的四個角
            ends = lambda q: (functools.reduce(np.minimum, q.T), functools.reduce(np.maximum, q.T))  # noqa: E731 — 比 min(1)、max(1) 快
            i = np.flatnonzero(ends(z)[0] > 1e-6)
            x, y = x[i] / z[i], y[i] / z[i]
            (x0, x1), (y0, y1) = ends(x), ends(y)
            wide, tall = np.minimum(x1, half[0]) - np.maximum(x0, -half[0]), np.minimum(y1, half[1]) - np.maximum(y0, -half[1])
            ok = (x0 > -2.5) & (y0 > -2.5) & (x1 < 2.5) & (y1 < 2.5) & (wide > 0.2) & (tall > 0.06)
            i, c = i[ok], np.stack([x[ok], y[ok]], 2)
            i = i[_area(c) > 0.012]
            if not len(i):
                continue
            H = U[i // len(_PAIRS)] @ _PAIRS[i % len(_PAIRS)]
            off, f = metric(H)
            H, f, off = H[off < 0.2], f[off < 0.2], off[off < 0.2]
            if not len(H):
                continue
            s = np.concatenate([lines.rough(H[k:k + 4000]) for k in range(0, len(H), 4000)]) * np.exp(-0.5 * (off / 0.12) ** 2)
            k = np.argsort(-s, kind="stable")[:60]
            found.append((H[k], f[k], off[k]))
    if not found:
        return []
    H, f, off = (np.concatenate(v) for v in zip(*found))
    s = np.concatenate([lines.rank(H[k:k + 1000], f[k:k + 1000], off[k:k + 1000]) for k in range(0, len(H), 1000)])
    tried, out = [], []

    def polish(H, f, reach, k1=0.0):
        """假設 → 微調 → 記下來。"""
        try:
            th, miss = pose(H, f, size)
            if _backwards(_to_court(th, size)[1].center):
                th, miss = pose(H @ _TURN, f, size)
            th[7] = k1
            th = fit(soft, th, reach) if miss < 0.02 * w else th * np.nan
            c = clues(th, soft) if np.isfinite(th).all() and _to_court(th, size)[1].center[2] > 2 else None
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return
        if c is not None and not any(np.abs(th - q[2]).max() < 1e-3 for q in out):
            out.append((*judge(c), th, c))

    for k in np.argsort(-s, kind="stable"):
        c = _flat(COURT_CORNERS) @ H[k].T
        c = c[:, :2] / c[:, 2:]
        if not any(min(np.abs(c - o).max(), np.abs(np.roll(c, 2, 0) - o).max()) < 0.006 for o in tried):
            tried.append(c)
            polish(H[k], f[k], (0.008, 0.005, 0.004))
        if len(tried) >= top:
            break
    if out:
        _, _, th, c = max(out, key=lambda q: q[0])
        if c[3] > 0.1:  # 線在該停的地方沒有停：可能把旁邊的線當成底線了（網球的發球線就在底線內 1 呎）→ 試試外面那一條
            R = cv2.Rodrigues(th[1:4])[0]
            P = np.diag([np.exp(th[0]) / w, np.exp(th[0]) / w, 1]) @ np.column_stack([R[:, 0], -R[:, 1], th[4:7]])
            for a, b in ((0, 1), (-1, 0), (-1, 1)):
                polish(P @ np.array([[1, 0, 0], [0, 1 + (b - a) / _L, a], [0, 0, 1.0]]), float(np.exp(th[0]) / w), (0.004, 0.004), th[7])
    return sorted((q[:3] for q in out), key=lambda q: -q[0])


def detect(frame: np.ndarray) -> Calibration:
    """從一張畫面自動找出球場。找不到、或沒有把握，會丟出 NoCourt。

    從側面拍時，球場座標有 180° 的不確定（對稱），由 View 之間的比對決定。
    """
    h, w = frame.shape[:2]
    sc = min(1.0, WIDE / w)
    small = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else frame
    best = candidates(line_image(small))
    if not best:
        raise NoCourt()
    _, trust, th = best[0]
    if trust < 0.6:
        raise NoCourt(_to_court(th, small.shape[1::-1])[0].to_image(COURT_CORNERS) / sc)
    th = th.copy()
    th[0] -= np.log(sc)
    soft = soften(line_image(frame))
    cal = grade(soft, fit(soft, th, (0.004, 0.003, 0.0025)))
    cal.trust = trust
    return cal


# ---------------------------------------------------------------- 使用者自己指
def _through(q: np.ndarray) -> np.ndarray:
    """影像中的四個角 (n, 4, 2) → 單應矩陣 (n, 3, 3)。"""
    A, b = np.zeros((len(q), 8, 8)), q.reshape(-1, 8, 1)
    P = _flat(COURT_CORNERS)
    A[:, 0::2, :3] = A[:, 1::2, 3:6] = P
    A[:, 0::2, 6:] = -q[..., :1] * P[:, :2]
    A[:, 1::2, 6:] = -q[..., 1:] * P[:, :2]
    return np.concatenate([np.linalg.solve(A + 1e-12 * np.eye(8), b)[..., 0], np.ones((len(q), 1))], 1).reshape(-1, 3, 3)


class Hint:
    """使用者在一張乾淨的畫面上指出球場的四個角。手指不會很準，所以在附近找線對得最好的位置。"""

    NEAR = 0.012  # 大概會差多少（畫面寬度的比例）

    def __init__(self, frame: np.ndarray):
        self.size = w, h = frame.shape[1], frame.shape[0]
        self.scale = sc = min(1.0, WIDE / w)
        self.full = soften(line_image(frame))
        self.soft = soften(line_image(cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA))) if sc < 1 else self.full
        w = self.soft.shape[1]
        thin = np.clip(self.soft - cv2.GaussianBlur(self.soft, (0, 0), 0.008 * w), 0, 18)  # 又細又亮的東西，淡到認不出是線的也算
        self.glow = cv2.GaussianBlur(thin, (0, 0), 0.0022 * w)

    def _bright(self, H: np.ndarray, bend: np.ndarray) -> np.ndarray:
        """球場線畫在畫面上，平均有多亮。bend：鏡頭變形 k1 / f²。"""
        h, w = self.glow.shape
        p = np.einsum("nij,gj->ngi", H, _flat(_DENSE))
        u = p[..., :2] / np.maximum(p[..., 2:], 1e-6)
        u = u * (1 + bend[:, None, None] * (u**2).sum(-1, keepdims=True))
        x, y = u[..., 0] * w + w / 2, u[..., 1] * w + h / 2
        ins = (p[..., 2] > 0) & (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        g, one = np.where(ins, self.glow[np.where(ins, y, 0).astype(int), np.where(ins, x, 0).astype(int)], 0), np.eye(8)[_DID]
        vis = ins @ one
        return np.where(vis > 2, np.sqrt(g @ one / np.maximum(vis, 1)), 0).sum(1) / np.maximum((vis > 2).sum(1), 1)

    def _search(self, home: np.ndarray):
        """在四個角附近亂數試，每一輪留下最好的、範圍縮小。→ [(分數, 單應矩陣, 焦距, 變形)]，好的在前，太像的只留一個。"""
        rng, near = np.random.default_rng(0), self.NEAR
        base, bend = home[None], np.zeros(1)
        for i, (span, m) in enumerate(((1, 700), (0.6, 600), (0.35, 500), (0.2, 400), (0.1, 300))):
            at = rng.integers(len(base), size=m)
            at[:len(base)] = np.arange(len(base))
            new = np.arange(m) >= len(base)
            q = base[at] + rng.normal(0, span * near, (m, 4, 2)) * new[:, None, None]
            k = np.where(new, np.clip(bend[at] + (rng.normal(0, 0.1 * span, m) if i else rng.uniform(-0.35, 0.05, m)), -0.4, 0.1), bend[at])
            u = q
            for _ in range(5):  # 去除變形
                u = q / np.maximum(1 + k[:, None, None] * (u**2).sum(-1, keepdims=True), 0.2)
            H = _through(u)
            off, f = metric(H)
            s = self._bright(H, k) - 0.6 * np.minimum(off, 1) - 6 * np.maximum(np.abs(q - home).max((1, 2)) - 1.2 * near, 0)
            o = np.argsort(-s, kind="stable")[:24]
            base, bend = q[o], k[o]
        own = [a for a in range(len(o)) if a == 0 or (np.abs(base[:a] - base[a]).max((1, 2)) > 0.004).all()]
        return [(s[o[a]], H[o[a]], f[o[a]], bend[a]) for a in own]

    def seat(self, corners, snap: bool = True) -> Calibration | None:
        """四個角（順序不拘）→ 校正；圍不成球場時回傳 None。哪兩個角在同一條底線上，由球場線和相機幾何決定。

        snap：附近有對得上的白線就貼上去；沒有，或是 False，就完全照使用者指的位置。
        """
        w, h = self.size
        c = np.asarray(corners, float).reshape(4, 2)
        m = c - c.mean(0)
        c = c[np.argsort(np.arctan2(m[:, 1], m[:, 0]))]  # 在畫面裡順時針
        e = np.roll(c, -1, 0) - c
        if (e[:, 0] * np.roll(e, -1, 0)[:, 1] - e[:, 1] * np.roll(e, -1, 0)[:, 0] < 2e-4 * w * w).any():  # 要是凸的，也不能擠成一直線
            return None
        c = (c - [w / 2, h / 2]) / w
        ways = [self._search(np.roll(c, k, 0)) for k in (0, 1)]
        k = int(ways[1][0][0] > ways[0][0][0])
        size, best = self.soft.shape[1::-1], None
        for _, H, f, bend in ways[k][:3] if snap else ():
            try:
                th = pose(H, f, size)[0]
                if _backwards(_to_court(th, size)[1].center):
                    th = pose(H @ _TURN, f, size)[0]
                th[7] = bend * f**2
                th = fit(self.soft, th, (0.006, 0.004, 0.004))
                cal = grade(self.soft, th)
                at = (cal.court.to_image(COURT_CORNERS) - [size[0] / 2, size[1] / 2]) / size[0]
            except (np.linalg.LinAlgError, ValueError):
                continue
            moved = min(np.abs(np.roll(at, t, 0) - np.roll(c, k, 0)).max() for t in (0, 2))
            if best is None or cal.support - 6 * moved > best[0]:
                best = cal.support - 6 * moved, th
        if best:
            th = best[1]
            th[0] -= np.log(self.scale)
            cal = grade(self.full, fit(self.full, th, (0.004, 0.003, 0.0025)))
            seen = clues(th, self.full)
            if cal.error_px < 2 and (cal.support > 0.55 or cal.support > 0.25 and seen is not None and judge(seen)[1] > 0.5):
                return cal
        q = np.roll(c, k, 0) * w + [w / 2, h / 2]
        cam = Camera(Court(q), self.size)
        if _backwards(cam.center):
            cam = Camera(Court(np.roll(q, 2, 0)), self.size)
        return Calibration(cam.court, cam, float("nan"), 0.0)
