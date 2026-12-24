"""把逐幀的 3D 骨架解成一段連貫、合乎人體的動作，給 3D 動畫和疊圖用。

逐幀的骨架有幾個毛病：骨頭忽長忽短、站著的腳會滑會浮、從高處拍的人會往前倒。這裡把一位球員整段的動作當成一組未知數，
讓所有條件一次滿足（迭代重加權最小平方，每一輪用共軛梯度法解）：
  · 投影回影像，要落在看到的關節上
  · 骨頭長度固定（照這個人在影像上的長度估計）
  · 踩在地上的腳不滑、不浮起來、不陷下去；膝蓋只會往前彎
  · 動作連貫：每個關節的加速度有限
  · 擊球那一刻，球拍要在球上
深度（離鏡頭多遠）單靠影像看不出來，用骨架模型的猜測，但先把固定的傾斜扳正：平均來說，重心要在兩腳上方。

誰打的、打在哪裡是解碼器決定的，這裡不會改變那些結果。
"""
from __future__ import annotations

import numpy as np

from .pose import _J, JOINTS, Body

# 體型 1.0 的人，關節中心之間的距離（英尺）
SIZE_FT = {"sho": 1.13, "hip": 0.64, "side": 1.74, "upper": 0.97, "fore": 0.87, "hand": 0.27, "thigh": 1.36, "shin": 1.38,
           "foot": 0.78, "heel": 0.30, "toe": 0.62, "ear": 0.50, "nose": 0.42, "neck": 0.92}


def _both(name, a, b, sd):
    return [(name, f"{s}_{a}", f"{s}_{b}", sd) for s in "lr"]


# 長度固定的連線：(名稱, 關節, 關節, 允許的誤差)
LINKS = [("sho", "l_shoulder", "r_shoulder", 0.04), ("hip", "l_hip", "r_hip", 0.03), *_both("side", "shoulder", "hip", 0.05),
         ("diag", "l_shoulder", "r_hip", 0.05), ("diag", "r_shoulder", "l_hip", 0.05), *_both("upper", "shoulder", "elbow", 0.025),
         *_both("fore", "elbow", "wrist", 0.025), *_both("hand", "wrist", "hand", 0.03), *_both("thigh", "hip", "knee", 0.025),
         *_both("shin", "knee", "ankle", 0.025), *_both("foot", "heel", "toe", 0.02), *_both("heel", "ankle", "heel", 0.02),
         *_both("toe", "ankle", "toe", 0.03), ("ear", "l_ear", "r_ear", 0.03), ("nose", "nose", "l_ear", 0.03), ("nose", "nose", "r_ear", 0.03),
         *_both("neck", "ear", "shoulder", 0.10)]
_A, _B = (np.array([_J[q[k]] for q in LINKS]) for k in (1, 2))
_LINK_W2 = np.array([q[3] for q in LINKS])[:, None] ** -2.0


def _per_joint(table: dict, other: float = 1.0) -> np.ndarray:
    return np.array([table.get(n.split("_")[-1], other) for n in JOINTS])


_SEE = _per_joint({"hip": 1.5, "shoulder": 1.2, "hand": 1.6, "heel": 1.3, "toe": 1.3})  # 影像上每個關節認得多準（相對值，越大越不準）
_MOVE = _per_joint({"hip": 0.012, "shoulder": 0.015, "ear": 0.015, "nose": 0.015, "knee": 0.022, "ankle": 0.025, "heel": 0.025, "toe": 0.028,
                    "elbow": 0.028, "wrist": 0.035, "hand": 0.04})  # 25 Hz 時，每一步的速度變化（英尺）
MASS = _per_joint({"ear": 0.0405, "shoulder": 0.140, "elbow": 0.0213, "wrist": 0.0129, "hip": 0.181, "knee": 0.0697, "ankle": 0.0346}, 0.0)  # 重心
_FEET = {s: [_J[f"{s}_{k}"] for k in ("ankle", "heel", "toe")] for s in "lr"}
_SOLES = [_J["l_heel"], _J["l_toe"], _J["r_heel"], _J["r_toe"]]
_HIPS = [_J["l_hip"], _J["r_hip"]]
SOLE = 0.06  # 腳跟、腳尖的關節點離地多高
REACH, RING = 0.95, 0.2  # 手腕 → 拍面中心，和允許的誤差


def _groups(a: np.ndarray, b: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """把連線分成幾組，同一組裡每個關節最多出現一次，才能直接用索引相加。"""
    left, out = list(range(len(a))), []
    while left:
        used, k = set(), []
        for i in left:
            if not {a[i], b[i]} & used:
                used |= {a[i], b[i]}
                k.append(i)
        left = [i for i in left if i not in k]
        out.append((a[k], b[k], np.array(k)))
    return out


_GROUPS = _groups(_A, _B)


def _sizes(uv: np.ndarray, vis: np.ndarray, depth: np.ndarray, focal: np.ndarray) -> dict[str, float]:
    """這個人的骨頭多長：影像上看到的長度，加上骨架模型猜的深度差，取中位數。（高估 2%，站直的人膝蓋就會彎 20 度。）"""
    s = {}
    for k in ("sho", "hip", "side", "upper", "fore", "thigh", "shin", "foot"):
        v = []
        for name, a, b, _ in LINKS:
            if name == k:
                a, b = _J[a], _J[b]
                ok = np.minimum(vis[:, a], vis[:, b]) > 0.7
                flat = np.linalg.norm(uv[:, a] - uv[:, b], axis=1) * 0.5 * (depth[:, a] + depth[:, b]) / focal
                v.append(np.hypot(flat, depth[:, a] - depth[:, b])[ok])
        v = np.concatenate(v)
        if len(v) >= 12:
            s[k] = float(np.median(v)) / SIZE_FT[k]
    body = float(np.clip(np.median([s[k] for k in ("side", "upper", "thigh", "shin") if k in s] or [1.0]), 0.6, 1.5))
    out = {k: v * body * float(np.clip((s.get(k, body) / body) ** 0.7, 0.88, 1.12)) for k, v in SIZE_FT.items()}
    a, b = out["sho"], out["hip"]
    out["diag"] = float(np.sqrt(max(out["side"] ** 2 - ((a - b) / 2) ** 2, 1.0) + ((a + b) / 2) ** 2))
    return out | {"body": body}


def _upright(C: np.ndarray, V: np.ndarray, view: np.ndarray, cams: list) -> np.ndarray:
    """各關節相對骨盆的位移 V (K, 21, 3)，把每個機位固定的傾斜扳正：平均來說重心要在兩腳上方。"""
    V = V.copy()
    lean = np.einsum("n,knj->kj", MASS, V) - 0.5 * (V[:, _FEET["l"]].mean(1) + V[:, _FEET["r"]].mean(1))
    for k in np.unique(view):
        m = view == k
        d = (C[m] - cams[k].center) * [1, 1, 0]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        out = np.median((lean[m] * d).sum(1) / np.maximum(lean[m, 2], 0.8))
        th = float(np.clip(np.arctan(out), -0.5, 0.5)) * m.sum() / (m.sum() + 8)
        h, z = np.einsum("knj,kj->kn", V[m], d), V[m][..., 2]
        V[m] += ((np.cos(th) - 1) * h - np.sin(th) * z)[..., None] * d[:, None]
        V[m, :, 2] = np.sin(th) * h + np.cos(th) * z
    return V


def _standing(t: np.ndarray, view: np.ndarray, spot: np.ndarray, unit: np.ndarray, at: np.ndarray) -> np.ndarray:
    """在 at 這些時刻，這隻腳是不是站著沒動。spot (K, 2)：腳在影像上的位置；unit (K,)：那個距離的 1 像素是幾英尺。"""
    K = len(t)
    j = np.arange(K)[:, None] + np.arange(-4, 5)
    ok = (j >= 0) & (j < K)
    j = np.clip(j, 0, K - 1)
    x = t[j] - t[:, None]
    ok &= (np.abs(x) < 0.095) & (view[j] == view[:, None])
    n = ok.sum(1)
    x = np.where(ok, x - ((x * ok).sum(1) / n)[:, None], 0.0)
    v = np.linalg.norm(np.einsum("kj,kjc->kc", x, spot[j]) / np.maximum((x**2).sum(1), 1e-9)[:, None], axis=1) * unit
    slow = (n >= 3) & (np.ptp(x, axis=1) > 0.07) & (v < 1.1)
    near = np.clip(np.searchsorted(t, at), 1, K - 1)
    seen = np.minimum(np.abs(at - t[near - 1]), np.abs(at - t[near])) < 0.1
    return seen & (np.interp(at, t, slow.astype(float)) > 0.6)


def _inv3(M: np.ndarray) -> np.ndarray:
    """對稱 3×3 矩陣的反矩陣；M (N, 3, 3, T)。"""
    a, b, c, d, e, f = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2], M[:, 1, 1], M[:, 1, 2], M[:, 2, 2]
    A, B, C = d * f - e * e, c * e - b * f, b * e - c * d
    D, E, F = a * f - c * c, b * c - a * e, a * d - b * b
    return np.stack([np.stack([A, B, C], 1), np.stack([B, D, E], 1), np.stack([C, E, F], 1)], 1) / (a * A + b * B + c * C)[:, None, None]


def _mul(M: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.einsum("nijt,njt->nit", M, x)


class _Rigid:
    """粗網格：整個人慢慢平移、轉動（共軛梯度法最難收斂的方向）直接解出來。每 STEP 格一個節點，節點之間線性內插。"""

    STEP = 5

    def __init__(self, X, D0, D1, wa, wd, look, knees):
        N, _, T = X.shape
        self.Q = Q = X - 0.5 * (X[_HIPS[0]] + X[_HIPS[1]])
        self.a = np.minimum(np.arange(T) // self.STEP, (T - 1) // self.STEP)
        self.w = np.arange(T) / self.STEP - self.a
        self.n = n = self.a[-1] + 2 + (self.a[-1] % 2)  # 節點數（偶數，兩個一組）
        self.start = np.unique(self.a, return_index=True)[1]
        O = np.zeros((N, T))
        U = np.zeros((N, 3, 6, T))  # 平移、轉動時每個關節往哪裡動
        U[:, 0, 0] = U[:, 1, 1] = U[:, 2, 2] = 1
        U[:, :, 3], U[:, :, 4], U[:, :, 5] = (np.stack(v, 1) for v in ([O, -Q[:, 2], Q[:, 1]], [Q[:, 2], O, -Q[:, 0]], [-Q[:, 1], Q[:, 0], O]))
        S0 = np.einsum("nimt,nilt->mlt", U, np.einsum("nijt,njlt->nilt", D0, U))
        g = np.cross(Q, look[None], axis=1)
        S0[3:, 3:] += np.einsum("nit,njt->ijt", g * wd[:, None], g)
        for hip, knee, ankle, fw, wk in knees:
            g = np.cross(Q[knee] - 0.5 * (Q[hip] + Q[ankle]), fw, axis=0)
            S0[3:, 3:] += np.einsum("it,jt->ijt", g * wk, g)
        S1 = np.einsum("nimt,nilt->mlt", U[..., :-1], np.einsum("nijt,njlt->nilt", D1, U[..., 1:]))
        S2 = np.einsum("nimt,nilt->mlt", U[..., :-2] * wa[:, None, None], U[..., 2:])
        C = np.zeros((n, 3, 6, 6))  # C[k, d]：節點 k 和 k + d
        for lag, S in ((0, S0), (1, S1), (2, S2)):
            S, i, j = S.transpose(2, 0, 1), np.arange(T - lag), np.arange(lag, T)
            for p in (0, 1):
                for q in (0, 1):
                    ka, kb = self.a[i] + p, self.a[j] + q
                    v = S * ((self.w[i] if p else 1 - self.w[i]) * (self.w[j] if q else 1 - self.w[j]))[:, None, None]
                    up = kb >= ka
                    np.add.at(C, (ka[up], (kb - ka)[up]), v[up])
                    if lag:  # 對稱的另一半
                        lo = kb <= ka
                        np.add.at(C, (kb[lo], (ka - kb)[lo]), v[lo].transpose(0, 2, 1))
        self._factor(C)

    def _factor(self, C):
        n = self.n // 2
        D, E = np.zeros((n, 12, 12)), np.zeros((n, 12, 12))  # 兩個節點一組：三對角的 12×12 小塊
        D[:, :6, :6], D[:, :6, 6:], D[:, 6:, 6:] = C[::2, 0], C[::2, 1], C[1::2, 0]
        D[:, 6:, :6] = C[::2, 1].transpose(0, 2, 1)
        E[:, :6, :6], E[:, 6:, :6], E[:, 6:, 6:] = C[::2, 2], C[1::2, 1], C[1::2, 2]
        D += np.eye(12) * 1e-3
        self.E, self.inv, self.L = E, [], [None]
        S = D[0]
        for k in range(n):
            if k:
                self.L.append(E[k - 1].T @ self.inv[-1])
                S = D[k] - self.L[-1] @ E[k - 1]
            self.inv.append(np.linalg.inv(S))

    def __call__(self, R):
        """R (N, 3, T) → 粗網格上的修正量。"""
        y = np.concatenate([R.sum(0), np.cross(self.Q, R, axis=1).sum(0)])
        c = np.zeros((6, self.n))
        k = len(self.start)
        c[:, :k] += np.add.reduceat(y * (1 - self.w), self.start, axis=1)
        c[:, 1:k + 1] += np.add.reduceat(y * self.w, self.start, axis=1)
        r = c.T.reshape(-1, 12)
        for k in range(1, len(r)):
            r[k] -= self.L[k] @ r[k - 1]
        r[-1] = self.inv[-1] @ r[-1]
        for k in range(len(r) - 2, -1, -1):
            r[k] = self.inv[k] @ (r[k] - self.E[k] @ r[k + 1])
        c = r.reshape(-1, 6).T
        y = c[:, self.a] * (1 - self.w) + c[:, self.a + 1] * self.w
        return y[:3] + np.cross(y[3:], self.Q, axisa=0, axisb=1, axisc=1)


def _solve(t, view, uv, vis, P, dep, X0, hz, size, hits=(), outer=6, inner=20, log=None):
    """一段動作。K 筆觀測：t 秒（從這一段開頭算起，由小到大）、view 機位、uv (K, 21, 2)、vis (K, 21)、P (K, 3, 4)（第三列是單位向量）、
    dep (K, 21) 各關節比骨盆遠多少（英尺）。X0 (T, 21, 3)：起點。hits：[(秒, "l"／"r", 球的位置)]。→ (T, 21, 3)"""
    T, N = X0.shape[:2]
    X = X0.transpose(1, 2, 0).copy()  # (關節, xyz, 時刻)：時刻放最後，運算最快
    x = np.clip(t * hz, 0, T - 1 - 1e-6)
    g = x.astype(int)
    f = (x - g)[:, None, None]
    cell, start = np.unique(g, return_index=True)
    ell = np.array([size[k] for k, *_ in LINKS])[:, None]
    move = _MOVE[:, None] * (25.0 / hz) ** 2
    grid = np.arange(T) / hz

    def spread(q, w0, w1):
        """每筆觀測的量，加到前後兩格上。"""
        out = np.zeros((T, *q.shape[1:]))
        out[cell] += np.add.reduceat(q * w0, start, axis=0)
        out[cell + 1] += np.add.reduceat(q * w1, start, axis=0)
        return out

    # 影像：關節對得多準；深度換算到每一格（用同一個機位最近的觀測）
    tall = np.maximum(np.percentile(uv[..., 1], 97, axis=1) - uv[..., 1].min(1), 20.0)
    see = np.clip(vis, 0.03, 1.0) / ((0.012 * tall + 0.8)[:, None] * _SEE)
    b = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    a = b - 1
    u = np.clip((grid - t[a]) / np.maximum(t[b] - t[a], 1e-6), 0, 1)
    u = np.where(view[a] == view[b], u, u > 0.5)
    ok = np.minimum(np.abs(grid - t[a]), np.abs(grid - t[b])) < 0.1
    look = P[np.where(u > 0.5, b, a), 2, :3].T  # (3, T)
    dep = (dep[a] * (1 - u)[:, None] + dep[b] * u[:, None]).T  # (N, T)
    wd = np.where(ok, 0.32**-2.0, 0.05) * np.ones((N, 1))

    # 站定的腳
    calm = np.zeros((2, T))
    for q, s in enumerate("lr"):
        Y = X[_FEET[s]].mean(0).T
        far = np.einsum("kj,kj->k", P[:, 2, :3], Y[g]) + P[:, 2, 3]
        on = _standing(t, view, uv[:, _FEET[s]].mean(1), far / np.linalg.norm(P[:, 0, :3], axis=1), grid)
        on &= X[_FEET[s][1:], 2].min(0) < 0.45
        for i, j in np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])).reshape(-1, 2):
            if j - i >= 4:
                calm[q, i:j] = 1
    foot = np.array([0, 0, 1, 1])  # _SOLES 的每一點是哪隻腳

    for it in range(outer):
        # 投影（在目前的位置展開成線性）
        Y = X.transpose(2, 0, 1)
        Y = Y[g] * (1 - f) + Y[g + 1] * f
        d = np.maximum(np.einsum("kj,knj->kn", P[:, 2, :3], Y) + P[:, 2, 3][:, None], 3.0)
        r = ((np.einsum("kij,knj->kni", P[:, :2, :3], Y) + P[:, None, :2, 3]) / d[..., None] - uv) * see[..., None]
        w = (see / np.sqrt(1 + (r**2).sum(-1) / 6.0) / d)[..., None]  # 差很多的關節（多半認錯了）降低權重
        G = (P[:, None, :2, :3] - uv[..., None] * P[:, None, None, 2, :3]) * w[..., None]
        H = np.einsum("knij,knil->knjl", G, G)
        q, f4 = np.einsum("knij,kni->knj", G, (uv * P[:, None, 2, 3:4] - P[:, None, :2, 3]) * w), f[..., None]
        D0 = spread(H, (1 - f4) ** 2, f4**2).transpose(1, 2, 3, 0).copy()
        D1 = np.zeros((T, N, 3, 3))
        D1[cell] = np.add.reduceat(H * f4 * (1 - f4), start, axis=0)
        D1 = D1[:-1].transpose(1, 2, 3, 0).copy()
        rhs = spread(q, 1 - f, f).transpose(1, 2, 0).copy()
        # 動作連貫
        acc = X[..., 2:] - 2 * X[..., 1:-1] + X[..., :-2]
        wa = move**-2.0 / (1 + (acc**2).sum(1) / (2 * move) ** 2)  # (N, T-2)
        same, step = np.full((N, T), 1e-6), np.zeros((N, T - 1))
        same[:, 2:] += wa
        same[:, 1:-1] += 4 * wa
        same[:, :-2] += wa
        step[:, 1:] -= 2 * wa
        step[:, :-1] -= 2 * wa
        # 站定的腳不滑
        for q, s in enumerate("lr"):
            v = X[_FEET[s], :, 1:] - X[_FEET[s], :, :-1]
            wv = calm[q, 1:] * calm[q, :-1] * 1e4 / (1 + (v**2).sum(1) / 0.04**2)
            same[np.ix_(_FEET[s], range(1, T))] += wv
            same[np.ix_(_FEET[s], range(T - 1))] += wv
            step[_FEET[s]] -= wv
        for i in range(3):
            D0[:, i, i] += same
            D1[:, i, i] += step
        # 地板
        z = X[_SOLES, 2]
        lows = np.minimum(z[[0, 0, 2, 2]], z[[1, 1, 3, 3]])
        wz = np.where(z < SOLE, 0.03**-2.0, 0.0)
        wz = np.maximum(wz, np.where((calm[foot] > 0) & (z <= lows), 0.04**-2.0, np.where((calm[foot] > 0) & (z < 0.25), 0.08**-2.0, 0.0)))
        wz = np.maximum(wz, (z <= z.min(0)) * 0.25**-2.0)
        D0[_SOLES, 2, 2] += wz
        rhs[_SOLES, 2] += wz * SOLE
        # 擊球：手腕離球剛好一支球拍的長度；拍子大致順著前臂和手掌
        for th, side, ball in hits:
            i = int(min(max(th * hz, 0), T - 1 - 1e-6))
            v = min(max(th * hz - i, 0.0), 1.0)
            e, h, m = (X[_J[f"{side}_{k}"], :, i] * (1 - v) + X[_J[f"{side}_{k}"], :, i + 1] * v for k in ("elbow", "wrist", "hand"))
            k = 0.55 * (h - e) / max(np.linalg.norm(h - e), 1e-3) + 0.45 * (m - h) / max(np.linalg.norm(m - h), 1e-3)
            goal = ball - REACH * k / max(np.linalg.norm(k), 1e-3)
            far = max(np.linalg.norm(h - ball), 1e-3)
            r = (h - ball) / far
            wh, wk = RING**-2.0 / (1 + (far - REACH) ** 2), 1 / (1 + ((goal - h) ** 2).sum() / 1.5**2)
            j, W, q = _J[f"{side}_wrist"], wh * np.outer(r, r) + wk * np.eye(3), wh * (r @ ball + REACH) * r + wk * goal
            D0[j, :, :, i] += (1 - v) ** 2 * W
            D0[j, :, :, i + 1] += v**2 * W
            D1[j, :, :, i] += v * (1 - v) * W
            rhs[j, :, i] += (1 - v) * q
            rhs[j, :, i + 1] += v * q
        # 骨頭長度
        e = X[_A] - X[_B]
        n = np.sqrt((e**2).sum(1))
        e /= np.maximum(n, 1e-6)[:, None]
        q = (_LINK_W2 * ell)[:, None] * e
        for ja, jb, k in _GROUPS:
            rhs[ja] += q[k]
            rhs[jb] -= q[k]
        # 膝蓋往前彎
        knees = []
        for s in "lr":
            hip, knee, ankle, heel, toe = (_J[f"{s}_{k}"] for k in ("hip", "knee", "ankle", "heel", "toe"))
            fw = (X[toe] - X[heel]) * np.array([[1.0], [1.0], [0.0]])
            fw /= np.maximum(np.sqrt((fw**2).sum(0)), 1e-3)
            wk = np.where(((X[knee] - 0.5 * (X[hip] + X[ankle])) * fw).sum(0) < 0.03, 0.05**-2.0, 0.0)
            if wk.any():
                knees.append((hip, knee, ankle, fw, wk))
                q = 0.03 * wk * fw
                rhs[knee] += q
                rhs[hip] -= 0.5 * q
                rhs[ankle] -= 0.5 * q
        # 深度：相對於骨盆
        q = wd * dep
        q[_HIPS] -= 0.5 * q.sum(0)
        rhs += q[:, None] * look

        def A(Z):
            out = _mul(D0, Z)
            out[..., :-1] += _mul(D1, Z[..., 1:])
            out[..., 1:] += _mul(D1, Z[..., :-1])
            out[..., :-2] += wa[:, None] * Z[..., 2:]
            out[..., 2:] += wa[:, None] * Z[..., :-2]
            q = np.einsum("njt,jt->nt", Z, look)
            q = wd * (q - 0.5 * (q[_HIPS[0]] + q[_HIPS[1]]))
            q[_HIPS] -= 0.5 * q.sum(0)
            out += q[:, None] * look
            q = Z[_A] - Z[_B]
            q = (np.einsum("ljt,ljt->lt", q, e) * _LINK_W2)[:, None] * e
            for ja, jb, k in _GROUPS:
                out[ja] += q[k]
                out[jb] -= q[k]
            for hip, knee, ankle, fw, wk in knees:
                q = wk * ((Z[knee] - 0.5 * (Z[hip] + Z[ankle])) * fw).sum(0) * fw
                out[knee] += q
                out[hip] -= 0.5 * q
                out[ankle] -= 0.5 * q
            return out

        M = D0 + np.einsum("nt,it,jt->nijt", wd, look, look)
        q = np.einsum("lit,ljt->lijt", e, e) * _LINK_W2[:, None, None]
        for ja, jb, k in _GROUPS:
            M[ja] += q[k]
            M[jb] += q[k]
        M = _inv3(M)  # 每個關節、每個時刻自己的 3×3 當作預條件，再加上粗網格
        body = _Rigid(X, D0, D1, wa, wd, look, knees)
        R = rhs - A(X)
        Z = _mul(M, R) + body(R)
        p, rz = Z, float((R * Z).sum())
        first = rz
        for c in range(inner):
            Ap = A(p)
            al = rz / max(float((p * Ap).sum()), 1e-12)
            X = X + al * p
            R = R - al * Ap
            Z = _mul(M, R) + body(R)
            now = float((R * Z).sum())
            if now < 1e-6 * first:
                break
            p, rz = Z + now / rz * p, now
        if log is not None:
            log.append((it, c + 1, first, now, float(np.sqrt(np.mean((n - ell) ** 2)))))
    return X.transpose(2, 0, 1)


def refine(bodies: dict[int, Body], cams: list, hands: dict[int, str], shots: list[dict], **how) -> dict[int, Body]:
    """pose.lift() 的結果 → 連貫、骨頭長度固定、腳不滑的動作。shots：每一拍（擊球者、時刻、擊球點）。"""
    out = {}
    for p, body in bodies.items():
        out[p] = body
        if body.seen is None:
            continue
        t, view, uv, vis, C, V = body.seen
        hits = [(s["t"], hands.get(p, "r"), np.array(s["contact"], float)) for s in shots if s["player"] == p]
        P = np.stack([c.P / np.linalg.norm(c.P[2, :3]) for c in cams])[view]
        V = _upright(C, V, view, cams)
        size = _sizes(uv, vis, np.einsum("kj,knj->kn", P[:, 2, :3], C[:, None] + V) + P[:, 2, 3][:, None], np.array([c.focal for c in cams])[view])
        dep = np.einsum("kj,knj->kn", P[:, 2, :3], V - 0.5 * (V[:, _HIPS[:1]] + V[:, _HIPS[1:]]))
        J, hz = body.joints.copy(), body.hz
        ok = np.isfinite(J[:, 0, 0])
        for a, b in np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])).reshape(-1, 2):
            m = (t * hz >= a) & (t * hz <= b - 1)
            if b - a >= 8 and m.sum() >= 4:
                J[a:b] = _solve(t[m] - a / hz, view[m], uv[m], vis[m], P[m], dep[m], J[a:b], hz, size,
                                [(h[0] - a / hz, *h[1:]) for h in hits if a <= h[0] * hz <= b - 1], **how)
        out[p] = Body(hz, J, body.scale, body.sd)
    return out
