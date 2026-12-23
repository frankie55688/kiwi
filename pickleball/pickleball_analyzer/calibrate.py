"""自動球場校正：影像 → 相機位置、焦距、鏡頭變形。

1. 找出畫面裡所有白色細線，列舉「哪條線是底線、廚房線、邊線」的所有可能，
   把整個球場模型投影回去比對，選出最吻合的一組。
2. 沿著每一條球場線（和網子上緣）量測線中心的次像素位置，用最小平方法把相機參數調到最準。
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
    support: float  # 看得到的球場線有多少比例對得上（0~1）

    @property
    def reliable(self) -> bool:
        return self.support > 0.55 and self.error_px < 2.0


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
    """沿法線方向找最亮的細線。回傳 (相對偏移, 對比)；找不到時對比 = 0。"""
    st = 0.5
    s = np.arange(-reach, reach + st / 2, st, np.float32)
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
    r[(nl < 2) | (nr < 2)] = -1e3
    k = np.argmax(r - 0.25 * np.abs(s)[None], axis=1)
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


def _normals(th, X, N, size):
    a, b = _project(th, X - N * _H, size), _project(th, X + N * _H, size)
    d = b - a
    w = np.linalg.norm(d, axis=1)
    return d / np.maximum(w, 1e-6)[:, None], np.clip(w, 1.2, 40)


def refine(img: np.ndarray, camera: Camera, reach=(0.02, 0.01, 0.005, 0.004), lens: bool = True) -> Calibration:
    """由粗略的相機開始，量測球場線 → 調整參數，反覆幾次。img：line_image() 的結果。"""
    size = (img.shape[1], img.shape[0])
    X, N, net = _model()
    th = _theta(camera)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    f0 = np.log(size[0] * 1.3)
    for it, rc in enumerate(reach):
        rc_px = max(3.0, rc * size[0])
        for _ in range(3):
            uv = _project(th, X, size)
            n, w = _normals(th, X, N, size)
            off, con, inside = _measure(img, uv, n, w, max(rc_px, 3.0), 7.0)
            ok = con > 0
            if ok.sum() < 20:
                break
            m = uv + off[:, None] * n
            wt = np.sqrt(np.clip(con / 25, 0.3, 1)) * np.where(net, 0.5, 1.0) / 0.8  # 網子高度常有誤差，權重較低
            free = np.array([0, 1, 2, 3, 4, 5, 6] + ([7] if lens and it >= 1 else []))

            def resid(q):
                r = ((_project(q, X[ok], size) - m[ok]) * n[ok]).sum(1) * wt[ok]
                return r

            lam = 1e-3
            for _ in range(6):
                r = resid(th)
                J = np.empty((len(r), len(free)))
                for a, p in enumerate(free):
                    h = 1e-5 * max(1.0, abs(th[p]))
                    q = th.copy()
                    q[p] += h
                    J[:, a] = (resid(q) - r) / h
                c = max(1.0, 1.5 * 1.4826 * np.median(np.abs(r)))
                g = 1 / (1 + (r / c) ** 2) ** 2  # Geman–McClure：完全忽略離群點
                A = (J * g[:, None]).T @ J
                b = (J * g[:, None]).T @ r
                prior = np.zeros(len(free))
                prior[0] = 1 / 1.0**2
                b[0] += (th[0] - f0) * prior[0]
                if 7 in free:
                    prior[-1] = 1 / 0.05**2
                    b[-1] += th[7] * prior[-1]
                step = -np.linalg.solve(A + np.diag(prior + lam * np.diag(A) + 1e-12), b)
                th = th.copy()
                th[free] += step
                if np.abs(step).max() < 1e-7:
                    break
    uv = _project(th, X, size)
    n, w = _normals(th, X, N, size)
    off, con, inside = _measure(img, uv, n, w, max(4.0, 0.006 * size[0]), 7.0)
    vis = inside & ~net
    good = (con > 0) & (np.abs(off) < np.maximum(2.0, 0.5 * w)) & vis
    sup = float(good.sum() / max(vis.sum(), 1)) if vis.sum() > 25 else 0.0
    err = float(np.median(np.abs(off[good]))) if good.any() else 99.0
    court, cam = _to_court(th, size)
    return Calibration(court, cam, err, sup)


# ---------------------------------------------------------------- 從零開始找球場
def _lines(img: np.ndarray, limit: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """白色細線 → (橫線, 縱線) 的齊次座標，以及細線遮罩。"""
    h, w = img.shape
    k = max(9, int(w * 0.016) | 1)
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    hat = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    thr = max(14.0, float(np.percentile(hat, 93)) * 0.6)
    mask = ((hat > thr) * 255).astype(np.uint8)
    seg = cv2.HoughLinesP(mask, 1, np.pi / 720, int(0.05 * w), minLineLength=0.05 * w, maxLineGap=0.015 * w)
    if seg is None:
        return np.zeros((0, 3)), np.zeros((0, 3)), mask
    seg = seg.reshape(-1, 4).astype(float)
    d = seg[:, 2:] - seg[:, :2]
    ln = np.hypot(*d.T)
    order = np.argsort(-ln)
    out = [[], []]
    for i in order:  # 合併共線的線段，累加長度
        x0, y0, x1, y1 = seg[i]
        L = np.cross([x0, y0, 1.0], [x1, y1, 1.0])
        L /= np.hypot(L[0], L[1])
        kind = 0 if abs(d[i, 1]) < 0.55 * abs(d[i, 0]) else 1
        for q in out[kind]:
            a, b = seg[q["i"], :2], seg[q["i"], 2:]
            near = max(abs(L @ [*a, 1]), abs(L @ [*b, 1])) < 0.006 * w or \
                max(abs(q["L"] @ [x0, y0, 1]), abs(q["L"] @ [x1, y1, 1])) < 0.0035 * w
            if near and abs(q["L"][:2] @ L[:2]) > 0.9985:
                q["len"] += ln[i]
                break
        else:
            if len(out[kind]) < 60:
                out[kind].append({"i": i, "L": L, "len": ln[i]})
    pick = [np.array([q["L"] for q in sorted(o, key=lambda q: -q["len"])[:limit]]).reshape(-1, 3) for o in out]
    return pick[0], pick[1], mask


def detect(frame: np.ndarray, top: int = 6) -> Calibration:
    """從一張（最好沒有人的）畫面自動找出球場。找不到會丟出 RuntimeError。"""
    H, W = frame.shape[:2]
    sc = min(1.0, 960 / W)
    small = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else frame
    img = line_image(small)
    hz, vt, mask = _lines(img)
    if len(hz) < 2 or len(vt) < 2:
        raise RuntimeError("找不到足夠的球場線")
    size = (small.shape[1], small.shape[0])
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    ys = [_H, _N - _K + _H, _N + _K - _H, _L - _H]
    xs = [_H, _W / 2, _W - _H]
    a, b = np.triu_indices(len(hz), 1)
    c, d = np.triu_indices(len(vt), 1)
    hp = np.stack([hz[a], hz[b]], 1)
    # 上下排序：影像中央處較高的是遠端
    yc = -(hp[..., 0] * size[0] / 2 + hp[..., 2]) / np.where(np.abs(hp[..., 1]) < 1e-6, 1e-6, hp[..., 1])
    hp = np.where((yc[:, 0] > yc[:, 1])[:, None, None], hp[:, ::-1], hp)
    keep = np.abs(yc[:, 0] - yc[:, 1]) > 0.02 * size[1]
    hp = hp[keep]
    vp = np.stack([vt[c], vt[d]], 1)
    xc = -(vp[..., 1] * size[1] * 0.75 + vp[..., 2]) / np.where(np.abs(vp[..., 0]) < 1e-6, 1e-6, vp[..., 0])
    vp = np.where((xc[:, 0] > xc[:, 1])[:, None, None], vp[:, ::-1], vp)
    vp = vp[np.abs(xc[:, 0] - xc[:, 1]) > 0.03 * size[0]]
    if not len(hp) or not len(vp):
        raise RuntimeError("找不到足夠的球場線")
    # 四個交點：遠左、遠右、近右、近左
    P = np.stack([np.cross(hp[:, None, i], vp[None, :, j]) for i, j in ((0, 0), (0, 1), (1, 1), (1, 0))], 2)
    P = P.reshape(-1, 4, 3)
    ok = np.all(np.abs(P[..., 2]) > 1e-6, axis=1)
    P = P[ok]
    q = P[..., :2] / P[..., 2:]
    ok = np.all((q[..., 0] > -1.5 * size[0]) & (q[..., 0] < 2.5 * size[0]) & (q[..., 1] > -0.5 * size[1]) & (q[..., 1] < 2.5 * size[1]), 1)
    q = q[ok]
    X, _, net = _model(1.0)
    G = X[~net][:, :2]
    Gh = np.column_stack([G, np.ones(len(G))])
    best: list[tuple[float, np.ndarray]] = []
    corners = np.column_stack([COURT_CORNERS, np.ones(4)])
    for i in range(4):
        for j in range(i + 1, 4):
            for k in range(3):
                for m in range(k + 1, 3):
                    src = np.array([[xs[k], ys[i]], [xs[m], ys[i]], [xs[m], ys[j]], [xs[k], ys[j]]])
                    Hs = _homographies(src, q)
                    good = np.isfinite(Hs).all((1, 2))
                    good &= _plausible(Hs, corners, size)
                    Hs = Hs[good]
                    for z in range(0, len(Hs), 4000):
                        h = Hs[z:z + 4000]
                        p = np.einsum("nij,gj->ngi", h, Gh)
                        u, v = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
                        ins = (u >= 0) & (u < size[0] - 1) & (v >= 0) & (v < size[1] - 1) & (p[..., 2] > 0)
                        dd = dist[np.clip(v, 0, size[1] - 1).astype(int), np.clip(u, 0, size[0] - 1).astype(int)]
                        hit = np.where(ins, np.exp(-0.5 * (dd / 1.8) ** 2), 0).sum(1)
                        n_in = ins.sum(1)
                        s = (hit - 0.35 * (n_in - hit)) / len(G) * (n_in > 0.45 * len(G))
                        for g in np.argsort(-s)[:4]:
                            best.append((float(s[g]), h[g]))
    best.sort(key=lambda t: -t[0])
    results = []
    for s, h in best[:top * 3]:
        c4 = corners @ h.T
        court = Court(c4[:, :2] / c4[:, 2:])
        try:
            cal = refine(img, Camera(court, size), reach=(0.015, 0.008, 0.005), lens=False)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if np.isfinite(cal.error_px) and cal.camera.center[2] > 2:
            results.append(cal)
        if len(results) >= top:
            break
    if not results:
        raise RuntimeError("找不到球場，請手動指定四個角點")
    best_cal = max(results, key=lambda c: c.support - 0.08 * c.error_px)
    full = line_image(frame)
    cam = Camera(Court(best_cal.court.image_corners / sc), (W, H), focal=best_cal.camera.focal / sc)
    out = refine(full, cam, reach=(0.008, 0.005, 0.004))
    if out.support < 0.4:
        raise RuntimeError("球場線不夠清楚，請手動指定四個角點")
    return out


def _homographies(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src (4,2) → 每一組 dst (N,4,2) 的單應矩陣 (N,3,3)。"""
    n = len(dst)
    A = np.zeros((n, 8, 8))
    b = np.zeros((n, 8))
    x, y = src[:, 0], src[:, 1]
    u, v = dst[..., 0], dst[..., 1]
    A[:, :4, 0], A[:, :4, 1], A[:, :4, 2] = x, y, 1
    A[:, 4:, 3], A[:, 4:, 4], A[:, 4:, 5] = x, y, 1
    A[:, :4, 6], A[:, :4, 7] = -u * x, -u * y
    A[:, 4:, 6], A[:, 4:, 7] = -v * x, -v * y
    b[:, :4], b[:, 4:] = u, v
    det = np.abs(np.linalg.det(A))
    ok = det > 1e-3
    h = np.full((n, 9), np.nan)
    if ok.any():
        h[ok, :8] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        h[ok, 8] = 1
    return h.reshape(n, 3, 3)


def _plausible(Hs: np.ndarray, corners: np.ndarray, size) -> np.ndarray:
    """遠端要比近端小、左右不能翻面、球場佔畫面的比例合理。"""
    with np.errstate(all="ignore"):
        p = np.einsum("nij,cj->nci", Hs, corners)
        front = np.all(p[..., 2] > 0, axis=1)
        q = p[..., :2] / p[..., 2:]
        far, near = q[:, 1, 0] - q[:, 0, 0], q[:, 2, 0] - q[:, 3, 0]
        top, bot = (q[:, 0, 1] + q[:, 1, 1]) / 2, (q[:, 2, 1] + q[:, 3, 1]) / 2
        return front & (far > 0.08 * size[0]) & (near > 1.02 * far) & (near < 5 * size[0]) & (bot - top > 0.12 * size[1])
