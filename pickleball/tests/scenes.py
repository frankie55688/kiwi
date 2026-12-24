"""隨機的球場畫面，用來考驗自動找球場（finder.py），也是它的權重的來源。

每個 seed 是一張不同的照片：站在底線後面、場邊或角落，不同的高度、焦距、鏡頭變形、顏色和線的深淺；
旁邊可能有別的球場、網球線、圍網、看板、影子，還有沒清乾淨的人影。

    python tests/scenes.py 5000 400        # 從 seed 5000 開始測 400 張，印出成功率
    python tests/scenes.py --look 5000 out.png   # 看看這些畫面長什麼樣子
"""
from __future__ import annotations

import sys

import cv2
import numpy as np

from pickleball_analyzer.court import COURT_LENGTH as L, COURT_WIDTH as W, NET_Y as N, NVZ_DEPTH as K, Lens

GRID = np.array([[x, y, 0] for x in (0, 10, 20) for y in (0, 15, 22, 29, 44)], float)
CLOSE = 0.006  # 球場上 15 個點的最大誤差小於畫面寬度的 0.6% 才算找對
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Cam:
    """知道答案的相機。"""

    def __init__(self, size, f, pos, target, roll=0.0, k1=0.0):
        self.size, self.f, self.pos = size, f, np.array(pos, float)
        ahead = np.array(target, float) - self.pos
        ahead /= np.linalg.norm(ahead)
        right = np.array([-ahead[1], ahead[0], 0.0])
        right /= np.linalg.norm(right)
        up = -np.cross(right, ahead)
        up = up if up[2] > 0 else -up
        c, s = np.cos(roll), np.sin(roll)
        right, up = c * right + s * up, c * up - s * right
        R = np.stack([right, -up, ahead])
        self.P = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]]) @ np.column_stack([R, -R @ self.pos])
        self.k1, self.lens = k1, Lens(f, size[0] / 2, size[1] / 2, k1) if k1 else None

    def project(self, X):
        X = np.asarray(X, float).reshape(-1, 3)
        q = np.hstack([X, np.ones((len(X), 1))]) @ self.P.T
        uv = q[:, :2] / np.where(q[:, 2] > 0.05, q[:, 2], np.nan)[:, None]
        return self.lens.distort(uv) if self.lens else uv


def _clip(cam, X):
    """多邊形裁到比畫面大一點的視錐裡（鏡頭後面、太外面的部分去掉），不然投影和變形會翻摺。"""
    w, h = cam.size
    R = np.linalg.solve(np.array([[cam.f, 0, w / 2], [0, cam.f, h / 2], [0, 0, 1.0]]), cam.P)
    Q, wide = np.column_stack([X, np.ones(len(X))]) @ R.T, 1.25 if cam.k1 < 0 else 1.0
    a, b = 0.62 * w / cam.f * wide, 0.62 * h / cam.f * wide
    for n, d in (((0, 0, 1), -0.3), ((1, 0, a), 0), ((-1, 0, a), 0), ((0, 1, b), 0), ((0, -1, b), 0)):
        if not len(Q):
            break
        v, out = Q @ np.array(n, float) + d, []
        for i in range(len(Q)):
            j = (i + 1) % len(Q)
            if v[i] >= 0:
                out.append(Q[i])
            if (v[i] >= 0) != (v[j] >= 0):
                out.append(Q[i] + v[i] / (v[i] - v[j]) * (Q[j] - Q[i]))
        Q = np.array(out).reshape(-1, 3)
    return Q


def poly(img, cam, X, color, sub=12, alpha=1.0):
    X = _clip(cam, np.asarray(X, float))
    if len(X) < 3:
        return
    t = np.linspace(0, 1, sub, endpoint=False)[:, None]
    X = np.vstack([X[i] + (X[(i + 1) % len(X)] - X[i]) * t for i in range(len(X))])  # 切細，變形後的邊才會彎
    q = X[:, :2] / X[:, 2:] * cam.f + [cam.size[0] / 2, cam.size[1] / 2]
    pts = [np.round((cam.lens.distort(q) if cam.lens else q) * 16).astype(np.int32)]
    if alpha >= 1:
        cv2.fillPoly(img, pts, color, cv2.LINE_AA, 4)
    else:
        over = img.copy()
        cv2.fillPoly(over, pts, color, cv2.LINE_AA, 4)
        cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def rect(img, cam, x0, y0, x1, y1, color, **k):
    poly(img, cam, [[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], color, **k)


def lines(img, cam, dx, dy, color, alpha=1.0):
    """一個匹克球場的線。"""
    w = 2 / 12
    for x0, y0, x1, y1 in ((0, 0, w, L), (W - w, 0, W, L), (0, 0, W, w), (0, L - w, W, L), (0, N - K, W, N - K + w), (0, N + K - w, W, N + K),
                           (W / 2 - w / 2, 0, W / 2 + w / 2, N - K), (W / 2 - w / 2, N + K, W / 2 + w / 2, L)):
        rect(img, cam, x0 + dx, y0 + dy, x1 + dx, y1 + dy, color, alpha=alpha)


def tennis_lines(img, cam, color):
    """網球場（36 × 78 呎），中心和匹克球場相同：發球線就在匹克球底線內側 1 呎。"""
    x, a, b = W / 2 - 18, N - 39, N + 39
    for r in ((x, a, x + .2, b), (x + 35.8, a, x + 36, b), (x + 4.5, a, x + 4.7, b), (x + 31.3, a, x + 31.5, b), (x, a, x + 36, a + .3),
              (x, b - .3, x + 36, b), (x + 4.5, N - 21, x + 31.5, N - 20.8), (x + 4.5, N + 20.8, x + 31.5, N + 21), (W / 2 - .1, N - 21, W / 2 + .1, N + 21)):
        rect(img, cam, *r, color)


def net(img, cam, dx, dy, r):
    y, e = N + dy, 1.0
    poly(img, cam, [[-e + dx, y, 0], [W + e + dx, y, 0], [W + e + dx, y, 3], [W / 2 + dx, y, 2.833], [-e + dx, y, 3]], (35, 35, 35),
         alpha=float(r.uniform(0.3, 0.6)))
    x = np.linspace(-e, W + e, 25)
    z = 3 - 0.167 * (1 - np.abs(x - W / 2) / (W / 2 + e))
    tape = np.vstack([np.column_stack([x + dx, 0 * x + y, z]), np.column_stack([x + dx, 0 * x + y, z - 2 / 12])[::-1]])
    poly(img, cam, tape, (int(r.integers(200, 250)),) * 3, sub=2)
    for px in (-e + dx, W + e + dx):
        poly(img, cam, [[px - .1, y, 0], [px + .1, y, 0], [px + .1, y, 3.1], [px - .1, y, 3.1]], (30, 30, 30))


def _camera(r, u, size):
    """隨機的鏡位；重抽到球場大致都在畫面裡為止。"""
    w, h = size
    for _ in range(200):
        kind = str(r.choice(["end", "end", "end", "side", "corner"]))
        if kind == "end":  # 底線後面：手機架在圍網上，或是看台上的長鏡頭
            back = u(8, 30)
            if r.random() < 0.25:
                back = u(30, 110)
            z = u(4, 14) if back < 30 else u(12, 35)
            pos, aim = (u(-4, 24), L + back, z), (W / 2 + u(-3, 3), u(12, 26), 0)
            f = u(0.55, 1.05) * w if back < 30 else u(1.0, 1.35) * w * (back + 22) / 42
        elif kind == "side":
            pos, aim = (W + u(7, 30), N + u(-6, 6), u(5, 16)), (W / 2 + u(-3, 3), N + u(-4, 4), 0)
            f = u(0.42, 0.75) * w * max(1, (pos[0] - 10) / 26)
        else:
            pos, aim = (W + u(2, 12), L + u(2, 14), u(6, 18)), (u(6, 12), u(16, 28), 0)
            f = u(0.5, 0.95) * w
        k1 = u(-0.12, 0.02) if f < 0.8 * w and r.random() < 0.6 else 0.0
        cam = Cam(size, f, pos, aim, np.radians(u(-2.5, 2.5)), k1)
        c = cam.project([[0, 0, 0], [W, 0, 0], [W, L, 0], [0, L, 0]])
        if not np.isfinite(c).all() or k1 and np.abs(c - [w / 2, h / 2]).max() > 0.7 * w:  # 變形模型在太外面不成立
            continue
        ins = (c[:, 0] > 0) & (c[:, 0] < w) & (c[:, 1] > 0) & (c[:, 1] < h)
        if ins.sum() >= (4 if r.random() < 0.7 else 3) and ins[:2].all() and np.ptp(np.clip(c[:, 0], 0, w)) > 0.35 * w:
            break
    return cam, kind


def _backdrop(r, u, cam, ground):
    """天空、看台、樹，以及地面。"""
    w, h = cam.size
    top, bot = np.array([u(60, 230), u(60, 200), u(50, 190)]), np.array([u(40, 160)] * 3)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.clip(top + (bot - top) * np.linspace(0, 1, h)[:, None, None], 0, 255)
    noise = cv2.resize(r.normal(0, 1, (h // 10, w // 10, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    noise = noise + 0.6 * cv2.resize(r.normal(0, 1, (h // 3, w // 3, 3)).astype(np.float32), (w, h))
    img = np.clip(img + noise * u(5, 32), 0, 255).astype(np.uint8)
    # 逐像素看視線有沒有往下（廣角變形時用多邊形會摺起來）
    gx, gy = np.meshgrid(np.arange(0, w, 4) + 2.0, np.arange(0, h, 4) + 2.0)
    q = np.column_stack([gx.ravel(), gy.ravel()])
    q = cam.lens.undistort(q) if cam.lens else q
    ray = np.column_stack([(q[:, 0] - w / 2) / cam.f, (q[:, 1] - h / 2) / cam.f, np.ones(len(q))])
    ray = ray @ np.linalg.solve(np.diag([cam.f, cam.f, 1.0]), np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]]) @ cam.P[:, :3])
    far = np.where(ray[:, 2] < -1e-6, cam.pos[2] / np.maximum(-ray[:, 2], 1e-6), 1e9)
    m = ((ray[:, 2] < 0) & (cam.pos[1] + far * ray[:, 1] > -45)).reshape(gx.shape)
    m = cv2.resize(m.astype(np.float32), (w, h))[..., None]
    return (img * (1 - m) + np.clip(ground, 0, 255) * m).astype(np.uint8)


def scene(seed: int, size=None) -> tuple[np.ndarray, Cam, dict]:
    """→ (畫面, 真正的相機, 這個場景有什麼)"""
    r = np.random.default_rng(seed)

    def u(a, b):
        return float(r.uniform(a, b))

    def T(c):
        return tuple(int(v) for v in np.clip(c, 0, 255))

    paint = [(150, 95, 40), (120, 70, 30), (90, 130, 70), (60, 100, 60), (140, 60, 110), (70, 90, 160), (165, 140, 95), (110, 110, 110), (55, 65, 140),
             (180, 120, 60)]

    def color():
        return np.array(paint[r.integers(10)], float) * u(0.7, 1.2)

    size = size or ((1280, 720) if r.random() < 0.6 else (1920, 1080))
    w, h = size
    cam, kind = _camera(r, u, size)
    around, inside = color(), color()
    kitchen = inside if r.random() < 0.4 else color()
    img = _backdrop(r, u, cam, around)
    more = []  # 旁邊、後面的球場
    if r.random() < 0.55:
        more += [(s * u(26, 36), u(-2, 2)) for s in ((1, -1) if r.random() < 0.5 else (r.choice([-1, 1]),))]
    if r.random() < 0.3:
        more.append((u(-1, 1), -u(54, 64)))
    white = [(245, 245, 245), (225, 230, 232), (205, 215, 218), (180, 225, 235), (235, 225, 190)]
    line, alpha = np.array(white[r.integers(len(white))], float), u(0.65, 1.0)
    tennis = r.random() < 0.15
    if tennis:
        tennis_lines(img, cam, T(np.array([245, 245, 245.0]) * u(0.85, 1)))
    for dx, dy in more + [(0, 0)]:
        if not tennis:
            rect(img, cam, dx, dy, dx + W, dy + L, T(inside), sub=30)
            rect(img, cam, dx, dy + N - K, dx + W, dy + N + K, T(kitchen))
        if not tennis or (dx, dy) == (0, 0):
            lines(img, cam, dx, dy, T(line), alpha=alpha)
    for _ in range(r.integers(0, 4)):  # 影子
        q = np.array([[u(-12, 32), u(-10, 54), 0]] * 4) + np.column_stack([r.uniform(-14, 14, 4), r.uniform(-14, 14, 4), np.zeros(4)])
        poly(img, cam, q[np.argsort(np.arctan2(*(q - q.mean(0))[:, :2].T))], (10, 10, 10), alpha=u(0.15, 0.5))
    if r.random() < 0.4:  # 場邊的字
        x, y = u(3, 17), L + u(1.5, 4)
        q = cam.project([[x, y, 0]])[0]
        if np.isfinite(q).all():
            cv2.putText(img, "PICKLE", tuple(int(v) for v in q), FONT, u(0.6, 1.6), (235, 235, 235), int(u(2, 7)), cv2.LINE_AA)
    if kind != "side" or r.random() < 0.5:  # 遠處的圍網、看板
        y, z = -u(8, 22), u(3, 12)
        poly(img, cam, [[-60, y, 0], [80, y, 0], [80, y, z], [-60, y, z]], T(color() * 0.6), sub=30)
        if r.random() < 0.6:
            for a in np.linspace(0, z, 4):
                poly(img, cam, [[-60, y, a], [80, y, a], [80, y, a + .12], [-60, y, a + .12]], (190, 190, 190), sub=20, alpha=0.6)
            for x in np.arange(-55, 78, u(7, 11)):
                poly(img, cam, [[x, y, 0], [x + .15, y, 0], [x + .15, y, z], [x, y, z]], (190, 190, 190), alpha=0.6)
        for x in np.arange(-50, 70, 18):
            if r.random() < 0.5:
                q = cam.project([[x, y, z * .55]])[0]
                if np.isfinite(q).all():
                    cv2.putText(img, "SPONSOR", tuple(int(v) for v in np.clip(q, -9999, 9999)), FONT, u(0.4, 1.0), (230, 230, 230), 2, cv2.LINE_AA)
    for dx, dy in sorted(more + [(0, 0)], key=lambda d: d[1]):
        net(img, cam, dx, dy, r)
    for _ in range(r.integers(0, 5)):  # 沒清乾淨的人影
        x, y = u(1, 19), u(-2, 46)
        a, b = cam.project([[x, y, 0], [x, y, 5.7]])
        if np.isfinite([*a, *b]).all():
            tall, over = abs(a[1] - b[1]), img.copy()
            cv2.ellipse(over, (int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2)), (max(2, int(tall * .16)), max(2, int(tall * .5))), 0, 0, 360,
                        T(r.uniform(20, 240, 3)), -1)
            v = u(0.3, 1.0)
            img = cv2.addWeighted(over, v, img, 1 - v, 0)
    light = np.linspace(u(0.7, 1.1), u(0.7, 1.1), w)[None, :, None] * np.linspace(u(0.8, 1.1), u(0.8, 1.1), h)[:, None, None]
    img = np.clip(img * light + r.normal(0, u(0.5, 3), img.shape), 0, 255).astype(np.uint8)
    if r.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), u(0.5, 1.2))
    if r.random() < 0.7:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(u(35, 90))])[1], 1)
    return img, cam, dict(kind=kind, others=len(more), tennis=bool(tennis), k1=round(cam.k1, 3), f=round(cam.f / w, 2), alpha=round(alpha, 2))


def error(cam: Cam, court) -> float:
    """球場上 15 個點（看得到的）在畫面裡的最大誤差，以畫面寬度為 1。轉 180 度也算對，因為球場長得一樣。"""
    t, (w, h) = cam.project(GRID), cam.size
    ok = np.isfinite(t).all(1) & (t[:, 0] > 0) & (t[:, 0] < w) & (t[:, 1] > 0) & (t[:, 1] < h)
    return min(float(np.linalg.norm(court.to_image(g) - t, axis=1)[ok].max() / w) for g in (GRID[:, :2], np.array([W, L]) - GRID[:, :2]))


def attempt(seed: int) -> dict:
    from pickleball_analyzer.finder import detect

    cv2.setNumThreads(1)
    img, cam, info = scene(seed)
    try:
        found = detect(img)
        return dict(seed=seed, error=error(cam, found.court), trust=found.trust, **info)
    except RuntimeError:
        return dict(seed=seed, error=None, trust=0.0, **info)


def report(rows: list[dict]) -> str:
    def rate(rows):
        return f"{100 * np.mean([r['error'] is not None and r['error'] < CLOSE for r in rows]):.1f}%（{len(rows)} 張）"

    wrong = [r for r in rows if r["error"] is not None and r["error"] >= CLOSE]
    groups = {"站在底線後面": lambda r: r["kind"] == "end", "場邊": lambda r: r["kind"] == "side", "角落": lambda r: r["kind"] == "corner",
              "旁邊有別的球場": lambda r: r["others"], "有網球線": lambda r: r["tennis"], "廣角變形": lambda r: r["k1"] < -0.03,
              "線很淡": lambda r: r["alpha"] < 0.75}
    out = [f"找對 {rate(rows)}；說找不到 {sum(r['error'] is None for r in rows)} 張；找錯 {len(wrong)} 張 {[r['seed'] for r in wrong]}",
           f"找對時的誤差中位數 {1000 * np.median([r['error'] for r in rows if r['error'] is not None and r['error'] < CLOSE]):.2f}‰ 畫面寬度"]
    out += [f"  {name}：{rate(sel)}" for name, f in groups.items() if (sel := [r for r in rows if f(r)])]
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1] == "--look":
        first, tiles = int(sys.argv[2]), []
        for s in range(first, first + 12):
            img, cam, info = scene(s)
            tiles.append(cv2.putText(cv2.resize(img, (640, 360)), f"{s} {info['kind']} f{info['f']} k{info['k1']}", (8, 20), 0, .5, (0, 255, 255), 1))
        cv2.imwrite(sys.argv[3], np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, 12, 3)]))
    else:
        from concurrent.futures import ProcessPoolExecutor

        first, count = int(sys.argv[1]), int(sys.argv[2])
        with ProcessPoolExecutor() as pool:
            print(report(list(pool.map(attempt, range(first, first + count), chunksize=2))))
