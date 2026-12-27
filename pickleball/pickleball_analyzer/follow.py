"""鏡頭會轉、會拉近：每一張畫面都重新校正球場。

轉播常用三種拍得到整個球場的鏡頭：底線後方固定的、場邊會轉動和拉近的、低角度慢慢移動的。
第一次看到某個鏡頭時從白線找出球場（慢），之後每一張都從上一張的相機參數開始，用球場線微調（快）。
看過的鏡頭記在 Library 裡，下一分切回同一個鏡頭時就不必重找。

座標：分析用的小畫面（寬 WIDTH）。相機參數 th = [ln 焦距, 旋轉向量 (3), 平移 (3), 鏡頭變形 k1]，見 calibrate.py。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import cv2
import numpy as np

from .calibrate import _FLIP, _line_id, _measure, _model, _normals, _project, _slope, _theta, _to_court, line_image, soften
from .finder import NoCourt, detect

WIDTH = 960
GOOD, LINES = 0.55, 5  # 剛換鏡頭：看得到的線至少要對上這麼多、這麼多條，才算找到球場
KEEP, FEW = 0.3, 3  # 已經在追的：看得到兩三條線就夠（人站在線上、低角度時很常見）
TRIES = (1, 9, 30)  # 換鏡頭之後第幾次看的時候，去找沒見過的球場（很慢；第一張常常還在轉場）
AGAIN, OTHER, CALM = 10, 0.85, 0.97  # 同一個鏡頭也會從特寫慢慢拉開成全景：和上次去找的時候已經不像了（相關低於這個），至少隔這麼多次、畫面也停下來了（和上一次看的時候一樣），就再找一次
WIDE = (0.04, 0.015, 0.004)  # 放寬範圍再對一次
SURE, BETTER = 0.8, 0.05  # 線對上不到這麼多，就可能卡在差一點的位置：每看 5 張放寬再對一次，多對上這麼多才換
ACROSS = 0.45, 3  # 橫過球場的線（底線、非截擊區線、網子）：對上這麼多成才算對上；要有這麼多條，前後的距離才可靠


def tiny(f: np.ndarray) -> np.ndarray:
    """很小的灰階圖，用來比兩張畫面像不像。"""
    g = cv2.cvtColor(cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    return g / (float(np.linalg.norm(g)) + 1e-6)


def center(th: np.ndarray) -> np.ndarray:
    """相機位置（球場座標，英尺）。"""
    R = cv2.Rodrigues(th[1:4])[0] * _FLIP
    return -np.linalg.solve(R, th[4:7])


def sane(th: np.ndarray) -> bool:
    """像真的攝影機：在地面上方、球場附近，焦距合理。"""
    c = center(th)
    return bool(np.isfinite(th).all() and 1.0 < c[2] < 90 and abs(c[0] - 10) < 150 and abs(c[1] - 22) < 200 and 0.25 < np.exp(th[0]) / WIDTH < 9 and abs(th[7]) < 0.4)


@dataclass
class Library:
    """這場比賽看過的鏡頭：(樣子, 相機參數)。"""

    looks: list = field(default_factory=list)

    def near(self, t: np.ndarray, most: int = 6) -> list[np.ndarray]:
        s = [float((t * q).sum()) for q, _ in self.looks]
        return [self.looks[i][1] for i in np.argsort(s)[::-1][:most] if s[i] > 0.35]

    def add(self, t: np.ndarray, th: np.ndarray, most: int = 240):
        if all(float((t * q).sum()) < 0.93 for q, _ in self.looks) and len(self.looks) < most:
            self.looks.append((t, th))


_X, _N, _NET = _model()
_LINE = _line_id(_X, _N)
_WIDTHWISE = np.array([np.ptp(_X[_LINE == k, 1]) < 1.0 for k in range(_LINE.max() + 1)])  # 這條線是不是橫過球場的


class Fit(NamedTuple):
    th: np.ndarray  # 參數
    share: float = 0.0  # 看得到的線對上幾成
    count: int = 0  # 對上幾條線
    err: float = 99.0  # 誤差像素
    across: float = 0.0  # 橫過球場的線夠不夠：1 是夠。只有直的線對上的時候，畫面看起來差不多，球員離網多遠卻是錯的

    @property
    def score(self) -> float:
        """多可靠：這就是存下來的「對上幾成」。"""
        return self.share * self.across


def lock(soft: np.ndarray, th: np.ndarray, reach=(0.012, 0.004), drift: float = 0.06) -> Fit:
    """接著上一張往下追：攝影機的位置幾乎不變（drift 呎），只有方向和焦距會變，所以看得到兩三條線就夠。"""
    size, C0 = (soft.shape[1], soft.shape[0]), center(th)
    p, prior = np.r_[th[:4], 0, 0, 0], np.r_[np.zeros(4), np.full(3, 1 / drift**2)]

    def full(p):
        o = np.r_[p[:4], 0, 0, 0, th[7]]
        o[4:7] = -(cv2.Rodrigues(p[1:4])[0] * _FLIP) @ (C0 + p[4:7])
        return o

    def measure(px):
        q = full(p)
        uv = _project(q, _X, size)
        n, w = _normals(q, _X, _N, size, _NET)
        off, con, inside = _measure(soft, uv, n, w, px)
        return uv, n, w, off, con, inside

    for it, rc in enumerate(reach):
        px = max(3.0, rc * size[0])
        for _ in range(2):
            uv, n, w, off, con, _ = measure(px)
            ok = (con > 0) & (w > 0)
            if ok.sum() < 12:
                break
            m, X, k = (uv + off[:, None] * n)[ok], _X[ok], n[ok]
            wt = np.sqrt(np.clip(con[ok] / 25, 0.3, 1)) * np.where(_NET[ok], 0.5, 1.0)
            for _ in range(2):
                at, turn, move = _slope(np.r_[p[:4], 0, 0, 0, th[7]], (X - C0 - p[4:7]) * _FLIP, np.zeros(3), size)
                r = ((at - m) * k).sum(1) * wt
                J = (np.concatenate([turn[..., :4], -move @ (cv2.Rodrigues(p[1:4])[0] * _FLIP)], 2) * k[:, :, None]).sum(1) * wt[:, None]
                c = max(1.0, 2.2 * np.median(np.abs(r)), 0.25 * px if it < len(reach) - 1 else 0.0)
                g = 1 / (1 + (r / c) ** 2) ** 2
                A = (J * g[:, None]).T @ J
                p = p - np.linalg.solve(A + np.diag(prior + 1e-3 * np.diag(A) + 1e-9), (J * g[:, None]).T @ r + prior * p)
    _, n, w, off, con, inside = measure(max(4.0, 0.006 * size[0]))
    good, vis = (con > 0) & (np.abs(off) < np.maximum(2.0, 0.5 * w)) & inside, inside & ~_NET
    seen, hit = np.bincount(_LINE, inside, len(_WIDTHWISE)), np.bincount(_LINE, good, len(_WIDTHWISE))
    wide = _WIDTHWISE & (seen >= 5)
    across = min(1.0, float((hit[wide] >= ACROSS[0] * seen[wide]).sum()) / min(ACROSS[1], wide.sum())) if wide.any() else 0.0
    out, good = full(p), good & ~_NET
    if vis.sum() < 20 or not sane(out):
        return Fit(th)
    seen, hit = np.bincount(_LINE, vis), np.bincount(_LINE, good)
    return Fit(out, float(good.sum() / vis.sum()), int(((hit > 0.35 * seen) & (hit >= 5)).sum()), float(np.median(np.abs(off[good]))) if good.any() else 99.0, across)


def _pack(soft: np.ndarray) -> np.ndarray:
    """白線圖存成一個位元組一格，之後回頭看用。"""
    return np.clip(soft + 60, 0, 255).astype(np.uint8)


def _open(s: np.ndarray) -> np.ndarray:
    return s.astype(np.float32) - 60


class Follower:
    """依序看每一張小畫面。feed() 每一張都要給（看有沒有切鏡頭）；look=True 的那幾張才校正球場，中間的由 result() 內插。"""

    def __init__(self, library: Library | None = None):
        self.lib = library or Library()
        self.th: list = []  # 每一張的相機參數；None = 看不到球場，或還沒看
        self.support: list = []  # 每一張多可靠（Fit.score）
        self.take: list = []  # 每一張是第幾個連續鏡頭
        self.keys: list[int] = []  # 看過的是哪幾張
        self._takes, self._age, self._last, self._soft, self._held = -1, 0, None, [], 0
        self._weak: list = []  # 線對得不夠多的那幾張：找到更好的答案，再回頭改
        self._tried: tuple[int, np.ndarray] | None = None  # 上次從白線去找球場的時候：(第幾次看, 樣子)
        self._was: np.ndarray | None = None  # 上一次看的時候的樣子
        self._since = 0  # 從第幾張開始是一張接一張追過來的；中途換成別的答案，就從那一張重新算起

    def feed(self, frame: np.ndarray, look: bool = True):
        t, i = tiny(frame), len(self.th)
        if self._last is None or float((t * self._last).sum()) < 0.6:  # 切鏡頭了
            self._takes, self._age, self._soft, self._held, self._weak, self._tried = self._takes + 1, 0, [], 0, [], None
            look = True
        self.th.append(None), self.support.append(0.0), self.take.append(self._takes)
        self._last = t
        if look:
            self._look(i, frame, t)

    def settled(self, i: int) -> bool:
        """第 i 張（看過的）看不看得到球場，不會再變了。這個鏡頭還沒找到球場的時候，之後可能會往回補。"""
        return self.th[i] is not None or all(k != i for k, _ in self._soft)

    def _look(self, i: int, frame: np.ndarray, t: np.ndarray):
        soft = soften(line_image(frame))
        old = [k for k in self.keys[-2:] if self.take[k] == self._takes and self.th[k] is not None]
        got = None
        if self._age and old and old[-1] == self.keys[-1]:
            was = self.th[old[-1]]
            guess = was
            if len(old) == 2 and old[0] >= self._since and np.abs(was - self.th[old[0]])[:4].max() < 0.08:  # 照剛才轉動的速度往前猜；剛換過答案的不算，那不是鏡頭在動（連變形和位置都會越猜越遠）
                guess = was + (was - self.th[old[0]]) * (i - old[1]) / (old[1] - old[0])
            for start, reach in ((guess, (0.012, 0.004)), (was, WIDE)):
                got = lock(soft, start, reach)
                if fine := got.share > KEEP and got.count >= FEW and got.err < 1.2:
                    break
            if fine:
                self._held = 0
                if got.score < SURE and self._age % 5 == 0 and (best := self._better(soft, t, got)) is not got:
                    got, self._since = best, i
                if got.score < SURE:
                    self._weak = [*self._weak[-90:], (i, _pack(soft))]
                elif self._weak:
                    self._redo(got.th)
                if self._age % 5 == 0 and got.share > GOOD and got.count >= LINES and got.across == 1:
                    self.lib.add(t, got.th)
            else:  # 線暫時被人擋住：先沿用
                got, self._held = (Fit(was), self._held + 1) if self._held < 4 else (None, 0)
                if got is not None:
                    self._weak = [*self._weak[-90:], (i, _pack(soft))]
        if got is None:
            if self._age < 2 or self._age % 3 == 0 or self._new(t):
                got = self._find(frame, soft, t)
            if got is None:
                self._soft = [*self._soft[-30:], (i, _pack(soft))]
            else:
                self._since = i
                self._back(got.th)
                if got.score < SURE:
                    self._weak.append((i, _pack(soft)))
        if got is not None:
            self.th[i], self.support[i] = got.th, got.score
        self.keys.append(i)
        self._was, self._age = t, self._age + 1

    def _new(self, t: np.ndarray) -> bool:
        """值不值得從白線重新找（很慢）：剛換鏡頭，或畫面和上次找的時候已經不像了。"""
        return self._age in TRIES or self._tried is not None and self._age - self._tried[0] >= AGAIN and float((t * self._tried[1]).sum()) < OTHER and float((t * self._was).sum()) > CALM

    def _find(self, frame, soft, t) -> Fit | None:
        """沒有上一張可以接：先試看過的鏡頭，再從白線重新找。"""
        best = None
        for q in self.lib.near(t):
            f = lock(soft, q, WIDE, 1.0)
            if f.err < 0.8 and f.count >= LINES and f.share >= GOOD and (best is None or f.score > best.score):
                best = f
            if best is not None and best.score > SURE:
                break
        if best is None and self._new(t):
            self._tried = self._age, t
            try:
                c = detect(frame)
                th = _theta(c.camera)
                if c.trust and c.trust > 0.75 and c.error_px < 0.8 and c.support > 0.25 and sane(th):
                    best = max((lock(soft, th, r, 1.0) for r in ((), WIDE)), key=lambda f: f.score if f.err < 1.2 else 0.0)
            except NoCourt:
                pass
        if best is not None and best.across == 1:
            self.lib.add(t, best.th)
        return best

    def _better(self, soft, t, now: Fit) -> Fit:
        """線對得不夠多：放寬範圍再對一次；隔久一點也從看過的鏡頭試。真的多對上才換，前面那幾張也回頭改。"""
        best = now
        for q in [now.th, *(self.lib.near(t, 3) if self._age % 15 == 0 else [])]:
            f = lock(soft, q, WIDE, 1.0)
            if f.score > max(now.score + BETTER, best.score) and f.count >= max(now.count, FEW) and f.err < 1.2:
                best = f
            if best.score > SURE:
                break
        if best is not now:
            self._redo(best.th)
        return best

    def _redo(self, th: np.ndarray):
        """現在對好了：前面對得不夠好的那幾張，往回一張一張重對，沒有變好就停。"""
        for i, s in reversed(self._weak):
            f = lock(_open(s), th, (0.02, 0.004))
            if f.score >= self.support[i] + BETTER and f.count >= FEW and f.err < 1.2:
                self.th[i], self.support[i], th = f.th, f.score, f.th
            elif self.support[i] == 0.0:  # 線被擋住、沿用別張的：現在沿用改好的
                self.th[i] = th
            else:
                break
        self._weak = []

    def _back(self, th: np.ndarray):
        """找到球場之前的那幾張：往回接。"""
        for i, s in reversed(self._soft):
            f = lock(_open(s), th, (0.02, 0.004))
            if f.share < KEEP or f.count < FEW or f.err > 1.2:
                break
            self.th[i], self.support[i], th = f.th, f.score, f.th
            if f.score < SURE:
                self._weak.insert(0, (i, s))
        self._soft = []

    def result(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """→ (每一張的相機參數 (n, 8)，看不到球場是 NaN；對上的比例；第幾個連續鏡頭)。沒看的那幾張由前後內插。"""
        n = len(self.th)
        th, sup, take = np.full((n, 8), np.nan), np.array(self.support, float), np.array(self.take, int)
        seen = lambda a, b: 0 <= a < b < n and take[a] == take[b] and self.th[a] is not None and self.th[b] is not None  # noqa: E731
        for o, a, b in zip([-1, *self.keys], self.keys, [*self.keys[1:], n]):
            if self.th[a] is None:
                continue
            th[a] = self.th[a]
            if seen(a, b):
                w = (np.arange(a + 1, b) - a) / (b - a)
                th[a + 1:b], sup[a + 1:b] = self.th[a] + w[:, None] * (self.th[b] - self.th[a]), min(sup[a], sup[b])
            else:  # 這個鏡頭最後看的一張：後面兩三張照原來的速度往下推，切鏡頭就停
                j = np.arange(a + 1, min(b, a + 4))
                j = j[take[j] == take[a]]
                th[j], sup[j] = self.th[a] + ((self.th[a] - self.th[o]) / (a - o) * (j - a)[:, None] if seen(o, a) else 0.0), sup[a]
        return th, sup, take


# ---------------------------------------------------------------- 整理成解碼器要的樣子
_PTS = np.array([[x, y, z] for x in (0.0, 10.0, 20.0) for y in (0.0, 15.0, 22.0, 29.0, 44.0) for z in (0.0, 3.0)])


def _pose(th: np.ndarray, C: np.ndarray, size, steps: int = 6) -> np.ndarray:
    """相機位置改成 C，其他參數（焦距、方向）調到畫面盡量不變。"""
    want = _project(th, _PTS, size)
    ok = (np.abs(want - np.array(size) / 2) < 0.8 * np.array(size)).all(1)
    if ok.sum() < 8:
        return th
    q = th.copy()

    def full(p):
        o = np.r_[p, 0, 0, 0, th[7]]
        o[4:7] = -(cv2.Rodrigues(p[1:4])[0] * _FLIP) @ C
        return o

    p = q[:4].copy()
    for _ in range(steps):
        r = (_project(full(p), _PTS[ok], size) - want[ok]).ravel()
        J = np.empty((len(r), 4))
        for a in range(4):
            h = np.zeros(4)
            h[a] = 1e-5
            J[:, a] = ((_project(full(p + h), _PTS[ok], size) - want[ok]).ravel() - r) / 1e-5
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        p = p + step
        if np.abs(step).max() < 1e-7:
            break
    return full(p)


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    """前後 w 張的局部直線擬合。x：(n, k)。"""
    n, out = len(x), np.empty_like(x)
    for i in range(n):
        a, b = max(0, i - w), min(n, i + w + 1)
        t = np.arange(a, b) - i
        g = 1 - (np.abs(t) / (w + 1)) ** 2
        A = np.column_stack([np.ones(len(t)), t]) * g[:, None]
        out[i] = np.linalg.lstsq(A, x[a:b] * g[:, None], rcond=None)[0][0] if len(t) > 2 else x[i]
    return out


def steady(ths: list[np.ndarray], size, fps: float) -> tuple[np.ndarray, float]:
    """同一個連續鏡頭裡每一張的參數 → 去掉抖動。固定的腳架：相機位置只有一個；會移動的：平滑地移動。→ (參數 (n, 8), 相機位置的抖動 ft)"""
    a = np.stack(ths)
    C = np.stack([center(t) for t in a])
    mid = np.median(C, 0)
    jitter = float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))) if len(C) > 3 else 0.0
    w = max(2, int(0.4 * fps))
    drift = float(np.quantile(np.linalg.norm(_smooth(C, w) - mid, axis=1), 0.9)) if len(C) > 2 * w else 0.0
    C = np.tile(mid, (len(a), 1)) if drift < 0.35 else _smooth(C, w)
    out = np.stack([_pose(t, c, size) for t, c in zip(a, C)])
    still = np.abs(out[:, :4] - np.median(out[:, :4], 0)).max(0)
    if still[0] < 0.004 and still[1:4].max() < 0.003:  # 完全沒動
        out[:] = _pose(np.median(a, 0), mid, size)
    return out, jitter


def virtual(ths: np.ndarray, size) -> tuple[np.ndarray, np.ndarray, callable]:
    """把會轉動的鏡頭換算成一台「朝向固定」的虛擬相機：球的軌跡在虛擬畫面裡是平滑的，也不必知道球有多遠。

    → (每一張的投影矩陣 (n, 3, 4), 參考參數, 換算函式 (第幾張, 畫面座標 (m, 2)) → 虛擬畫面座標)"""
    ref = ths[len(ths) // 2]
    f0, c = float(np.exp(np.median(ths[:, 0]))), np.array(size) / 2
    R0 = cv2.Rodrigues(ref[1:4])[0]
    K0 = np.array([[f0, 0, c[0]], [0, f0, c[1]], [0, 0, 1.0]])
    P, turn = [], []
    for th in ths:
        P.append(K0 @ np.column_stack([R0 * _FLIP, -(R0 * _FLIP) @ center(th)]))
        turn.append(K0 @ R0 @ cv2.Rodrigues(th[1:4])[0].T)

    def move(i: int, uv: np.ndarray) -> np.ndarray:
        th = ths[i]
        d = (np.asarray(uv, float).reshape(-1, 2) - c) / np.exp(th[0])
        q = d
        for _ in range(6):  # 去掉鏡頭變形
            q = d / (1 + th[7] * (q**2).sum(1, keepdims=True))
        w = np.column_stack([q, np.ones(len(q))]) @ turn[i].T
        return w[:, :2] / w[:, 2:]

    return np.stack(P), ref, move


def ground(th: np.ndarray, uv, size) -> np.ndarray:
    """畫面上的點 → 地面上的球場座標（只適用於地面上的東西：腳、落地點）。"""
    court, _ = _to_court(th, size)
    return court.to_court(uv)
