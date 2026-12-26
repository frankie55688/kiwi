"""球的偵測與追蹤。

1. 每幀找出所有「可能是球」的小斑點（刻意多抓）：和背景不同、又小又獨立的東西，或顏色像球的東西。
2. 先用「任何顏色都可以」的斑點找出幾段漂亮的拋物線，從中學到這顆球的顏色與大小 → 不必假設球是黃色。
3. 用動態規劃在整段影片上找出總分最高的軌跡：每個斑點有「像球」的分數，移動不平滑、中斷都要扣分。
   一次看完整段再決定，不會像逐幀追蹤那樣跟丟一次就跑去追球鞋。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

# 每個候選的特徵欄位：位置、大小、核心顏色、和背景的差異、外圍前景比例、最鮮豔處的顏色
X, Y, AREA, W, H, L_, A_, B_, FG, RING, PL, PA, PB = range(13)
N_FEAT = 13


def _blobs(mask: np.ndarray, weight: np.ndarray, lab: np.ndarray, fg: np.ndarray, max_side: int, limit: int,
           big: float = 1e9, toward: np.ndarray | None = None) -> np.ndarray:
    """遮罩 → 獨立的小斑點。big：比球大的斑點（球剛好貼在鞋子、球拍旁邊）會用更高的門檻再切開。
    toward：從場地色指向球色的方向，用來找斑點裡最鮮豔的地方。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros((0, N_FEAT), np.float32)
    s = stats[1:]
    side = np.maximum(s[:, 2], s[:, 3])
    ok = np.where((s[:, 4] >= 2) & (side <= max_side))[0]
    if len(ok) > limit:  # 雜訊太多時只留最明顯的
        peak = [-weight[y:y + h, x:x + w].max() for x, y, w, h, _ in s[ok]]
        ok = ok[np.lexsort((s[ok, 0], s[ok, 1], -s[ok, 4], peak))[:limit]]  # 一樣明顯的，大的優先
    todo = [(*s[i, :4], labels[s[i, 1]:s[i, 1] + s[i, 3], s[i, 0]:s[i, 0] + s[i, 2]] == i + 1) for i in ok]
    wide = np.where((s[:, 4] >= 2) & (np.minimum(s[:, 2], s[:, 3]) > big) & (side <= 5 * max_side) | (side > 2 * big) & (side <= 5 * max_side))[0]
    for i in wide[np.lexsort((s[wide, 0], s[wide, 1], -s[wide, 4]))[:12]]:
        x, y, w, h = s[i, :4]
        inner = np.where(labels[y:y + h, x:x + w] == i + 1, weight[y:y + h, x:x + w], 0.0)
        m2, l2, s2, _ = cv2.connectedComponentsWithStats((inner > 0.72 * inner.max()).astype(np.uint8), connectivity=8)
        for j in np.lexsort((s2[1:, 0], s2[1:, 1], -s2[1:, 4]))[:4] + 1:
            a, b, c, d, area = s2[j]
            if area >= 3 and max(c, d) <= max_side:
                todo.append((x + a, y + b, c, d, l2[b:b + d, a:a + c] == j))
    out = np.zeros((len(todo), N_FEAT), np.float32)
    HH, WW = mask.shape
    for k, (x, y, w, h, m) in enumerate(todo):
        area = int(m.sum())
        wt = weight[y:y + h, x:x + w] * m
        tot = float(wt.sum()) + 1e-6
        cx, cy = float((wt.sum(0) * np.arange(w)).sum() / tot), float((wt.sum(1) * np.arange(h)).sum() / tot)
        core = wt >= 0.6 * wt.max()
        px = lab[y:y + h, x:x + w][m].astype(np.float32)
        c = lab[y:y + h, x:x + w][core].mean(0)
        top = px[np.argsort(px @ toward)[-4:]].mean(0) if toward is not None else c
        # 外圍一圈的前景比例：獨立的小斑點 ≈ 0，黏在球員身上的 ≈ 1
        p = max(2, int(0.6 * max(w, h)))
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(WW, x + w + p), min(HH, y + h + p)
        around = fg[y0:y1, x0:x1] > 24
        inner = int((fg[y:y + h, x:x + w] > 24).sum())
        ring = (int(around.sum()) - inner) / max(1, around.size - w * h)
        out[k] = (x + cx, y + cy, area, w, h, *c, fg[y:y + h, x:x + w][core].mean(), ring, *top)
    return out


@dataclass
class BallColor:
    """球色模型（OpenCV 的 8-bit Lab）。

    球很小又會糊掉，通常看到的是「真正的球色」和「場地顏色」的混合；飛過白鞋、皮膚前面時混得少，
    看起來更鮮豔。所以除了通常的顏色，也接受從場地色往球色方向更鮮豔的樣子（最多 far 倍）。
    """

    mean: np.ndarray  # 通常看到的顏色
    sd: np.ndarray
    floor: np.ndarray | None = None  # 場地的顏色
    far: float = 1.7

    def distance(self, lab: np.ndarray) -> np.ndarray:
        q = (lab - self.mean) / self.sd
        if self.floor is not None:
            u = (self.mean - self.floor) / self.sd
            a = np.clip((q @ u) / (u @ u), 0.0, self.far - 1.0)
            q = q - a[..., None] * u
        return np.sqrt((q**2).sum(-1))

    @property
    def toward(self) -> np.ndarray | None:
        return None if self.floor is None else ((self.mean - self.floor) / self.sd**2).astype(np.float32)

    def box(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        """離模型 k 個標準差以內的顏色範圍（用來快速篩選像素）。"""
        ends = [self.mean] if self.floor is None else [self.mean, self.floor + self.far * (self.mean - self.floor)]
        return np.clip(np.min(ends, 0) - k * self.sd, 0, 255), np.clip(np.max(ends, 0) + k * self.sd, 0, 255)


# 還不知道球色時的初始假設：螢光黃到萊姆綠
DEFAULT_COLOR = BallColor(np.array([190.0, 104.0, 188.0]), np.array([45.0, 14.0, 24.0]))


class BallFinder:
    """單幀 → 候選斑點 (K, N_FEAT)。"""

    def __init__(self, ball_px: tuple[float, float], limit: int = 40):
        """ball_px：畫面上球直徑可能的範圍（像素）。"""
        self.lo, self.hi = ball_px
        self.max_side = int(np.ceil(max(9.0, 4.5 * self.hi)))  # 動態模糊會把球拉長
        k = int(2 * np.ceil(max(4.0, 1.3 * self.hi)) + 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.limit = limit

    def moving(self, frame: np.ndarray, background: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """任何顏色、只在這一刻出現在這裡的獨立小亮點（和背景、前後幀都不同）。"""
        d = [cv2.absdiff(frame, o) for o in (background, before, after)]
        d = [cv2.max(cv2.max(q[..., 0], q[..., 1]), q[..., 2]) for q in d]
        hat = cv2.morphologyEx(cv2.min(cv2.min(d[0], d[1]), d[2]), cv2.MORPH_TOPHAT, self.kernel)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        return _blobs((hat > 18).astype(np.uint8), hat.astype(np.float32), lab, d[0], self.max_side, self.limit)

    def __call__(self, frame: np.ndarray, background: np.ndarray, color: BallColor) -> np.ndarray:
        """已知球色：顏色像球、而且和背景不同的小斑點。"""
        diff = cv2.absdiff(frame, background)
        fg = cv2.max(cv2.max(diff[..., 0], diff[..., 1]), diff[..., 2])
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        like = np.zeros(fg.shape, np.float32)
        lo, hi = color.box(3.2)
        near = cv2.bitwise_and(cv2.inRange(lab, lo, hi), cv2.compare(fg, 9, cv2.CMP_GT))
        ys, xs = np.nonzero(near)  # 只算可能的像素，省下九成以上的時間
        if len(ys):
            d = color.distance(lab[ys, xs].astype(np.float32))
            like[ys, xs] = np.exp(-0.5 * (d / 1.6) ** 2)
        return _blobs((like > 0.18).astype(np.uint8), like, lab, fg, self.max_side, self.limit, 1.5 * self.hi, color.toward)


def _runs(cands: list[np.ndarray], max_px: float, min_len: int = 6):
    """把候選串成短而平滑的軌跡（等加速度），用來學球的顏色。"""
    tracks, live = [], []
    for f, c in enumerate(cands):
        nxt, used = [], set()
        for tr in live:
            p = tr[-1][1:3] if len(tr) == 1 else 2 * tr[-1][1:3] - tr[-2][1:3]
            gate = max_px if len(tr) == 1 else 4.0 if len(tr) == 2 else 2.5
            if len(c):
                d = np.hypot(c[:, X] - p[0], c[:, Y] - p[1]) + 0.2 * np.abs(c[:, L_:B_ + 1] - tr[-1][3:6]).sum(1) / 10
                j = int(np.argmin(d))
                if d[j] < gate + 1:
                    tr.append(np.r_[f, c[j, X], c[j, Y], c[j, L_:B_ + 1], c[j, AREA], c[j, RING]])
                    nxt.append(tr), used.add(j)
                    continue
            if len(tr) >= min_len:
                tracks.append(np.array(tr))
        nxt += [[np.r_[f, c[j, X], c[j, Y], c[j, L_:B_ + 1], c[j, AREA], c[j, RING]]] for j in range(len(c)) if j not in used]
        live = nxt
    return tracks + [np.array(t) for t in live if len(t) >= min_len]


def learn_color(bursts: list[list[np.ndarray]], ball_px: tuple[float, float], debug: bool = False) -> BallColor | None:
    """bursts：幾段連續幀的候選（任何顏色）。回傳球色；找不到可靠的證據就回傳 None。

    會平滑飛行的小東西不只有球（還有球的影子、球鞋、球拍反光），但比賽用球一定是鮮豔的，
    而且以黃綠、橘色最常見 → 依鮮豔程度加權，再看哪個顏色在各段影片中累積最多證據。
    """
    rows = []
    for b, cands in enumerate(bursts):
        for t in _runs(cands, max_px=12 * ball_px[1]):
            step = np.hypot(*np.diff(t[:, 1:3], axis=0).T)
            path, chord = step.sum(), np.hypot(*(t[-1, 1:3] - t[0, 1:3]))
            if np.median(step) < 0.25 * ball_px[1] or chord < 0.6 * path or np.median(t[:, 7]) > 0.3:
                continue  # 不太動、來回亂跳、或黏在人身上
            lab = np.median(t[:, 3:6], axis=0)
            acc = np.hypot(*np.diff(t[:, 1:3], n=2, axis=0).T)
            chroma = np.hypot(lab[1] - 128, lab[2] - 128)
            hue = np.degrees(np.arctan2(lab[2] - 128, lab[1] - 128))  # 黃 ≈ 90，萊姆綠 ≈ 115，橘 ≈ 60
            common = np.exp(-0.5 * (max(0.0, abs(hue - 95) - 35) / 25) ** 2)
            w = min(len(t), 15) * np.exp(-np.median(acc)) * min(1.0, np.median(step) / ball_px[1])
            rows.append([*lab, w * min(1.0, chroma / 45) ** 2 * (0.25 + 0.75 * common), b])
    if not rows:
        return None
    r = np.array(rows)
    dist = np.linalg.norm((r[:, None, :3] - r[None, :, :3]) * [0.5, 1.0, 1.0], axis=2)
    kern = np.exp(-0.5 * (dist / 14) ** 2) * r[None, :, 3]
    votes = kern.sum(1)
    if debug:
        for k in np.argsort(-votes)[:12]:
            print("   ", r[k, :3].round(), "weight", r[k, 3].round(2), "votes", votes[k].round(1))
    near = dist[int(np.argmax(votes))] < 26
    if r[near, 3].sum() < 1.2 or near.sum() < 3:
        return None
    m = np.average(r[near, :3], axis=0, weights=r[near, 3])
    sd = np.sqrt(np.average((r[near, :3] - m) ** 2, axis=0, weights=r[near, 3]))
    return BallColor(m, np.maximum(1.5 * sd, [26.0, 8.0, 13.0]))


def _steady(cands: list[np.ndarray], picked: np.ndarray) -> np.ndarray:
    """追得最可靠的幀：前後都有、而且移動平滑。"""
    f = np.where(picked >= 0)[0]
    f = f[(np.isin(f - 1, f)) & (np.isin(f + 1, f))]
    if len(f) == 0:
        return f
    prev, row, nxt = (np.array([cands[i + d][picked[i + d], :2] for i in f]) for d in (-1, 0, 1))
    acc, step = np.hypot(*(prev + nxt - 2 * row).T), np.hypot(*(nxt - prev).T) / 2
    return f[(acc < max(2.0, np.median(acc))) & (step > 0.8)]


def refine_color(cands: list[np.ndarray], picked: np.ndarray, color: BallColor) -> BallColor:
    """用第一輪追到的球重新估計顏色（以運動最平滑的那些幀為準）。"""
    row = np.array([cands[i][picked[i]] for i in _steady(cands, picked)]).reshape(-1, N_FEAT)
    row = row[row[:, RING] < 0.2]
    if len(row) < 15:
        return color
    lab = row[:, L_:B_ + 1]
    m = np.median(lab, axis=0)
    return replace(color, mean=m, sd=np.maximum(1.4826 * np.median(np.abs(lab - m), axis=0) * 1.3, [24.0, 7.0, 12.0]))


class BallSense:
    """從這支影片自己學「什麼樣的斑點是球」：第一輪追得可靠的球 vs. 同一時間的其他斑點。

    特徵是核心色、最鮮豔處的顏色、大小、外圍；球用厚尾分布（容忍偶爾長得不一樣），雜物用寬的常態分布。
    """

    def __init__(self, color: BallColor):
        self.color, self.pos, self.neg = color, None, None

    def _x(self, c: np.ndarray) -> np.ndarray:
        base = self.color.mean if self.color.floor is None else self.color.floor
        lab = np.hstack([(c[:, L_:B_ + 1] - base) / self.color.sd, (c[:, PL:PB + 1] - base) / self.color.sd])
        return np.column_stack([lab, 2.0 * np.log(np.maximum(c[:, AREA], 1)), 2.0 * c[:, RING]])

    def fit(self, cands: list[np.ndarray], picked: np.ndarray) -> "BallSense":
        f = _steady(cands, picked)
        if len(f) < 60:
            return self
        good = np.array([cands[i][picked[i]] for i in f])
        other = [np.delete(cands[i], picked[i], axis=0) for i in f]
        other = np.concatenate([o[np.hypot(*(o[:, :2] - g[:2]).T) > 12] for o, g in zip(other, good)])
        if len(other) < 60:
            return self
        out = []
        for x, reg in ((self._x(good), 0.35), (self._x(other), 0.8)):
            m = np.median(x, axis=0)
            q = np.clip(x - m, -4 * np.maximum(x.std(0), 0.3), 4 * np.maximum(x.std(0), 0.3))
            C = q.T @ q / len(q) + reg**2 * np.eye(x.shape[1])
            out.append((m, np.linalg.inv(C), np.linalg.slogdet(C)[1]))
        self.pos, self.neg = out
        return self

    def score(self, c: np.ndarray, ball_px: tuple[float, float]) -> np.ndarray:
        """像球的分數：約 +4 = 很確定，負的 = 不像。"""
        base = scores(c, self.color, ball_px)
        if self.pos is None or len(c) == 0:
            return base
        x, (mp, Ip, dp), (mn, In, dn) = self._x(c), self.pos, self.neg
        d = x.shape[1]
        qp, qn = np.einsum("ni,ij,nj->n", x - mp, Ip, x - mp), np.einsum("ni,ij,nj->n", x - mn, In, x - mn)
        llr = -0.5 * (6 + d) * np.log1p(qp / 6) - 0.5 * dp + 0.5 * np.minimum(qn, 40.0) + 0.5 * dn
        return np.clip(0.5 * base + 0.5 * np.clip(0.7 * llr, -5.0, 4.0), -5.0, 4.0)


# ---------------------------------------------------------------- 全域最佳軌跡
@dataclass
class LinkConfig:
    start: float = 5.0  # 開始一段新軌跡
    miss: float = 0.7  # 軌跡中有一幀沒偵測到
    max_gap: int = 10
    beam: int = 4
    accel_px: float = 3.0  # 平滑飛行時的加速度（含量測誤差），以 30 fps 計
    turn: float = 6.0  # 擊球、落地造成的轉折最多扣這麼多
    leap: float = 25.0  # 兩段軌跡之間的距離，球再快也到不了


def scores(c: np.ndarray, color: BallColor, ball_px: tuple[float, float]) -> np.ndarray:
    """每個候選「像球」的對數勝算。"""
    if len(c) == 0:
        return np.zeros(0)
    d = color.distance(c[:, L_:B_ + 1])
    small, big = np.minimum(c[:, W], c[:, H]), np.maximum(c[:, W], c[:, H])
    lo, hi = 0.45 * ball_px[0], 1.7 * ball_px[1]
    size = np.where(small < lo, (lo - small) / lo, np.where(small > hi, (small - hi) / hi, 0.0))
    return 4.0 - 0.9 * np.minimum(d, 5) ** 1.5 - 3.0 * size - 1.2 * c[:, RING] - 0.5 * np.maximum(0, big / np.maximum(small, 1) - 3)


def find_static(cands: list[np.ndarray], fps: float, tol: float) -> list[np.ndarray]:
    """哪些候選是停在原地不動的東西（場邊的毛巾、撿球籃、地上的備用球）。比賽中的球不會懸著不動。

    在前後 2.5 秒內取 20 個時刻，看同一個位置還有沒有東西：連續半秒都在，或斷斷續續出現很多次
    （被走動的人擋住又露出來）→ 靜止。
    """
    n, most = len(cands), max([len(c) for c in cands] or [0])
    if most == 0:
        return [np.zeros(0, bool) for _ in cands]
    xy = np.full((n, most, 2), np.nan)
    for f, c in enumerate(cands):
        xy[f, :len(c)] = c[:, :2]
    steps = np.unique(np.maximum(1, np.round(np.array([0.12, 0.24, 0.36, 0.48, 0.7, 0.95, 1.25, 1.6, 2.0, 2.5]) * fps).astype(int)))
    seen = np.zeros((2, len(steps), n, most), bool)
    with np.errstate(invalid="ignore"):
        for q, k in enumerate(steps):
            if k >= n:
                break
            near = (((xy[k:, :, None] - xy[:-k, None]) ** 2).sum(-1) < tol**2)
            seen[0, q, k:], seen[1, q, :-k] = near.any(2), near.any(1)
    still = (seen[:, :4].sum(1) >= 3).any(0) | (seen.sum((0, 1)) >= 6)
    return [still[f, :len(c)] for f, c in enumerate(cands)]


def link(cands: list[np.ndarray], score: list[np.ndarray], fps: float, max_speed_px: float, cfg: LinkConfig | None = None,
         skip: np.ndarray | None = None) -> np.ndarray:
    """找出總分最高的軌跡組合。回傳每幀選中的候選編號（−1 = 沒有）。skip：重複幀，不算漏失。

    球被擋住的時候，別的東西（播放器的縮圖、看板）會乘虛而入，自成一小段。它和前後兩段之間的距離快得不可能，
    所以拿掉它，再找一次：那段時間裡也許有比較不明顯、但接得起來的球。
    """
    cfg, score = cfg or LinkConfig(), list(score)
    for _ in range(4):
        pick, false = _link(cands, score, fps, max_speed_px, cfg, skip)
        if len(false) == 0:
            break
        for f in false:
            score[f] = np.array(score[f], float)
            score[f][pick[f]] = -9.0
        pick[false] = -1
    return pick


def _chain(ends: np.ndarray, weight: np.ndarray, vmax, cfg: LinkConfig) -> np.ndarray:
    """ends：(段數, 起訖, [幀, x, y])。前後接得起來、總分最高的那些段落。→ 要不要留下 (段數,)

    vmax：每幀最多移動多遠；畫面各處的比例差很多時，給每一段起訖各自的 (段數, 起訖)。"""
    n = len(ends)
    vmax = np.broadcast_to(vmax, (n, 2))
    best, back = np.array(weight, float), np.full(n, -1)
    for j in range(1, n):
        gap, move = ends[j, 0, 0] - ends[:j, 1, 0], np.hypot(*(ends[j, 0, 1:] - ends[:j, 1, 1:]).T)
        before = best[:j] - np.where(move > 1.2 * np.maximum(vmax[j, 0], vmax[:j, 1]) * gap, cfg.leap, 0.0)
        i = j - 1 - int(np.argmax(before[::-1]))
        if before[i] > 0:
            best[j], back[j] = weight[j] + before[i], i
    keep, j = np.zeros(n, bool), int(np.argmax(best)) if n else -1
    while j >= 0:
        keep[j], j = True, back[j]
    return keep


def _grow(cands, score, clock, skip, sa, vmax, cfg):
    """每個候選接在前面哪個節點後面，總分最高。→ 節點的 (位置, 分數, 候選, 幀, 前一節點)、到每一幀為止最好的總分與它的節點。

    clock：真正經過的幀數；sa：每幀速度通常變多少；vmax：每幀最多移動多遠。手機版換成 C++（browser/fast.py）。"""
    n = len(cands)
    P, V, S, K, F, PAR = ([] for _ in range(6))  # 節點：位置、速度、分數、候選、幀、前一節點
    ptr, idle, idle_node = np.zeros(n + 1, int), np.zeros(n + 1), np.full(n + 1, -1)
    total = 0
    for f in range(n):
        idle[f + 1], idle_node[f + 1] = idle[f], idle_node[f]
        c, s = cands[f], score[f]
        keep = np.where(s > -4)[0]
        if len(keep) and not skip[f]:
            xy, sc = c[keep][:, [X, Y]], s[keep]
            # 新軌跡
            p, v = [xy], [np.full_like(xy, np.nan)]
            tot, par, kk = [idle[f] - cfg.start + sc], [np.full(len(keep), -2 - idle_node[f])], [keep]
            f0 = f
            while f0 > 0 and clock[f] - clock[f0 - 1] <= cfg.max_gap:
                f0 -= 1
            a, b = ptr[f0], ptr[f]
            if b > a:
                Pp, Vp = np.concatenate(P[f0:f]) if f0 < f else None, np.concatenate(V[f0:f])
                Sp, Fp = np.concatenate(S[f0:f]), np.concatenate(F[f0:f])
                dt = (clock[f] - clock[Fp]).astype(float)
                new_v = (xy[:, None] - Pp[None]) / dt[None, :, None]
                speed = np.hypot(new_v[..., 0], new_v[..., 1])
                dv = new_v - Vp[None]
                first = np.isnan(Vp[:, 0])
                acc2 = np.where(first[None], (speed / (0.5 * vmax)) ** 2, (dv**2).sum(-1) / (sa * np.sqrt(1 + 1.5 / dt[None])) ** 2)
                turn = cfg.turn * (1 - np.exp(-0.5 * acc2 / cfg.turn))
                t = Sp[None] + sc[:, None] - turn - cfg.miss * (dt[None] - 1) - np.where(speed > vmax, 1e3, 0)
                m = min(cfg.beam, t.shape[1])
                top = np.argpartition(-t, m - 1, axis=1)[:, :m]
                r = np.arange(len(keep))[:, None]
                p.append(np.repeat(xy, m, 0)), v.append(new_v[r, top].reshape(-1, 2))
                tot.append(t[r, top].ravel()), par.append((top + a).ravel()), kk.append(np.repeat(keep, m))
            p, v, tot, par, kk = (np.concatenate(q) for q in (p, v, tot, par, kk))
            good = tot > idle[f] - cfg.start - 4
            p, v, tot, par, kk = p[good], v[good], tot[good], par[good], kk[good]
        else:
            p, v, tot, par, kk = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, int), np.zeros(0, int)
        P.append(p), V.append(v), S.append(tot), K.append(kk), F.append(np.full(len(p), f)), PAR.append(par)
        ptr[f + 1] = ptr[f] + len(p)
        if len(tot) and tot.max() > idle[f + 1]:
            idle[f + 1], idle_node[f + 1] = tot.max(), ptr[f] + int(np.argmax(tot))
    P, S, K, F, PAR = (np.concatenate(q) for q in (P, S, K, F, PAR))
    return P, S, K, F, PAR, idle, idle_node


def _link(cands, score, fps, max_speed_px, cfg, skip) -> tuple[np.ndarray, np.ndarray]:
    """→ (每幀選中的候選, 其中哪幾幀屬於不可能的段落)"""
    n = len(cands)
    skip = np.zeros(n, bool) if skip is None else skip
    clock = np.cumsum(~skip)  # 真正經過的（不重複）幀數
    sa, vmax = cfg.accel_px * (30.0 / fps) ** 2 + 1.2, max_speed_px * 30.0 / fps
    P, S, K, F, PAR, idle, idle_node = _grow(cands, score, clock, skip, sa, vmax, cfg)
    out = np.full(n, -1)
    if len(S) == 0:
        return out, np.zeros(0, int)
    node, tracks = idle_node[n], []
    while node >= 0:
        t = [node]
        while PAR[t[-1]] >= 0:
            t.append(PAR[t[-1]])
        tracks.append(np.array(t[::-1]))
        out[F[t]] = K[t]
        node = -2 - PAR[t[-1]]
    tracks.reverse()
    ends = np.array([[[F[q], *P[q]] for q in (t[0], t[-1])] for t in tracks]).reshape(-1, 2, 3)
    keep = _chain(ends, np.array([S[t[-1]] - idle[F[t[0]]] for t in tracks]), vmax, cfg)
    return out, np.concatenate([F[t] for t, k in zip(tracks, keep) if not k] or [np.zeros(0, int)])
