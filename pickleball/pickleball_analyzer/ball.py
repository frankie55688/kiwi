"""球的偵測與追蹤。

1. 每幀找出所有「可能是球」的小斑點（刻意多抓）：和背景不同、又小又獨立的東西，或顏色像球的東西。
2. 先用「任何顏色都可以」的斑點找出幾段漂亮的拋物線，從中學到這顆球的顏色與大小 → 不必假設球是黃色。
3. 用動態規劃在整段影片上找出總分最高的軌跡：每個斑點有「像球」的分數，移動不平滑、中斷都要扣分。
   一次看完整段再決定，不會像逐幀追蹤那樣跟丟一次就跑去追球鞋。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# 每個候選的特徵欄位
X, Y, AREA, W, H, L_, A_, B_, FG, RING = range(10)
N_FEAT = 10


def _blobs(mask: np.ndarray, weight: np.ndarray, lab: np.ndarray, fg: np.ndarray, max_side: int, limit: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros((0, N_FEAT), np.float32)
    s = stats[1:]
    ok = np.where((s[:, 4] >= 2) & (np.maximum(s[:, 2], s[:, 3]) <= max_side))[0]
    if len(ok) > limit:  # 雜訊太多時只留最明顯的
        peak = [weight[y:y + h, x:x + w].max() for x, y, w, h, _ in s[ok]]
        ok = ok[np.argsort(peak)[::-1][:limit]]
    out = np.zeros((len(ok), N_FEAT), np.float32)
    HH, WW = mask.shape
    for k, i in enumerate(ok):
        x, y, w, h, area = s[i]
        m = labels[y:y + h, x:x + w] == i + 1
        wt = weight[y:y + h, x:x + w] * m
        tot = float(wt.sum()) + 1e-6
        cx, cy = float((wt.sum(0) * np.arange(w)).sum() / tot), float((wt.sum(1) * np.arange(h)).sum() / tot)
        core = wt >= 0.6 * wt.max()
        c = lab[y:y + h, x:x + w][core].mean(0)
        # 外圍一圈的前景比例：獨立的小斑點 ≈ 0，黏在球員身上的 ≈ 1
        p = max(2, int(0.6 * max(w, h)))
        x0, y0, x1, y1 = max(0, x - p), max(0, y - p), min(WW, x + w + p), min(HH, y + h + p)
        around = fg[y0:y1, x0:x1] > 24
        inner = int((fg[y:y + h, x:x + w] > 24).sum())
        ring = (int(around.sum()) - inner) / max(1, around.size - w * h)
        out[k] = (x + cx, y + cy, area, w, h, *c, fg[y:y + h, x:x + w][core].mean(), ring)
    return out


@dataclass
class BallColor:
    """球色模型（OpenCV 的 8-bit Lab）。"""

    mean: np.ndarray
    sd: np.ndarray

    def distance(self, lab: np.ndarray) -> np.ndarray:
        return np.sqrt((((lab - self.mean) / self.sd) ** 2).sum(-1))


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
        lo, hi = np.clip(color.mean - 3.2 * color.sd, 0, 255), np.clip(color.mean + 3.2 * color.sd, 0, 255)
        near = cv2.bitwise_and(cv2.inRange(lab, lo, hi), cv2.compare(fg, 9, cv2.CMP_GT))
        ys, xs = np.nonzero(near)  # 只算可能的像素，省下九成以上的時間
        if len(ys):
            d = color.distance(lab[ys, xs].astype(np.float32))
            like[ys, xs] = np.exp(-0.5 * (d / 1.6) ** 2)
        return _blobs((like > 0.18).astype(np.uint8), like, lab, fg, self.max_side, self.limit)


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


def refine_color(cands: list[np.ndarray], picked: np.ndarray, color: BallColor) -> BallColor:
    """用第一輪追到的球重新估計顏色（以運動最平滑的那些幀為準）。"""
    f = np.where(picked >= 0)[0]
    f = f[(np.isin(f - 1, f)) & (np.isin(f + 1, f))]
    if len(f) < 20:
        return color
    row = np.array([cands[i][picked[i]] for i in f])
    prev, nxt = (np.array([cands[i + d][picked[i + d], :2] for i in f]) for d in (-1, 1))
    acc = np.hypot(*(prev + nxt - 2 * row[:, :2]).T)
    ok = (acc < max(2.0, np.median(acc))) & (row[:, RING] < 0.2)
    if ok.sum() < 15:
        return color
    lab = row[ok, L_:B_ + 1]
    m = np.median(lab, axis=0)
    return BallColor(m, np.maximum(1.4826 * np.median(np.abs(lab - m), axis=0) * 1.3, [24.0, 7.0, 12.0]))


# ---------------------------------------------------------------- 全域最佳軌跡
@dataclass
class LinkConfig:
    start: float = 5.0  # 開始一段新軌跡
    miss: float = 0.7  # 軌跡中有一幀沒偵測到
    max_gap: int = 10
    beam: int = 4
    accel_px: float = 3.0  # 平滑飛行時的加速度（含量測誤差），以 30 fps 計
    turn: float = 6.0  # 擊球、落地造成的轉折最多扣這麼多


def scores(c: np.ndarray, color: BallColor, ball_px: tuple[float, float]) -> np.ndarray:
    """每個候選「像球」的對數勝算。"""
    if len(c) == 0:
        return np.zeros(0)
    d = color.distance(c[:, L_:B_ + 1])
    small, big = np.minimum(c[:, W], c[:, H]), np.maximum(c[:, W], c[:, H])
    lo, hi = 0.45 * ball_px[0], 1.7 * ball_px[1]
    size = np.where(small < lo, (lo - small) / lo, np.where(small > hi, (small - hi) / hi, 0.0))
    return 4.0 - 0.9 * np.minimum(d, 5) ** 1.5 - 3.0 * size - 1.2 * c[:, RING] - 0.5 * np.maximum(0, big / np.maximum(small, 1) - 3)


def link(cands: list[np.ndarray], score: list[np.ndarray], fps: float, max_speed_px: float, cfg: LinkConfig | None = None,
         skip: np.ndarray | None = None) -> np.ndarray:
    """找出總分最高的軌跡組合。回傳每幀選中的候選編號（−1 = 沒有）。skip：重複幀，不算漏失。"""
    cfg = cfg or LinkConfig()
    n = len(cands)
    skip = np.zeros(n, bool) if skip is None else skip
    clock = np.cumsum(~skip)  # 真正經過的（不重複）幀數
    sa, vmax = cfg.accel_px * (30.0 / fps) ** 2 + 1.2, max_speed_px * 30.0 / fps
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
    out = np.full(n, -1)
    if ptr[-1] == 0:
        return out
    K, F, PAR = np.concatenate(K), np.concatenate(F), np.concatenate(PAR)
    node = idle_node[n]
    while node >= 0:
        out[F[node]] = K[node]
        q = PAR[node]
        node = q if q >= 0 else -2 - q
    return out
