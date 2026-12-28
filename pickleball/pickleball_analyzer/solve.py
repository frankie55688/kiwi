"""細看的結果（look.Raw）→ 這一分的球路、每一拍、球員位置。

  1. 鏡頭：每個連續鏡頭去掉抖動，換成「朝向固定」的虛擬相機（follow.py）；場邊的鏡頭分不出哪一邊是近端，用切換前後球員站的位置決定。
  2. 球：每個候選有多像球（sift.py：網路的分數，加上它動起來像不像球）→ 接得起來、總分最高的那一串（ball.link）。
  3. 人：一直站在場邊不動的（裁判、線審）不算；每一邊固定兩個人。
  4. 球路：規則約束的 3D 解碼（decoder.py）→ 每一拍的時間、是哪一邊打的、落點。和計分板對不上的，照計分板再挑一次結尾。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from . import follow, sift
from .ball import N_FEAT, LinkConfig, link
from .calibrate import _to_court
from .court import FAR, NEAR
from .decoder import NEVER, DecoderConfig
from .events import RallyTrack, reconstruct
from .look import Raw, detections
from .players import associate, feet_of, fill, turned

_TURN = np.array([[-1, 0, 0, 20.0], [0, -1, 0, 44.0], [0, 0, 1, 0], [0, 0, 0, 1.0]])  # 球場轉 180 度
MORE, MISS, SPEED = 1.0, 0.35, 130.0  # 接球：勝算再加多少（寧可多接一點）；一張沒看到扣多少；球在畫面上每 1/30 秒最多移動幾個像素
STILL = 3.0  # 接起來之後，停在原地不動的那一小段，每一張扣多少
FAST = 102.0  # ft/s：球最快飛多快（實測的真球換算成畫面上的移動，最快約 104）
SNAP = 2.2, 6.0  # 兩張之間移動的速度，最多是前後速度的幾倍、再加每 1/30 秒幾個像素；超過就是跳到別的東西上了
HOVER = 4, 2.0  # 連續幾張都在幾個像素以內：停著不動。飛行中的球只有在最高點、又正對著鏡頭飛的時候才會這樣
WIPE = 2.5  # 秒：重播和現場之間的過場動畫，最長多久
SAME_SPOT = 6.0  # ft：相機位置差這麼多以內，是同一台
FOUND = 3  # 勉強找出來的球路，要有這麼多拍才算；一兩拍可能只是發球前在拍球
REPLY, QUICK = 2.6, 0.6  # 秒：球打過去，對方最慢這麼久之內會打到；真的死球之後，沒有人這麼快就再打一下（實測最快 0.9）
LIVE = DecoderConfig(quickest=0.22)  # 兩邊在網前對抽，最快也要隔這麼久（實測最快 0.25）；更快的多半是切鏡頭的時候認錯球
WHOLE = DecoderConfig(quickest=0.22, cost_restart=80.0, cost_tap=30.0)  # 看起來把球判死了、其實還在打的時候，再解一次用的：不讓它輕易說「死球之後又有人打」
SURE = DecoderConfig(quickest=0.22, skip_obs=6.0, skip_held=2.5)  # 這段時間裡一定有一分，卻算成沒有人在打球的時候，再解一次用的


@dataclass
class Shot:
    """一個連續鏡頭。"""

    rows: np.ndarray  # 哪幾張
    th: np.ndarray  # 每一張的參數 (n, 8)
    spot: np.ndarray  # 相機位置（統一過方向）
    turn: bool  # 校正選的方向和 spot 相反


def shots(raw: Raw) -> list[Shot]:
    """每一個連續鏡頭。重播不算。"""
    out = []
    for k in np.unique(raw.take[raw.live()]):
        i = np.where((raw.take == k) & np.isfinite(raw.th[:, 0]))[0]
        if len(i) < 6:
            continue
        th, _ = follow.steady(list(raw.th[i]), raw.size, raw.fps)
        c = np.median([follow.center(q) for q in th], axis=0)
        side = abs(c[0] - 10) / 10 > abs(c[1] - 22) / 22
        turn = bool(c[0] < 10 if side else c[1] < 22)
        out.append(Shot(i, th, np.array([20 - c[0], 44 - c[1], c[2]]) if turn else c, turn))
    return out


def _crowd(raw: Raw, s: Shot, turn: bool, rows=None) -> tuple[dict, dict]:
    """這個鏡頭裡每一次看到的人：({第幾張: 偵測}, {第幾張: 球場})"""
    dets, courts, frame = {}, {}, raw.people[:, 0].astype(int) if len(raw.people) else np.zeros(0, int)
    for j, i in enumerate(s.rows):
        if rows is not None and i not in rows:
            continue
        m = frame == i
        if m.any():
            court, _ = _to_court(s.th[j], raw.size)
            courts[int(i)] = turned(court) if turn else court
            dets[int(i)] = detections(raw.people[m, 1:])
    return dets, courts


def _field(xy: np.ndarray) -> np.ndarray:
    """可能是球員的位置：球場四周。"""
    return (np.abs(xy[:, 0] - 10) < 17) & (np.abs(xy[:, 1] - 22) < 36)


def _lookers_on(dets: dict, courts: dict) -> np.ndarray:
    """一直站（坐）在場外同一個地方的人在哪裡 (k, 2)：裁判、線審、撿球員、攝影師。"""
    xy = [feet_of(dets[i], courts[i]) for i in dets]
    out = [q[(q[:, 0] < -2.5) | (q[:, 0] > 22.5) | (q[:, 1] < -9) | (q[:, 1] > 53)] for q in xy]
    all_, found = np.vstack(out) if out else np.zeros((0, 2)), []
    while len(all_) and len(dets) >= 6:
        near = np.linalg.norm(all_[:, None] - all_[None], axis=2) < 1.6
        k = int(np.argmax(near.sum(1)))
        spot = np.median(all_[near[k]], axis=0)
        if np.mean([(np.linalg.norm(q - spot, axis=1) < 1.8).any() if len(q) else False for q in out]) < 0.5:
            break
        found.append(spot)
        all_ = all_[np.linalg.norm(all_ - spot, axis=1) > 1.8]
    return np.array(found).reshape(-1, 2)


def _players(dets: dict, courts: dict) -> dict:
    """去掉場外的閒人和看起來不在球場的人。"""
    idle, out = _lookers_on(dets, courts), {}
    for i, d in dets.items():
        xy = feet_of(d, courts[i])
        ok = _field(xy) if len(xy) else np.zeros(0, bool)
        if len(idle) and len(xy):
            ok &= np.linalg.norm(xy[:, None] - idle[None], axis=2).min(1) > 1.8
        out[i] = [q for q, k in zip(d, ok) if k]
    return out


# ---------------------------------------------------------------- 場邊鏡頭的方向
def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """兩組人最近距離的平均（上限 10 ft）。"""
    d = np.minimum(np.linalg.norm(a[:, None] - b[None], axis=2), 10.0)
    return float(d.min(1).mean() + d.min(0).mean())


def evidence(raw: Raw, cut: list[Shot] | None = None) -> list[tuple]:
    """切換鏡頭的前後，球員不會瞬間移動：[(前一台的位置, 後一台的位置, 方向一致的對數勝算)]。位置都用統一過的方向。"""
    cut, out = shots(raw) if cut is None else cut, []
    for a, b in zip(cut, cut[1:]):
        if raw.t[b.rows[0]] - raw.t[a.rows[-1]] > 0.7:
            continue
        xy = []
        for s, rows in ((a, a.rows[-12:]), (b, b.rows[:12])):
            d, c = _crowd(raw, s, s.turn, set(rows.tolist()))
            d = _players(d, c)
            q = [feet_of(d[i], c[i]) for i in (sorted(d)[-2:] if s is a else sorted(d)[:2]) if d[i]]
            xy.append(np.vstack(q) if q else np.zeros((0, 2)))
        if min(map(len, xy)) >= 2:
            out.append((a.spot, b.spot, float(np.clip(1.35 * (_apart(xy[0], [20.0, 44.0] - xy[1]) - _apart(*xy)), -8, 8))))
    return out


@dataclass
class Stand:
    """這場比賽有哪幾台攝影機、各要不要轉 180 度才和主鏡頭同一個方向。"""

    spots: list[np.ndarray] = field(default_factory=list)
    turn: list[bool] = field(default_factory=list)
    score: dict[tuple, float] = field(default_factory=dict)  # 每一種轉法 → 對數機率

    def of(self, spot: np.ndarray) -> int:
        d = [np.linalg.norm(q - spot) for q in self.spots]
        return int(np.argmin(d)) if d and min(d) < 2.5 * SAME_SPOT else -1

    def sure(self, i: int, j: int = 0) -> float:
        """第 i、j 台的方向是不是一致，有多確定（對數勝算）。第 0 台是主鏡頭。"""
        if i == j:
            return np.inf
        if min(i, j) < 0:
            return 0.0
        same = self.turn[i] == self.turn[j]
        return max(self.score.values()) - max(v for f, v in self.score.items() if (f[i] == f[j]) != same)


def stand(seen: list[tuple[np.ndarray, int]], proof: list[tuple]) -> Stand:
    """seen：每個鏡頭的（位置, 幾張）；proof：evidence() 的結果。"""
    spots, weight = [], []
    for c, n in sorted(seen, key=lambda q: -q[1]):
        d = [np.linalg.norm(q - c) for q in spots]
        if d and min(d) < SAME_SPOT:
            weight[int(np.argmin(d))] += n
        else:
            spots.append(np.asarray(c, float))
            weight.append(n)
    if not spots:
        return Stand()
    keep = sorted(range(len(spots)), key=lambda k: -weight[k])[:7]
    spots, weight = [spots[k] for k in keep], [weight[k] for k in keep]
    ends = [k for k, c in enumerate(spots) if abs(c[0] - 10) < 14 and c[1] > 44]
    first = max(ends or range(len(spots)), key=lambda k: weight[k])  # 主鏡頭：底線後方、用得最久的
    spots.insert(0, spots.pop(first))
    s, odds = Stand(spots), {}
    for a, b, v in proof:
        i, j = s.of(a), s.of(b)
        if min(i, j) >= 0 and i != j:
            odds[min(i, j), max(i, j)] = odds.get((min(i, j), max(i, j)), 0.0) + v
    n = len(spots)
    score = {f: sum(v if f[i] == f[j] else -v for (i, j), v in odds.items()) / 2 for f in itertools.product((False,), *[(False, True)] * (n - 1))}
    best = max(score, key=lambda f: (score[f], -sum(f)))
    s.turn, s.score = list(best), score
    return s


# ---------------------------------------------------------------- 球
def scale(P: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """畫面上這幾個位置 (m, 2)，1 英尺至少有幾個像素（用地面上的點算；球在空中只會更近、更大）。P：各自的投影矩陣 (m, 3, 4)"""
    P = P / np.linalg.norm(P[:, 2, :3], axis=1)[:, None, None]
    focal = np.linalg.norm(np.cross(P[:, 0, :3], P[:, 2, :3]), axis=1)
    far = (P[:, 2] @ np.array([[0, 0, 0, 1], [20, 0, 0, 1], [0, 44, 0, 1], [20, 44, 0, 1.0]]).T).max(1) + 10
    w = (np.linalg.inv(P[:, :, [0, 1, 3]])[:, 2] * np.column_stack([xy, np.ones(len(xy))])).sum(1)  # 1 / 深度
    return focal * np.clip(w, 1 / far, 1 / 3.0)


def _hovers(i: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """哪幾個點是停著不動的：和連著的前後好幾張幾乎在同一個位置。→ (點數,)"""
    out = np.zeros(len(i), bool)
    for k in range(len(i) - HOVER[0] + 1):
        p = slice(k, k + HOVER[0])
        if np.diff(i[p]).max() <= 2 and np.ptp(xy[p], axis=0).max() <= HOVER[1]:
            out[p] = True
    return out


def _flying(i: np.ndarray, xy: np.ndarray, s: np.ndarray, most: np.ndarray, room: float, leap: float) -> np.ndarray:
    """接起來的點裡，哪些真的是球：跳走、停一下、又跳回來的那一小段不是。→ (點數,)

    i：第幾張；xy：位置；s：多像球；most：真球在那個位置，每張最多移動幾個像素；room：每張多給幾個像素的誤差；leap：不可能的跳動扣多少。
    分成好幾段，前後接得起來、總分最高的那幾段留下。接不接得起來：
      移動得比真球的極速還快，不行；前後都看得到、都不快，中間突然跳開，不行（球被打到、落地只會轉向、變快，不會憑空換位置）；
      停著不動的，球要慢慢停下來才行，不會飛快地跳過去就停住。"""
    v, still = np.hypot(*np.diff(xy, axis=0).T) / np.diff(i), _hovers(i, xy)
    p = np.r_[np.inf, np.inf, v, np.inf, np.inf]
    calm = np.maximum(np.minimum(p[:-4], p[1:-3]), np.minimum(p[3:-1], p[4:]))  # 前後各看兩個間隔，取慢的：單獨一張認錯，前後的間隔也會很快
    a = np.r_[0, np.where((v > np.minimum(1.2 * np.maximum(most[1:], most[:-1]), SNAP[0] * calm + room)) | (np.diff(i) > 3) | (still[1:] != still[:-1]))[0] + 1]
    b = np.r_[a[1:], len(i)] - 1
    head, tail = (np.array([min(v[p:q], default=np.inf) for p, q in w]) for w in ([(p, min(p + 2, q)) for p, q in zip(a, b)], [(max(q - 2, p), q) for p, q in zip(a, b)]))
    best = np.maximum(np.add.reduceat(s - STILL * still, a), 0.1)
    back, own = np.full(len(a), -1), best.copy()
    for j in range(1, len(a)):
        gap, e = i[a[j]] - i[b[:j]], b[:j]
        top = 1.2 * np.maximum(most[a[j]], most[e])
        top = np.where(gap <= 3, np.minimum(top, SNAP[0] * np.maximum(head[j], tail[:j]) + room), top)
        top = np.where(still[e], np.minimum(top, 1.2 * head[j] + room / 2), top)
        if still[a[j]]:
            top = np.minimum(top, 1.2 * tail[:j] + room / 2)
        before = best[:j] - np.where(np.hypot(*(xy[a[j]] - xy[e]).T) > top * gap, leap, 0.0)
        k = j - 1 - int(np.argmax(before[::-1]))
        if before[k] > 0:
            best[j], back[j] = own[j] + before[k], k
    keep, j = np.zeros(len(i), bool), int(np.argmax(best))
    while j >= 0:
        keep[a[j]:b[j] + 1], j = True, back[j]
    return keep


def ball_track(cands: list[np.ndarray], fps: float, P: np.ndarray | None = None, people: list[np.ndarray] | None = None, screen: list[np.ndarray] | None = None) -> np.ndarray:
    """一個鏡頭裡每一張的候選 [(x, y, 分數)] → 球的位置 (n, 2)，看不到是 NaN。

    P：每一張的投影矩陣，用來擋掉快得不可能的跳動；people：每一張的人 (幾個人, 17, 3)；screen：候選在畫面上原來的位置（見 sift.odds）。"""
    C, S = [], []
    for q, u in zip(cands, sift.odds(cands, fps, people, screen)):
        f = np.zeros((len(q), N_FEAT), np.float32)
        if len(q):
            f[:, :2] = q[:, :2]
        C.append(f)
        S.append(np.r_[np.clip(u[:len(q)] + MORE, -9.0, 6.0), np.full(max(0, len(q) - sift.TOP), -9.0)])
    cfg = LinkConfig(miss=MISS)
    for _ in range(6):  # 球被擋住的那幾格，鞋子、帽子會乘虛而入：前後都跳得太快的一小段拿掉，再接一次
        pick = link(C, S, fps, SPEED, cfg)
        i = np.where(pick >= 0)[0]
        if P is None or len(i) < 2:
            break
        xy, s = np.array([C[f][pick[f], :2] for f in i], float), np.array([S[f][pick[f]] for f in i])
        keep = _flying(i, xy, s, FAST / fps * scale(P[i], xy), SNAP[1] * 30.0 / fps, cfg.leap)
        if keep.all():
            break
        for f in i[~keep]:
            S[f][pick[f]] = -9.0
            pick[f] = -1
    out = np.full((len(C), 2), np.nan)
    for i, k in enumerate(pick):
        if k >= 0:
            out[i] = C[i][k, :2]
    return out


# ---------------------------------------------------------------- 合在一起
@dataclass
class Scene:
    t: np.ndarray  # 每一張是影片的第幾秒
    fps: float
    cam: np.ndarray  # 第幾個鏡頭；-1 = 看不到球場
    P: np.ndarray  # 每一張的投影矩陣（虛擬相機）
    ball: np.ndarray  # (n, 2) 虛擬相機裡球的位置
    feet: dict[int, np.ndarray]  # 球員 1、2 近端，3、4 遠端
    tracks: dict[int, dict]  # 球員 → {第幾張: (x, y, 外框, 關節)}
    shots: list[Shot]
    where: Stand | None = None  # 換算到球場時用的鏡頭方向
    joints: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)  # 球員 → {第幾張: 17 個關節在虛擬相機裡的 (x, y, 分數)}
    replays: list[tuple[float, float]] = field(default_factory=list)  # 哪幾段是重播、廣告（計分板不在畫面上）：影片的第幾秒到第幾秒
    rallies: list[RallyTrack] = field(default_factory=list)
    fit: np.ndarray | None = None  # 每一張的場地線對得上幾成（look.Raw.support）
    clicks: np.ndarray | None = None  # 聽到的每一聲，換成畫面的第幾秒；沒有聲音、對不起來是 None


def scene(raw: Raw, where: Stand | None = None) -> Scene | None:
    cut = shots(raw)
    if not cut:
        return None
    where = where or stand([(s.spot, len(s.rows)) for s in cut], evidence(raw, cut))
    n, fps = len(raw.t), raw.fps
    cam, P, ball = np.full(n, -1), np.zeros((n, 3, 4)), np.full((n, 2), np.nan)
    frame = raw.ball[:, 0].astype(int) if len(raw.ball) else np.zeros(0, int)
    who = raw.people[:, 0].astype(int) if len(raw.people) else np.zeros(0, int)
    dets, courts, moves = {}, {}, {}
    for k, s in enumerate(cut):
        j = where.of(s.spot)
        turn = s.turn ^ (where.turn[j] if j >= 0 else False)
        p, _, move = follow.virtual(s.th, raw.size)
        P[s.rows], cam[s.rows] = p @ _TURN if turn else p, k
        a, b = s.rows[0], s.rows[-1] + 1
        moves.update({int(i): (move, m) for m, i in enumerate(s.rows)})
        cands, screen, people = [np.zeros((0, 3))] * (b - a), [np.zeros((0, 3))] * (b - a), [np.zeros((0, 17, 3))] * (b - a)
        for m, i in enumerate(s.rows):
            q = raw.ball[frame == i, 1:]
            if len(q):
                cands[i - a], screen[i - a] = np.column_stack([move(m, q[:, :2]), q[:, 2]]), q
            if (who == i).any():
                people[i - a] = np.stack([_moved(kp, move, m) for kp in raw.people[who == i, 6:]])
        ball[a:b] = ball_track(cands, fps, P[a:b], people, screen)
        d, c = _crowd(raw, s, turn)
        dets.update(_players(d, c))
        courts.update(c)
    seen = np.where(cam >= 0)[0]  # 看不到球場的那幾張沒有球，投影矩陣用最近的一張頂著
    P = P[seen[np.argmin(np.abs(np.arange(n)[:, None] - seen[None]), axis=1)]]
    tracks = associate(dets, courts, fps, 2)
    feet = {p: fill(t, n, fps, cam)[0] for p, t in tracks.items()}
    joints = {p: {f: _moved(v[3], *moves[f]) for f, v in t.items() if v[3] is not None and f in moves} for p, t in tracks.items()}
    return Scene(raw.t, fps, cam, P, ball, feet, tracks, cut, where, joints, _replays(raw, cam), fit=raw.support)


def _replays(raw: Raw, cam: np.ndarray) -> list[tuple[float, float]]:
    """哪幾段看不到現場。計分板先回來、過場的圖案還擋著球場的那一下，也算在裡面。"""
    d, out = np.diff(np.r_[0, ~raw.live(), 0].astype(int)), []
    for a, b in zip(np.where(d > 0)[0], np.where(d < 0)[0]):
        z = b
        while z < len(cam) and cam[z] < 0:
            z += 1
        out.append((float(raw.t[a]), float(raw.t[(z if raw.t[min(z, len(cam) - 1)] - raw.t[b - 1] < WIPE else b) - 1])))
    return out


def _moved(kp: np.ndarray, move, m: int) -> np.ndarray:
    kp = np.array(kp, float).reshape(-1, 3)
    kp[:, :2] = move(m, kp[:, :2])
    return kp


HEAR, SPREAD = 0.8, 0.045  # 擊球聲聽得到的比例；聲音比畫面晚多少，每一拍差幾秒（實測）


def hearing(clicks: np.ndarray, t: np.ndarray, lag: float) -> np.ndarray:
    """每一張如果有人擊球，錄音聽起來像不像：負的對數似然比。clicks：錄音裡每一聲在第幾秒；lag：聲音比畫面晚幾秒。"""
    c = clicks[(clicks > t[0] - 1) & (clicks < t[-1] + 1)] - lag
    rate = max(0.5, len(c) / (t[-1] - t[0] + 2.0))  # 沒有人擊球的時候，也會聽到這麼多聲
    d = (c[None] - t[:, None]) / SPREAD if len(c) else np.full((len(t), 1), 9.0)
    return -np.log((1 - HEAR) + HEAR * np.exp(-0.5 * (d ** 2).min(1)) / (SPREAD * 2.507 * rate))


def lag_of(hits: np.ndarray, clicks: np.ndarray) -> float | None:
    """聲音比畫面晚幾秒：由看得到的每一拍一起決定。對不起來（沒有聲音、音樂太大聲）就是 None。"""
    if len(hits) < 12 or not len(clicks):
        return None
    at, c = np.arange(-0.6, 0.61, 0.01), np.r_[-np.inf, np.sort(clicks), np.inf]
    due = hits[None] + at[:, None]
    k = np.searchsorted(c, due)
    near = np.minimum(c[k] - due, due - c[k - 1])  # 離最近的一聲多遠
    got = np.exp(-0.5 * (near / SPREAD) ** 2).mean(1)
    k = int(np.argmax(got))
    rest = got[np.abs(at - at[k]) > 0.15]
    return float(at[k]) if got[k] > rest.mean() + max(4 * rest.std(), 0.15) else None


def decode(s: Scene, clicks: np.ndarray | None = None, lag: float | None = None, judge=None, sure: bool = False) -> list[RallyTrack]:
    """3D 解碼。結果的時間是從第一張算起的秒數。judge(回合們) → 另外要付的代價：已經知道這一分誰贏的話，用它挑結尾（見 cells.judge）。
    sure：這段時間裡一定有一分（計分板變了一次）。"""
    heard = None if clicks is None or lag is None else hearing(np.asarray(clicks, float), s.t, lag)
    s.clicks = None if heard is None else np.sort(np.asarray(clicks, float)) - lag
    run = lambda cfg=LIVE: reconstruct(s.P, s.ball, s.fps, s.feet, cfg, cam=s.cam, view=np.arange(len(s.t)), sides={p: NEAR if p < 3 else FAR for p in s.feet}, workers=1, heard=heard, judge=judge)  # noqa: E731
    most = lambda q: max((sum(e.kind == "hit" for e in r.events) for r in q), default=0)  # noqa: E731
    s.rallies = run()
    if sure and not most(s.rallies):  # 看得到的球太少，算成沒有人在打球比較划算；可是一定有人在打
        s.rallies = q if most(q := run(SURE)) >= FOUND else []
        for r in s.rallies:
            r.forced = True
    if torn(s.rallies) and (judge is None or max((r.extra for r in s.rallies), default=0.0) >= NEVER):
        whole = run(WHOLE)
        if most(whole) > most(s.rallies) + 1:  # 接起來真的多了好幾拍才算；只多一拍，可能是死球之後順手碰的
            s.rallies = whole
    return s.rallies


def rival(raw: Raw, where: Stand, k: int, at: float) -> float:
    """第 k 台攝影機如果轉 180 度，球路的代價會多多少（負的：轉過來才說得通）。at：畫面切到它、或從它切走的那一刻，是影片的第幾秒。

    球員都站在網前的時候左右對稱，看站的位置分不出方向；可是切鏡頭的那一下，球不會自己換邊。"""
    cost = []
    for flip in (False, True):
        s = scene(raw, replace(where, turn=[bool(t) != (flip and j == k) for j, t in enumerate(where.turn)]))
        t = at - s.t[0]
        cost.append(next((r.whole for r in decode(s) if r.start - 0.5 <= t <= r.end + 0.5), np.nan))
    return float(np.nan_to_num(cost[1] - cost[0]))


def torn(rallies: list[RallyTrack]) -> bool:
    """球還在打，卻被判成死球：後面又連打了好幾拍，中間隔不到一球的飛行時間；或死球之後一眨眼就有人把球打回去。

    計分板兩次變動之間只會有一分，這兩種都不可能發生。會這樣拆，是因為中間有幾個點認錯了。"""
    hits = [[e.t for e in r.events if e.kind == "hit"] for r in rallies]
    if any(len(a) > 1 and len(b) > 1 and b[0] - a[-1] < REPLY for a, b in zip(hits, hits[1:])):
        return True
    first = lambda r, ok: next((e.t for e in r.events if ok(e)), np.inf)  # noqa: E731
    return any(first(r, lambda e: e.kind == "tap") - first(r, lambda e: e.dead) < QUICK for r in rallies if any(e.dead for e in r.events))
