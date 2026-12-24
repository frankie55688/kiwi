"""影像 → 球的軌跡 + 球員位置（多核心平行）。

主行程依序解碼影片並分批送出，工作行程各自偵測（每幀找球、每 0.1 秒找人），
最後在主行程用整段影片的資訊一次決定球的軌跡與球員 ID。

轉播會在好幾個機位之間切換：每一幀都記下自己屬於哪個機位，球的顏色、大小、背景各機位分開學，
球員則一律換算成球場座標，所以切換鏡頭時 ID 不會變。
"""
from __future__ import annotations

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from . import sync, video
from .ball import DEFAULT_COLOR, N_FEAT, BallFinder, BallSense, find_static, learn_color, link, refine_color
from .camera import Camera
from .court import Court
from .events import noise_by_camera
from .players import associate, fill, make_detector, orient, prepare, turned
from .view import Scene

BALL_FT = 0.243  # 球直徑 74 mm


@dataclass
class Tracks:
    fps: float
    n: int
    size: tuple[int, int]
    ball: np.ndarray  # (n, 2) 該幀所屬機位的參考畫面座標，NaN = 沒看到
    feet: dict[int, np.ndarray]  # 球員 → (n, 2) 球場座標
    boxes: dict[int, np.ndarray]  # 球員 → (n, 4) 影像外框
    dup: np.ndarray = field(repr=False, default=None)  # 沒有新畫面的時間格
    cam: np.ndarray = field(repr=False, default=None)  # 每一幀屬於哪個機位；-1 = 不是現場的球場畫面
    courts: list = field(repr=False, default_factory=list)  # 各機位的球場校正（方向已統一）
    moves: dict = field(repr=False, default_factory=dict)  # 相機有移動的幀 → 對齊到參考畫面的 3×3 變換
    colors: list = field(repr=False, default_factory=list)
    detector: str = ""
    kps: dict = field(repr=False, default_factory=dict)  # 球員 → {幀: COCO 17 個關鍵點}
    skeletons: dict | None = field(repr=False, default=None)  # 球員 → pose.RawPose；None = 還沒跑
    late: dict = field(repr=False, default_factory=dict)  # 決定機位方向時順便量到的時間差：{(i, j): 機位 j 比 i 慢幾幀}
    placed: list = field(repr=False, default_factory=list)  # 各機位的方向有沒有把握

    def __post_init__(self):
        if self.cam is None:
            self.cam = np.zeros(self.n, int)
        if self.dup is None:
            self.dup = np.zeros(self.n, bool)


_S: dict = {}  # 工作行程自己的狀態


def _init(scene, ball_px, detector, samples):
    cv2.setNumThreads(1)
    _S.update(scene=scene, finder=[BallFinder(b) for b in ball_px], det={}, kind=detector, samples=samples, last=None)
    _S["learner"] = [(k, BallFinder(b), _smaller(v.clean, k)) for (k, b), v in zip(map(_enough, ball_px), scene.views)]


def _enough(ball_px) -> tuple[int, tuple[float, float]]:
    """學顏色不需要看得太清楚：球有 5 px 左右就夠，畫面可以先縮小幾倍。→ (倍數, 縮小後的球直徑範圍)"""
    k = max(1, round((ball_px[0] * ball_px[1]) ** 0.5 / 5))
    return k, (ball_px[0] / k, ball_px[1] / k)


def _smaller(f, k):
    return f if k == 1 else cv2.resize(f, (f.shape[1] // k, f.shape[0] // k), interpolation=cv2.INTER_AREA)


def _learn(burst, gap):
    """一小段連續畫面 → (機位, 每幀「任何顏色的小東西」候選)。座標是縮小後的（見 _enough）。"""
    sc, kept, at = _S["scene"], [], None
    for f in burst:
        got = sc.locate(f, at)
        if at is not None and got[0] != at[0]:  # 切到別的鏡頭了
            if len(kept) > 6 * gap:
                break
            kept = []
        at = got if got[0] >= 0 else None
        if at:
            k = at[0]
            kept.append(_smaller(sc.views[k].warp(f, at[1]), _S["learner"][k][0]))
    n = len(kept)
    if n <= 2 * gap:
        return -1, []
    _, fd, clean = _S["learner"][k]
    return k, [fd.moving(kept[i], clean, kept[max(i - gap, 0)], kept[min(i + gap, n - 1)]) for i in range(n)]


def _detector(k):
    if k not in _S["det"]:
        if _S["kind"] != "motion":
            try:
                import torch

                torch.set_num_threads(1)
            except ImportError:
                pass
        _S["det"][k] = make_detector(_S["kind"], _S["scene"].views[k].cal.court, _S["samples"] and _S["samples"][k],
                                     share=next(iter(_S["det"].values()), None))
    return _S["det"][k]


def _people_seen(frames) -> float:
    """偵測器在幾張畫面裡通常找到幾個球員。"""
    return float(np.median([len(_detector(0)(f)) for f in frames]))


def _aligned(frame, small=None) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    """一幀 → (機位, 對齊到參考畫面的影像, 變換 | None＝不必變換)；機位 −1 = 不是現場的球場畫面。small：已經有縮圖的話。"""
    sc = _S["scene"]
    k, H = _S["last"] = sc.locate(frame, _S["last"], small)
    return (-1, None, None) if k < 0 else (k, sc.views[k].warp(frame, H), None if np.array_equal(H, np.eye(3)) else H.astype(np.float32))


def _balls(k, frame, colors) -> np.ndarray:
    return _S["finder"][k](frame, _S["scene"].views[k].clean, colors[k])


def _detect(batch, colors):
    """每幀 → (編號, 機位, 球的候選, 球員偵測 | None, 對齊變換 | None)。"""
    out = []
    for g, frame, people in batch:
        k, frame, H = _aligned(frame)
        out.append((g, k, None, None, None) if k < 0 else (g, k, _balls(k, frame, colors), _detector(k)(frame) if people else None, H))
    return out


class _Serial:
    """不能開子行程時（瀏覽器、受限環境）的替代品。"""

    def __init__(self, init, args):
        init(*args)

    def submit(self, fn, *a):
        r = fn(*a)
        return type("Done", (), {"result": lambda self: r})()

    def shutdown(self, **_):
        pass


def make_pool(workers: int, args: tuple, init=_init):
    if workers > 1 and not mp.current_process().daemon:
        # 每個行程只用一個執行緒，等待時要讓出核心；預設的「忙碌等待」會讓幾個行程互搶，慢上十幾倍
        for k, v in {"OMP_NUM_THREADS": "1", "OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0"}.items():
            os.environ.setdefault(k, v)  # 要在子行程載入數學函式庫之前就設好
        try:
            return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=init, initargs=args)
        except (OSError, ValueError, ImportError):
            pass
    return _Serial(init, args)


def _ball_px(court: Court, size) -> tuple[tuple[float, float], float]:
    """這個機位看到的球直徑範圍、近處每英尺幾個像素（只看畫面裡的位置）。"""
    cam = Camera(court, size)
    ppf = []
    for x in (0.0, 10.0, 20.0):
        for y in (0.0, 11.0, 22.0, 33.0, 44.0):
            u, v = cam.project([[x, y, 0.0]])[0]
            if -0.05 * size[0] < u < 1.05 * size[0] and -0.05 * size[1] < v < 1.05 * size[1]:
                ppf.append(cam.pixels_per_foot(x, y))
    ppf = ppf or [cam.pixels_per_foot(10, 22)]
    return (BALL_FT * min(ppf), BALL_FT * max(ppf)), max(ppf)


def _floor(view) -> np.ndarray:
    """場地的顏色（Lab 中位數）。"""
    h, w = view.clean.shape[:2]
    m = np.zeros((h, w), np.uint8)
    edge = view.cal.court.to_image([[x, y] for a, b in (((0, 0), (20, 0)), ((20, 0), (20, 44)), ((20, 44), (0, 44)), ((0, 44), (0, 0)))
                                    for x, y in np.linspace(a, b, 12, endpoint=False)])
    cv2.fillPoly(m, [np.round(np.clip(edge, -2 * w, 3 * w)).astype(np.int32)], 1)
    px = cv2.cvtColor(view.clean, cv2.COLOR_BGR2LAB)[m > 0]
    return np.median(px, axis=0).astype(float)


def _runs(cam: np.ndarray) -> list[tuple[int, int, int]]:
    """連續屬於同一個機位的區段 (起, 迄（不含）, 機位)。"""
    cut = np.where(np.diff(cam))[0] + 1
    return [(int(a), int(b), int(cam[a])) for a, b in zip(np.r_[0, cut], np.r_[cut, len(cam)]) if cam[a] >= 0]


@dataclass
class Raw:
    """逐幀偵測的原始結果（還沒決定哪個是球、誰是誰）。"""

    fps: float
    n: int
    size: tuple[int, int]
    balls: dict  # 幀 → 球的候選
    people: dict  # 幀 → 球員偵測
    seen: dict  # 幀 → 機位
    repeats: list  # 沒有新畫面的時間格
    moves: dict
    colors: list
    detector: str


def color_models(learned: list, scene: Scene, ball_px: list) -> list[BallColor]:
    """各機位的球色。learned：幾小段畫面的 _learn() 結果。"""
    n = len(scene.views)
    colors = [learn_color([r for k, r in learned if k == c and r], _enough(ball_px[c])[1]) for c in range(n)]
    known = [c for c in colors if c is not None]
    return [replace(c or (known[0] if known else DEFAULT_COLOR), floor=_floor(v)) for c, v in zip(colors, scene.views)]


def learn_gap(fps: float) -> int:
    """學球的顏色時，和前後第幾幀比較。"""
    return max(2, int(round(fps / 15)))


def track(info: video.VideoInfo, scene: Scene, detector: str = "auto", workers: int | None = None, progress=None,
          people_hz: float = 10.0, known: list | None = None) -> Tracks:
    """scene：來自 view.find_views()，座標是縮放到 info.size 的參考畫面。known：同一支影片的其他片段量到的機位（sync.remember()）。"""
    return assemble(detect(info, scene, detector, workers, progress, people_hz), scene, known=known, workers=workers)


def detect(info: video.VideoInfo, scene: Scene, detector: str = "auto", workers: int | None = None, progress=None,
           people_hz: float = 10.0) -> Raw:
    workers, auto = workers or min(8, os.cpu_count() or 1), detector == "auto"
    detector = prepare(detector)
    courts = [v.cal.court for v in scene.views]
    ball_px = [_ball_px(c, info.size)[0] for c in courts]
    start = lambda kind: make_pool(workers, (scene, ball_px, kind, [v.samples for v in scene.views] if kind == "motion" else None))
    pool = start(detector)
    if auto and detector != "motion" and pool.submit(_people_seen, scene.views[0].samples[::6][:5]).result() < 1.5:
        pool.shutdown()  # 模型認不出人（動畫、人太小）：改找場上和背景不一樣的東西
        detector = "motion"
        pool = start(detector)
    tell = progress or (lambda f: None)
    try:
        learned = [pool.submit(_learn, b, learn_gap(info.fps)) for b in video.bursts(info, count=6 if len(courts) == 1 else 12)]
        colors = color_models([j.result() for j in learned], scene, ball_px)
        tell(0.05)
        every = max(1, int(round(info.fps / people_hz)))
        balls, people, repeats, moves, seen = {}, {}, [], {}, {}
        jobs, batch, last_people = deque(), [], -10**9

        def collect(k):
            while len(jobs) > k:
                for g, c, cand, d, H in jobs.popleft().result():
                    seen[g] = c
                    if c < 0:
                        continue
                    balls[g] = cand
                    if H is not None:
                        moves[g] = H
                    if d is not None:
                        people[g] = d
                    tell(min(0.95, 0.05 + 0.9 * g / info.n))

        for g, frame, dup in video.frames(info):
            last = g
            if dup:
                repeats.append(g)
            who = g - last_people >= every
            last_people = g if who else last_people
            batch.append((g, frame, who))
            if len(batch) == 6:
                jobs.append(pool.submit(_detect, batch, colors))
                batch = []
                collect(3 * workers)
        if batch:
            jobs.append(pool.submit(_detect, batch, colors))
        collect(0)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    tell(1.0)
    return Raw(info.fps, last + 1, info.size, balls, people, seen, repeats, moves, colors, detector)


def _settle(people: dict, ball: np.ndarray, cam: np.ndarray, cameras: list[Camera], fps: float, known: list | None = None, workers: int | None = None):
    """統一各機位的方向（球場轉 180 度長得一樣，單看一台分不出來），再認出每位球員 → (各機位的校正, 球員的 ID, 補齊的每一幀, 順便量到的時間差, 各機位有沒有把握)。

    依序看：切換前後球員站的位置、球的飛行、同一支影片的其他片段；還是沒把握，就把兩種方向各自連同擊球完整解碼一次來比較。"""
    def assign(flip):
        courts = [turned(c.court) if f else c.court for c, f in zip(cameras, flip)]
        found = associate(people, {g: courts[cam[g]] for g in people}, fps)
        return courts, found, {p: fill(t, len(cam), fps, cam) for p, t in found.items()}

    if len(cameras) < 2:
        return *assign([False]), {}, [True]
    flat, P = np.full_like(ball, np.nan), np.stack([c.P for c in cameras])
    for k, c in enumerate(cameras):
        flat[cam == k] = c.court.undistort(ball[cam == k])
    sigma, hints = noise_by_camera(flat, cam, len(P)), sync.layout(known, [c.center for c in cameras])
    for key, v in sync.same_end(P, flat, cam, fps, sigma).items():
        hints[key] = hints.get(key, 0.0) + v
    (flip, sure), late = orient(people, cam, [c.court for c in cameras], fps, hints), {}
    for k in np.argsort(sure):
        if sure[k] >= sync.SURE:
            break
        near = [i for i in range(len(P)) if i != k and np.any((cam[1:] == k) & (cam[:-1] == i) | (cam[1:] == i) & (cam[:-1] == k))]
        cost, found = [], []
        for way in (flip, [f != (i == k) for i, f in enumerate(flip)]):
            feet = {p: xy for p, (xy, _) in assign(way)[2].items()}
            cams = np.stack([p @ sync.TURN if f else p for p, f in zip(P, way)])
            got = {key: g for i in near if (g := sync.by_play(cams, flat, cam, feet, fps, sigma, *(key := (min(i, k), max(i, k))), workers=workers))}
            cost.append(sum(g[2] for g in got.values()))
            found.append({key: g[0] for key, g in got.items() if g[1] >= sync.SURE})
        gain = cost[1] - cost[0] + sure[k] if np.isfinite(cost).all() else sure[k]
        if gain < 0:
            flip[k], found = not flip[k], found[1:]
        sure[k] = abs(gain)
        late.update(found[0])
    return *assign(flip), late, [bool(s >= sync.SURE) for s in sure]


def assemble(raw: Raw, scene: Scene, debug: dict | None = None, known: list | None = None, workers: int | None = None) -> Tracks:
    """看過整段影片之後，一次決定球的軌跡和每位球員的 ID。debug：給一個 dict 就會存進中間結果。"""
    fps, n, none = raw.fps, raw.n, np.zeros((0, N_FEAT), np.float32)
    courts = [v.cal.court for v in scene.views]
    ball_px, near = zip(*[_ball_px(c, raw.size) for c in courts])
    cam = np.array([raw.seen.get(g, -2) for g in range(n)])
    for g in np.where(cam == -2)[0]:  # 沒解到的格子：前後是同一個機位就算進去
        a = cam[g - 1] if g else -1
        b = next((cam[q] for q in range(g + 1, min(g + 12, n)) if cam[q] != -2), -1)
        cam[g] = a if a == b else -1
    missing = np.array([g not in raw.balls for g in range(n)])
    for run in np.split(raw.repeats, np.where(np.diff(raw.repeats) > 1)[0] + 1) if raw.repeats else []:
        if len(run) <= 2:  # 前後都在動，中間卻沒變 → 重複幀，球的位置是舊的；一直沒變則是場上真的沒有東西在動
            missing[run] = True
    balls = [raw.balls[g] if not missing[g] else none for g in range(n)]
    runs = _runs(cam)
    still = [np.zeros(0, bool)] * n
    for a, b, k in runs:
        still[a:b] = find_static(balls[a:b], fps, 1.2 + 0.0012 * raw.size[0])

    def follow(sense):
        pick = np.full(n, -1)
        for a, b, k in runs:  # 近端約 105 mph，以 30 fps 計的每幀位移
            score = [sense[k].score(balls[g], ball_px[k]) for g in range(a, b)]
            score = [np.where(m, np.minimum(s, -0.5), s) for s, m in zip(score, still[a:b])]  # 不動的東西：路過可以，不能停在上面
            pick[a:b] = link(balls[a:b], score, fps, 5.2 * near[k], skip=missing[a:b])
        return pick

    sense = [BallSense(c) for c in raw.colors]
    for _ in range(2):  # 第一輪用保守的顏色模型，之後從追到的球學它在這支影片裡的樣子
        pick = follow(sense)
        own = [np.where(cam == k, pick, -1) for k in range(len(courts))]
        colors = [refine_color(balls, p, s.color) for p, s in zip(own, sense)]
        sense = [BallSense(c).fit(balls, p) for p, c in zip(own, colors)]
    pick = follow(sense)
    if debug is not None:
        debug.update(balls=balls, still=still, sense=sense, ball_px=ball_px, pick=pick)
    ball = np.full((n, 2), np.nan)
    ok = pick >= 0
    ball[ok] = [balls[g][pick[g], :2] for g in np.where(ok)[0]]
    courts, found, filled, late, placed = _settle(raw.people, ball, cam, [v.cal.camera for v in scene.views], fps, known, workers)
    return Tracks(fps, n, raw.size, ball, {p: a for p, (a, _) in filled.items()}, {p: b for p, (_, b) in filled.items()},
                  missing, cam, courts, raw.moves, colors, raw.detector,
                  {p: {f: o[3] for f, o in t.items() if o[3] is not None} for p, t in found.items()}, late=late, placed=placed)
