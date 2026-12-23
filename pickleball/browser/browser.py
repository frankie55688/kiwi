"""瀏覽器版的主流程：和 pipeline.analyze() 相同的步驟，但影片解碼與神經網路由 JavaScript 非同步提供。

這個檔案在 Pyodide（WebAssembly 版的 Python）裡執行；`_host` 是 JavaScript 端提供的模組：
    seek(起, 迄) / at([秒…])   準備讀一段連續畫面／幾個瞬間
    await next(位址)            下一幀寫進指定的記憶體，回傳時間戳（秒）；−1 = 沒有了
    prepare(x0, y0, x1, y1, w, h)  之後的畫面先裁切、縮放
    await infer(名稱, 位址, 張數)   跑一次神經網路
    tell(JSON)                  進度與預覽資料
"""
import asyncio
import json
import time

import cv2
import numpy as np

import _host
from pickleball_analyzer import events, pipeline, pose, video, view, vision
from pickleball_analyzer.court import COURT_LENGTH, COURT_WIDTH, NET_Y
from pickleball_analyzer.players import person_boxes, tiles

PERSON, POSE = 448, pose.SIZE  # 兩個模型的輸入大小


def tell(kind: str, **data):
    _host.tell(json.dumps({"kind": kind, **data}, separators=(",", ":")))


def _addr(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


class Film:
    """JavaScript 端的影片。畫面以「檔案裡的第幾幀」或「第幾秒」指定。"""

    def __init__(self, meta: dict):
        self.size = meta["width"], meta["height"]
        self.count, self.fps, self.t0 = int(meta["count"]), float(meta["fps"]), float(meta["start"])
        self.shape = self.size[::-1]

    def use(self, info: video.VideoInfo):
        """之後讀到的都是分析用的畫面。"""
        _host.prepare(*(info.crop or (0, 0, *self.size)), *info.size)
        self.shape = info.size[::-1]

    async def _next(self):
        f = np.empty((*self.shape, 3), np.uint8)
        t = await _host.next(_addr(f))
        return None if t < 0 else (t, f)

    def when(self, i: int) -> float:
        return self.t0 + i / self.fps

    async def run(self, first: int, count: int | None = None):
        """從第 first 幀開始的連續畫面。"""
        _host.seek(self.when(first) - 0.25 / self.fps, 1e9 if count is None else self.when(first + count) + 1.0)
        n = 0
        while (count is None or n < count) and (got := await self._next()):
            n += 1
            yield got

    async def at(self, frames):
        """幾個分散的瞬間。"""
        _host.at(json.dumps([self.when(int(i)) + 0.25 / self.fps for i in frames]))
        for _ in frames:
            got = await self._next()
            if got:
                yield got[1]


class Net:
    """把工作交給跑神經網路的 worker。同時最多排 limit 件，不然裁切圖會把記憶體塞滿。"""

    def __init__(self, limit: int):
        self.gate, self.jobs = asyncio.Semaphore(limit), set()

    async def submit(self, name: str, images: list[np.ndarray], done):
        """images：大小相同的 RGB 影像。done(輸出)：算好之後呼叫。"""
        await self.gate.acquire()
        batch = np.ascontiguousarray(np.stack(images))
        task = asyncio.ensure_future(self._run(name, batch, done))
        self.jobs.add(task)
        task.add_done_callback(self.jobs.discard)

    async def _run(self, name, batch, done):
        try:
            out = await _host.infer(name, _addr(batch), batch.nbytes, len(batch))
            done(np.asarray(out.to_py(), np.float32))
        finally:
            self.gate.release()

    async def wait(self):
        while self.jobs:
            for r in await asyncio.gather(*self.jobs, return_exceptions=True):
                if isinstance(r, BaseException):
                    raise r


class Persons:
    """EfficientDet-Lite2：每次看左右兩塊畫面。"""

    def __init__(self, net: Net, courts: list, size):
        self.net, self.courts, self.parts = net, courts, [np.round(tiles(c, size)).astype(int) for c in courts]

    async def __call__(self, k: int, frame: np.ndarray, done):
        part = self.parts[k]
        crops = [cv2.resize(frame[y0:y1, x0:x1], (PERSON, PERSON), interpolation=cv2.INTER_AREA if x1 - x0 > PERSON else cv2.INTER_LINEAR)
                 for x0, y0, x1, y1 in part]

        def ready(out):  # (N, 6)：第幾塊、x0、y0、x1、y1（0–1）、信心
            q = out.reshape(-1, 6)
            p = part[q[:, 0].astype(int)]
            w = (p[:, 2:] - p[:, :2])[:, [0, 1, 0, 1]]
            done(person_boxes(self.courts[k], np.column_stack([q[:, 1:5] * w + p[:, [0, 1, 0, 1]], q[:, 5]])))

        await self.net.submit("person", crops, ready)


def _outline(cal) -> dict:
    """球場線與網子在畫面上的位置，給預覽畫面用。"""
    W, L, K = COURT_WIDTH, COURT_LENGTH, 7.0
    lines = [((0, 0), (W, 0)), ((W, 0), (W, L)), ((W, L), (0, L)), ((0, L), (0, 0)), ((0, NET_Y - K), (W, NET_Y - K)), ((0, NET_Y + K), (W, NET_Y + K)),
             ((W / 2, 0), (W / 2, NET_Y - K)), ((W / 2, NET_Y + K), (W / 2, L))]
    out = [np.round(cal.court.to_image(np.linspace(a, b, 9)), 1).tolist() for a, b in lines]
    net = [cal.camera.project([[x, NET_Y, 3.0 - 0.17 * (1 - abs(x - 10) / 10)] for x in np.linspace(0, W, 9)]), cal.camera.project([[0, NET_Y, 0], [0, NET_Y, 3.0]]),
           cal.camera.project([[W, NET_Y, 0], [W, NET_Y, 3.0]])]
    return {"lines": out, "net": [np.round(n, 1).tolist() for n in net]}


async def analyze(meta: dict, start: float = 0.0, end: float | None = None, max_width: int = 1920, people_hz: float = 5.0, pose_hz: float = 25.0) -> dict:
    began = time.time()
    clock = lambda: round(time.time() - began, 1)
    film = Film(meta)
    # 1. 幀率、重複幀、黑邊
    first = min(int(max(0.0, start) * film.fps), max(0, film.count - 2))
    count = max(2, min(film.count, int(np.ceil(end * film.fps)) if end else film.count) - first)
    starts, length = video.spread(count, film.fps, windows=2 if count < 1500 else 3, seconds=1.6)
    looks = []
    for s in starts:
        q = video.Look()
        async for t, f in film.run(first + s, length):
            q.add(f, t)
        looks.append(q)
        tell("progress", stage="probe", value=len(looks) / len(starts))
    info = video.conclude(looks, "video", film.size, count, film.fps, first, end is not None, None, max_width)
    film.use(info)
    tell("info", fps=round(info.fps, 2), file_fps=round(info.file_fps, 2), size=info.size, seconds=round(info.n / info.fps, 1), took=clock())
    # 2. 機位與球場
    pick, samples = video.sample_at(info, int(np.clip(info.n / info.fps, 48, 96))), []
    async for f in film.at(first + pick):
        samples.append(f)
        tell("progress", stage="court", value=0.6 * len(samples) / len(pick))
    scene = view.find_views(samples)
    del samples
    courts = [v.cal.court for v in scene.views]
    for k, v in enumerate(scene.views):
        tell("court", view=k, count=len(courts), support=round(v.cal.support, 3), share=round(v.share, 2), **_outline(v.cal), took=clock())
    # 3. 球的顏色
    ball_px = [vision._ball_px(c, info.size)[0] for c in courts]
    vision._init(scene, ball_px, "external", None)
    at, length = video.bursts_at(info, count=5 if len(courts) == 1 else 9, length=30)
    learned = []
    for s in at:
        burst = video.distinct(info, [f async for _, f in film.run(first + s, length)])
        if len(burst) > 8:
            learned.append(vision._learn(burst, vision.learn_gap(info.fps)))
        tell("progress", stage="ball", value=(at.index(s) + 1) / len(at))
    colors = vision.color_models(learned, scene, ball_px)
    tell("ball", lab=[np.round(c.mean).tolist() for c in colors], took=clock())
    # 4. 逐幀找球、找人
    net = Net(6)
    persons, every, last_people = Persons(net, courts, info.size), max(1, int(round(info.fps / people_hz))), -10**9
    balls, people, seen, moves, repeats, line, g = {}, {}, {}, {}, [], video.Timeline(info), -1
    async for t, f in film.run(first, None if first + count >= film.count else count):
        spot = line.place(f, t)
        if spot is None:
            continue
        g, dup = spot
        if dup:
            repeats.append(g)
        k, f, H = vision._aligned(f)
        seen[g] = k
        if k >= 0:
            balls[g] = vision._balls(k, f, colors)
            if H is not None:
                moves[g] = H
            if g - last_people >= every:
                last_people = g
                await persons(k, f, lambda d, g=g: people.__setitem__(g, d))
        if g % 4 == 0:
            c = balls.get(g)
            best = c[np.argsort(-vision.BallSense(colors[k]).score(c, ball_px[k]))[:3], :2] if k >= 0 and c is not None and len(c) else []
            near = max((q for q in people if q <= g), default=None)
            tell("frame", g=g, t=round(t, 3), view=k, value=min(1.0, g / max(info.n, 1)), balls=np.round(best, 1).tolist() if len(best) else [],
                 people=[[round(d.x1), round(d.y1), round(d.x2), round(d.y2)] for d in people[near]] if near is not None and k >= 0 and seen.get(near) == k else [])
    await net.wait()
    tell("tracked", frames=g + 1, took=clock())
    kind = "efficientdet-lite2"
    if people and np.median([len(d) for d in people.values()]) < 1.5:
        raise RuntimeError("畫面裡找不到球員。請選看得到整個球場、球員清楚的影片。")
    raw = vision.Raw(info.fps, g + 1, info.size, balls, people, seen, repeats, moves, colors, kind)
    trk = vision.assemble(raw, scene)
    tell("linked", seen=round(float(np.isfinite(trk.ball[~trk.dup, 0]).mean()), 3), players=len(trk.feet), took=clock())
    # 5. 骨架
    pad = int(0.5 * trk.fps)
    spans = [(a - pad, b + pad) for a, b in events.visible_runs(trk.ball, int(trk.fps), int(1.2 * trk.fps), cam=trk.cam)]
    todo, net, line = pose.Crops(trk, spans, pose_hz), Net(24), video.Timeline(info)
    live = {}

    def posed(meta):
        def ready(out):  # 每張：39×5、39×3、信心
            q = pose.read_pose(out[:195], out[195:312], float(out[312]))
            todo.add([meta], [q])
            g, p, M, _ = meta
            if q[2] > 0.5:
                live[p] = (g, np.round(pose.to_image(q[0], M)[pose.PREVIEW], 1).tolist())
        return ready

    if todo.end >= 0:
        a = max(0, min(np.where(todo.want)[0]))  # 沒有球的開頭不用再看一次
        async for t, f in film.run(first, None if first + count >= film.count else count):
            spot = line.place(f, t)
            if spot is None:
                continue
            g = spot[0]
            if g > todo.end or todo.hopeless:
                break
            meta, crops = todo.of(g, f)
            for m, c in zip(meta, crops):
                await net.submit("pose", [c], posed(m))
            if meta:
                tell("pose", g=g, t=round(t, 3), view=int(trk.cam[g]), value=(g - a) / max(todo.end - a, 1), ball=[None if not np.isfinite(q[0]) else np.round(q, 1).tolist() for q in trk.ball[max(0, g - 14):g + 1]],
                     bodies={str(p): v for p, (h, v) in live.items() if g - h < 0.2 * trk.fps})
        await net.wait()
    trk.skeletons = {} if todo.hopeless else todo.result()
    tell("posed", took=clock())
    # 6. 3D 解碼、規則、統計
    result = pipeline.finish(info, scene, trk, workers=1, progress=lambda f: tell("progress", stage="decode", value=round(f, 3)), title="")
    result["meta"]["processing_s"] = clock()
    tell("done", took=clock())
    return result


async def main(meta: str, options: str) -> str:
    return json.dumps(await analyze(json.loads(meta), **json.loads(options)), ensure_ascii=False, separators=(",", ":"))
