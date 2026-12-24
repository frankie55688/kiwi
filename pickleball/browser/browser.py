"""瀏覽器版的主流程：和 pipeline.analyze() 相同的步驟，但影片解碼與神經網路由 JavaScript 非同步提供。

這個檔案在 Pyodide（WebAssembly 版的 Python）裡執行；`_host` 是 JavaScript 端提供的模組：
    await seek(起, 迄[, 時間戳]) / at([秒…])   準備讀一段連續畫面（只要指定的那幾幀）／幾個瞬間
    await next(縮圖, 資訊)       下一幀的縮圖寫進指定的記憶體，回傳時間戳（秒）；−1 = 沒有了
    full(畫面)                  現在這一幀的整張畫面寫進指定的記憶體
    prepare(x0, y0, x1, y1, w, h, k, 倍數)  之後的畫面先裁切、縮放、補曝光；縮圖是 1/k
    await infer(名稱, 位址, 位元組, 張數)   跑一次神經網路
    await hear(起, 迄) / sound(位址, 個數)   開始讀錄音，回傳取樣率（0 = 沒有）／接下來幾個取樣，回傳寫了幾個（−1 = 沒有了）
    watch(要不要) / keep()       產生預覽圖／先留著這一幀的預覽圖，等骨架算好再一起送出
    still(位址, 寬, 高)          一張 BGR 影像，跟著下一個事件一起送出
    await answer()              等使用者回答（JSON）
    tell(JSON)                  進度與預覽資料

選範圍的時候還沒開始分析，JavaScript 直接呼叫 `Ear` 找長影片裡的回合。
"""
import asyncio
import collections
import functools
import json
import time

import cv2
import numpy as np

import _host
import fast
from pickleball_analyzer import events, match, pipeline, pose, rallies, sound, video, view, vision
from pickleball_analyzer.court import COURT_CORNERS, COURT_LENGTH, COURT_WIDTH, NET_Y
from pickleball_analyzer.finder import Hint, NoCourt
from pickleball_analyzer.players import person_boxes, tiles

fast.install()
PERSON = 448  # 人物模型的輸入大小


def tell(kind: str, **data):
    _host.tell(json.dumps({"kind": kind, **data}, separators=(",", ":")))


def _addr(a: np.ndarray) -> int:
    return a.__array_interface__["data"][0]


class Shot:
    """讀到的一幀：縮圖、時間戳、和上一張差多少、有沒有預覽圖。整張影像要用到才轉換，而且只能在讀下一幀之前拿。"""

    def __init__(self, shape, small, t, info):
        self.shape, self.small, self.t, self.change, self.seen = shape, small, t, None if info[0] < 0 else float(info[0]), bool(info[1])

    @functools.cached_property
    def image(self) -> np.ndarray:
        f = np.empty((*self.shape, 3), np.uint8)
        _host.full(_addr(f))
        return f


class Film:
    """JavaScript 端的影片。畫面以「檔案裡的第幾幀」或「第幾秒」指定。"""

    def __init__(self, meta: dict):
        self.size = meta["width"], meta["height"]
        self.count, self.fps, self.t0 = int(meta["count"]), float(meta["fps"]), float(meta["start"])
        self.info = np.zeros(2)
        self._set((0, 0, *self.size), self.size)

    def _set(self, box, size, gain=1.0):
        k = video.shrink(size[0])
        self.shape, self.small = size[::-1], (size[1] // k, size[0] // k)
        _host.prepare(*box, *size, k, gain)

    def use(self, info: video.VideoInfo):
        """之後讀到的都是分析用的畫面。"""
        self._set(info.crop or (0, 0, *self.size), info.size, info.gain)

    async def _next(self) -> Shot | None:
        s = np.empty((*self.small, 3), np.uint8)
        t = await _host.next(_addr(s), _addr(self.info))
        return None if t < 0 else Shot(self.shape, s, t, self.info)

    def when(self, i: int) -> float:
        return self.t0 + i / self.fps

    async def run(self, first: int, count: int | None = None):
        """從第 first 幀開始的連續畫面。看時間戳決定到哪裡：手機在暗處會自動降低幀率，數張數會不準。"""
        await _host.seek(self.when(first) - 0.25 / self.fps, 1e9 if count is None else self.when(first + count) - 0.25 / self.fps)
        while got := await self._next():
            yield got

    async def only(self, times: list[float]):
        """這幾個時間戳的畫面。"""
        await _host.seek(times[0] - 1e-4, times[-1] + 1e-4, json.dumps(times))
        while got := await self._next():
            yield got

    def at(self, frames):
        """幾個分散的瞬間：第幾幀。"""
        return self.moments([self.when(int(i)) + 0.25 / self.fps for i in frames])

    async def moments(self, times):
        """幾個分散的瞬間：第幾秒（影片裡的時間戳）。"""
        await _host.at(json.dumps([t + 1e-4 for t in times]))
        for _ in times:
            got = await self._next()
            if got:
                yield got


class Ear(rallies.Ear):
    """長影片裡的回合在哪裡：JavaScript 一段一段送聲音和關鍵幀過來。"""

    def hear(self, e, t, x, done) -> str:
        self.add(np.asarray(e.to_py(), np.float32), done)
        if len(t):
            self.see(t.to_py(), np.asarray(x.to_py(), np.uint8))
        return json.dumps(self.rallies(done))


async def _listen(start: float, end: float) -> np.ndarray | None:
    """錄音 → 每一毫秒突然變大聲的程度。沒有聲音、不能解碼：None。"""
    try:
        rate = await _host.hear(start, end)
        if not rate:
            return None
        out, x = sound.Onsets(rate), np.empty(int(rate), np.float32)
        while (n := await _host.sound(_addr(x), len(x))) > 0:
            out.add(x[:n].copy())
        return out.strength()
    except Exception as e:  # 沒有聲音也能分析
        tell("log", text=f"聲音：{e}")
        return None


class Net:
    """把工作交給跑神經網路的 worker。同時最多排 limit 件，不然裁切圖會把記憶體塞滿。"""

    def __init__(self, limit: int):
        self.gate, self.jobs, self.problem = asyncio.Semaphore(limit), set(), None

    async def submit(self, name: str, images: list[np.ndarray], done):
        """images：大小相同的 BGR 影像。done(輸出)：算好之後呼叫。"""
        await self.gate.acquire()
        if self.problem:
            raise self.problem
        batch = np.ascontiguousarray(np.stack(images))
        task = asyncio.ensure_future(self._run(name, batch, done))
        self.jobs.add(task)
        task.add_done_callback(self.jobs.discard)

    async def _run(self, name, batch, done):
        try:
            out = await _host.infer(name, _addr(batch), batch.nbytes, len(batch))
            done(np.asarray(out.to_py(), np.float32))
        except BaseException as e:
            self.problem = self.problem or e
        finally:
            self.gate.release()

    async def wait(self):
        while self.jobs:
            await asyncio.gather(*self.jobs)
        if self.problem:
            raise self.problem


class Persons:
    """EfficientDet-Lite2：每次看左右兩塊畫面。"""

    def __init__(self, net: Net, courts: list, size):
        self.net, self.courts, self.parts = net, courts, [np.round(tiles(c, size)).astype(int) for c in courts]

    async def __call__(self, k: int, frame: np.ndarray, done):
        part = self.parts[k]
        crops = [cv2.resize(frame[y0:y1, x0:x1], (PERSON, PERSON), interpolation=cv2.INTER_AREA if x1 - x0 > 1.6 * PERSON else cv2.INTER_LINEAR)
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


def _still(image: np.ndarray):
    image = np.ascontiguousarray(image)
    _host.still(_addr(image), image.shape[1], image.shape[0])


async def _place(clean: np.ndarray, corners):
    """請使用者在乾淨的畫面上拖四個角。每放手一次，就用白線對齊給他看，直到他說可以。→ 校正"""
    hint, cal = Hint(clean), None
    _still(clean)
    tell("ask", corners=None if corners is None else np.round(corners, 1).tolist(), size=clean.shape[1::-1])
    while True:
        m = json.loads(await _host.answer())
        if m.get("corners"):
            cal = hint.seat(m["corners"], m.get("snap", True))
            tell("placed", id=m.get("id"), good=cal is not None, **({} if cal is None else {
                "corners": np.round(cal.court.to_image(COURT_CORNERS), 1).tolist(), "support": round(cal.support, 3), **_outline(cal)}))
        if m.get("done") and cal is not None:
            return cal


def _again(clean: np.ndarray, home: dict):
    """同一支影片的別的回合已經放好球場了：從那個位置重新對齊白線。→ 校正；相機動過、對不上就是 None。"""
    (w, h), (a, b) = clean.shape[1::-1], home["size"]
    if abs(w / h - a / b) > 0.01 * w / h:
        return None
    cal = Hint(clean).seat(np.array(home["corners"], float) * w / a, home["support"] > 0)
    return cal if cal is not None and cal.support >= 0.7 * home["support"] else None


def _skeleton(q, M) -> list:
    return np.round(pose.to_image(q[0], M)[pose.PREVIEW], 1).tolist()


async def analyze(meta: dict, start: float = 0.0, end: float | None = None, max_width: int = 1920, people_hz: float = 5.0, pose_hz: float = 25.0, ask: bool = False,
                  home: dict | None = None, quiet: bool = False, late: list | None = None, bones: bool = False, dress: bool = False) -> dict:
    """ask：球場找到了也要請使用者確認（自動找的不對時用）。
    home：同一支影片的別的回合放好的球場 {"corners", "support", "size", "hand"：是使用者指的}。quiet：找不到球場就算了，不要停下來問。
    late：別的回合量到的機位時間差，[[[機位在哪裡, 慢幾秒], …], …]（見 sync.remember()）。
    bones：要不要量每個人每一刻的骨架。3D 動畫才用得到，卻要花三分之一以上的時間，所以預設不量；分不清楚是誰打的那幾拍，解碼完再回去看那一瞬間。
    dress：不量骨架的時候，也挑幾個瞬間看每個人穿什麼（整場的回合合併時，靠穿著認出同一個人）。"""
    began = time.time()
    clock = lambda: round(time.time() - began, 1)
    film = Film(meta)
    # 1. 幀率、重複幀、黑邊
    first = min(int(max(0.0, start) * film.fps), max(0, film.count - 2))
    count = max(2, min(film.count, int(np.ceil(end * film.fps)) if end else film.count) - first)
    parts, looks = video.spread(count, film.fps, windows=3, seconds=2.0), []
    _host.watch(True)
    for s, length in parts:
        q = video.Look()
        async for f in film.run(first + s, length):
            q.add(f.image if q.wants else None, f.change, f.t)
            if f.seen:
                tell("look", t=f.t)
        looks.append(q)
        tell("progress", stage="probe", value=len(looks) / len(parts))
    info = video.conclude(looks, "video", film.size, count, film.fps, first, end, None, max_width)
    film.use(info)
    tell("info", fps=round(info.rate, 2), real_fps=round(info.fps, 2), file_fps=round(info.file_fps, 2), size=info.size, seconds=round(info.n / info.rate, 1), took=clock())
    # 2. 機位與球場
    pick, samples = video.sample_at(info, int(np.clip(info.n / info.rate, 40, 72))), []
    async for f in film.at(first + pick):
        samples.append(f.image)
        tell("progress", stage="court", value=0.6 * len(samples) / len(pick))
        if f.seen:
            tell("look", t=f.t)
    _host.watch(False)
    try:
        scene = view.find_views(samples)
        main = scene.views[0]
        clean, corners, sure = main.clean, main.cal.court.to_image(COURT_CORNERS), main.cal.reliable
    except NoCourt as e:
        clean, corners, sure = e.clean, e.guess, False
    # 使用者指過的比自動找的可信；自動找不到的時候，也先從別的回合的位置找找看
    cal, hand = _again(clean, home) if home and not ask and (home["hand"] or not sure) else None, False
    if cal is not None:
        hand = home["hand"]
    elif ask or not sure:
        if quiet:
            raise RuntimeError("這個回合的畫面看不到整個球場。")
        if home and home["hand"]:  # 上次指的位置要修正：從那裡開始調
            corners = np.array(home["corners"], float) * clean.shape[1] / home["size"][0]
        cal, hand = await _place(clean, corners), True
    if cal is not None:
        scene = view.find_views(samples, fixed=(clean, cal))
    del samples, clean
    courts = [v.cal.court for v in scene.views]
    for k, v in enumerate(scene.views):
        _still(v.samples[0] if v.samples else v.clean)
        _still(v.clean)  # 把每個人都抹掉的球場
        tell("court", view=k, count=len(courts), support=round(v.cal.support, 3), share=round(v.share, 2), eye=np.round(v.cal.camera.center, 1).tolist(),
             corners=np.round(v.cal.court.to_image(COURT_CORNERS), 1).tolist(), size=info.size, hand=hand and k == 0, **_outline(v.cal), took=clock())
        v.samples = []  # 用完了，記憶體留給後面
    # 3. 球的顏色
    ball_px = [vision._ball_px(c, info.size)[0] for c in courts]
    vision._init(scene, ball_px, "external", None)
    at, length = video.bursts_at(info, count=5 if len(courts) == 1 else 8, length=26)
    learned = []
    for n, s in enumerate(at):
        burst, k = [], 0
        async for f in film.run(first + s, length):
            if video.is_new(info, f.change):
                if k % info.skip == 0:
                    burst.append(f.image)
                k += 1
        if len(burst) > 8:
            learned.append(vision._learn(burst, vision.learn_gap(info.rate)))
        tell("progress", stage="ball", value=(n + 1) / len(at))
    colors = vision.color_models(learned, scene, ball_px)
    del learned, burst
    tell("ball", lab=[np.round(c.mean).tolist() for c in colors], took=clock())
    # 4. 逐幀找球、找人
    net = Net(6)
    persons, every, last_people = Persons(net, courts, info.size), max(1, int(round(info.rate / people_hz))), -10**9
    balls, people, seen, moves, repeats, when, line, g = {}, {}, {}, {}, [], {}, video.Timeline(info), -1
    trail = collections.deque(maxlen=int(0.5 * info.rate))  # 最近半秒最像球的位置（預覽用）
    _host.watch(True)
    async for f in film.run(first, None if first + count >= film.count else count):
        spot = line.place(f.change, f.t, f.small)
        if spot is None:
            continue
        g, dup = spot
        when[g] = f.t
        if dup:
            repeats.append(g)
        k, frame, H = vision._aligned(f.image, f.small)
        seen[g] = k
        if k >= 0:
            balls[g] = vision._balls(k, frame, colors)
            if H is not None:
                moves[g] = H
            if g - last_people >= every:
                last_people = g
                await persons(k, frame, lambda d, g=g: people.__setitem__(g, d))
        c = balls.get(g)
        best = c[np.argsort(-vision.BallSense(colors[k]).score(c, ball_px[k]))[:3], :2] if c is not None and len(c) else []
        trail.append([k, *np.round(best[0], 1).tolist()] if len(best) else None)
        if f.seen or g % 40 == 0:
            near = max((q for q in people if q <= g), default=None)
            tell("frame", g=g, view=k, value=min(1.0, g / max(info.n, 1)), balls=np.round(best, 1).tolist() if len(best) else [], trail=[q[1:] if q and q[0] == k else None for q in trail], H=None if H is None else np.round(H, 6).ravel().tolist(),
                 people=[[round(d.x1), round(d.y1), round(d.x2), round(d.y2)] for d in people[near]] if near is not None and k >= 0 and seen.get(near) == k else [])
    await net.wait()
    tell("tracked", frames=g + 1, took=clock())
    if people and np.median([len(d) for d in people.values()]) < 1.5:
        raise RuntimeError("畫面裡找不到球員。請選看得到整個球場、球員清楚的影片。")
    info.start_s = line.t0 if line.t0 is not None else info.start_s  # 時間格 0 就是真正讀到的第一格
    raw = vision.Raw(info.rate, g + 1, info.size, balls, people, seen, repeats, moves, colors, "efficientdet-lite2", line.moved, line.where)
    trk = vision.assemble(raw, scene, known=late, workers=1)
    del raw, balls, people
    tell("linked", seen=round(float(np.isfinite(trk.ball[~trk.dup, 0]).mean()), 3), players=len(trk.feet), took=clock(), frames=trk.n,
         path=[[int(g), int(trk.cam[g]), *np.round(trk.ball[g], 1).tolist()] for g in np.where(np.isfinite(trk.ball[:, 0]))[0]])
    # 5. 骨架：只看有球在飛的那幾段，而且只解碼用得到的幀
    pad = int(0.5 * trk.fps)
    spans = [(a - pad, b + pad) for a, b in events.visible_runs(trk.ball, int(trk.fps), int(1.2 * trk.fps), cam=trk.cam, jumps=trk.jumps)]
    todo, net = pose.Crops(trk, spans, pose_hz), Net(24)
    want = {t: g for g, t in when.items() if todo.needs(g)}
    waiting, bodies, last = {}, {}, {}  # 有預覽圖的幀：還差幾個人、已經算好的人；每個人最近一次的骨架

    def posed(meta):
        def ready(out):  # 每張：39×5、39×3、信心
            q = pose.read_pose(out[:195], out[195:312], float(out[312]))
            todo.add([meta], [q])
            g, p, M, _ = meta
            if q[2] > 0.5:
                last[p] = g, q, M
            if g in waiting:
                waiting[g] -= 1
                if q[2] > 0.5:
                    bodies.setdefault(g, {})[p] = _skeleton(q, M)
                show(g)
        return ready

    def show(g):
        if waiting[g]:
            return
        del waiting[g]
        now = bodies.pop(g, {})
        for p, (h, q, M) in last.items():  # 離球遠的人隔一次才看：用剛剛那一次的
            if p not in now and abs(g - h) <= 0.1 * trk.fps and trk.cam[h] == trk.cam[g]:
                now[p] = _skeleton(q, M)
        path = trk.ball[max(0, g - int(0.6 * trk.fps)):g + 1]
        H = trk.moves.get(g)
        tell("pose", g=g, t=when[g], view=int(trk.cam[g]), value=len(done) / len(want), bodies={str(p): v for p, v in now.items()}, H=None if H is None else np.round(H, 6).ravel().tolist(),
             ball=[None if not np.isfinite(q[0]) else np.round(q, 1).tolist() for q in path])

    done = set()
    if want and bones:
        async for f in film.only(sorted(want)):
            if todo.hopeless:
                break
            g = want[f.t]
            meta, crops = todo.of(g, f.image)
            done.add(g)
            if f.seen or len(done) % 40 == 0:
                waiting[g] = len(meta)
                if f.seen:
                    _host.keep()
                show(g)
            for m, c in zip(meta, crops):
                await net.submit("pose", [c], posed(m))
        await net.wait()
    _host.watch(False)
    trk.skeletons = todo.result() if bones else {}
    tell("posed", took=clock(), looks=sum(len(v) for v in todo.out.values()))
    # 6. 錄音、3D 解碼、規則、統計
    strength = await _listen(film.when(first), film.when(first + count))
    steps, looks = pipeline.finishing(info, scene, trk, workers=1, progress=lambda f: tell("progress", stage="decode", value=round(f, 3)), title="", strength=strength, known=late, skeletons=bones), None

    async def glance(ask):
        """解碼完，回去看幾個瞬間：是誰的手在打；整場比賽的話，順便看每個人穿什麼。"""
        nonlocal todo
        todo = pose.Crops(trk, spans if dress else [], min(0.6, 16 * trk.fps / max(1, sum(b - a for a, b in spans))), ask)
        times = {t: g for g, t in when.items() if todo.needs(g)}
        if times:
            async for f in film.moments(sorted(times)):
                if f.t in times:
                    for m, c in zip(*todo.of(times[f.t], f.image)):
                        await net.submit("pose", [c], posed(m))
            await net.wait()
        trk.skeletons = todo.result()
        tell("glanced", took=clock(), asked=len(ask), looks=len(todo.seen))
        return todo.looks()

    while True:
        try:
            ask = steps.send(looks)
        except StopIteration as e:
            result = e.value
            break
        looks = await glance(ask)
    result["meta"]["processing_s"], result["meta"]["animated"] = clock(), bones
    tell("done", took=clock(), heard=result["meta"]["sound"])
    return result


def merge(texts, options: str) -> str:
    """整場比賽：每個回合的分析結果（JSON 文字，JavaScript 的陣列）合併成一份。options：order、found、ids，見 match.merge()。"""
    return json.dumps(match.merge([json.loads(t) for t in texts], **json.loads(options)), ensure_ascii=False, separators=(",", ":"))


async def main(meta: str, options: str) -> str:
    options = json.loads(options)
    prof = None
    if options.pop("profile", False):  # 量測哪裡慢（要用 build.mjs --all 打包）
        import cProfile

        prof = cProfile.Profile()
        prof.enable()
    result = await analyze(json.loads(meta), **options)
    if prof:
        import io
        import pstats

        prof.disable()
        out = io.StringIO()
        pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(45)
        tell("log", text=out.getvalue())
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
