"""認球的網路，用這一場自己的畫面再練一次。不用任何人工標記。

每個場地的光線、球鞋、看板都不一樣，沒看過的場地常常把球跟丟。但是跟得到的那些，答案很可靠：好幾張畫面的候選連得成一條球路，
物理上說得通，每一張又都差不到幾個像素。拿這些位置當教材再練幾百步，那個場地就看得清楚多了。

  1. lessons()：從算好的幾分，挑出球路和畫面對得上的位置。當時分數很低、照球路才知道是球的，最值得練。
  2. Drill：每一題是連續三張畫面的同一塊，隨機放大縮小、左右翻、倒著放、改亮度和壓縮。
  3. practice()：一步一步改權重。往回算要用的計算圖是 eye_step.onnx（只有算式，沒有權重），有 onnxruntime 就能跑，不用 PyTorch。
  4. better()：留幾分不拿來練，考新的和舊的；沒有比較好就不換。

  python -m pickleball_analyzer.learn        （重新產生 eye_step.onnx；要有 torch）
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibrate import _project

STEP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eye_step.onnx")
SIZE, BATCH = 256, 16  # 一題多大、一步幾題
SURE = 7, 2.5, 0.2  # 一段球路至少對上幾張、平均差幾個像素以內、飛了幾秒以上，才拿來當教材
NEAR = 5.0  # 候選離球路幾個像素以內，就是那顆球
WEAK = 0.4  # 分數不到這麼多：網路看不太出來，靠球路才知道
SPAN, EACH, HARD = 90, 14, 8  # 每幾張（3 秒）挑一次、每次最多挑幾張、其中看不太出來的最多幾張
STEPS, RATE, RECIPE = 600, 1.5e-3, 1  # 練幾步、每一步改多少；做法改了就加一
TEACH, TEST, ENOUGH = 5, 3, 300  # 每一分最多挑幾組來練、幾組來考；教材不到幾張就不練


# ---------------------------------------------------------------- 教材
@dataclass
class Card:
    """一分裡的幾張：畫面（JPEG）和球的位置。"""

    n: int  # 第幾分
    at: dict[int, tuple[float, float, float]] = field(default_factory=dict)  # 第幾張 → x、y、當時的分數
    im: dict[int, bytes] = field(default_factory=dict)  # 第幾張 → 畫面；at 的每一張，前後各一張也在裡面

    def three(self, i: int) -> list[np.ndarray]:
        return [cv2.imdecode(np.frombuffer(self.im[j], np.uint8), 1) for j in (i - 1, i, i + 1)]


def lessons(raw, fps: float, plays: list) -> dict[int, tuple[float, float, float]]:
    """算好的一分 → {第幾張: (x, y, 當時的分數)}：球路投影到畫面上，旁邊就有候選的那些。"""
    by: dict[int, list] = {}
    for r in raw.ball:
        by.setdefault(int(r[0]), []).append(r[1:4])
    out = {}
    for f in (f for p in plays if not p.raw.forced for f in p.raw.flights):
        if f.n_obs < SURE[0] or f.rmse_px > SURE[1] or f.t1 - f.t0 < SURE[2]:
            continue
        on = [i for i in range(int(np.ceil((f.t0 + 0.03) * fps)), int((f.t1 - 0.03) * fps) + 1) if 0 < i < len(raw.t) - 1 and np.isfinite(raw.th[i, 0])]
        best: dict = {}
        for turn in (False, True):  # 鏡頭在球場的另一頭：座標轉半圈
            got = {}
            for i in on:
                x = f.pos(i / fps)
                u = _project(raw.th[i], np.array([[20 - x[0], 44 - x[1], x[2]] if turn else x]), raw.size)[0]
                q = min(by.get(i, []), key=lambda r: np.hypot(*(r[:2] - u)), default=None)  # noqa: B023
                if q is not None and np.hypot(*(q[:2] - u)) < NEAR and 4 < q[0] < raw.size[0] - 5 and 4 < q[1] < raw.size[1] - 5:
                    got[i] = tuple(float(v) for v in q)
            best = max(best, got, key=len)
        if len(best) >= max(6, len(on) / 2):
            out.update(best)
    return out


def choose(at: dict[int, tuple], rng: np.random.Generator, most: int) -> list[list[int]]:
    """挑哪幾張：每 3 秒一組，看不太出來的優先；最多 most 組，那種多的組先。"""
    groups: dict[int, list[int]] = {}
    for i in at:
        groups.setdefault(i // SPAN, []).append(i)
    weak = lambda i: at[i][2] < WEAK
    out = []
    for g in sorted(groups.values(), key=lambda g: -(3 * sum(map(weak, g)) + 0.3 * len(g)))[:most]:
        hard = rng.permutation([i for i in g if weak(i)])[:HARD]
        easy = rng.permutation([i for i in g if not weak(i)])[: EACH - len(hard)]
        out.append(sorted(int(i) for i in (*hard, *easy)))
    return out


def cards(n: int, path: str, raw, shape: tuple[int, int], fps: float, at: dict[int, tuple], most: int, rng: np.random.Generator) -> list[Card]:
    """把挑中的畫面從影片拿出來。"""
    from .look import frames

    out = []
    for g in choose(at, rng, most):
        need = {j for i in g for j in (i - 1, i, i + 1)}
        a, b, im = min(need), max(need), {}
        for when, big in frames(path, float(raw.t[a]) - 0.004, float(raw.t[b]) + 0.02, max(1, round(fps / 30)), shape):
            i = int(np.argmin(np.abs(raw.t - when)))
            if i in need and abs(raw.t[i] - when) < 0.003:
                im[i] = cv2.imencode(".jpg", cv2.resize(big, raw.size, interpolation=cv2.INTER_AREA) if big.shape[1] != raw.size[0] else big, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        got = {i: at[i] for i in g if all(j in im for j in (i - 1, i, i + 1))}
        if got:
            out.append(Card(n, got, im))
    return out


# ---------------------------------------------------------------- 出題
class Drill:
    def __init__(self, pack: list[Card]):
        self.pack, self.all = pack, [(k, i) for k, c in enumerate(pack) for i in c.at]
        w = np.array([2.0 if pack[k].at[i][2] < WEAK else 1.0 for k, i in self.all])
        self.w = w / w.sum()

    def one(self, r: np.random.Generator):
        """一題 → (9, SIZE, SIZE) 的畫面，和標準答案：這裡是球、格子裡的位移、哪幾格要算位移。"""
        k, i = self.all[r.choice(len(self.all), p=self.w)]
        im, (x, y, _) = self.pack[k].three(i), self.pack[k].at[i]
        (h, w), z = im[0].shape[:2], float(np.exp(r.uniform(np.log(0.72), np.log(1.45))))
        n = min(int(round(SIZE / z)), h - 4)
        if r.random() < 0.7:  # 切到球的那一塊
            a, b = (int(np.clip(v - r.uniform(0.06, 0.94) * n, 0, m - n)) for v, m in ((x, w), (y, h)))
        else:  # 隨便一塊：多半沒有球，練不要認錯
            a, b = int(r.integers(0, w - n + 1)), int(r.integers(0, h - n + 1))
        im = [cv2.resize(q[b:b + n, a:a + n], (SIZE, SIZE), interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR) for q in im]
        u, v = (x + 0.5 - a) * SIZE / n - 0.5, (y + 0.5 - b) * SIZE / n - 0.5
        q = np.concatenate(im if r.random() < 0.5 else im[::-1], 2)
        if r.random() < 0.5:
            q, u = q[:, ::-1], SIZE - 1 - u
        return self.dim(q, r).transpose(2, 0, 1), *target(u, v)

    @staticmethod
    def dim(q: np.ndarray, r: np.random.Generator) -> np.ndarray:
        """三張一起變亮變暗、偏色、變模糊；每一張各自壓縮。"""
        t = np.arange(256) / 255
        lut = np.stack([np.clip(255 * t ** np.exp(r.uniform(-0.4, 0.4)) * r.uniform(0.75, 1.2) + r.uniform(-12, 12), 0, 255)] * 3) * r.uniform(0.92, 1.08, (3, 1))
        im = [cv2.LUT(np.ascontiguousarray(q[..., k:k + 3]), np.clip(lut.T, 0, 255).astype(np.uint8)[:, None]) for k in (0, 3, 6)]
        if r.random() < 0.3:
            s = r.uniform(0.3, 1.0)
            im = [cv2.GaussianBlur(f, (0, 0), s) for f in im]
        if r.random() < 0.5:
            s = int(r.integers(35, 95))
            im = [cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, s])[1], 1) for f in im]
        return np.concatenate(im, 2)

    def batch(self, seed: int, k: int) -> list[np.ndarray]:
        """第 k 步的題目：亂數只看 seed 和 k，用幾個執行緒出題都一樣。"""
        r = np.random.default_rng([seed, k])
        x, *y = zip(*(self.one(r) for _ in range(BATCH)))
        return [np.stack(x).astype(np.float32) / 255 - np.float32(0.45), *map(np.stack, y)]


def target(x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """球在 (x, y) → 每 2 像素一格的標準答案。不在這一塊裡面的話，整塊都沒有球。"""
    n = SIZE // 2
    heat, off, on = np.zeros((n, n), np.float32), np.zeros((2, n, n), np.float32), np.zeros((n, n), np.float32)
    u, v, g = (x + 0.5) / 2 - 0.5, (y + 0.5) / 2 - 0.5, np.arange(n)
    i, j = int(round(u)), int(round(v))
    if -3 < u < n + 2 and -3 < v < n + 2:
        heat = np.exp(-((g[None] - u) ** 2 + (g[:, None] - v) ** 2) / (2 * 1.1**2)).astype(np.float32) * np.float32(0.999)
    if 0 <= i < n and 0 <= j < n:
        heat[j, i] = 1
        a, b = slice(max(j - 1, 0), j + 2), slice(max(i - 1, 0), i + 2)
        off[0][a, b], off[1][a, b], on[a, b] = (u - g[None])[:, b], (v - g[:, None])[a], 1
    return heat, off, on


# ---------------------------------------------------------------- 練
def practice(state: dict[str, np.ndarray], drill: Drill, steps: int = STEPS, seed: int = 0, tell=None, threads: int | None = None) -> dict[str, np.ndarray]:
    """從 state（ball_eye.npz 的權重）開始練，→ 新的權重（最後幾百步的平均，比最後一步穩）。"""
    import onnxruntime as ort

    ort.disable_telemetry_events()
    o, cores = ort.SessionOptions(), os.cpu_count() or 2
    o.intra_op_num_threads, o.log_severity_level = threads or max(1, cores - 1), 3
    s = ort.InferenceSession(STEP, o, providers=["CPUExecutionProvider"])
    outs = [q.name for q in s.get_outputs()][1:]
    grad, norm = [q[2:] for q in outs if q.startswith("d.")], [q[2:] for q in outs if q.startswith("m.")]  # 每個權重的梯度、每一層的平均（後面是變異數）
    p = {k: np.array(v, np.float32) for k, v in state.items() if k != "about" and np.asarray(v).dtype.kind == "f"}
    mean = {k: v.copy() for k, v in p.items()}
    m, v = ({k: np.zeros_like(p[k]) for k in grad} for _ in range(2))
    with ThreadPoolExecutor(max(1, min(3, cores // 2))) as pool:
        jobs = [pool.submit(drill.batch, seed, k) for k in range(min(4, steps))]
        for k in range(steps):
            x, heat, off, on = jobs.pop(0).result()
            if k + 4 < steps:
                jobs.append(pool.submit(drill.batch, seed, k + 4))
            loss, *got = s.run(None, {"x": x, "heat": heat, "off": off, "on": on, **{q: p[q] for q in grad}})
            d = dict(zip(outs, got))
            for q in norm:  # 批次正規化：練的時候用這一批的，之後看畫面用平均的
                for a, b in (("running_mean", "m."), ("running_var", "s.")):
                    p[f"{q}.{a}"] = 0.9 * p[f"{q}.{a}"] + 0.1 * d[b + q]
            size = float(np.sqrt(sum(float((d["d." + q] ** 2).sum()) for q in grad)))
            if not np.isfinite(size):
                raise FloatingPointError("練到一半算壞了")
            rate, cut = RATE * min(1.0, (k + 1) / min(60, steps / 5)) * (0.5 * (1 + np.cos(np.pi * k / steps)) * 0.99 + 0.01), min(1.0, 5.0 / (size + 1e-6))
            for q in grad:  # AdamW
                g = d["d." + q] * cut
                m[q], v[q] = 0.9 * m[q] + 0.1 * g, 0.999 * v[q] + 0.001 * g * g
                p[q] = p[q] * np.float32(1 - rate * 1e-4) - np.float32(rate) * (m[q] / (1 - 0.9 ** (k + 1))) / (np.sqrt(v[q] / (1 - 0.999 ** (k + 1))) + np.float32(1e-8))
            keep = np.float32(min(0.998, (k + 1) / (k + 20)))
            for q in mean:
                mean[q] = mean[q] * keep + p[q] * (1 - keep)
            if tell:
                tell(k + 1, loss)
    return {k: q.astype(np.float32) for k, q in mean.items()}


def exam(eye, pack: list[Card]) -> tuple[float, float]:
    """→ (分數最高的候選就是球的比例, 每一張有幾個分數很高、卻不是球的)。"""
    good = wrong = n = 0
    for c in pack:
        for i, (x, y, _) in c.at.items():
            q = eye(c.three(i))[0]
            far = np.hypot(q[:, 0] - x, q[:, 1] - y) >= NEAR
            good, wrong, n = good + (len(q) > 0 and not far[0]), wrong + int((far & (q[:, 2] >= WEAK)).sum()), n + 1
    return good / max(n, 1), wrong / max(n, 1)


def better(new: tuple[float, float], old: tuple[float, float]) -> bool:
    """新的有沒有比較好：找得到的比例減掉認錯的。"""
    return new[0] - 0.5 * new[1] > old[0] - 0.5 * old[1]


def possible() -> bool:
    """這台電腦能不能練：要有 onnxruntime，和轉好的原來的模型。"""
    from . import eye, fast

    base = eye.weights()
    return base is not None and fast.ready(base) and os.path.isfile(STEP)


def settings() -> dict:
    """怎麼練的（換了做法就要重練）。"""
    return {"做法": RECIPE, "步數": STEPS, "一步幾題": BATCH, "步伐": RATE}


def learn(seen: dict[int, tuple], held: list[int], path: str, shape: tuple[int, int], fps: float, out: str, tell=None, seed: int = 0) -> dict:
    """seen：{第幾分: (Raw, 每秒幾張, 算好的 plays)}；held：哪幾分留著考試；out：練好的權重存在哪裡。

    → {"better": 有沒有比較好, "say": 寫在紀錄裡的一句話}。沒有比較好就不存。"""
    from . import eye, fast

    tell = tell or (lambda f: None)
    at = {n: lessons(raw, z, plays) for n, (raw, z, plays) in seen.items()}
    with ThreadPoolExecutor(max(1, min(3, (os.cpu_count() or 2) // 2))) as pool:
        packs = dict(zip(at, pool.map(lambda n: cards(n, path, seen[n][0], tuple(shape), fps, at[n], TEST if n in held else TEACH, np.random.default_rng([seed, n])), at)))
    teach, test = ([c for n in sorted(packs) if (n in held) == q for c in packs[n]] for q in (False, True))
    many, asked = (sum(len(c.at) for c in q) for q in (teach, test))
    if many < ENOUGH or asked < ENOUGH / 10:
        return {"better": False, "say": f"這一場只找到 {many} 張可以拿來練習的畫面，不夠，用原來的模型"}
    base = eye.weights()
    with np.load(base) as d:
        w = practice({k: d[k] for k in d.files}, Drill(teach), STEPS, seed, lambda k, _: tell(0.05 + 0.9 * k / STEPS))
    fast.refit(fast.onnx_of(base), w, out)
    a, b = (exam(eye.Eye(p, "cpu"), test) for p in (base, out))
    score = f"留 {len([n for n in packs if n in held])} 分共 {asked} 張考試：找得到球 {a[0]:.0%} → {b[0]:.0%}，每 100 張認錯 {100 * a[1]:.0f} → {100 * b[1]:.0f} 個"
    if not better(b, a):
        os.remove(out)
        return {"better": False, "say": f"用這一場 {many} 張畫面練習過，但沒有比較好，用原來的模型（{score}）"}
    return {"better": True, "say": f"用這一場 {many} 張畫面多練了 {STEPS} 步，沒有用到任何人工標記，權重識別碼 {fast.mark(out)[:12]}（{score}）"}


# ---------------------------------------------------------------- 往回算的計算圖
def _graph():
    """eye._net() 練一步的算式：往前算、算差多少、往回算每個權重該怎麼改。寫成只有基本運算的樣子，onnxruntime 才跑得動。"""
    import torch
    import torch.nn.functional as F

    from .eye import _net

    names = [k for k, _ in _net().named_parameters()]

    class Step(torch.nn.Module):
        def forward(self, x, heat, off, on, *weights):
            p, grad, stat = dict(zip(names, weights)), {}, {}

            def slope(x, dy, w, st, pad, d):
                """權重的梯度：權重的每一格各是一次矩陣相乘。步伐是 1 的時候把每一張拉成一條，錯開幾格就是整塊搬，快很多。"""
                (h, v), n, x = dy.shape[2:], w.shape[2], F.pad(x, (pad,) * 4)
                if st == 1:
                    row, x, dy = v + 2 * pad, x.flatten(2), F.pad(dy, (0, 2 * pad))
                    last = row * h - 2 * pad  # 最後一列補的 0 不用算
                    cut = [x[:, :, (i * row + j) * d:(i * row + j) * d + last] for i in range(n) for j in range(n)]
                    q = dy.flatten(2)[:, :, :last].transpose(1, 2)
                else:
                    cut = [x[:, :, i:i + st * (h - 1) + 1:st, j:j + st * (v - 1) + 1:st].flatten(2) for i in range(n) for j in range(n)]
                    q = dy.flatten(2).transpose(1, 2)
                return torch.stack([(c @ q).sum(0) for c in cut], 2).view(w.shape[1], w.shape[0], n, n).transpose(0, 1)

            def back(dy, w, st, pad, d):
                return F.conv_transpose2d(dy, w, None, st, pad, st - 1, 1, d)

            def layer(k, x, st=1, d=1):  # 卷積、批次正規化、去掉負的
                w, g, b = p[k + ".0.weight"], p[k + ".1.weight"].view(1, -1, 1, 1), p[k + ".1.bias"].view(1, -1, 1, 1)
                pad = d * (w.shape[2] // 2)
                z = F.conv2d(x, w, None, st, pad, d)
                mid = z.mean((0, 2, 3), keepdim=True)
                var = ((z - mid) * (z - mid)).mean((0, 2, 3), keepdim=True)
                r = 1.0 / torch.sqrt(var + 1e-5)
                n = (z - mid) * r
                y = n * g + b
                live = (y > 0).to(y.dtype)
                stat["m." + k + ".1"], stat["s." + k + ".1"] = mid.flatten(), var.flatten()

                def undo(dy, more=True):
                    dy = dy * live
                    grad[k + ".1.bias"], grad[k + ".1.weight"] = dy.sum((0, 2, 3)), (dy * n).sum((0, 2, 3))
                    q = dy * g
                    dz = (q - q.mean((0, 2, 3), keepdim=True) - n * (q * n).mean((0, 2, 3), keepdim=True)) * r
                    grad[k + ".0.weight"] = slope(x, dz, w, st, pad, d)
                    return back(dz, w, st, pad, d) if more else None

                return y * live, undo

            twice, half = lambda q: F.interpolate(q, scale_factor=2.0, mode="nearest"), lambda q: F.avg_pool2d(q, 2) * 4.0  # noqa: E731
            a0, stem = layer("stem", x, 2)
            a, e1 = layer("e1", a0)
            b0, d1 = layer("d1", a, 2)
            b1, e20 = layer("e2.0", b0)
            b, e21 = layer("e2.1", b1)
            c0, d2 = layer("d2", b, 2)
            c1, e30 = layer("e3.0", c0)
            c2, e31 = layer("e3.1", c1, 1, 2)
            c, e32 = layer("e3.2", c2)
            u, u2 = layer("u2", b + twice(F.conv2d(c, p["l2.weight"])))
            t, u1 = layer("u1", a + twice(F.conv2d(u, p["l1.weight"])))
            y = F.conv2d(t, p["h.weight"], p["h.bias"])

            q, heat, on = torch.sigmoid(y[:, :1]).clamp(1e-5, 1 - 1e-5), heat[:, None], on[:, None]
            hit = (heat >= 1).to(y.dtype)
            n, m, far, e = hit.sum().clamp(min=1.0), on.sum().clamp(min=1.0), (1 - hit) * (1 - heat) ** 4, y[:, 1:] - off
            loss = torch.stack([-(hit * (1 - q) ** 2 * torch.log(q)).sum() / n, -(far * q**2 * torch.log(1 - q)).sum() / n, (e.abs() * on).sum() / m])
            dq = (hit * (2 * q * (1 - q) ** 2 * torch.log(q) - (1 - q) ** 3) + far * (q**3 - 2 * q**2 * (1 - q) * torch.log(1 - q))) / n
            dy = torch.cat([dq, 0.5 * torch.sign(e) * on / m], 1)

            grad["h.bias"], grad["h.weight"] = dy.sum((0, 2, 3)), slope(t, dy, p["h.weight"], 1, 0, 1)
            da = u1(back(dy, p["h.weight"], 1, 0, 1))
            g = half(da)
            grad["l1.weight"] = slope(u, g, p["l1.weight"], 1, 0, 1)
            db = u2(back(g, p["l1.weight"], 1, 0, 1))
            g = half(db)
            grad["l2.weight"] = slope(c, g, p["l2.weight"], 1, 0, 1)
            g = d2(e30(e31(e32(back(g, p["l2.weight"], 1, 0, 1))))) + db
            stem(e1(d1(e20(e21(g))) + da), False)
            self.outs = ["loss", *("d." + k for k in names), *stat]
            return (loss, *(grad[k] for k in names), *stat.values())

    return Step(), names


def write(path: str = STEP):
    """產生 eye_step.onnx。"""
    import torch

    from .eye import _net

    step, names = _graph()
    w = dict(_net().named_parameters())
    n = SIZE // 2
    x = (torch.zeros(BATCH, 9, SIZE, SIZE), torch.rand(BATCH, n, n), torch.zeros(BATCH, 2, n, n), torch.ones(BATCH, n, n), *(w[k].detach() for k in names))
    with torch.no_grad():
        step(*x)
        torch.onnx.export(step, x, path, input_names=["x", "heat", "off", "on", *names], output_names=step.outs, opset_version=17, dynamo=False)


if __name__ == "__main__":
    write()
