"""認球的網路用一場自己的畫面再練：挑教材、出題、練的算式對不對、會不會變好。畫面都是畫出來的。"""
import cv2
import numpy as np
import pytest
from test_look import rally

from pickleball_analyzer import eye, learn, solve, study

ort = pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("kw", [{}, {"cuts": (2.6, 5.0), "turn": True}])
def test_lessons_are_the_balls_the_path_agrees_with(kw):
    """拿來當教材的都是真的球（分數 0.6），不是一直在旁邊、分數更高的鞋子（0.7）；場邊的鏡頭也有。"""
    raw, gt = rally(1401, 20.0, **kw)
    w = study.Seen(raw, solve.shots(raw), [])
    w.proof = solve.evidence(raw, w.cut)
    clicks = np.array([20.0 + h["t"] for h in gt["hits"]])
    study._solve(w, *study._together([w], clicks), clicks)
    at = learn.lessons(raw, w.scene.fps, w.plays)
    true = {int(r[0]): r[1:3] for r in raw.ball if r[3] < 0.65}
    assert len(at) > 60 and all(abs(s - 0.6) < 1e-3 and np.hypot(*(true[i] - (x, y))) < 1e-3 for i, (x, y, s) in at.items())
    assert {int(raw.take[i]) for i in at} == ({0, 1, 2} if kw else {0})


def test_the_hard_ones_come_first():
    at = {i: (100.0, 100.0, 0.2 if 200 <= i < 212 or i == 500 else 0.9) for i in range(0, 900)}
    got = learn.choose(at, np.random.default_rng(0), 3)
    assert len(got) == 3 and [len(g) for g in got] == [learn.EACH] * 3 and all(g == sorted(set(g)) and g[-1] // learn.SPAN == g[0] // learn.SPAN for g in got)
    assert [sum(at[i][2] < learn.WEAK for i in g) for g in got] == [learn.HARD, 1, 0]
    assert learn.choose({}, np.random.default_rng(0), 3) == []


def picture(x, y, seed, bright=(60, 235, 215)):
    r = np.random.default_rng(seed)
    im = cv2.GaussianBlur(r.integers(20, 120, (540, 960, 3), np.uint8), (0, 0), 3)
    cv2.circle(im, (int(round(x * 8)), int(round(y * 8))), 5 * 8, bright, -1, cv2.LINE_AA, 3)
    return im


@pytest.fixture(scope="module")
def pack():
    r, out = np.random.default_rng(1), []
    for n in range(6):
        c = learn.Card(n)
        for k in range(3):
            i, (x, y), (u, v) = 10 * k + 1, r.uniform((60, 60), (900, 480)), r.uniform(-25, 25, 2)
            c.at[i] = (float(x), float(y), 0.2 if k else 0.9)
            c.im.update({i + d: cv2.imencode(".png", picture(x + d * u, y + d * v, n))[1].tobytes() for d in (-1, 0, 1)})
        out.append(c)
    return out


def test_the_answer_is_where_the_ball_is(pack):
    """縮放、翻面、倒著放之後，標準答案還是指著中間那一張的球；同樣的種子出同樣的題。"""
    d = learn.Drill(pack)
    x, heat, off, on = d.batch(0, 3)
    assert x.shape == (learn.BATCH, 9, learn.SIZE, learn.SIZE) and x.dtype == np.float32 and all(np.array_equal(a, b) for a, b in zip(d.batch(0, 3), (x, heat, off, on)))
    seen = 0
    for k in range(4):
        x, heat, off, on = d.batch(1, k)
        for q, h, o, w in zip(x, heat, off, on):
            j, i = np.unravel_index(h.argmax(), h.shape)
            if h[j, i] < 1 or not (6 < i < 121 and 6 < j < 121):
                continue
            u, v = ((c + o[z, j, i] + 0.5) * 2 - 0.5 for z, c in ((0, i), (1, j)))
            g = cv2.GaussianBlur(q[4] - 0.5 * q[3], (0, 0), 2)  # 中間那一張：球比背景亮很多
            y0, x0 = np.unravel_index(g.argmax(), g.shape)
            assert np.hypot(x0 - u, y0 - v) < 2.5 and w.sum() == 9
            seen += 1
    assert seen > 20


def start(seed=0) -> dict:
    """亂數的權重。大小照計算圖的輸入。"""
    s, r, w = ort.InferenceSession(learn.STEP, providers=["CPUExecutionProvider"]), np.random.default_rng(seed), {}
    for q in s.get_inputs()[4:]:
        n = q.shape
        w[q.name] = (r.normal(0, np.sqrt(2 / np.prod(n[1:])), n) if len(n) == 4 else np.full(n, float(q.name.endswith("1.weight")))).astype(np.float32)
        if q.name.endswith("1.weight"):
            w[q.name[:-6] + "running_mean"], w[q.name[:-6] + "running_var"] = np.zeros(n, np.float32), np.ones(n, np.float32)
    w["h.weight"] *= 0.1  # 一開始不要太肯定：機率貼著 0 或 1 的地方，兩邊的算法本來就不同
    w["h.bias"][0] = -4
    return w


def test_one_step_agrees_with_automatic_differentiation(pack):
    """和 PyTorch 自動微分（雙精度）比。單精度的捨入會讓貼著 0 的格子一下算、一下不算，所以容許差一點。"""
    torch = pytest.importorskip("torch")
    w, net = start(), eye._net().double()
    net.load_state_dict({k: torch.from_numpy(v).double() for k, v in w.items()}, strict=False)
    net.train()
    x, heat, off, on = learn.Drill(pack).batch(0, 0)
    y, h, o, m = net(torch.from_numpy(x).double()), *(torch.from_numpy(q).double() for q in (heat, off, on))
    p, hit = torch.sigmoid(y[:, 0]).clamp(1e-5, 1 - 1e-5), (h == 1).double()
    a = -(hit * (1 - p) ** 2 * torch.log(p)).sum() / hit.sum() - ((1 - hit) * (1 - h) ** 4 * p**2 * torch.log(1 - p)).sum() / hit.sum()
    (a + 0.5 * (torch.abs(y[:, 1:] - o) * m[:, None]).sum() / m.sum()).backward()
    s = ort.InferenceSession(learn.STEP, providers=["CPUExecutionProvider"])
    got = dict(zip([q.name for q in s.get_outputs()], s.run(None, {"x": x, "heat": heat, "off": off, "on": on, **{q.name: w[q.name] for q in s.get_inputs()[4:]}})))
    assert got["loss"][:2].sum() == pytest.approx(a.item(), rel=1e-3)
    far = {k: np.abs(got["d." + k] - q.grad.numpy()).max() / np.abs(q.grad.numpy()).max() for k, q in net.named_parameters()}
    assert max(far.values()) < 0.03 and np.median(list(far.values())) < 1e-3, far


def test_practice_learns_to_see_the_ball(pack):
    loss, w = [], start()
    new = learn.practice(w, learn.Drill(pack), 30, 0, lambda k, q: loss.append(q[:2].sum()))
    assert len(loss) == 30 and np.mean(loss[-5:]) < 0.5 * np.mean(loss[:3])
    assert set(new) == set(w) and all(new[k].shape == w[k].shape and new[k].dtype == np.float32 and np.isfinite(new[k]).all() for k in w)


def test_the_new_one_has_to_do_better(pack):
    def finds(share, extra):
        def eye(three):
            n = finds.n = finds.n + 1
            x = next((x, y) for c in pack for i, (x, y, _) in c.at.items() if np.array_equal(c.three(i)[1], three[1]))
            q = [(*x, 0.8)] if n % 10 < share else [(5.0, 5.0, 0.1)]
            return [np.array(q + [(1.0, 1.0, 0.6)] * (n % 10 < extra))]
        finds.n = -1
        return learn.exam(eye, pack)

    old, new = finds(6, 5), finds(8, 1)
    assert old[0] == pytest.approx(0.6, abs=0.08) and new[1] == pytest.approx(0.1, abs=0.04)
    assert learn.better(new, old) and not learn.better(old, new) and not learn.better(old, old)
