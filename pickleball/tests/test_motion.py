"""整段動作一起解的骨架：和真實動作比，要比逐幀的準，骨頭長度固定、站著的腳不滑、擊球時球拍碰得到球。"""
import numpy as np
import pytest

from pickleball_analyzer import motion, pose
from pickleball_analyzer.camera import Camera
from pickleball_analyzer.court import Court
from pickleball_analyzer.synthetic import SynthCamera

HZ, J, SIZE = 25.0, pose._J, motion.SIZE_FT


def bend(a, b, l1, l2, pole):
    """兩節骨頭從 a 到 b，中間那個關節往 pole 的方向彎。"""
    d = b - a
    n = np.linalg.norm(d)
    d = d / n
    n = min(n, (l1 + l2) * 0.999)
    x = (l1**2 - l2**2 + n**2) / (2 * n)
    side = pole - (pole @ d) * d
    return a + d * x + side / np.linalg.norm(side) * np.sqrt(max(l1**2 - x**2, 0)), a + d * n


def dance(T, at, facing, seed):
    """一位球員的真實動作 (T, 21, 3)：小碎步左右移動、蹲低、揮拍。兩隻腳輪流踩定，骨頭長度都固定。"""
    rng = np.random.default_rng(seed)
    t, X = np.arange(T) / HZ, np.zeros((T, 21, 3))
    fw, lt, up = np.array([0, facing, 0.0]), np.array([-facing, 0, 0.0]), np.array([0, 0, 1.0])
    step, path = 0.4, at + np.cumsum(np.r_[0, rng.uniform(-0.8, 0.8, int(T / HZ / 0.4) + 3)])  # 每一步之後身體的左右位置
    side = lambda q: np.interp(q, np.arange(len(path)) * step, path)
    phase, depth = rng.uniform(0, 6, 4), rng.uniform(0.35, 0.8)
    for i, q in enumerate(t):
        k, u = int(q / step), q / step % 1
        w = u * u * (3 - 2 * u)
        hip = np.array([side(q), 0, 0]) + up * (SIZE["thigh"] + SIZE["shin"] + 0.33 - 0.25 - depth * (0.5 + 0.4 * np.sin(2.1 * q + phase[0]))) - fw * 0.35
        yaw = 0.35 * np.sin(1.7 * q + phase[1])
        l = np.cos(yaw) * lt + np.sin(yaw) * fw
        f = np.cross(l, up) * 1.0
        f = f if f @ fw > 0 else -f
        lean = 0.45 + 0.1 * np.sin(1.3 * q + phase[2])
        spine = np.cos(lean) * up + np.sin(lean) * f
        X[i, J["l_hip"]], X[i, J["r_hip"]] = hip + l * SIZE["hip"] / 2, hip - l * SIZE["hip"] / 2
        chest = hip + spine * np.sqrt(SIZE["side"] ** 2 - ((SIZE["sho"] - SIZE["hip"]) / 2) ** 2)
        for s, m in (("l", 1), ("r", -1)):
            X[i, J[f"{s}_shoulder"]] = chest + l * m * SIZE["sho"] / 2
            moves = k % 2 == (m < 0)  # 這一步輪到這隻腳
            x = (1 - w) * path[max(k - 1, 0)] + w * path[k + 1] if moves else path[k]
            ank = np.array([x, 0, 0.33]) + lt * m * 0.75 + up * (0.35 * np.sin(np.pi * u) * moves)
            knee, ank = bend(X[i, J[f"{s}_hip"]], ank, SIZE["thigh"], SIZE["shin"], fw + 0.3 * lt * m)
            X[i, J[f"{s}_knee"]], X[i, J[f"{s}_ankle"]] = knee, ank
            X[i, J[f"{s}_heel"]] = ank - fw * 0.12 - up * 0.27
            X[i, J[f"{s}_toe"]] = X[i, J[f"{s}_heel"]] + fw * SIZE["foot"]
            swing = 0.7 * np.sin(3.0 * q + phase[3]) if s == "r" else 0.2
            wrist = X[i, J[f"{s}_shoulder"]] + f * 1.1 - up * (0.7 - 0.4 * abs(swing)) + l * (swing * 0.9 - 0.1 * m)
            elbow, wrist = bend(X[i, J[f"{s}_shoulder"]], wrist, SIZE["upper"], SIZE["fore"], l * m - up)
            X[i, J[f"{s}_elbow"]], X[i, J[f"{s}_wrist"]] = elbow, wrist
            X[i, J[f"{s}_hand"]] = wrist + (wrist - elbow) / SIZE["fore"] * SIZE["hand"]
            X[i, J[f"{s}_ear"]] = chest + up * 0.75 + f * 0.1 + l * m * SIZE["ear"] / 2
        X[i, J["nose"]] = chest + up * 0.72 + f * 0.43
    return X


@pytest.fixture(scope="module")
def solved():
    """從球場後面高處拍的四位球員，給一點都不完美的逐幀骨架。"""
    view = SynthCamera()
    cam = Camera(Court(view.corners()), (view.width, view.height))
    rng, fps, truth, first, shots = np.random.default_rng(7), 60.0, {}, {}, []
    for p, (x, y, face) in {1: (5, 40, -1), 2: (15, 30.5, -1), 3: (6, 13, 1), 4: (14, 3, 1)}.items():
        X = dance(100, x, face, p)
        X[..., 1] += y
        truth[p] = X
        t = np.arange(4, 96 / HZ * fps, 2.0) / fps  # 每兩幀看一次
        t = t[(t < 1.5) | (t > 1.62)]  # 中間被擋住一下
        g = np.minimum((t * HZ).astype(int), len(X) - 2)
        Y = X[g] + (X[g + 1] - X[g]) * (t * HZ - g)[:, None, None]
        slow = lambda n: np.stack([np.interp(t, np.arange(0, 5, 0.25), rng.normal(0, 1, 20)) for _ in range(21 * n)], -1).reshape(len(t), 21, n)  # 會持續一陣子的誤差
        uv = cam.project(Y.reshape(-1, 3)).reshape(len(t), 21, 2)
        tall = np.ptp(uv[..., 1], axis=1).mean()
        uv = uv + tall * (0.012 * slow(2) + 0.008 * rng.normal(0, 1, uv.shape))
        C = Y[:, [J["l_hip"], J["r_hip"]]].mean(1)
        V = Y - C[:, None]
        look = C - cam.center
        look /= np.linalg.norm(look, axis=1, keepdims=True)
        away = look * [1, 1, 0]
        away /= np.linalg.norm(away, axis=1, keepdims=True)
        h, z = (V * away[:, None]).sum(-1), V[..., 2]
        V = V + ((np.cos(0.25) - 1) * h + np.sin(0.25) * z)[..., None] * away[:, None]  # 往前倒 14 度
        V[..., 2] = np.cos(0.25) * z - np.sin(0.25) * h
        V = V - 0.2 * (V * look[:, None]).sum(-1, keepdims=True) * look[:, None] + 0.08 * slow(3) + 0.04 * rng.normal(0, 1, V.shape)  # 深度看得比較扁
        C = C + 0.25 * look * slow(1)[:, 0]
        grid = np.arange(len(X)) / HZ
        J0 = np.stack([np.interp(grid, t, (C[:, None] + V)[:, j, k]) for j in range(21) for k in range(3)], -1).reshape(-1, 21, 3)
        J0[(grid < t[0]) | (grid > t[-1])] = np.nan
        first[p] = pose.Body(HZ, J0, 1.0, None, (t, np.zeros(len(t), int), uv, np.full((len(t), 21), 0.95), C, V))
        q = float(rng.uniform(1.8, 3.0))  # 打一拍：球在球拍的中心
        w, m = (X[int(q * HZ), J[f"r_{k}"]] for k in ("wrist", "hand"))
        shots.append({"player": p, "t": int(q * HZ) / HZ, "contact": (w + (m - w) / np.linalg.norm(m - w) * motion.REACH).tolist()})
    return truth, first, motion.refine(first, [cam], dict.fromkeys(first, "r"), shots), shots


def errors(truth, got):
    """每個關節差多少英尺（中位數、90%）"""
    e = np.concatenate([np.linalg.norm(got[p].joints - truth[p], axis=2)[np.isfinite(got[p].joints[:, 0, 0])].ravel() for p in truth])
    return np.median(e), np.percentile(e, 90)


def test_closer_to_the_real_motion(solved):
    truth, first, new, _ = solved
    a, b = errors(truth, first), errors(truth, new)
    print("誤差（英尺）中位數／90%：逐幀", np.round(a, 2), "整段", np.round(b, 2))
    assert b[0] < 0.5 * a[0] and b[1] < 0.6 * a[1]


def test_bones_keep_their_length_and_feet_stay_put(solved):
    truth, first, new, _ = solved
    for p, X in truth.items():
        ok = np.isfinite(new[p].joints[:, 0, 0])
        spread = lambda b: np.mean([np.std(q := np.linalg.norm(b.joints[ok, J[f"{s}_{m}"]] - b.joints[ok, J[f"{s}_{n}"]], axis=1)) / np.mean(q) for s in "lr" for m, n in (("hip", "knee"), ("knee", "ankle"), ("elbow", "wrist"))])
        assert spread(new[p]) < 0.03 < spread(first[p])
        for s in "lr":
            foot = [J[f"{s}_heel"], J[f"{s}_toe"]]
            still = (np.linalg.norm(np.diff(X[:, foot].mean(1), axis=0), axis=1) * HZ < 0.05) & ok[1:] & ok[:-1]
            v = lambda b: np.median(np.linalg.norm(np.diff(b.joints[:, foot].mean(1), axis=0), axis=1)[still]) * HZ
            assert v(new[p]) < 0.45 < v(first[p])  # 站著的腳（英尺／秒）
        assert new[p].joints[ok][:, motion._SOLES, 2].min() > -0.08  # 沒有踩進地板


def test_knees_bend_as_much_as_they_really_do(solved):
    """骨頭長度估得太長，站直的人就會變成半蹲。"""
    def flex(X):
        a, b = (X[:, [J[f"{s}_{n}"] for s in "lr"]] - X[:, [J[f"{s}_knee"] for s in "lr"]] for n in ("hip", "ankle"))
        return 180 - np.degrees(np.arccos((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)))

    truth, _, new, _ = solved
    more = {p: float(np.nanmedian(flex(new[p].joints) - flex(X))) for p, X in truth.items()}
    print("膝蓋多彎幾度：", {p: round(v, 1) for p, v in more.items()})
    assert abs(np.mean(list(more.values()))) < 6 and max(map(abs, more.values())) < 12


def test_nothing_else_changes(solved):
    _, first, new, shots = solved
    for p, b in first.items():
        assert np.array_equal(np.isfinite(new[p].joints), np.isfinite(b.joints)) and new[p].scale == b.scale and new[p].hz == b.hz
    for s in shots:  # 球拍碰得到球
        assert abs(np.linalg.norm(new[s["player"]].at(s["t"], J["r_wrist"]) - s["contact"]) - motion.REACH) < 0.35
    old = pose.Body(HZ, first[1].joints, 1.0)  # 舊資料沒有逐幀的觀測：原封不動
    assert motion.refine({1: old}, [], {}, [])[1] is old
