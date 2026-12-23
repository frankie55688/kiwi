"""產生球員模型：用有號距離函數（SDF）捏出人體與衣物 → marching cubes → 簡化 → 骨架權重 → 緊湊的二進位檔。

開發工具，不是執行時的相依套件：pip install numpy scikit-image fast-simplification
  python tools/mannequin.py src/mannequin.js
座標：公尺，y 朝上，面向 +z，人物的左手在 +x。
"""
import base64
import sys

import fast_simplification
import numpy as np
from skimage.measure import marching_cubes

V = lambda *a: np.array(a, float)
J = {  # 關節的靜止位置
    "hips": V(0, .955, 0), "spine": V(0, 1.09, -.005), "chest": V(0, 1.27, -.01), "neck": V(0, 1.485, -.012), "head": V(0, 1.575, .004),
    "shoulder": V(.172, 1.432, -.012), "elbow": V(.372, 1.232, -.02), "wrist": V(.556, 1.048, .005), "hand": V(.618, .986, .012),
    "thigh": V(.094, .915, 0), "knee": V(.112, .5, .012), "ankle": V(.122, .085, -.018), "toe": V(.138, .03, .13),
}
BONES = ["hips", "spine", "chest", "neck", "head", "armL", "foreL", "handL", "armR", "foreR", "handR", "legL", "shinL", "footL", "legR", "shinR", "footR"]


def cap(p, a, b, ra, rb):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1) - (ra + (rb - ra) * t)


def ell(p, c, r):
    q = (p - c) / r
    k0, k1 = np.linalg.norm(q, axis=-1), np.linalg.norm(q / r, axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def smin(k, *ds):
    a = ds[0]
    for b in ds[1:]:
        h = np.maximum(k - np.abs(a - b), 0) / k
        a = np.minimum(a, b) - h * h * k / 4
    return a


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def body(P):
    """P：(..., 3)。回傳 {部位: 距離}；左右對稱，所以用 |x| 計算四肢。"""
    p = P.copy()
    p[..., 0] = np.abs(p[..., 0])
    j = J
    y, x, z = P[..., 1], p[..., 0], P[..., 2]
    torso = smin(.09, ell(p, V(0, 1.335, -.008), V(.168, .165, .112)), ell(p, V(.07, 1.36, .035), V(.1, .09, .075)),
                 ell(p, V(0, 1.12, 0), V(.134, .17, .098)), ell(p, V(0, .955, -.006), V(.158, .125, .112)),
                 cap(p, V(.03, 1.475, -.02), V(.16, 1.437, -.018), .05, .052))
    neck = cap(p, V(0, 1.45, -.012), V(0, 1.59, .008), .056, .05)
    head = smin(.035, ell(p, V(0, 1.685, .008), V(.076, .106, .095)), ell(p, V(0, 1.632, .03), V(.056, .066, .064)),
                ell(p, V(0, 1.672, .104), V(.012, .026, .016)))
    upper = smin(.03, cap(p, j["shoulder"], j["elbow"], .05, .039), ell(p, j["shoulder"] + V(.012, .0, 0), V(.062, .064, .058)),
                 ell(p, j["shoulder"] * .5 + j["elbow"] * .5 + V(0, .0, .016), V(.045, .07, .04)))
    fore = smin(.025, cap(p, j["elbow"], j["wrist"], .037, .025), ell(p, j["elbow"] * .72 + j["wrist"] * .28 + V(.004, 0, .004), V(.043, .052, .042)))
    ax = (j["hand"] - j["wrist"]) / np.linalg.norm(j["hand"] - j["wrist"])
    palm = j["wrist"] + ax * .055
    hand = smin(.02, cap(p, j["wrist"], palm, .024, .034), cap(p, palm, palm + ax * .05 + V(-.012, 0, .02), .031, .024),
                cap(p, palm - ax * .02 + V(0, 0, .022), palm + ax * .03 + V(-.004, 0, .05), .014, .012))
    arm = smin(.03, upper, fore, hand)
    glute = ell(p, V(.078, .93, -.052), V(.088, .098, .082))
    thigh = smin(.05, cap(p, j["thigh"] + V(.004, 0, 0), j["knee"], .084, .053), ell(p, V(.105, .72, .022), V(.072, .17, .074)), glute)
    calf = smin(.03, cap(p, j["knee"], j["ankle"], .05, .034), ell(p, V(.115, .36, -.03), V(.05, .125, .052)), ell(p, j["knee"] + V(0, 0, .014), V(.047, .055, .046)))
    leg = smin(.04, thigh, calf)
    a, t = j["ankle"], j["toe"]
    shoe = smin(.03, cap(p, V(a[0], .052, a[2] - .03), V(t[0] - .004, .038, t[2] - .02), .043, .043), cap(p, V(a[0], .07, a[2]), V(a[0], .1, a[2]), .044, .042),
                ell(p, V(t[0], .032, t[2] - .005), V(.046, .034, .07)))
    sole = np.maximum(smin(.02, cap(p, V(a[0], .02, a[2] - .034), V(t[0] - .002, .02, t[2] - .016), .049, .051), ell(p, V(t[0], .02, t[2]), V(.052, .03, .074))), y - .024)
    skin_ = smin(.03, torso, neck)
    # 衣物：身體往外推一點，再切出下襬與袖口
    fold = .0022 * np.sin(31 * y + 9 * x + 6 * np.sin(17 * z)) + .0016 * np.sin(23 * x - 40 * z + 14 * y)
    loose = .013 + .012 * ss(1.2, .95, y)
    sleeve = cap(p, j["shoulder"], j["elbow"], .068, .066)
    along = (p - j["shoulder"]) @ ((j["elbow"] - j["shoulder"]) / np.linalg.norm(j["elbow"] - j["shoulder"]))
    shirt = smin(.05, torso - loose, np.maximum(smin(.03, sleeve, ell(p, j["shoulder"] + V(.008, .004, 0), V(.073, .074, .069))), along - .185)) + fold
    shirt = np.maximum(shirt, .895 - y)
    collar = np.linalg.norm((p - V(0, 1.505, .012)) / V(1, .62, 1), axis=-1) - .074
    shirt = np.maximum(shirt, -collar)
    flare = .016 + .024 * ss(.9, .56, y)
    shorts = smin(.05, ell(p, V(0, .955, -.006), V(.16, .125, .113)) - .012, thigh - flare) + fold * 1.4
    shorts = np.maximum(np.maximum(shorts, .565 - y), y - 1.02)
    sock = np.maximum(np.maximum(calf - .006, y - .2), .07 - y)
    skull = ell(p, V(0, 1.695, .004), V(.084, .108, .104))
    cap_ = np.maximum(skull, 1.7 - y - .16 * (z - .05))
    brim = np.maximum(ell(p, V(0, 1.712, .115), V(.075, .012, .085)), .05 - z)
    hair = np.maximum(ell(p, V(0, 1.682, -.004), V(.083, .102, .101)) - .002, z - .035 + .5 * np.maximum(1.7 - y, 0))
    hair = np.maximum(hair, 1.6 - y)
    return {"torso": skin_, "head": head, "arm": arm, "leg": leg, "shirt": shirt, "shorts": shorts, "sock": sock, "shoe": shoe, "sole": sole,
            "cap": np.minimum(cap_, brim), "hair": hair}


MATERIAL = {"torso": 0, "head": 0, "arm": 0, "leg": 0, "shirt": 1, "shorts": 2, "sock": 3, "shoe": 4, "sole": 5, "cap": 6, "hair": 7}


def field(P):
    d = body(P)
    return np.min(np.stack(list(d.values())), axis=0)


def weights(v):
    p = v.copy()
    p[:, 0] = np.abs(p[:, 0])
    left = v[:, 0] > 0
    d = body(v)
    torso = np.minimum(d["torso"], np.minimum(d["head"], d["cap"]))
    pelvis = ell(p, V(0, .985, -.006), V(.16, .13, .115))
    W = np.zeros((len(v), len(BONES)))
    y = v[:, 1]
    # 軀幹：沿高度平滑過渡
    marks = [("hips", .0), ("spine", 1.04), ("chest", 1.2), ("neck", 1.485), ("head", 1.575)]
    keep = np.ones(len(v))
    for (name, h), wide in zip(reversed(marks[1:]), (.03, .04, .07, .07)):
        w = ss(h - wide, h + wide, y)
        W[:, BONES.index(name)] = keep * w
        keep = keep * (1 - w)
    W[:, 0] = keep
    # 手臂
    dir_ = (J["elbow"] - J["shoulder"]) / np.linalg.norm(J["elbow"] - J["shoulder"])
    s = (p - J["shoulder"]) @ dir_
    wa = ss(-.05, .055, torso - d["arm"]) * ss(-.055, .05, s) * (p[:, 0] > .09) * (y > .8)
    wa = np.maximum(wa, ss(.1, .16, s) * (d["arm"] < .035) * (p[:, 0] > .24))
    L1 = np.linalg.norm(J["elbow"] - J["shoulder"])
    dir2 = (J["wrist"] - J["elbow"]) / np.linalg.norm(J["wrist"] - J["elbow"])
    we = ss(-.035, .035, (p - J["elbow"]) @ dir2) * (s > L1 * .6)
    wh = ss(-.02, .024, (p - J["wrist"]) @ dir2) * (s > L1)
    # 腿：褲管跟著大腿走
    wl = ss(1.0, .83, y) * ss(-.07, .045, pelvis - d["leg"] + .02) * (wa < .5)
    wl = np.maximum(wl, ss(.86, .76, y) * (wa < .5))
    side = np.where(p[:, 0] < .02, .5 + .5 * p[:, 0] / .02, 1.0)  # 胯下兩腿共用
    wk = ss(.545, .455, y)
    wf = ss(.115, .07, y)
    for sgn, a, l in ((1, ("armL", "foreL", "handL"), ("legL", "shinL", "footL")), (-1, ("armR", "foreR", "handR"), ("legR", "shinR", "footR"))):
        on = left if sgn > 0 else ~left
        k = [BONES.index(b) for b in a]
        W[on] *= (1 - wa[on])[:, None]
        W[on, k[0]] = (wa * (1 - we))[on]
        W[on, k[1]] = (wa * we * (1 - wh))[on]
        W[on, k[2]] = (wa * we * wh)[on]
    core = W.copy()
    for sgn, l in ((1, ("legL", "shinL", "footL")), (-1, ("legR", "shinR", "footR"))):
        share = np.where(left if sgn > 0 else ~left, side, 1 - side)
        k = [BONES.index(b) for b in l]
        W[:, k[0]] += wl * share * (1 - wk)
        W[:, k[1]] += wl * share * wk * (1 - wf)
        W[:, k[2]] += wl * share * wk * wf
    legs = [BONES.index(b) for b in ("legL", "shinL", "footL", "legR", "shinR", "footR")]
    rest = [i for i in range(len(BONES)) if i not in legs]
    W[:, rest] = core[:, rest] * (1 - wl)[:, None]
    top = np.argsort(-W, axis=1)[:, :4]
    w = np.take_along_axis(W, top, 1)
    return top.astype(np.uint8), w / w.sum(1, keepdims=True)


def main(out, step=.0062, target=.72):
    lo, hi = V(-.72, -.012, -.2), V(.72, 1.83, .24)
    n = np.ceil((hi - lo) / step).astype(int)
    ax = [lo[i] + step * np.arange(n[i]) for i in range(3)]
    vol = np.empty(n, np.float32)
    for i in range(0, n[0], 12):
        g = np.stack(np.meshgrid(ax[0][i:i + 12], ax[1], ax[2], indexing="ij"), -1)
        vol[i:i + 12] = field(g)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(step,) * 3)
    v = v + lo
    print("raw", len(v), len(f))
    v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=target, agg=3)
    v = v.astype(float)
    for _ in range(3):  # 拉回真正的表面
        d = field(v)
        g = np.stack([(field(v + e) - field(v - e)) / .002 for e in np.eye(3) * .001], 1)
        v -= np.clip(d, -.004, .004)[:, None] * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    g = np.stack([(field(v + e) - field(v - e)) / .005 for e in np.eye(3) * .0025], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    if (np.sum(fn * g[f[:, 0]], 1) < 0).mean() > .5:
        f = f[:, ::-1]
    d = body(v)
    names = list(d)
    mat = np.array([MATERIAL[names[k]] for k in np.argmin(np.stack([d[k] for k in names]), 0)], np.uint8)
    si, sw = weights(v)
    sw = np.round(sw * 255).astype(int)
    sw[:, 0] += 255 - sw.sum(1)
    order = np.argsort(v[:, 1])  # 依高度排序，索引的差值較小，方便壓縮
    inv = np.empty(len(v), int)
    inv[order] = np.arange(len(v))
    v, g, mat, si, sw, f = v[order], g[order], mat[order], si[order], sw[order], inv[f]
    q = np.round((v - V(-1, -.1, -1)) / 2 * 65535).astype("<u2")
    nq = np.round(g * 127).astype(np.int8)
    assert len(v) < 65536
    blob = q.tobytes() + nq.tobytes() + mat.tobytes() + si.astype(np.uint8).tobytes() + sw.astype(np.uint8).tobytes() + f.astype("<u2").tobytes()
    print("final", len(v), len(f), len(blob) // 1024, "KB", np.bincount(mat))
    joints = {k: [round(float(q), 4) for q in p] for k, p in J.items()}
    with open(out, "w") as fh:
        fh.write("// 由 tools/mannequin.py 產生，請勿手動修改\n")
        fh.write(f"export const JOINTS = {joints!r};\n".replace("'", '"'))
        fh.write(f"export const BONES = {BONES!r};\n".replace("'", '"'))
        fh.write(f"export const VERTS = {len(v)}, FACES = {len(f)};\n")
        fh.write(f'export const DATA = "{base64.b64encode(blob).decode()}";\n')


if __name__ == "__main__":
    main(sys.argv[1])
