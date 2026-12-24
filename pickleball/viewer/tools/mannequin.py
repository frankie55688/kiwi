"""產生球員模型：用有號距離函數（SDF）捏出人體與衣物 → marching cubes → 簡化 → 骨架權重 → 緊湊的二進位檔。

開發工具，不是執行時的相依套件：pip install numpy scikit-image fast-simplification
  python tools/mannequin.py src/mannequin.js
座標：公尺，y 朝上，面向 +z，人物的左手在 +x。
頭、頭髮、帽子、手臂、上衣、短褲、腿、鞋襪各是一件封閉的模型，一件塞在另一件裡面，所以衣服可以寬鬆地垂下來。
手臂、腿、鞋襪左右對稱，只存左邊，載入時再鏡射。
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
unit = lambda v: v / np.linalg.norm(v)
# 手的座標：a 沿著手掌往指尖、b 往拇指、c 掌心面對的方向；原點在手腕
A = unit(J["hand"] - J["wrist"])
Bz = unit(V(0, 0, 1) - A * A[2])
C = np.cross(A, Bz)
GRIP = V(.080, 0, .030)  # 握把中心（手的座標）
HANDLE = unit(V(.60, .80, 0))  # 握把的方向：從掌根斜斜穿過去，由食指那一側出來


# ---------------------------------------------------------------- 基本形狀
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


def smax(k, *ds):
    return -smin(k, *(-d for d in ds))


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def half(P):
    """左右對稱：都算到左邊。"""
    p = P.copy()
    p[..., 0] = np.abs(p[..., 0])
    return p


# ---------------------------------------------------------------- 身體
def torso(p):
    return smin(.09, ell(p, V(0, 1.335, -.008), V(.162, .165, .108)), ell(p, V(.07, 1.36, .032), V(.098, .09, .07)),
                ell(p, V(0, 1.12, 0), V(.142, .18, .100)), ell(p, V(0, .955, -.006), V(.156, .125, .110)),
                cap(p, V(.025, 1.478, -.02), V(.158, 1.434, -.018), .046, .05))


def neck(p):
    n = smin(.03, cap(p, V(0, 1.44, -.020), V(0, 1.61, -.004), .055, .049), cap(p, V(.018, 1.458, .024), V(.046, 1.6, -.006), .015, .013))
    return smin(.05, n, cap(p, V(0, 1.460, -.022), V(.12, 1.438, -.018), .036, .034))


def head(P):
    p = half(P)
    skull = ell(p, V(0, 1.713, -.012), V(.0755, .088, .0955))
    face = ell(p, V(0, 1.660, .021), V(.0625, .079, .0655))
    jaw = smin(.02, ell(p, V(0, 1.602, .056), V(.029, .021, .030)), ell(p, V(.042, 1.628, .008), V(.022, .032, .036)))
    d = smin(.035, skull, face, jaw)
    d = smin(.018, d, cap(p, V(.010, 1.712, .082), V(.046, 1.710, .064), .009, .007))  # 眉骨
    d = smin(.02, d, ell(p, V(.045, 1.662, .055), V(.020, .017, .022)))  # 顴骨
    d = smax(.012, d, -ell(p, V(.0315, 1.692, .101), V(.0175, .0095, .0165)))  # 眼窩
    d = np.minimum(d, ell(p, V(.0315, 1.692, .0725), V(.0125, .0122, .0125)))  # 眼球
    d = smin(.012, d, cap(p, V(0, 1.702, .082), V(0, 1.667, .1045), .0075, .0115), ell(p, V(.0105, 1.6605, .0945), V(.0085, .0075, .0105)))  # 鼻子
    d = smin(.006, d, cap(p, V(0, 1.6335, .0885), V(.017, 1.632, .081), .0062, .0035), cap(p, V(0, 1.6245, .0868), V(.014, 1.6255, .0805), .0068, .004))  # 嘴唇
    q = p - V(.0765, 1.681, -.004)
    q = np.stack([q[..., 0] - .25 * -q[..., 2], q[..., 1], q[..., 2] + .2 * q[..., 1]], -1)
    ear = smax(.006, ell(q, V(0, 0, 0), V(.0105, .031, .0185)), -ell(q, V(.0095, .003, .003), V(.0065, .018, .0095)))
    return smin(.018, smin(.008, d, ear), neck(p))


def head_part(P):
    return smax(.02, head(P), 1.44 - P[..., 1])


def hair_part(P):
    p, y, z = half(P), P[..., 1], P[..., 2]
    x = p[..., 0]
    tuft = .0022 * np.sin(140 * P[..., 0] + 60 * z + 5 * np.sin(45 * y)) + .0016 * np.sin(95 * P[..., 0] - 120 * z + 80 * y)
    d = ell(p, V(0, 1.716, -.014), V(.0845, .0985, .1075)) + tuft * ss(1.68, 1.74, y)
    line = np.interp(z, [-.10, -.07, -.03, -.012, .006, .010, .030, .036, .05, .075, .09], [1.612, 1.615, 1.650, 1.705, 1.705, 1.664, 1.664, 1.722, 1.745, 1.760, 1.762])  # 髮際線
    d = smax(.012, d, line + .10 * np.maximum(x - .045, 0) * (z > .035) - y)
    return smax(.004, d, -(head(P) + .006))  # 裡面挖空，貼著頭皮


def cap_part(P):
    p, y, z = half(P), P[..., 1], P[..., 2]
    x = p[..., 0]
    crown = ell(p, V(0, 1.716, -.012), V(.0925, .1090, .1170))
    crown = smax(.006, crown, 1.739 + .15 * z - y)
    crown = np.minimum(crown, ell(p, V(0, 1.8235, -.010), V(.009, .005, .009)))
    bend = 1.754 - 2.4 * x**2 - .15 * (z - .09)  # 帽舌：兩側往下彎、往前微微下垂
    r = np.hypot(x / .080, (z - .075) / .098)
    brim = smax(.004, np.abs(y - bend) - .0028, (r - 1) * .08, .07 - z)
    return smin(.006, crown, brim)


def finger(p, base, ang, length, r):
    """一根手指：掌指關節 base，三節各自的方向（從手掌方向往掌心彎幾度）。"""
    d, q = [], base
    for k in range(3):
        a = np.radians(ang[k])
        n = q + length[k] * V(np.cos(a), 0, np.sin(a))
        d.append(cap(p, q, n, r - .0009 * k, r - .0009 * (k + 1)))
        q = n
    return smin(.004, *d)


def hand(p):
    """握著握把的手。p：世界座標（左手）。"""
    q = p - J["wrist"]
    h = np.stack([q @ A, q @ Bz, q @ C], -1)
    palm = smin(.022, ell(h, V(.052, 0, .002), V(.052, .0425, .0165)), cap(h, V(.01, .012, .004), V(.082, .028, .002), .0135, .0125), cap(h, V(.01, -.012, .004), V(.074, -.029, .003), .0135, .0115))
    palm = smin(.015, palm, ell(h, V(.036, .026, .013), V(.031, .0165, .0155)), cap(h, V(-.02, 0, 0), V(.02, 0, .002), .0235, .024))
    f = [finger(h, V(.089, .0295, .003), (34, 110, 162), (.043, .026, .021), .0112), finger(h, V(.093, .0100, .002), (47, 130, 180), (.045, .028, .021), .0114),
         finger(h, V(.089, -.0100, .002), (60, 147, 194), (.041, .026, .020), .0109), finger(h, V(.080, -.0285, .003), (70, 160, 207), (.033, .021, .018), .0099)]
    thumb = smin(.006, cap(h, V(.026, .030, .012), V(.055, .046, .026), .0145, .0128), cap(h, V(.055, .046, .026), V(.083, .040, .044), .0122, .0110), cap(h, V(.083, .040, .044), V(.098, .022, .054), .0108, .0098))
    return smin(.010, palm, *f, thumb)


def arm(p):
    s, e, w = J["shoulder"], J["elbow"], J["wrist"]
    upper = smin(.03, cap(p, s, e, .049, .038), ell(p, s + V(.010, .0, 0), V(.060, .062, .056)), ell(p, s * .5 + e * .5 + V(0, .0, .014), V(.044, .07, .040)),
                 ell(p, s * .55 + e * .45 + V(0, -.004, -.014), V(.042, .075, .036)))
    fore = smin(.025, cap(p, e, w, .037, .0265), ell(p, e * .74 + w * .26 + V(.004, .002, .003), V(.042, .054, .041)), ell(p, e + V(-.006, -.004, -.018), V(.022, .022, .02)))
    return smin(.02, smin(.03, upper, fore), hand(p))


def along_arm(p):
    return (p - J["shoulder"]) @ unit(J["elbow"] - J["shoulder"])


def arm_part(P):
    s = along_arm(P)
    return smax(.01, arm(P) + .010 * ss(SLEEVE, SLEEVE - .04, s), .125 - s)


def leg(p):
    glute = ell(p, V(.078, .93, -.052), V(.086, .096, .080))
    thigh = smin(.05, cap(p, J["thigh"] + V(.004, 0, 0), J["knee"], .084, .054), ell(p, V(.105, .72, .022), V(.071, .17, .072)), ell(p, V(.098, .70, -.022), V(.06, .15, .055)), glute)
    calf = smin(.03, cap(p, J["knee"], J["ankle"], .049, .034), ell(p, V(.118, .365, -.030), V(.049, .118, .050)), ell(p, V(.106, .34, -.026), V(.04, .1, .044)),
                ell(p, J["knee"] + V(0, .004, .020), V(.036, .046, .040)))
    return smin(.04, thigh, calf)


HEM, SLEEVE, SHORT = .862, .188, .585  # 衣襬、袖口（離肩膀多遠）、褲口的高度


def leg_part(P):
    y = P[..., 1]
    return smax(.012, leg(half(P)) + .014 * ss(SHORT - .01, SHORT + .03, y), .150 - y, y - SHORT - .06)  # 藏在褲管裡的部分縮小一點，才不會穿出來


SOCK = .205  # 襪子的上緣


def foot_part(P):
    p, y = half(P), P[..., 1]
    a, t = J["ankle"], J["toe"]
    calf = smin(.03, cap(p, J["knee"], J["ankle"], .049, .034), ell(p, V(.118, .365, -.030), V(.049, .118, .050)))
    rib = .0008 * np.sin(np.arctan2(p[..., 2] - a[2], p[..., 0] - a[0]) * 26)
    sock = smax(.006, calf - .0055 - .002 * ss(SOCK - .028, SOCK - .018, y) + rib, y - SOCK, .05 - y)
    toe = V(t[0] - .001, .036, t[2] - .012)
    upper = smin(.03, cap(p, V(a[0], .054, a[2] - .028), toe, .042, .040), cap(p, V(a[0], .062, a[2] - .006), V(a[0] + .003, .078, a[2] + .012), .046, .043),
                 ell(p, V(t[0], .034, t[2] - .004), V(.045, .033, .068)), ell(p, V(a[0] + .006, .060, .045), V(.036, .036, .07)))
    upper = smax(.008, upper, y - (.104 - .13 * np.clip(p[..., 2] - .0, 0, .2) + .012 * bump(p[..., 2], a[2] - .045, .03)))
    tongue = cap(p, V(a[0] + .003, .085, .028), V(a[0] + .002, .118, .012), .017, .013)
    outline = smin(.03, cap(p, V(a[0], .02, a[2] - .034), V(t[0] - .002, .02, t[2] - .016), .047, .050), ell(p, V(t[0], .02, t[2]), V(.051, .05, .074)))
    sole = smax(.006, outline, y - .027, .0005 - y)
    return np.minimum(sock, np.minimum(smin(.004, upper, tongue), sole))


# ---------------------------------------------------------------- 衣服
def folds(P):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    a = np.sin(26 * y + 14 * x + 4 * np.sin(11 * z + 9 * x)) * ss(1.30, 1.02, y)
    b = np.sin(38 * (y - .55 * np.abs(x)) + 7 * np.sin(13 * z)) * bump(y, 1.22, .10) * ss(.06, .15, np.abs(x))
    return .0030 * a + .0026 * b + .0012 * np.sin(47 * x - 33 * z + 19 * y)


def drape(p):
    """垂下來的上衣：從胸口、背部直直垂到下襬的橢圓筒，不貼腰。"""
    y = p[..., 1]
    rx = .185 + .003 * bump(y, 1.33, .10) + .005 * ss(1.05, HEM, y)
    rz = .124 + .005 * bump(y, 1.35, .09) + .010 * ss(1.08, HEM, y)
    q = np.stack([p[..., 0] / rx, (p[..., 2] - .002 + .013 * ss(1.28, 1.02, y)) / rz], -1)
    k0, k1 = np.linalg.norm(q, axis=-1), np.hypot(q[..., 0] / rx, q[..., 1] / rz)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def collar(P):
    return np.linalg.norm((P - V(0, 1.512, .020)) / V(1, .60, 1), axis=-1) - .078


def hips(p):
    """短褲：骨盆、臀部、兩條褲管"""
    return smin(.045, ell(p, V(0, .955, -.006), V(.150, .125, .108)) - .008, cap(p, V(.078, .93, -.004), V(.119, .56, .012), .088, .087), ell(p, V(.080, .925, -.050), V(.086, .10, .076)) - .006)


def shirt_part(P):
    p, y = half(P), P[..., 1]
    s, e = J["shoulder"], J["elbow"]
    top = smin(.06, torso(p) - .010, ell(p, s + V(.004, .002, 0), V(.074, .073, .068)))
    body = smin(.05, smax(.08, drape(p), y - 1.40), smax(.05, top, 1.20 - y), smax(.03, hips(p) - .011, y - 1.04))
    sleeve = smax(.010, cap(p, s, s + (e - s) * .8, .068, .079) + .0022 * np.sin(60 * along_arm(p) + 3 * np.sin(30 * p[..., 2])), along_arm(p) - SLEEVE)
    d = smin(.045, body, sleeve) + folds(P)
    return smax(.008, smax(.010, d, HEM - y), -collar(P))


def shorts_part(P):
    p, y, z = half(P), P[..., 1], P[..., 2]
    x = p[..., 0]
    crease = .0032 * np.sin(34 * y + 22 * x + 5 * np.sin(16 * z)) * ss(1.0, .8, y) + .0022 * np.sin(52 * (x + .6 * y) + 8 * z) * ss(.95, .86, y)
    d = hips(p) + crease
    return smax(.010, d, SHORT - y, y - 1.03)


SKIN, HAIR, CAP, SHIRT, SHORTS, FOOT = range(6)
PARTS = [  # 名稱、顏色種類、形狀、範圍、格子大小、頂點數、是否鏡射
    ("arm", SKIN, arm_part, (.20, .86, -.10), (.74, 1.37, .11), .0032, 1650, True),
    ("leg", SKIN, leg_part, (.02, .13, -.16), (.22, .68, .13), .006, 300, True),
    ("foot", FOOT, foot_part, (.05, -.01, -.13), (.21, .23, .24), .0036, 620, True),
    ("head", SKIN, head_part, (-.17, 1.42, -.13), (.17, 1.82, .13), .0030, 2300, False),
    ("shirt", SHIRT, shirt_part, (-.37, .84, -.18), (.37, 1.56, .18), .0052, 1900, False),
    ("shorts", SHORTS, shorts_part, (-.25, .56, -.18), (.25, 1.05, .16), .0056, 900, False),
    ("hair", HAIR, hair_part, (-.11, 1.58, -.14), (.11, 1.84, .13), .0032, 700, False),
    ("cap", CAP, cap_part, (-.11, 1.68, -.14), (.11, 1.84, .19), .0028, 650, False),  # 放最後：沒戴帽子的人就不畫這一段
]


# ---------------------------------------------------------------- 骨架權重
def weights(v, kind):
    p = half(v)
    left = v[:, 0] > 0
    y, body, arm_, leg_ = v[:, 1], np.minimum(torso(p), neck(p)), arm(p), leg(p)
    pelvis = ell(p, V(0, .985, -.006), V(.16, .13, .115))
    W = np.zeros((len(v), len(BONES)))
    # 軀幹：沿高度平滑過渡
    marks = [("spine", 1.04), ("chest", 1.2), ("neck", 1.492), ("head", 1.585)]
    keep = np.ones(len(v))
    for (name, h), wide in zip(reversed(marks), (.03, .04, .07, .07)):
        w = ss(h - wide, h + wide, y)
        W[:, BONES.index(name)] = keep * w
        keep = keep * (1 - w)
    W[:, 0] = keep
    # 手臂
    s = along_arm(p)
    wa = ss(-.05, .055, body - arm_) * ss(-.055, .05, s) * (p[:, 0] > .09) * (y > .8) * (y < 1.52)
    wa = np.maximum(wa, ss(.1, .16, s) * (arm_ < .05) * (p[:, 0] > .24))
    L1 = np.linalg.norm(J["elbow"] - J["shoulder"])
    we = ss(-.035, .035, (p - J["elbow"]) @ unit(J["wrist"] - J["elbow"])) * (s > L1 * .6)
    wh = ss(-.02, .024, (p - J["wrist"]) @ unit(J["wrist"] - J["elbow"])) * (s > L1)
    # 腿：褲管、衣襬跟著大腿走
    wl = ss(1.0, .83, y) * ss(-.07, .045, pelvis - leg_ + .02) * (wa < .5)
    wl = np.maximum(wl, ss(.86, .76, y) * (wa < .5))
    wl *= np.where(kind == SHIRT, .6, 1.0)  # 衣襬大半跟著骨盆，腿張開時才不會被撐成裙子
    side = np.where(p[:, 0] < .02, .5 + .5 * p[:, 0] / .02, 1.0)  # 胯下兩腿共用
    wk = ss(.545, .455, y)
    wf = ss(.118, .070, y - .1 * np.maximum(v[:, 2], 0))
    for sgn, a in ((1, ("armL", "foreL", "handL")), (-1, ("armR", "foreR", "handR"))):
        on = left if sgn > 0 else ~left
        k = [BONES.index(b) for b in a]
        W[on] *= (1 - wa[on])[:, None]
        W[on, k[0]] = (wa * (1 - we))[on]
        W[on, k[1]] = (wa * we * (1 - wh))[on]
        W[on, k[2]] = (wa * we * wh)[on]
    legs = [BONES.index(b) for b in ("legL", "shinL", "footL", "legR", "shinR", "footR")]
    rest = [i for i in range(len(BONES)) if i not in legs]
    W[:, rest] *= (1 - wl)[:, None]
    for sgn, l in ((1, legs[:3]), (-1, legs[3:])):
        share = np.where(left if sgn > 0 else ~left, side, 1 - side)
        W[:, l[0]] += wl * share * (1 - wk)
        W[:, l[1]] += wl * share * wk * (1 - wf)
        W[:, l[2]] += wl * share * wk * wf
    top = np.argsort(-W, axis=1)[:, :4]
    w = np.take_along_axis(W, top, 1)
    return top.astype(np.uint8), w / w.sum(1, keepdims=True)


# ---------------------------------------------------------------- 做成三角形
def mesh(field, lo, hi, step, count):
    lo, hi = V(*lo), V(*hi)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    ax = [lo[i] + step * np.arange(n[i]) for i in range(3)]
    vol = np.empty(n, np.float32)
    for i in range(0, n[0], 12):
        vol[i:i + 12] = field(np.stack(np.meshgrid(ax[0][i:i + 12], ax[1], ax[2], indexing="ij"), -1))
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(step,) * 3)
    v, f = fast_simplification.simplify((v + lo).astype(np.float32), f.astype(np.int32), target_count=2 * count, agg=3)
    v = v.astype(float)

    def grad(e):
        return np.stack([(field(v + d) - field(v - d)) / (2 * e) for d in np.eye(3) * e], 1)

    for _ in range(3):  # 拉回真正的表面
        g = grad(.0008)
        v = v - np.clip(field(v), -.003, .003)[:, None] * g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6) ** 2
    g = grad(.0016)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if (np.sum(np.cross(b - a, c - a) * g[f[:, 0]], 1) < 0).mean() > .5:
        f = f[:, ::-1]
    order = np.lexsort((v[:, 0], np.round(v[:, 1] / .02)))  # 鄰近的排在一起，方便壓縮
    inv = np.empty(len(v), int)
    inv[order] = np.arange(len(v))
    return v[order], g[order], inv[f]


def main(out):
    vs, gs, fs, parts, n, m = [], [], [], [], 0, 0
    for name, kind, field, lo, hi, step, count, both in PARTS:
        v, g, f = mesh(field, lo, hi, step, count)
        print(f"{name:7s} {len(v):5d} 點 {len(f):5d} 面")
        parts.append([kind, n, len(v), m, len(f), int(both)])
        vs.append(v), gs.append(g), fs.append(f + n)
        n, m = n + len(v), m + len(f)
    v, g, f = np.concatenate(vs), np.concatenate(gs), np.concatenate(fs)
    si, sw = weights(v, np.concatenate([np.full(len(q), p[0]) for q, p in zip(vs, parts)]))
    sw = np.round(sw * 255).astype(int)
    sw[:, 0] += 255 - sw.sum(1)
    assert len(v) < 65536
    q = np.round((v - V(-1, -.1, -1)) / 2 * 65535).astype("<u2")
    blob = q.tobytes() + np.round(g * 127).astype(np.int8).tobytes() + si.astype(np.uint8).tobytes() + sw.astype(np.uint8).tobytes() + f.astype("<u2").tobytes()
    print("合計", len(v), "點", len(f), "面", len(blob) // 1024, "KB")
    rnd = lambda p: [round(float(x), 4) for x in p]
    grip = {"at": rnd(np.stack([A, Bz, C], 1) @ GRIP), "axis": rnd(np.stack([A, Bz, C], 1) @ HANDLE), "palm": rnd(C)}
    with open(out, "w") as fh:
        fh.write("// 由 tools/mannequin.py 產生，請勿手動修改\n")
        fh.write(f"export const JOINTS = { {k: rnd(p) for k, p in J.items()}!r};\n".replace("'", '"'))
        fh.write(f"export const BONES = {BONES!r};\n".replace("'", '"'))
        fh.write(f"export const GRIP = {grip!r}; // 左手：握把中心（從手腕算起）、握把方向、掌心方向\n".replace("'", '"'))
        fh.write(f"export const LINES = { {'hem': HEM, 'sleeve': SLEEVE, 'short': SHORT, 'sock': SOCK}!r};\n".replace("'", '"'))
        fh.write(f"export const PARTS = {parts!r}; // 種類、第一個頂點、頂點數、第一個面、面數、是否鏡射\n")
        fh.write(f"export const VERTS = {len(v)}, FACES = {len(f)};\n")
        fh.write(f'export const DATA = "{base64.b64encode(blob).decode()}";\n')


if __name__ == "__main__":
    main(sys.argv[1])
