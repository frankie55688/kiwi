"""長影片裡，每個回合在哪裡：聽擊球聲找，不必看完整支影片。

球拍的「啪」起得突然、十幾毫秒就沒了，講話、歡呼、音樂都不會這樣。這種聲音隔半秒到兩秒一聲、連成一串，就是一個來回。
發球前拍球、撿球傳球的聲音也很像，所以另外看關鍵幀的小圖：轉播在兩個回合之間幾乎都會切鏡頭；一直重複出現的鏡位才是在拍球場。

這裡只決定「哪一段值得分析」，不影響分析結果。聽不出來就回傳空的，不硬猜。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading

import numpy as np

RATE = 16000  # 每秒取樣數
CUT = 700  # 只聽這個頻率以上 (Hz)
SHOT = (32, 18)  # 小圖的寬、高
START, SWITCH = 3.0, 1.5  # 另起一個回合、來回中切鏡頭的代價（對數機率）
RHYTHM, FAST, SLOW = 0.95, 0.7, 0.45  # 兩拍之間通常隔幾秒；比它快、比它慢的寬容程度（對數）
LONGEST = 4.2  # 隔這麼久就不會是同一個來回
LEAD, TAIL = 3.5, 3.5  # 建議的範圍往前、往後多留幾秒：頭尾各可能有一兩拍沒聽到
SAME = 0.88  # 兩張小圖的相關係數高於這個，就是同一個鏡位
TURNED = 0.8  # 平移之後的相關係數高於這個，只是鏡頭在轉，不是切鏡頭
LONG = 45  # 影片比這個長（秒），就值得先找回合再分析


def energy(path: str, tell=None) -> np.ndarray | None:
    """影片裡的聲音 → 每一毫秒的能量。沒有聲音，或這台電腦沒有 ffmpeg：None。tell(秒)：聽到哪裡了。"""
    tool = shutil.which("ffmpeg")
    if tool is None:
        return None
    cmd = [tool, "-v", "error", "-nostdin", "-i", path, "-vn", "-ac", "1", "-af", f"aresample=async=1:first_pts=0,highpass=f={CUT}", "-ar", str(RATE), "-f", "f32le", "-"]
    out, step, rest = [], RATE // 1000, b""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        while data := p.stdout.read(4 * RATE * 10):
            data = rest + data
            n = len(data) // (4 * step) * 4 * step
            rest = data[n:]
            out.append((np.frombuffer(data[:n], np.float32).reshape(-1, step) ** 2).mean(1))
            if tell:
                tell(sum(map(len, out)) / 1000)
    e = np.concatenate(out) if out else np.zeros(0, np.float32)
    return e if len(e) >= 1000 else None


def shots(path: str, tell=None) -> tuple[np.ndarray, np.ndarray] | None:
    """關鍵幀的（秒數, 灰階小圖）。關鍵幀不必解其他畫面，很快；壓縮時遇到切鏡頭也會剛好放一張。tell(秒)：看到哪裡了。"""
    tool = shutil.which("ffmpeg")
    if tool is None:
        return None
    w, h = SHOT
    cmd = [tool, "-v", "info", "-nostdin", "-nostats", "-skip_frame", "nokey", "-i", path, "-an", "-vf", f"scale={w}:{h}:flags=area,format=gray,showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    at: list[float] = []

    def times(stream):
        for line in stream:
            if m := re.search(rb"pts_time:\s*([-\d.]+)", line):
                at.append(float(m[1]))
                if tell:
                    tell(at[-1])

    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        side = threading.Thread(target=times, args=(p.stderr,))
        side.start()
        raw = p.stdout.read()
        side.join()
    x = np.frombuffer(raw[: len(raw) // (w * h) * w * h], np.uint8).reshape(-1, h, w)
    n = min(len(at), len(x))
    return (np.array(at[:n]), x[:n]) if n else None


def _clicks(e: np.ndarray, floor: float) -> np.ndarray:
    e = e + floor
    total = np.concatenate([[0.0], np.cumsum(e, dtype=float)])
    mean = lambda i, a, b: (total[np.minimum(i + b, len(e))] - total[np.maximum(i + a, 0)]) / (b - a)
    s = mean(np.arange(len(e)), -1, 2)
    i = np.arange(60, len(e) - 40)
    i = i[(s[i] >= s[i - 1]) & (s[i] > s[i + 1])]
    i = i[(s[i] > 4 * mean(i, -16, -5)) & (s[i] > 4 * mean(i, 12, 19))]  # 先挑掉不可能的，剩下的才細看
    if len(i) == 0:
        return np.zeros((0, 3))
    i = i[s[i] >= s[np.clip(i[:, None] + np.arange(-25, 26), 0, len(s) - 1)].max(1)]
    q = np.log10(s[i]) - (np.log10(mean(i, -16, -5)) + np.log10(mean(i, -60, -19)) + 2 * np.log10(mean(i, 12, 19))) / 4
    out = np.stack([i, q, 10 * np.log10(s[i])], 1)[q > 1.15]
    keep: list[int] = []
    for k in np.argsort(-out[:, 1], kind="stable"):  # 回音：0.15 秒內只留最像的一聲
        if not keep or np.abs(out[keep, 0] - out[k, 0]).min() > 150:
            keep.append(int(k))
    return out[sorted(keep)]


def clicks(e: np.ndarray) -> np.ndarray:
    """每毫秒的能量 → 每一聲 [毫秒, 分數, 響度 dB]。分數：比前面突然多少、多快消失（以 10 為底的對數），球拍大約 1.8。"""
    ear = Ear()
    ear.add(e, done=True)
    return ear.clicks()


def _slid(a: np.ndarray, b: np.ndarray, dx: int = 12, dy: int = 5) -> np.ndarray:
    """兩批小圖 (n, 高, 寬)：平移之後最像的程度，只比重疊的地方。"""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    (n, h, w), best = a.shape, np.full(len(a), -1.0)
    for y in range(-dy, dy + 1):
        for x in range(-dx, dx + 1):
            p = a[:, max(0, y):h + min(0, y), max(0, x):w + min(0, x)].reshape(n, -1)
            q = b[:, max(0, -y):h + min(0, -y), max(0, -x):w + min(0, -x)].reshape(n, -1)
            p, q = p - p.mean(1, keepdims=True), q - q.mean(1, keepdims=True)
            best = np.maximum(best, (p * q).sum(1) / (np.sqrt((p * p).sum(1) * (q * q).sum(1)) + 1e-3))
    return best


def look(t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """關鍵幀的小圖 → 哪兩張之間切了鏡頭 [[最早, 最晚的秒數]…]，以及每一張的鏡位佔整支影片的比例。"""
    t, y = np.asarray(t, float), np.asarray(x, np.float32).reshape(len(x), -1)
    y = y - y.mean(1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-3
    gap = np.diff(t)
    k = np.where((y[1:] * y[:-1]).sum(1) < SAME)[0]
    if np.ndim(x) == 3 and len(k):
        k = k[_slid(np.asarray(x)[k], np.asarray(x)[k + 1]) < TURNED]
    early = gap[k] < 0.9 * np.percentile(gap, 90)  # 比平常早來的關鍵幀，就是因為切了鏡頭才放的
    span = np.gradient(t)  # 每一張代表多長的時間
    share = np.array([span[y @ v > SAME].sum() for v in y]) / max(span.sum(), 1e-6)
    return np.stack([np.where(early, t[k + 1] - 0.05, t[k]), t[k + 1]], 1), share


def _beat(t: np.ndarray) -> bool:
    """是不是配樂的鼓點：拍子太準了，人打球不會這樣。"""
    if len(t) < 8:
        return False
    gap = np.diff(t)
    beat = np.median(gap)
    return bool((np.abs(gap / beat - np.maximum(1, np.round(gap / beat))) < 0.04).mean() > 0.8)


def _search(c: np.ndarray, end: float, frames: tuple[np.ndarray, np.ndarray] | None) -> list[dict]:
    """每一聲（和關鍵幀的小圖）→ 回合。"""
    if len(c) < 4:
        return []
    t, q, db = c[:, 0] / 1000, c[:, 1], c[:, 2]
    sure = np.sort(db[q > 1.5])
    loud = sure[-max(1, len(sure) // 5)] if len(sure) else db.max()
    gain = 1.3 * np.clip((q - 1.15) / 0.5, 0, 1) - np.clip((loud - 22 - db) / 6, 0, 1.5)  # 小聲很多的，多半是旁邊的球場
    cut = np.zeros((0, 2))
    if frames is not None and len(frames[0]) > 3:
        cut, share = look(*frames)
        if len(cut) * 60 > end and share[share > 0.08].size > len(share) / 2:  # 有在切鏡頭的轉播：沒重複出現的鏡位（特寫、重播、觀眾）多半不是在打球
            gain = gain - 0.5 * (share[np.maximum(np.searchsorted(frames[0], t, "right") - 1, 0)] < 0.04)

    def crossed(a: float, b: float) -> float:  # a 到 b 秒之間切過鏡頭的機會
        if len(cut) == 0:
            return 0.0
        return float(min(1.0, (np.clip(np.minimum(cut[:, 1], b) - np.maximum(cut[:, 0], a), 0, None) / np.maximum(cut[:, 1] - cut[:, 0], 1e-3)).max()))

    n = len(t)
    best, back = np.zeros(n), np.full(n, -1)  # best[i]：以第 i 聲作為目前最後一拍的最好分數
    done, where = np.zeros(n + 1), np.full(n + 1, -1)  # done[i]：只看前 i 聲、已經收尾的最好分數；where[i]：最後一個回合結束在哪一聲
    for i in range(n):
        best[i] = done[i] - START
        j = i - 1
        while j >= 0 and t[i] - t[j] <= LONGEST:
            g = t[i] - t[j]
            if g >= 0.28:
                z = np.log(g / RHYTHM) / (FAST if g < RHYTHM else SLOW)
                v = best[j] - 0.5 * z * z - (SWITCH * crossed(t[j], t[i]) if best[j] - 0.5 * z * z > best[i] else 0)
                if v > best[i]:
                    best[i], back[i] = v, j
            j -= 1
        best[i] += gain[i]
        done[i + 1], where[i + 1] = done[i], where[i]
        if best[i] > done[i]:
            done[i + 1], where[i + 1] = best[i], i
    out, i = [], int(where[n])
    while i >= 0:
        hits = [i]
        while back[hits[-1]] >= 0:
            hits.append(int(back[hits[-1]]))
        a, b = hits[-1], hits[0]
        if len(hits) >= 3 and not _beat(t[hits[::-1]]):
            out.append({"first": float(t[a]), "last": float(t[b]), "hits": len(hits)})
        i = int(where[a])
    out.reverse()
    for k, r in enumerate(out):  # 前後多留一點，但不要碰到隔壁的回合
        a, b = r["first"] - LEAD, r["last"] + TAIL
        if len(cut):  # 前幾拍可能沒聽到：從這個鏡頭的開頭算起
            before = cut[cut[:, 1] <= r["first"] - 1.7, 1]
            a = min(a, max(before.max() if len(before) else 0.0, a - 4))
        a = max(a, (out[k - 1]["last"] + r["first"]) / 2 if k else 0.0)
        b = min(b, (out[k + 1]["first"] + r["last"]) / 2 if k + 1 < len(out) else end)
        r["start"], r["end"] = a, b
    return [{k: round(v, 2) for k, v in r.items()} for r in out]


class Ear:
    """一邊聽、一邊找：聲音和關鍵幀一段一段加進來，隨時可以問目前找到哪些回合。"""

    EDGE = 300  # 每一段的頭尾要看前後多少毫秒才判斷得準

    def __init__(self):
        self.n, self.tail, self.heard = 0, np.zeros(0, np.float32), []
        self.t, self.x = [], []

    def add(self, e: np.ndarray, done: bool = False):
        """接下來的每毫秒能量。done：後面沒有了。"""
        e = np.concatenate([self.tail, np.asarray(e, np.float32)])
        a, first = self.n - len(self.tail), self.n == 0
        self.n = a + len(e)
        self.tail = e[-2 * self.EDGE:]
        if len(e) >= 200 and (e > 0).any():
            c = _clicks(e, 0.02 * float(np.median(e[e > 0])) + 1e-12)
            c = c[(c[:, 0] >= (0 if first else self.EDGE)) & (c[:, 0] < (len(e) if done else len(e) - self.EDGE))]
            c[:, 0] += a
            self.heard.append(c)

    def see(self, t, x):
        """關鍵幀：秒數、灰階小圖（n × 高 × 寬）。"""
        self.t.append(np.asarray(t, float))
        self.x.append(np.asarray(x, np.uint8).reshape(-1, SHOT[1], SHOT[0]))

    def clicks(self) -> np.ndarray:
        return np.concatenate(self.heard) if self.heard else np.zeros((0, 3))

    def rallies(self, done: bool = True) -> list[dict]:
        """目前找到的回合 [{start, end（建議的範圍）, first, last（第一拍、最後一拍）, hits（約幾拍）}]，單位是秒。還沒聽完的話，不列最後可能還沒打完的那一個。"""
        end = self.n / 1000
        out = _search(self.clicks(), end, (np.concatenate(self.t), np.concatenate(self.x)) if self.t else None)
        return out if done else [r for r in out if r["last"] < end - LONGEST - 1]


def find(e: np.ndarray, frames: tuple[np.ndarray, np.ndarray] | None = None, block: int = 240_000) -> list[dict]:
    """每毫秒的能量（和關鍵幀的小圖）→ 回合，見 Ear.rallies()。"""
    ear = Ear()
    for a in range(0, len(e), block):  # 一段一段算，記憶體才夠
        ear.add(e[a: a + block], done=a + block >= len(e))
    if frames is not None:
        ear.see(*frames)
    return ear.rallies()


def scan(path: str, length: float, progress=None) -> list[dict] | None:
    """影片檔 → 回合，見 Ear.rallies()。聽不到聲音（影片沒有聲音，或這台電腦沒有 ffmpeg）：None。length：影片有幾秒，只用來算進度。"""
    at, lock = {"e": 0.0, "f": 0.0}, threading.Lock()

    def tell(k):
        def f(t):
            with lock:
                at[k] = min(1.0, t / max(length, 1.0))
                if progress:
                    progress((at["e"] + at["f"]) / 2)
        return f

    got: dict = {}
    see = threading.Thread(target=lambda: got.update(f=shots(path, tell("f"))))  # 聲音和畫面同時讀
    see.start()
    e = energy(path, tell("e"))
    see.join()
    return None if e is None else find(e, got.get("f"))
