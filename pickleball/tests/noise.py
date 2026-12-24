"""合成一段很長的球場聲音：知道每一拍在什麼時候，用來檢查「找回合」。

擊球聲的樣子（多突然、多快消失、有幾成被蓋掉）照兩段真實影片量到的分布。
"""
import numpy as np

RATE = 16000


def highpass(x, cut=700.0):
    f = np.fft.rfft(x)
    k = np.fft.rfftfreq(len(x), 1 / RATE)
    return np.fft.irfft(f * (k / cut) ** 2 / np.sqrt(1 + (k / cut) ** 4), len(x)).astype(np.float32)


def energy(x):
    y = highpass(x)
    return (y[: len(y) // 16 * 16].reshape(-1, 16) ** 2).mean(1)


def band(rng, n, lo, hi):
    f = np.fft.rfft(rng.standard_normal(n))
    k = np.fft.rfftfreq(n, 1 / RATE)
    f[(k < lo) | (k > hi)] = 0
    x = np.fft.irfft(f, n)
    return x / (x.std() + 1e-9)


class Hall:
    """一座球場的聲音。t 都是秒，db 是相對於近處擊球的響度。"""

    def __init__(self, seconds, seed=0, room=-34.0, noise=-52.0):
        self.rng, self.n, self.room = np.random.default_rng(seed), int(seconds * RATE), room
        self.x = band(self.rng, self.n, 100, 6000) * 10 ** (noise / 20)
        self.seconds = seconds

    def put(self, t, y):
        a = int(t * RATE)
        y = y[: max(0, self.n - a)]
        self.x[a: a + len(y)] += y

    def pop(self, t, db=0.0, decay=None):  # 球拍：1 毫秒內到頂，每 3~7 毫秒掉到 1/e，後面拖一點回音
        rng, n = self.rng, int(0.25 * RATE)
        s, d = np.arange(n) / RATE, decay or rng.uniform(0.003, 0.007)
        y = sum(a * np.sin(2 * np.pi * f * s + rng.uniform(0, 6.3)) for f, a in ((rng.uniform(1000, 1600), 1.0), (rng.uniform(2000, 3200), 0.5), (rng.uniform(3500, 5000), 0.25))) * np.exp(-s / d) * np.minimum(1, s / 0.0006)
        y += 10 ** ((self.room + rng.uniform(-5, 5)) / 20) * rng.standard_normal(n) * np.exp(-s / 0.08)
        self.put(t, y * 10 ** (db / 20))

    def thud(self, t, db=-14.0):  # 球落地、鞋子：起得慢一點、悶一點
        rng, n = self.rng, int(0.12 * RATE)
        s = np.arange(n) / RATE
        self.put(t, band(rng, n, 300, 1800) * np.exp(-s / rng.uniform(0.012, 0.025)) * np.minimum(1, s / 0.004) * 10 ** (db / 20))

    def talk(self, a, b, db=-16.0):  # 講評、聊天：一個一個音節
        rng, t = self.rng, a
        while t < b:
            n = int(rng.uniform(0.08, 0.26) * RATE)
            s = np.arange(n) / RATE
            f = rng.uniform(110, 240)
            y = sum(np.sin(2 * np.pi * f * k * s + rng.uniform(0, 6)) / k ** 0.6 for k in range(1, 18)) + rng.uniform(0, 1.2) * band(rng, n, 2500, 6000)
            self.put(t, y / 3 * np.sin(np.pi * np.arange(n) / n) ** 0.7 * 10 ** ((db + rng.uniform(-8, 3)) / 20))
            t += n / RATE + (rng.uniform(0.02, 0.1) if rng.random() < 0.85 else rng.uniform(0.3, 1.2))

    def cheer(self, t, seconds=3.0, db=-12.0):
        n = int(seconds * RATE)
        s = np.arange(n) / n
        self.put(t, band(self.rng, n, 400, 5000) * np.minimum(1, s / 0.12) * (1 - s) ** 0.8 * 10 ** (db / 20))

    def music(self, a, b, bpm=124.0, db=-8.0):  # 配樂：很準的拍子
        for i, t in enumerate(np.arange(a, b, 30 / bpm)):
            self.pop(t, db - (6 if i % 2 else 0), 0.004)

    def rally(self, t, shots, far=-7.0, db=0.0):  # 一個來回，回傳每一拍的時間
        rng, times = self.rng, []
        for k in range(shots):
            times.append(t)
            if rng.random() > 0.12:  # 有些根本聽不到
                self.pop(t, db + (far if k % 2 else 0) + rng.normal(0, 3.5))
            gap = rng.uniform(1.0, 1.45) if k < 3 else rng.choice([rng.uniform(0.9, 1.4), rng.uniform(0.6, 0.9), rng.uniform(0.35, 0.6)], p=[0.55, 0.25, 0.2])
            if gap > 0.8 and rng.random() < 0.7:
                self.thud(t + gap - rng.uniform(0.15, 0.4), db - rng.uniform(10, 20))
            t += gap
        return times

    def match(self, start=5.0, dead=(9.0, 22.0), other=0.35, **k):
        """一場比賽：回合之間撿球、傳球、拍球。回傳每個回合每一拍的時間。"""
        rng, t, out = self.rng, start, []
        while t < self.seconds - 12:
            shots = int(np.clip(rng.geometric(0.12) + 2, 3, 40))
            r = self.rally(t, shots, **k)
            if r[-1] > self.seconds - 4:
                break
            out.append(r)
            t = r[-1] + rng.uniform(*dead)
            s = r[-1] + rng.uniform(2.5, 4)
            while s < t - 1.5:  # 回合之間零星的聲音
                if rng.random() < other:
                    self.pop(s, rng.uniform(-16, -3)) if rng.random() < 0.5 else self.thud(s, rng.uniform(-18, -6))
                s += rng.uniform(0.7, 2.2)
        return out
