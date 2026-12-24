"""用擊球聲核對每一拍。

3D 球路只看畫面；「啪」的一聲只在錄音裡。兩種證據互相獨立，所以時刻對得起來，就表示這一拍真的發生過。
真實影片沒有標準答案，這是唯一能在每一支影片上自動做的檢查。

作法：找出錄音裡每一毫秒「突然變大聲」的程度，再和分析出來的擊球時刻比對。錄音和畫面差多少（通常幾十毫秒）
由所有擊球一起決定；同時拿隨便挑的時刻來比，才知道「對得上」有沒有意義。背景音樂、旁邊球場的聲音會讓兩者差不多，
這時就老實說聽不出來。
"""
from __future__ import annotations

import shutil
import subprocess

import numpy as np

RATE = 16000  # 分析時的取樣率
EDGES = (450, 900, 1800, 3600, 7600)  # 頻帶 (Hz)：球拍的聲音集中在 1 kHz 上下，加上一點清脆的高頻
LAG = 600  # 錄音最多比畫面早或晚多少（毫秒）
NEAR = 25  # 差幾毫秒以內算對得上
FEET_PER_MS = 1.125  # 聲音每毫秒走多遠
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


class Onsets:
    """一段一段收錄音，算出每一毫秒突然變大聲的程度。"""

    def __init__(self, rate: float):
        self.rate, self.block, self.pad = rate, int(4 * rate), int(0.2 * rate)
        self.rest, self.count, self.energy = np.zeros(self.pad, np.float32), 0, []
        n = self.block + 2 * self.pad
        self.size = round(n * RATE / rate)
        f = np.fft.rfftfreq(n, 1 / rate)
        f = f[f <= RATE / 2]
        self.keep = len(f)
        with np.errstate(divide="ignore"):
            self.mask = [np.float32(self.size / n / np.sqrt((1 + (a / f) ** 8) * (1 + (f / b) ** 8))) for a, b in zip(EDGES[:-1], EDGES[1:])]

    def add(self, x: np.ndarray):
        """x：單聲道、−1 到 1 的一段錄音，接在前一段後面。"""
        self.count += len(x)
        self.rest = np.concatenate([self.rest, np.asarray(x, np.float32)])
        while len(self.rest) >= self.block + 2 * self.pad:
            self._cut()

    def _cut(self):
        spec = np.fft.rfft(self.rest[:self.block + 2 * self.pad])[:self.keep]
        edge = round(0.2 * RATE)
        self.energy.append(np.stack([(np.fft.irfft(spec * m, self.size)[edge:-edge].reshape(-1, RATE // 1000) ** 2).mean(1) for m in self.mask], 1).astype(np.float32))
        self.rest = self.rest[self.block:]

    def strength(self) -> np.ndarray | None:
        """每一毫秒一個數：各頻帶比前 60 毫秒大幾倍（以 10 為底的對數，平均）。球拍的聲音大約是 2。"""
        if self.count < self.rate:
            return None
        self.rest = np.concatenate([self.rest, np.zeros(self.block + 2 * self.pad, np.float32)])
        self._cut()
        e = np.concatenate(self.energy)[:int(1000 * self.count / self.rate)]
        floor = 0.02 * np.median(e, axis=0) + 1e-12
        e = (e + np.vstack([e[:1], e[:-1]]) + np.vstack([e[1:], e[-1:]])) / 3
        past = np.lib.stride_tricks.sliding_window_view(np.vstack([np.repeat(e[:1], 60, 0), e]), 61, axis=0)[::5]
        base = np.concatenate([np.median(past[i:i + 4000], axis=-1) for i in range(0, len(past), 4000)]).repeat(5, axis=0)[:len(e)]
        return np.maximum(0.0, np.log10((e + floor) / (base + 3 * floor))).mean(1).astype(np.float32)


def listen(path: str, start: float = 0.0, end: float | None = None) -> np.ndarray | None:
    """影片裡的聲音 → 每一毫秒突然變大聲的程度。沒有聲音，或這台電腦沒有 ffmpeg：None。"""
    tool = shutil.which("ffmpeg")
    if tool is None:
        return None
    cmd = [tool, "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", path, *(["-t", f"{end - start:.3f}"] if end else []),
           "-vn", "-ac", "1", "-af", "aresample=async=1:first_pts=0", "-ar", str(RATE), "-f", "f32le", "-"]
    out = Onsets(RATE)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as p:
        while data := p.stdout.read(16 * RATE):
            out.add(np.frombuffer(data[:len(data) // 4 * 4], np.float32))
    return out.strength()


def verify(result: dict, strength: np.ndarray | None) -> dict | None:
    """核對整份分析結果。寫入 meta.sound（check() 的結果；聽不出來是 None）、每一拍的 sound_ms，
    以及每個回合的 sound：{t0, v}，從 t0 秒開始每 10 毫秒一個字（0–z），畫時間軸用，時間已經和畫面對齊。"""
    got = result["meta"]["sound"] = check(strength, result["rallies"], result["meta"]["cameras"][0]["center_ft"])
    for r in result["rallies"]:
        r.pop("sound", None)
        if got:
            a, b = int(100 * r["start_t"]) - 30, int(100 * r["end_t"]) + 30
            i = 10 * np.arange(a, b)[:, None] + np.arange(10) + got["lag_ms"]
            v = np.where((i >= 0) & (i < len(strength)), strength[np.clip(i, 0, len(strength) - 1)], 0).max(1)
            r["sound"] = {"t0": a / 100, "v": "".join(DIGITS[k] for k in np.clip(12 * v, 0, 35).astype(int))}
    return got


def peaks(s: np.ndarray, half: int) -> np.ndarray:
    """前後 half 毫秒內的最大值。"""
    p = np.pad(s, half)
    return np.lib.stride_tricks.sliding_window_view(p, 2 * half + 1).max(-1)


def check(strength: np.ndarray | None, rallies: list[dict], eye=None, seed: int = 0) -> dict | None:
    """錄音和分析結果對不對得上。會在每一拍寫入 sound_ms：聲音比分析晚幾毫秒（None = 聽不到）。

    回傳 {heard, of, chance, spread_ms, lag_ms}：of 拍裡聽得到幾拍、隨便挑時刻會碰巧對上的比例、時刻差的標準差、
    錄音整體比畫面晚多少。聲音派不上用場（沒有聲音、音樂太大聲、旁邊球場太吵）時回傳 None。
    eye：攝影機的位置 (ft)。用攝影機收音時，遠處的聲音會晚一點到。"""
    shots = [s for r in rallies for s in r["shots"]]
    for s in shots:
        s["sound_ms"] = None
    if strength is None or len(shots) < 4:
        return None
    rng, wide = np.random.default_rng(seed), LAG + 200
    s = np.pad(strength, wide)
    near = peaks(s, 12)
    lags = np.arange(-LAG, LAG + 1)
    at = lambda t: np.clip(np.round(1000 * np.asarray(t)).astype(int), 0, len(strength) - 1) + wide
    which = np.concatenate([np.full(len(r["shots"]), k) for k, r in enumerate(rallies)]).astype(int)
    t = np.array([q["t"] for q in shots])
    span = np.array([[r["shots"][0]["t"] - 0.3, r["shots"][-1]["t"] + 0.3] if r["shots"] else [0, 0] for r in rallies])

    def align(times):
        g = near[at(times)[:, None] + lags].mean(0)
        return float(g.max()), int(lags[int(np.argmax(g))])

    # 1. 錄音和畫面差多少。隨便挑同樣多個時刻，也能湊出的吻合程度 → 沒有明顯比它好，就是聽不出來
    far = np.zeros(len(t)) if eye is None else np.linalg.norm(np.array([q["contact"] for q in shots]) - np.asarray(eye), axis=1) / FEET_PER_MS / 1000
    (best, lag), late = max(((align(t + d), d) for d in (far * 0, far)), key=lambda q: q[0][0] - 0.02 * bool(q[1].any()))
    luck = max(align(rng.uniform(*span[which].T))[0] for _ in range(40))
    if best < 1.15 * luck:
        return None
    # 2. 剪接過的影片，每個回合的時間差可能不一樣（最多差幾十毫秒）
    when, half = t + late + lag / 1000, 45
    for k in range(len(rallies)):
        m = which == k
        if m.sum() >= 5:
            g = peaks(s, 5)[at(when[m])[:, None] + np.arange(-half, half + 1)].mean(0) - 0.004 * np.abs(np.arange(-half, half + 1))
            when[m] += (int(np.argmax(g)) - half) / 1000
    # 3. 多大聲才算：讓真的擊球和隨便挑的時刻分得最開
    u = rng.uniform(0, 1, (max(1, 3000 // len(rallies)), len(rallies))) * (span[:, 1] - span[:, 0]) + span[:, 0]
    shift = np.array([np.median((when - t)[which == k]) if (which == k).any() else 0.0 for k in range(len(rallies))])
    away = np.abs(u[..., None] - t).min(-1) > 0.08
    peak = peaks(s, NEAR)
    hit, miss = peak[at(when)], peak[at((u + shift)[away])]
    loud = max((0.8, 1.0, 1.2, 1.5, 1.8), key=lambda q: (hit >= q).mean() - (miss >= q).mean())
    ok = hit >= loud
    chance = float((miss >= loud).mean())
    if ok.mean() < 0.5 or ok.mean() - chance < 0.35:
        return None
    win = s[at(when)[:, None] + np.arange(-NEAR, NEAR + 1)]
    gap = win.argmax(1) - NEAR
    for q, good, ms in zip(shots, ok, gap):
        q["sound_ms"] = int(ms) if good else None
    return {"heard": int(ok.sum()), "of": len(shots), "chance": round(chance, 3), "spread_ms": round(float(gap[ok].std()), 1), "lag_ms": int(np.median(1000 * (when - t)))}
