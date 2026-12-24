"""擊球聲核對：對得上的要認得出來，對不上的要老實說聽不出來。"""
import copy
import shutil
import subprocess
import wave

import numpy as np
import pytest

from pickleball_analyzer import sound

RATE = 48000


def recording(times, seconds, seed=0, noise=0.01, tick=0.0, music=0.0):
    """在 times 秒各有一聲「啪」的錄音：衰減很快的 1.1 kHz 敲擊聲，加上噪音、隨機的雜響與音樂。"""
    rng, t = np.random.default_rng(seed), np.arange(int(seconds * RATE)) / RATE
    x = noise * rng.normal(size=len(t))
    if music:  # 每半秒換一個音、有鼓點
        x += music * np.sin(2 * np.pi * np.cumsum(rng.choice([220, 330, 440, 660], int(seconds * 2) + 1).repeat(RATE // 2)[:len(t)]) / RATE)
        times = np.concatenate([times, []])
        for b in np.arange(0.1, seconds, 0.25):
            x += music * 3 * rng.uniform(0.6, 1.2) * _pop(t - b, rng)
    for s in times:
        x += rng.uniform(0.15, 0.5) * _pop(t - s, rng)
    for s in rng.uniform(0, seconds, int(tick * seconds)):  # 鞋子、觀眾
        x += rng.uniform(0.02, 0.1) * _pop(t - s, rng)
    return np.clip(x, -1, 1)


def _pop(t, rng):
    f = rng.uniform(900, 1400)
    return np.where(t >= 0, np.exp(-np.clip(t, 0, 1) / 0.004) * np.sin(2 * np.pi * f * np.clip(t, 0, 1)), 0)


def game(n=24, seed=1, rallies=2):
    """兩個回合、n 拍；近端與遠端輪流打。"""
    rng, t, out = np.random.default_rng(seed), 1.0, []
    for _ in range(rallies):
        shots = []
        for i in range(n // rallies):
            t += rng.uniform(0.5, 1.4)
            shots.append({"t": t, "contact": [float(rng.uniform(4, 16)), 40.0 if i % 2 else 4.0, 2.5]})
        out.append({"shots": shots, "start_t": shots[0]["t"], "end_t": t + 0.6})
        t += 4.0
    return out, t


def strength(x):
    o = sound.Onsets(RATE)
    for part in np.array_split(x, 37):  # 一段一段來，結果要和一次給完一樣
        o.add(part)
    return o.strength()


def times(rallies):
    return np.array([s["t"] for r in rallies for s in r["shots"]])


def test_real_hits_are_heard_and_the_lag_is_found():
    rallies, end = game()
    s = strength(recording(times(rallies) + 0.14, end, tick=1.5))
    assert abs(len(s) - 1000 * end) <= 1
    got = sound.check(s, rallies)
    assert got["of"] == 24 and got["heard"] >= 23 and got["chance"] < 0.2 and abs(got["lag_ms"] - 140) <= 6 and got["spread_ms"] < 6
    assert all(abs(q["sound_ms"]) <= 12 for r in rallies for q in r["shots"] if q["sound_ms"] is not None)


def test_a_microphone_far_from_the_paddles():
    """攝影機在底線後方 60 呎收音：遠端的聲音晚 35 毫秒才到。"""
    eye, (rallies, end) = [10.0, 104.0, 20.0], game(seed=5)
    far = np.array([np.linalg.norm(np.subtract(s["contact"], eye)) / 1125 for r in rallies for s in r["shots"]])
    s = strength(recording(times(rallies) + far, end, seed=2))
    got = sound.check(s, rallies, eye)
    assert got["heard"] >= 23 and got["spread_ms"] < 5


def test_shots_that_never_happened_are_not_heard():
    rallies, end = game(seed=3)
    s, fake = strength(recording(times(rallies), end)), copy.deepcopy(rallies)
    for k in (3, 7, 10):  # 夾在兩拍中間的假擊球
        fake[0]["shots"][k]["t"] += 0.21
    got = sound.check(s, fake)
    assert got["of"] == 24 and got["heard"] == 21
    assert [fake[0]["shots"][k]["sound_ms"] for k in (3, 7, 10)] == [None] * 3


@pytest.mark.parametrize("x", ["wrong", "music", "silence", "none"])
def test_says_so_when_the_sound_proves_nothing(x):
    rallies, end = game(seed=4)
    rng = np.random.default_rng(9)
    s = {"wrong": lambda: strength(recording(np.sort(rng.uniform(1, end, 24)), end)), "music": lambda: strength(recording([], end, music=0.2)),
         "silence": lambda: strength(np.zeros(int(end * RATE))), "none": lambda: None}[x]()
    result = {"meta": {"cameras": [{"center_ft": [10.0, 80.0, 20.0]}]}, "rallies": rallies}
    assert sound.verify(result, s) is None and result["meta"]["sound"] is None
    assert all(q["sound_ms"] is None for r in rallies for q in r["shots"]) and "sound" not in rallies[0]


def test_a_short_rally_borrows_the_lag_of_the_others():
    """三拍的回合太短，單獨看不能確定；知道錄音晚多少之後就分得出真假。"""
    good = bad = 0
    for seed in range(12):
        rallies, end = game(n=3, seed=20 + seed, rallies=1)
        x = strength(recording(times(rallies) + 0.14, end + 1, seed=seed, tick=0.5))
        result = {"meta": {"cameras": [{"center_ft": [10.0, 80.0, 20.0]}]}, "rallies": rallies}
        assert sound.verify(result, x) is None and "echo" in rallies[0] and "sound" not in rallies[0]
        fake = copy.deepcopy(rallies[0])
        for s, d in zip(fake["shots"], (0.17, -0.21, 0.23)):  # 時刻都不對
            s["t"] += d
        if sound.borrow(rallies[0], np.array([131.0, 140.0, 147.0]), 1.0):
            good += 1
            w = rallies[0]["sound"]
            assert abs(w["lag_ms"] - 140) <= 25 and w["t0"] == pytest.approx(rallies[0]["start_t"] - 0.3, abs=0.02)
            assert len(w["v"]) == pytest.approx(100 * (rallies[0]["end_t"] - rallies[0]["start_t"]) + 60, abs=2)
            for s in rallies[0]["shots"]:
                i = round(100 * (s["t"] - w["t0"]))
                assert s["sound_ms"] is None or max(int(c, 36) for c in w["v"][i - 4:i + 5]) >= 12
        bad += sound.borrow(fake, 140.0, 1.0)
        assert "echo" not in rallies[0] and "echo" not in fake
    assert good == 12 and bad == 0


def test_reads_the_sound_of_a_video(tmp_path):
    if not shutil.which("ffmpeg"):
        assert sound.listen("whatever.mp4") is None
        return
    rallies, end = game(n=12, rallies=1)
    with wave.open(str(tmp_path / "a.wav"), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes((recording(times(rallies), end) * 32767).astype("<i2").tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=black:s=160x90:r=30:d={end}", "-i", str(tmp_path / "a.wav"), "-c:v", "mpeg4", "-c:a", "aac",
                    "-shortest", str(tmp_path / "a.mp4")], check=True)
    for q in rallies[0]["shots"]:  # 從第 0.8 秒開始分析
        q["t"] -= 0.8
    rallies[0].update(start_t=rallies[0]["start_t"] - 0.8, end_t=rallies[0]["end_t"] - 0.8)
    result = {"meta": {"cameras": [{"center_ft": [10.0, 80.0, 20.0]}]}, "rallies": rallies}
    got = sound.verify(result, sound.listen(str(tmp_path / "a.mp4"), 0.8))
    assert got["heard"] == got["of"] == 12 and abs(got["lag_ms"]) < 60
    w = rallies[0]["sound"]
    at = [round(100 * (q["t"] - w["t0"])) for q in rallies[0]["shots"]]
    assert all(max(int(c, 36) for c in w["v"][i - 3:i + 4]) >= 12 for i in at)  # 時間軸上，每一拍的位置都有聲音
    assert sound.listen(str(tmp_path / "a.wav")[:-4] + "_missing.mp4") is None
