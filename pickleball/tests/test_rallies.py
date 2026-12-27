"""長影片找回合：聽擊球聲、看切鏡頭。"""
import shutil
import subprocess
import wave

import cv2
import numpy as np
import pytest
from noise import RATE, Hall, energy

from pickleball_analyzer import rallies

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="沒有 ffmpeg")


def score(found, true):
    """4 拍以上的回合：找到幾成、整段都包住的幾成；多找出來的個數。"""
    real, hit, whole = [r for r in true if len(r) >= 4], 0, 0
    for r in real:
        k = [f for f in found if f["last"] > r[0] and f["first"] < r[-1]]
        hit += bool(k)
        whole += any(f["start"] <= r[0] and f["end"] >= r[-1] + 0.5 for f in k)
    extra = sum(not any(f["last"] > r[0] - 0.1 and f["first"] < r[-1] + 0.1 for r in true) for f in found)
    return hit / len(real), whole / len(real), extra


@pytest.mark.parametrize("kind, least, cover, spare", [("quiet", 0.95, 0.9, 2), ("broadcast", 0.9, 0.85, 3), ("park", 0.97, 0.95, 3)])
def test_finds_the_rallies_of_a_match(kind, least, cover, spare):
    got = []
    for seed in (1, 2):
        hall = Hall(480, seed)
        true = hall.match(dead=(9, 20), other=0.5 if kind == "park" else 0.3)
        if kind == "broadcast":  # 講評一直講，每一分結束有歡呼
            hall.talk(0, hall.seconds, -20)
            for r in true:
                hall.cheer(r[-1] + 0.6, 3.5, -12)
        if kind == "park":  # 旁邊還有三個球場
            hall.talk(0, hall.seconds, -26)
            for start in (3.0, 5.0, 8.0):
                hall.match(start=start, dead=(6, 15), db=-24)
        got.append(score(rallies.find(energy(hall.x)), true))
    hit, whole, extra = np.mean([g[0] for g in got]), np.mean([g[1] for g in got]), sum(g[2] for g in got)
    assert hit >= least and whole >= cover and extra <= spare, (hit, whole, extra)


def test_hears_nothing_in_talk_or_music():
    talk, music = Hall(240, 3), Hall(240, 4)
    talk.talk(0, 240, -8)
    for t in np.arange(10, 230, 25):
        talk.cheer(t, 4, -6)
    music.music(0, 240, 118.0)
    assert rallies.find(energy(talk.x)) == [] and rallies.find(energy(music.x)) == []
    assert rallies.find(np.zeros(60_000, np.float32)) == [] and rallies.find(np.ones(100, np.float32)) == []


def test_can_listen_piece_by_piece():
    hall = Hall(200, 7)
    true = hall.match(dead=(8, 14))
    e, ear, counts = energy(hall.x), rallies.Ear(), []
    whole = rallies.find(e)
    for a in range(0, len(e), 17_000):
        ear.add(e[a: a + 17_000], done=a + 17_000 >= len(e))
        counts.append(len(ear.rallies(done=False)))
    assert counts == sorted(counts) and counts[2] < len(true)  # 越聽越多，還沒打完的不會先列出來
    assert [(r["first"], r["last"]) for r in ear.rallies()] == [(r["first"], r["last"]) for r in whole]


def views(rng, plan, every=2.0, w=32, h=18):
    """plan = [(起, 迄, 鏡位)]：每個鏡位一張固定的圖，再加一點變化。"""
    scene, t, x = {}, [], []
    for a, b, k in plan:
        base = scene.setdefault(k, np.kron(rng.uniform(30, 220, (h // 3, w // 4)), np.ones((3, 4))))
        for s in np.arange(a, b, every):
            t.append(s)
            x.append(np.clip(base + rng.normal(0, 6, (h, w)), 0, 255))
    return np.array(t), np.array(x, np.uint8)


def test_camera_cuts_split_rallies_and_mute_close_ups():
    rng, hall = np.random.default_rng(5), Hall(90, 5)
    first = hall.rally(6, 9)
    second = hall.rally(first[-1] + 9.0, 8)
    for t in np.arange(first[-1] + 1.6, second[0] - 1.0, 1.7):  # 兩個回合之間在傳球，光聽聲音會連在一起
        hall.pop(t, -4)
    for t in np.arange(second[-1] + 8, 88, 1.1):  # 特寫的時候也有差不多的聲音
        hall.pop(t + rng.normal(0, 0.15), -6 + rng.normal(0, 2))
    e, mid = energy(hall.x), first[-1] + 2.0
    plan = [(0, mid, "main"), (mid, mid + 3, "a"), (mid + 3, second[-1] + 3, "main")] + [(t, t + 4, f"close{t:.0f}") for t in np.arange(second[-1] + 3, 90, 4.0)]
    plain, seen = rallies.find(e), rallies.find(e, views(rng, plan))
    assert any(r["first"] < first[-1] and r["last"] > second[0] for r in plain)  # 只聽聲音：併成一個
    assert not any(r["first"] < first[-1] and r["last"] > second[0] for r in seen)
    for r in (first, second):
        assert any(f["start"] <= r[0] and f["end"] >= r[-1] for f in seen)


@needs_ffmpeg
def test_reads_sound_and_key_frames_from_a_file(tmp_path):
    hall = Hall(60, 9)
    true = hall.match(dead=(8, 12))
    with wave.open(str(tmp_path / "a.wav"), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes((np.clip(hall.x * 0.3, -1, 1) * 32767).astype("<i2").tobytes())
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=30", "-f", "lavfi", "-i", "smptebars=s=320x180:r=25:d=30", "-i", str(tmp_path / "a.wav"),
                    "-filter_complex", "[0][1]concat=n=2[v]", "-map", "[v]", "-map", "2:a", "-c:v", "mpeg4", "-g", "50", "-c:a", "aac", "-shortest", str(video)], check=True)
    e, frames = rallies.energy(str(video)), rallies.shots(str(video))
    assert abs(len(e) - 60_000) < 200
    assert score(rallies.find(e, frames), true)[0] == 1.0
    cut, share = rallies.look(*frames)
    assert len(cut) == 1 and cut[0, 0] - 0.1 <= 30 <= cut[0, 1] + 0.1 and share.min() > 0.4
    silent = tmp_path / "s.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=2", "-c:v", "mpeg4", str(silent)], check=True)
    assert rallies.energy(str(silent)) is None and len(rallies.shots(str(silent))[0]) >= 1


def test_a_turning_camera_is_not_a_cut():
    """關鍵幀放得很密的影片：鏡頭跟著球轉，前後兩張差很多，可是平移之後就一樣。換到另一台攝影機才是切鏡頭。"""
    r = np.random.default_rng(2)
    wide = [cv2.GaussianBlur(cv2.resize(r.integers(0, 255, (6, 24), np.uint8), (160, 18), interpolation=cv2.INTER_CUBIC), (0, 0), 1.0) for _ in range(2)]
    x = np.stack([w[:, a:a + 32] for w in wide for a in range(0, 50, 5)])
    t = 1.5 * np.arange(len(x))
    plain = x.reshape(len(x), -1).astype(float)
    assert np.mean([np.corrcoef(p, q)[0, 1] < rallies.SAME for p, q in zip(plain, plain[1:])]) > 0.8  # 直接比的話，每一張都像切了鏡頭
    cut, _ = rallies.look(t, x)
    assert len(cut) == 1 and cut[0, 0] <= t[10] <= cut[0, 1]
