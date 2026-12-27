"""影片讀取：幀率、重複幀、黑邊、只看其中一段。"""
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from pickleball_analyzer import video
from pickleball_analyzer.fetch import FetchError, _public, explain, fetch, is_link, link_start, parse_time


def write(path, frames, fps, codec="mp4v"):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
    if not out.isOpened():
        pytest.skip(f"這台電腦沒有 {codec} 編碼器")
    for f in frames:
        out.write(f)
    out.release()
    return str(path)


def moving(n, size=(240, 320), step=5):
    """有東西一直在動的畫面。"""
    bg = np.random.default_rng(0).integers(60, 160, (*size, 3), np.uint8)
    out = []
    for i in range(n):
        f = bg.copy()
        cv2.circle(f, (20 + (i * step) % 280, 60 + (i * 3) % 120), 14, (255, 255, 255), -1)
        out.append(f)
    return out


def test_frame_rate_from_time_stamps(tmp_path):
    info = video.probe(write(tmp_path / "a.mp4", moving(150), 25.0))
    assert info.fps == pytest.approx(25.0, rel=0.005) and info.ratio == 1.0
    assert info.n == pytest.approx(150, abs=1)


def test_frame_rate_with_millisecond_time_stamps(tmp_path):
    """WebM 的時間戳只精確到毫秒（17、17、16…）：60 fps 不能算成 58.8。"""
    info = video.probe(write(tmp_path / "a.webm", moving(200), 60.0, "VP80"))
    assert info.fps == pytest.approx(60.0, rel=0.005)


def test_source_rate_behind_repeated_frames(tmp_path):
    """30 fps 的影片用 60 fps 錄影：每一幀出現兩次，要找回原本的 30。"""
    info = video.probe(write(tmp_path / "a.mp4", [f for f in moving(120) for _ in range(2)], 60.0))
    assert info.fps == pytest.approx(30.0, rel=0.01)


def test_only_half_the_pictures_of_a_fast_video_are_analysed():
    """60 fps 只看一半；時間格每 1/30 秒一格。跳過的那張和沒跳過的都算進「變了多少」。"""
    info = video.VideoInfo("", 60.0, (1920, 1080), 1.0, 240, 60.0, change=1500.0, skip=video.pace(60.0))
    line, got = video.Timeline(info), [i for i in range(240)]
    seen = [(i, at) for i in got if (at := line.place(9000.0 if i == 101 else 1500.0, i / 60.0))]
    assert info.rate == 30.0 and info.n == 120
    assert [i for i, _ in seen] == list(range(0, 240, 2)) and [g for _, (g, _) in seen] == list(range(120))
    assert not any(dup for _, (_, dup) in seen) and max(line.moved, key=line.moved.get) == 51  # 第 101 張才變，所以是第 51 格（第 102 張）和前一格不同
    assert [video.pace(f) for f in (24.0, 25.0, 29.97, 50.0, 59.94, 120.0, 240.0)] == [1, 1, 1, 2, 2, 4, 8]


def test_a_dropped_picture_leaves_its_slot_empty():
    """該看的那一張掉了，不能拿下一張頂替：晚了 1/60 秒，球速會算錯。"""
    info = video.VideoInfo("", 60.0, (1920, 1080), 1.0, 240, 60.0, change=1500.0, skip=2)
    line, lost = video.Timeline(info), {20, 41, 70}
    got = {at[0]: i for i in range(120) if i not in lost and (at := line.place(1500.0, i / 60.0))}
    assert got == {i // 2: i for i in range(0, 120, 2) if i not in lost}


def test_the_phone_drops_to_half_the_rate():
    """暗處自動降到 30 fps，而且剛好都落在「不看」的那一半：還是每一格都要有，只有換節奏的那一格空著。"""
    info = video.VideoInfo("", 60.0, (1920, 1080), 1.0, 240, 60.0, change=1500.0, skip=2)
    line, times = video.Timeline(info), [i / 60.0 for i in range(60)] + [i / 60.0 for i in range(61, 180, 2)]
    assert [at[0] for t in times if (at := line.place(1500.0, t))] == [g for g in range(90) if g != 30]


def test_a_held_first_picture_does_not_move_the_start():
    """手機螢幕錄影的第一張常常停很久，最前面那一小段只讀得到一張。影片還是從第 0 秒開始，不是從下一小段開始。"""
    looks = []
    for first, n in ((0.0, 1), (12.0, 60), (24.0, 60)):
        q = video.Look()
        for i in range(n):
            q.add(np.full((90, 160, 3), 128, np.uint8), 1500.0, first + i / 60.0)
        looks.append(q)
    assert video.conclude(looks, "", (160, 90), 1600, 60.0).start_s == 0.0


def test_a_repeated_frame_with_compression_noise_is_still_a_repeat():
    """50 fps 的片源放在 60 fps 的檔案裡。重複的那張有時會有一點點雜訊；當成新畫面的話，後面好幾張都會放錯時間格。"""
    rng = np.random.default_rng(0)
    info = video.VideoInfo("", 50.0, (1920, 1080), 1.0, 600, 60.0, ratio=5 / 6, change=1500.0)
    line, got = video.Timeline(info), []
    for i in range(600):
        repeat = i % 6 == 5
        change = (46.0 if i % 24 == 17 else 0.0) if repeat else rng.uniform(1100, 1900)
        at = line.place(None if i == 0 else change, i / 60)
        assert (at is None) == repeat, i
        got += [] if at is None else [at[0]]
    assert got == list(range(500))


def test_when_the_action_dies_down_frames_are_not_thrown_away():
    """大動作突然變成小動作（轉場剛結束、大家站著等）：最多只會看錯一張。"""
    info = video.VideoInfo("", 50.0, (1920, 1080), 1.0, 300, 50.0, change=1500.0)
    line = video.Timeline(info)
    dup = [line.place(None if i == 0 else 1500.0 if i < 100 else 90.0, i / 50)[1] for i in range(300)]
    assert sum(dup) <= 1


def test_black_bars_are_cropped(tmp_path):
    frames = [cv2.copyMakeBorder(f, 60, 60, 0, 0, cv2.BORDER_CONSTANT) for f in moving(60)]
    info = video.probe(write(tmp_path / "a.mp4", frames, 30.0))
    assert info.source == (320, 360) and info.crop is not None
    x0, y0, x1, y1 = info.crop
    assert abs(y0 - 60) <= 4 and abs(y1 - 300) <= 4 and x0 == 0 and x1 == 320


def test_dim_footage_is_brightened(tmp_path):
    """手機的 HDR 影片轉成一般影像會暗一大截：補到白色看起來是白色，不然球的顏色會學錯。"""
    dim = [(f * 0.5).astype(np.uint8) for f in moving(60)]
    info = video.probe(write(tmp_path / "dim.mp4", dim, 30.0))
    assert info.gain == pytest.approx(video.BRIGHT / 128, rel=0.05)
    seen = next(iter(video.frames(info)))[1]
    assert 225 <= np.percentile(seen, 99.5) <= 245


def test_normal_footage_is_left_alone(tmp_path):
    info = video.probe(write(tmp_path / "a.mp4", moving(60), 30.0))
    assert info.gain == 1.0


def test_only_a_section(tmp_path):
    info = video.probe(write(tmp_path / "a.mp4", moving(300), 30.0), start=2.0, end=6.0)
    assert info.n == pytest.approx(120, abs=2) and info.start_s == pytest.approx(2.0, abs=0.05)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="要用 ffmpeg 做可變幀率的影片")
def test_section_ends_on_time_when_the_frame_rate_changes(tmp_path):
    """手機在暗處會自動降低幀率：用平均幀率數張數，會在幀率高的那一段提早結束。"""
    whole, out = write(tmp_path / "a.mp4", moving(360), 30.0), str(tmp_path / "b.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-i", whole, "-vf", "select='if(lt(t,6),not(mod(n,3)),1)'", "-fps_mode", "vfr", out], check=True)
    info = video.probe(out, start=7.0, end=11.0)
    grid = [g for g, _, _ in video.frames(info)]
    assert info.start_s == pytest.approx(7.0, abs=0.1) and info.start_s + grid[-1] / info.fps == pytest.approx(11.0, abs=0.12)


@pytest.mark.parametrize("text, seconds", [("90", 90), ("1:30", 90), ("1:02:03", 3723), ("1h2m3s", 3723), ("45.5", 45.5), ("", None), (None, None)])
def test_parse_time(text, seconds):
    assert parse_time(text) == seconds


def test_parse_time_rejects_nonsense():
    with pytest.raises(ValueError):
        parse_time("一分鐘")


def test_links():
    assert is_link("https://youtu.be/abc?t=83") and not is_link("match.mp4") and not is_link("javascript:alert(1)")
    assert link_start("https://youtu.be/abc?t=83") == 83 and link_start("https://youtu.be/abc") == 0


@pytest.mark.parametrize("url", ["http://localhost/a.mp4", "http://127.0.0.1:8000/", "http://192.168.1.1/x.mp4", "http://[::1]/x", "http://169.254.169.254/meta", "http://router/x", "http://nas.local/x.mp4"])
def test_links_into_the_local_network_are_refused(url, tmp_path):
    """網頁服務會替別人抓連結：不能被拿來探測內部網路。"""
    assert not _public(url)
    pytest.importorskip("yt_dlp")
    with pytest.raises(FetchError):
        fetch(url, str(tmp_path))


def test_download_errors_are_readable():
    for said, told in (("ERROR: [youtube] abc: Sign in to confirm you're not a bot", "要求登入"), ("ERROR: Private video", "私人"), ("Video unavailable", "找不到這支影片"),
                       ("ERROR: unable to download video data: HTTP Error 403: Forbidden", "還沒跟上"), ("ERROR: [youtube] a404b: Requested format is not available", "還沒跟上"),
                       ("Unable to connect to proxy: Tunnel connection failed: 403 Forbidden", "網路有通"), ("Failed to resolve 'www.youtube.com' ([Errno 11001] getaddrinfo failed)", "網路有通"),
                       ("[WinError 10054] 遠端主機已強制關閉一個現存的連線。", "網路有通"), ("[WinError 112] 磁碟空間不足。", "硬碟空間")):
        assert told in explain(said), said


def test_going_back_for_a_few_pictures_gives_the_same_pictures(tmp_path):
    """只回去看幾格（video.pick）和從頭播一次（video.frames）拿到的要一模一樣；離得遠時會直接跳過去。"""
    path = str(tmp_path / "count.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (160, 90))
    for i in range(900):
        f = np.full((90, 160, 3), 40, np.uint8)
        f[:, : 8 * (i % 20)] = 200
        f[: 2 * (i // 20)] = 120
        out.write(f)
    out.release()
    info = video.probe(path)
    line = video.Timeline(info)
    first = {g: f for g, f, _ in video.frames(info, line)}
    want = [3, 4, 40, 300, 301, 440]
    again = {g: f for g, f, _ in video.pick(info, line.at, want)}
    assert sorted(again) == want and all(np.abs(again[g].astype(int) - first[g]).mean() < 1.0 for g in want)
