"""影片讀取：幀率、重複幀、黑邊、只看其中一段。"""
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


def test_black_bars_are_cropped(tmp_path):
    frames = [cv2.copyMakeBorder(f, 60, 60, 0, 0, cv2.BORDER_CONSTANT) for f in moving(60)]
    info = video.probe(write(tmp_path / "a.mp4", frames, 30.0))
    assert info.source == (320, 360) and info.crop is not None
    x0, y0, x1, y1 = info.crop
    assert abs(y0 - 60) <= 4 and abs(y1 - 300) <= 4 and x0 == 0 and x1 == 320


def test_only_a_section(tmp_path):
    info = video.probe(write(tmp_path / "a.mp4", moving(300), 30.0), start=2.0, end=6.0)
    assert info.n == pytest.approx(120, abs=2) and info.start_s == pytest.approx(2.0, abs=0.05)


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
    assert "上傳檔案" in explain("ERROR: [youtube] abc: Sign in to confirm you're not a bot")
    assert "私人" in explain("ERROR: Private video")
    assert "找不到" in explain("Video unavailable")
