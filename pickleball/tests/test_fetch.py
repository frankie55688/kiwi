"""下載：用本機的假影片網站（畫面和聲音分開的串流，和 YouTube 一樣），不連外網。"""
import functools
import http.server
import os
import shutil
import subprocess
import sys
import threading

import pytest

from pickleball_analyzer import fetch as F

pytest.importorskip("yt_dlp")
pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="需要 ffmpeg")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,height:format=duration", "-of", "default=nw=1", path], capture_output=True, text=True).stdout
    rows = [line.split("=") for line in out.split()]
    return [v for k, v in rows if k == "codec_type"], max(int(v) for k, v in rows if k == "height"), next(float(v) for k, v in rows if k == "duration")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """一支 40 秒的影片：720p 和 240p 兩種畫質，聲音另外放；另外有一個只有一種畫質的 mp4。"""
    root = tmp_path_factory.mktemp("site")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=25:d=40", "-f", "lavfi", "-i", "sine=f=900:r=44100:d=40", "-filter_complex", "[0:v]split[a][b];[b]scale=426:240[c]",
                    "-map", "[a]", "-map", "[c]", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-g", "50", "-c:a", "aac", "-f", "hls", "-hls_time", "4", "-hls_playlist_type", "vod",
                    "-var_stream_map", "v:0,agroup:s v:1,agroup:s a:0,agroup:s", "-master_pl_name", "match.m3u8", "-hls_segment_filename", str(root / "s%v_%d.ts"), str(root / "v%v.m3u8")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=6", "-c:v", "libx264", "-preset", "ultrafast", str(root / "single.mp4")], check=True)

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def local(monkeypatch):
    monkeypatch.setattr(F, "_public", lambda url: True)


def test_part_of_a_long_video(site, tmp_path):
    """只抓 20–30 秒：最好的畫質，而且有聲音（核對擊球要用）。"""
    seen = []
    clip = F.fetch(f"{site}/match.m3u8", str(tmp_path), 20, 30, progress=seen.append)
    kinds, height, seconds = probe(clip.path)
    assert sorted(kinds) == ["audio", "video"] and height == 720 and 9 < seconds < 16
    assert clip.offset == 20 and clip.start == 0 and clip.end is None and clip.full
    assert seen[-1] == 1.0 and seen == sorted(seen)


def test_sketch_is_small_and_has_sound(site, tmp_path):
    about = F.about(f"{site}/match.m3u8")
    assert about["title"] and abs(about["length"] - 40) < 1
    clip = F.sketch(f"{site}/match.m3u8", str(tmp_path))
    kinds, height, seconds = probe(clip.path)
    assert sorted(kinds) == ["audio", "video"] and height == 240 and abs(seconds - 40) < 1 and not clip.full


def test_only_one_quality(site, tmp_path):
    """只有一種畫質：找回合用的那一份就可以直接分析，不必再下載。"""
    clip = F.sketch(f"{site}/single.mp4", str(tmp_path))
    assert clip.full and probe(clip.path)[:2] == (["video"], 360)


def test_errors_are_readable(site, tmp_path):
    with pytest.raises(F.FetchError, match="找不到這支影片"):
        F.fetch(f"{site}/gone.mp4", str(tmp_path))
    with pytest.raises(F.FetchError, match="超過影片長度"):
        F.fetch(f"{site}/match.m3u8", str(tmp_path), 500)


def test_only_public_addresses(monkeypatch, tmp_path):
    monkeypatch.undo()
    for url in ("http://127.0.0.1/a.mp4", "http://localhost/a.mp4", "http://nas.local/a.mp4", "http://169.254.169.254/x"):
        with pytest.raises(F.FetchError, match="不是可以下載"):
            F.fetch(url, str(tmp_path))


def test_the_downloader_is_updated_before_a_download(site, tmp_path):
    """影片網站改版之後，舊的下載工具會抓不到：Windows 安裝包每次下載前先更新。更新不了，也要照樣用原本的下載。"""
    said, tool = tmp_path / "said.txt", tmp_path / "uv"
    tool.write_text(f'#!/bin/sh\necho "$@" >> "{said}"\nexit 1\n')
    tool.chmod(0o755)
    go = "import sys; from pickleball_analyzer import fetch as F; F._public = lambda url: True; [print(F.fetch(sys.argv[1], sys.argv[2] + str(k)).path) for k in range(2)]"
    for uv in (tool, tmp_path / "沒有這個檔"):
        r = subprocess.run([sys.executable, "-c", go, f"{site}/single.mp4", str(tmp_path / uv.name)], env={**os.environ, "PICKLEBALL_UV": str(uv), "PYTHONPATH": os.path.dirname(os.path.dirname(F.__file__)), "PYTHONUTF8": "1"}, capture_output=True, encoding="utf-8")
        assert r.returncode == 0 and probe(r.stdout.splitlines()[-1])[1] == 360, r.stderr
    assert said.read_text().count("--upgrade-package yt-dlp yt-dlp[default,deno]") == 1  # 一個行程只更新一次
