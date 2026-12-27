"""確認畫面：在真的瀏覽器裡只用鍵盤操作（mark_page.js）。"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_desk import Client
from test_marks import rally

from pickleball_analyzer import marks

HERE = Path(__file__).parent
if shutil.which("ffmpeg") is None or shutil.which("node") is None or subprocess.run(["node", "-e", "require('playwright')"], capture_output=True).returncode:
    pytest.skip("沒有 ffmpeg 或 Playwright", allow_module_level=True)


def test_everything_with_the_keyboard(tmp_path):
    d = tmp_path / "matches" / "t1"
    d.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=100", "-c:v", "libvpx", "-g", "10", "-b:v", "300k", "-deadline", "realtime", str(d / "video.webm")], check=True)  # 測試用的瀏覽器放不出 H.264
    (d / "match.json").write_text(json.dumps({"id": "t1", "title": "測試", "source": "video.webm", "file": "video.webm", "state": "done", "fps": 10.0, "length": 100.0}), encoding="utf-8")
    s = marks.refresh(marks.fresh(), [{**rally(k, *who), "looked": True} for k, who in enumerate(("AA", "AA", "AB", "BB"))], {"version": "t"}, {})
    marks.save(str(d / "marks.json"), s)
    c = Client(tmp_path / "matches")
    got = subprocess.run(["node", str(HERE / "mark_page.js"), f"http://127.0.0.1:{c.port}", "t1"], capture_output=True, encoding="utf-8", timeout=120)
    c.close()
    assert got.returncode == 0 and "通過" in got.stdout, got.stdout + got.stderr
