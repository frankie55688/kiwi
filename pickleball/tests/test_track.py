"""從影片檔裡讀出原本的聲音（viewer/src/track.js）：每一包的位置、大小、時間都要和 ffprobe 看到的一樣。"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "viewer" / "src" / "track.js"
SCRIPT = """
import fs from "fs"; import { open } from "./track.mjs";
let read = 0; const d = fs.readFileSync(process.argv[2]), blob = new Blob([d]), old = blob.slice.bind(blob); blob.slice = (a, b) => { read += Math.min(b, d.length) - a; return old(a, b); };
const t = await open(blob); console.log(JSON.stringify(t && { cfg: t.cfg, time: [...t.time], pos: [...t.pos], size: [...t.size], read, total: d.length }));
"""


def run(tmp_path, *args, name="a.mp4"):
    if not (shutil.which("node") and shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("需要 node 與 ffmpeg")
    f = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=6", *args, str(f)], check=True)
    shutil.copy(SRC, tmp_path / "track.mjs")
    (tmp_path / "go.mjs").write_text(SCRIPT, encoding="utf-8")
    got = json.loads(subprocess.run(["node", str(tmp_path / "go.mjs"), str(f)], check=True, capture_output=True).stdout)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_packets", "-show_streams", "-of", "json", str(f)], check=True, capture_output=True).stdout)
    return got, probe


SOUND = ["-f", "lavfi", "-i", "sine=f=700:r=48000:d=6", "-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-shortest"]


@pytest.mark.parametrize("name,extra", [("a.mp4", []), ("fast.mp4", ["-movflags", "+faststart"]), ("b.mov", ["-ar", "44100", "-ac", "2"]), ("late.mp4", [])])
def test_packets_match_ffprobe(tmp_path, name, extra):
    got, probe = run(tmp_path, *(["-itsoffset", "0.5"] if name == "late.mp4" else []), *SOUND, "-c:a", "aac", *extra, name=name)  # late：聲音晚半秒才開始
    packets, stream = probe["packets"], probe["streams"][0]
    assert got["cfg"] == [2, {48000: 3, 44100: 4}[int(stream["sample_rate"])], stream["channels"]]
    assert got["pos"] == [int(p["pos"]) for p in packets] and got["size"] == [int(p["size"]) for p in packets]
    assert max(abs(a - float(p["pts_time"])) for a, p in zip(got["time"], packets)) < 0.0015
    assert (got["time"][0] > 0.4) == (name == "late.mp4")
    assert got["read"] < 0.2 * got["total"]  # 只讀索引，不讀整支影片


def test_no_usable_sound(tmp_path):
    assert run(tmp_path, "-c:v", "mpeg4")[0] is None  # 沒有聲音
    assert run(tmp_path, *SOUND, "-c:a", "mp3", name="mp3.mp4")[0] is None  # 不是 AAC
    assert run(tmp_path, *SOUND, "-c:a", "aac", name="a.mkv")[0] is None  # 不是 mp4
