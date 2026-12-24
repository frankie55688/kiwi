"""短影片的 MP4 封裝（viewer/src/mp4.js）：用 node 做一個小檔，再逐個盒子拆開核對。"""
import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "viewer" / "src" / "mp4.js"
SCRIPT = """
import { mp4 } from %s;
const V = [0, 3, 1, 2, 4, 5, 6, 7].map((k, i) => ({ data: new Uint8Array(10 + i).fill(i + 1), key: i %% 4 === 0, time: k / 4 })); // 時間順序和編碼順序不同（有 B 幀）
const A = Array.from({ length: 94 }, (_, i) => ({ data: new Uint8Array(3).fill(200 + (i %% 50)), size: 1024 }));
const b = mp4({ video: { width: 720, height: 1280, fps: 4, config: new Uint8Array([1, 66, 0, 31]), color: { primaries: "bt709", transfer: "bt709", matrix: "bt709", fullRange: false }, samples: V }, audio: %s });
process.stdout.write(Buffer.from(await b.arrayBuffer()));
"""


def build(tmp_path, audio):
    node = shutil.which("node")
    if not node:
        pytest.skip("沒有 node")
    shutil.copy(SRC, tmp_path / "mp4.mjs")
    (tmp_path / "go.mjs").write_text(SCRIPT % (json.dumps("./mp4.mjs"), audio), encoding="utf-8")
    return subprocess.run([node, str(tmp_path / "go.mjs")], check=True, capture_output=True).stdout


def boxes(d, a=0, z=None):
    z, out = len(d) if z is None else z, []
    while a < z:
        n, name = struct.unpack(">I4s", d[a:a + 8])
        assert 8 <= n <= z - a
        out.append((name.decode(), a + 8, a + n))
        a += n
    assert a == z
    return out


def find(d, path, a=0, z=None):
    for name in path.split("/"):
        a, z = next((x, y) for n, x, y in boxes(d, a, z) if n == name)
    return a, z


def table(d, a, z, width):
    n = struct.unpack(">I", d[a + 4:a + 8])[0]
    return [struct.unpack(f">{width}I", d[a + 8 + 4 * width * i:a + 8 + 4 * width * (i + 1)]) for i in range(n)]


def samples(d, trak):
    """照 stsc / stsz / stco 把每一包資料找回來"""
    a, z = find(d, "mdia/minf/stbl", *trak)
    sizes = struct.unpack(f">{struct.unpack('>I', d[find(d, 'stsz', a, z)[0] + 8:][:4])[0]}I", d[find(d, "stsz", a, z)[0] + 12:find(d, "stsz", a, z)[1]])
    offsets, chunks, out, k = [q[0] for q in table(d, *find(d, "stco", a, z), 1)], table(d, *find(d, "stsc", a, z), 3), [], 0
    for i, pos in enumerate(offsets):
        for _ in range([c for first, c, _ in chunks if first <= i + 1][-1]):
            out.append(d[pos:pos + sizes[k]])
            pos += sizes[k]
            k += 1
    assert k == len(sizes)
    return out


def test_layout_and_offsets(tmp_path):
    d = build(tmp_path, '{ codec: "aac", rate: 48000, channels: 2, bitrate: 128000, config: new Uint8Array([17, 144]), samples: A }')
    assert [n for n, _, _ in boxes(d)] == ["ftyp", "moov", "mdat"]  # 索引在前面，邊下載就能播
    video, audio = [(a, z) for n, a, z in boxes(d, *find(d, "moov")) if n == "trak"]
    assert [s[0] for s in samples(d, video)] == list(range(1, 9)) and all(set(s) == {s[0]} for s in samples(d, video))
    assert [s[0] for s in samples(d, audio)] == [200 + i % 50 for i in range(94)]
    a, z = find(d, "mdia/minf/stbl", *video)
    assert [q[0] for q in table(d, *find(d, "stss", a, z), 1)] == [1, 5]
    late = [struct.unpack(">i", struct.pack(">I", v))[0] for n, v in table(d, *find(d, "ctts", a, z), 2) for _ in range(n)]
    assert [i * 512 + v for i, v in enumerate(late)] == [512 * k for k in (0, 3, 1, 2, 4, 5, 6, 7)]  # 顯示時間要還原成原來的順序
    assert table(d, *find(d, "mdia/minf/stbl/stts", *audio), 2) == [(94, 1024)]
    scale, length = struct.unpack(">II", d[find(d, "moov/mvhd")[0] + 12:][:8])
    assert scale == 1000 and length == round(94 * 1024 / 48)


def test_without_sound(tmp_path):
    d = build(tmp_path, "null")
    assert [n for n, _, _ in boxes(d, *find(d, "moov"))] == ["mvhd", "trak"]
    assert struct.unpack(">I", d[find(d, "moov/mvhd")[0] + 16:][:4])[0] == 2000
