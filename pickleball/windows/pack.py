"""做給 Windows 用的 ZIP：解壓縮、點兩下「開始標記」就能用。

  python windows/pack.py 匹克球標記工具.zip --models 模型資料夾 [--sample 比賽資料夾 [--video 影片檔] [--source 影片連結]] [--later 比賽資料夾 影片連結]

--sample 連影片一起放進去；--later 只放分析好的結果，影片太大，按「繼續」的時候才從連結下載。
match.json 裡的 tuned 寫 false，就是測試用的比賽；沒寫就當成拿來調整程式的，數字不算準確率。
比賽資料夾裡有 names.json 的話，兩隊的名字也先寫好：{"A": "計分板上面那一隊兩個人的全名，中間用 / 隔開", "B": "下面那一隊的"}。

模型資料夾裡要有 ball_eye.npz、ball_eye.onnx、yolo26n-pose.onnx（.onnx 用 python -m pickleball_analyzer.fast 轉）。
ball_eye 是用轉播畫面訓練的，附的比賽也是轉播畫面：這個 ZIP 只能私下給人，不能放到公開的地方。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from pickleball_analyzer import __version__, marks  # noqa: E402
from pickleball_analyzer.fetch import video_id  # noqa: E402
from pickleball_analyzer.stamp import code  # noqa: E402

UV = "0.14.0"
TOP = "匹克球標記工具"
MODELS = ("ball_eye.npz", "ball_eye.onnx", "yolo26n-pose.onnx")
NOTICE = """這個資料夾裡有別人寫的東西：

uv.exe：Astral Software Inc.，MIT 或 Apache-2.0，https://github.com/astral-sh/uv
models/yolo26n-pose.onnx：由 Ultralytics 的 yolo26n-pose.pt 轉成，AGPL-3.0，https://github.com/ultralytics/ultralytics
web/bc-*.woff2：Barlow Condensed，SIL Open Font License 1.1

第一次打開的時候會下載：Python（PSF）、numpy（BSD）、opencv-python-headless（Apache-2.0）、openpyxl（MIT）、ONNX Runtime（MIT）、
yt-dlp（Unlicense）、Deno（MIT）、imageio-ffmpeg（BSD-2-Clause，裡面的 ffmpeg 是 GPL）、Microsoft Visual C++ 執行檔。
"""


def windows_text(text: str) -> bytes:
    """記事本和 cmd 都看得懂的文字檔。"""
    return text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8-sig")


def uv_exe() -> dict[str, bytes]:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:", "--platform", "win_amd64", "-d", d, f"uv=={UV}"], check=True)
        with zipfile.ZipFile(glob.glob(os.path.join(d, "uv-*.whl"))[0]) as z:
            pick = lambda end: z.read(next(n for n in z.namelist() if n.endswith(end)))
            return {"app/uv.exe": pick("scripts/uv.exe"), "app/licenses/uv-LICENSE-MIT.txt": pick("LICENSE-MIT"), "app/licenses/uv-LICENSE-APACHE.txt": pick("LICENSE-APACHE")}


def sample(folder: str, video: str | None, source: str | None) -> tuple[dict[str, bytes], dict[str, str]]:
    """一場已經分析好的比賽 → (要寫的檔, 要照抄的檔)。標記表重新做一份乾淨的，只有軟體的答案。"""
    load = lambda name: json.load(open(os.path.join(folder, name), encoding="utf-8"))
    m, found = load("match.json"), load("found.json")
    if found["about"].get("code", code()) != code():
        raise SystemExit("附的比賽不是用這一版程式算的，先重算再打包。")
    video = video or (m["file"] if os.path.isabs(m["file"]) else os.path.join(folder, m["file"]))
    to, name = f"app/samples/{m['id']}/", "video" + os.path.splitext(video)[1].lower()
    m.update(file=name, source=source or m["title"], state="done", message="", tuned=True)  # 附的是拿來調整程式的那一場
    if os.path.getsize(video) != found["about"]["video"]["bytes"]:
        found["note"] = m["note"] = [*(found.get("note") or []), "附的影片是縮小過的，答案是看原本的影片算的。"]
    sheet = marks.refresh(marks.fresh(), found["rallies"], found["about"], found.get("teams") or {})
    text = {"match.json": m, "found.json": found, "marks.json": sheet}
    copy = {to + name: video}
    for f in [f for name in ("look/*", "old.json", "names.json") for f in glob.glob(os.path.join(folder, name))]:
        copy[to + os.path.relpath(f, folder).replace(os.sep, "/")] = f
    return {to + k: json.dumps(v, ensure_ascii=False).encode() for k, v in text.items()}, copy


def later(folder: str, link: str) -> dict[str, bytes]:
    """一場已經分析好的比賽，影片不放進來：按「繼續」就從連結下載，下載完就能標，不用再分析一次。"""
    load = lambda name: json.load(open(os.path.join(folder, name), encoding="utf-8"))
    m, found = load("match.json"), load("found.json")
    if found["about"].get("code") != code() or not all(r.get("looked") for r in found["rallies"]):
        raise SystemExit("附的比賽不是用這一版程式算完的，先重算再打包。")
    found["about"]["video"] = {"link": video_id(link), "name": "從連結下載"}
    m.update(file="", source=link, state="stopped", tuned=m.get("tuned") is not False, message=f"這一場已經分析好了（{len(found['rallies'])} 分），只差影片。按「繼續」會下載影片，下載完就能開始標，不用再等分析。")
    text = {"match.json": m, "found.json": found, "marks.json": marks.refresh(marks.fresh(), found["rallies"], found["about"], found.get("teams") or {})}
    for name in ("old.json", "names.json"):  # 舊標記表：一致性報告一打開就有
        if os.path.isfile(os.path.join(folder, name)):
            text[name] = load(name)
    return {f"app/samples/{m['id']}/{k}": json.dumps(v, ensure_ascii=False).encode() for k, v in text.items()}


def pack(out: str, models: str, samples: list[tuple] = (), links: list[tuple] = ()):
    root = os.path.dirname(HERE)
    with open(os.path.join(HERE, "start.bat"), "rb") as f:
        text = {"開始標記.bat": f.read()}
    with open(os.path.join(HERE, "readme.txt"), encoding="utf-8") as f:
        text["請先看.txt"] = windows_text(f.read())
    text.update({"app/licenses/說明.txt": windows_text(NOTICE), "app/version.txt": __version__.encode(), **uv_exe()})
    copy = {f"app/{n}": os.path.join(HERE, n) for n in ("start.py", "requirements.txt")}
    for f in glob.glob(os.path.join(root, "pickleball_analyzer", "**"), recursive=True):
        if os.path.isfile(f) and "__pycache__" not in f and not f.endswith((".npz.bak", ".pyc")) and os.path.basename(f) != "ball_eye.npz":
            copy["app/" + os.path.relpath(f, root).replace(os.sep, "/")] = f
    for n in MODELS:
        copy["app/models/" + n] = os.path.join(models, n)
    for s in samples:
        a, b = sample(*s)
        text.update(a)
        copy.update(b)
    for s in links:
        text.update(later(*s))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for k, v in text.items():
            z.writestr(f"{TOP}/{k}", v)
        for k, f in copy.items():
            z.write(f, f"{TOP}/{k}", zipfile.ZIP_STORED if k.endswith((".mp4", ".mkv", ".webm", ".npz")) else zipfile.ZIP_DEFLATED)
    return len(text) + len(copy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--models", required=True)
    p.add_argument("--sample", action="append", default=[], help="標記工具的一場比賽（matches 裡的一個資料夾）")
    p.add_argument("--video", help="附的比賽改用這個影片檔（例如縮小過的）")
    p.add_argument("--source", help="附的比賽是從哪個連結來的")
    p.add_argument("--later", nargs=2, action="append", default=[], metavar=("比賽資料夾", "影片連結"), help="分析好的比賽，影片等要看的時候才從連結下載")
    a = p.parse_args()
    n = pack(a.out, a.models, [(s, a.video, a.source) for s in a.sample], a.later)
    print(f"{a.out}：{n} 個檔案，{os.path.getsize(a.out) / 1e6:.0f} MB")
