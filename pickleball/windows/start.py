"""Windows：點兩下「開始標記.bat」就會執行這支程式。

第一次先把需要的東西裝好（全部放在 app 資料夾裡，不會動到電腦其他地方），之後直接打開標記工具。
有 NVIDIA 顯卡就裝能用顯卡的 PyTorch，沒有就用處理器算。要移除的話，把整個資料夾刪掉就好。
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

APP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP)
MATCHES = os.path.join(ROOT, "matches")  # 影片和標記都在這裡；更新程式的時候不會動到
VENV = os.path.join(APP, ".venv")
BIN = os.path.join(VENV, "Scripts" if os.name == "nt" else "bin")
PY = os.path.join(BIN, "python.exe" if os.name == "nt" else "python")
NEED = os.path.join(APP, "requirements.txt")
STAMP = os.path.join(VENV, "ready.json")
WHERE = os.path.join(VENV, "where.txt")
LONGEST = 175  # 裝好之後，app 資料夾裡最長的檔案路徑有幾個字；Windows 的上限是 259
CHECK = "import cv2, numpy, openpyxl, torch, ultralytics, yt_dlp; from pickleball_analyzer import eye; print(torch.__version__, eye.device())"  # 顯卡要真的算得動


def say(text: str = ""):
    print(text, flush=True)


def ask(cmd: list[str], **more) -> subprocess.CompletedProcess:
    """執行一個指令，把它說的話收回來。Windows 預設的編碼不是 UTF-8，所以要寫明；認不得的字換掉，不要當掉。"""
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", **more)


def card() -> tuple[str, int]:
    """(NVIDIA 顯卡的名字, 記憶體 MB)。沒有：("", 0)。"""
    tool = shutil.which("nvidia-smi") or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
    try:
        out = ask([tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=30).stdout
        name, mb = out.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), int(float(mb))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return "", 0


def uv(*args: str) -> bool:
    """執行 uv（負責下載和安裝的工具）。它自己會顯示進度。"""
    tool = os.environ.get("UV") or os.path.join(APP, "uv.exe")
    return subprocess.run([tool, *args]).returncode == 0


def key(gpu: str) -> str:
    with open(NEED, "rb") as f:
        return hashlib.sha256(f.read() + gpu.encode()).hexdigest()[:16]


def here() -> bool:
    """裝好的東西認得自己的位置：整個資料夾搬家之後要重裝一次（下載過的還在，很快）。"""
    try:
        with open(WHERE, encoding="utf-8") as f:
            return f.read() == VENV and os.path.isfile(PY)
    except OSError:
        return False


def ready(gpu: str) -> dict | None:
    """裝好的紀錄；還沒裝、換了版本、換了顯卡、搬了家：None。"""
    try:
        with open(STAMP, encoding="utf-8") as f:
            d = json.load(f)
        return d if d["key"] == key(gpu) and here() else None
    except (OSError, ValueError, KeyError):
        return None


def install(gpu: str) -> dict:
    need = 10 if gpu else 2
    free = shutil.disk_usage(APP).free / 1e9
    say(f"  要先下載、安裝需要的東西，大約會用掉 {need} GB 的硬碟。請不要關掉這個視窗。\n")
    if os.name == "nt" and len(ROOT) + LONGEST > 258:
        raise RuntimeError("這個資料夾放得太深了，Windows 不能用這麼長的路徑。請把整個資料夾搬到 C 槽底下，再打開一次。")
    if "onedrive" in ROOT.lower():
        say("  提醒：這個資料夾在 OneDrive 裡，裝好的東西會一直被上傳。建議先關掉這個視窗，把整個資料夾搬到 C 槽底下再打開。\n")
    if free < need + 1:
        raise RuntimeError(f"硬碟空間不夠：這個磁碟只剩 {free:.0f} GB，需要 {need + 1} GB 以上。")
    if not here():
        if not uv("venv", "--python", "3.13", "--clear", VENV):
            raise RuntimeError("Python 沒有裝起來。")
        with open(WHERE, "w", encoding="utf-8") as f:
            f.write(VENV)
    base = ["pip", "install", "--python", PY]
    # 有顯卡：讓 uv 看驅動程式能用哪一版；驅動程式太舊、配不到這一版 PyTorch，就退回只用處理器
    ways = ([["-r", NEED, "--torch-backend", "auto"]] if gpu else []) + [["-r", NEED]]
    if not any(uv(*base, *w) for w in ways):
        raise RuntimeError("下載或安裝沒有完成。")
    for f in glob.glob(os.path.join(BIN, "*140*.dll")):  # 微軟的執行檔：PyTorch 要用，很多電腦沒有裝或太舊。放在它旁邊就找得到，不用系統管理員權限
        shutil.copy(f, os.path.join(VENV, "Lib", "site-packages", "torch", "lib"))
    exe = os.path.join(BIN, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not os.path.isfile(exe):
        got = glob.glob(os.path.join(VENV, "**", "imageio_ffmpeg", "binaries", "ffmpeg-*"), recursive=True)
        if not got:
            raise RuntimeError("找不到處理影片的 ffmpeg。")
        shutil.copyfile(got[0], exe)
        os.chmod(exe, 0o755)
    r = ask([PY, "-c", CHECK], env=env())
    if r.returncode:
        raise RuntimeError(f"裝好了，但是打不開（代碼 {r.returncode}）：\n    " + "\n    ".join(r.stderr.strip().splitlines()[-3:]))
    torch, dev = r.stdout.split()[-2:]
    d = {"key": key(gpu), "torch": torch, "device": dev}
    with open(STAMP, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return d


def env() -> dict:
    """每個程式都從 app 資料夾裡面找東西、也只寫在裡面；看球員的套件不讓它回報使用情形、不讓它自己安裝東西。"""
    here = lambda *p: os.path.join(APP, *p)
    return {**os.environ, "PATH": BIN + os.pathsep + os.environ.get("PATH", ""), "PYTHONPATH": APP, "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1",
            "PICKLEBALL_MODELS": here("models"), "YOLO_CONFIG_DIR": here("cache", "ultralytics"), "MPLCONFIGDIR": here("cache", "matplotlib"), "TORCH_HOME": here("cache", "torch"),
            "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"}


def samples():
    """附的比賽（已經分析好的）：第一次放進 matches。標過的、刪掉的都不會再動。"""
    src = os.path.join(APP, "samples")
    for name in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        to = os.path.join(MATCHES, name)
        if os.path.exists(to) or os.path.exists(os.path.join(MATCHES, "已刪除", name)):
            continue
        shutil.rmtree(to + ".part", ignore_errors=True)
        shutil.copytree(os.path.join(src, name), to + ".part", copy_function=shutil.copyfile)
        os.replace(to + ".part", to)


def main() -> int:
    say("\n  匹克球標記工具\n")
    name, mb = card()
    if name:
        say(f"  顯卡：{name}（{mb / 1024:.0f} GB）。會用它來分析，比較快。")
    else:
        say("  顯卡：沒有找到 NVIDIA 顯卡，用處理器分析。看畫面會慢很多，建議睡覺前開始跑。")
    try:
        d = ready(name) or install(name)
    except (RuntimeError, OSError) as e:
        say(f"\n  沒有裝好：{e}\n  請確認網路有通、硬碟空間夠，再點兩下「開始標記」重試一次；已經下載的會接著用。\n  還是不行的話，把這個視窗的畫面截圖給我。\n")
        return 1
    if name and d["device"] != "cuda":
        say("  （這張顯卡目前不能用來分析，可能是驅動程式太舊，或顯卡太舊，所以改用處理器。\n   想試試看的話：到 NVIDIA 官網更新驅動程式，把 app 裡的 .venv 資料夾刪掉，再重新打開。）")
    os.makedirs(MATCHES, exist_ok=True)
    samples()
    try:
        return subprocess.run([PY, "-m", "pickleball_analyzer", "mark", "--folder", MATCHES, *sys.argv[1:]], env=env(), cwd=ROOT).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
