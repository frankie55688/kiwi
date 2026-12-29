"""Windows：點兩下「開始標記.bat」就會執行這支程式。

第一次先把需要的東西裝好（全部放在 app 資料夾裡，不會動到電腦其他地方），之後直接打開標記工具。
分析用處理器算，不需要獨立顯卡。要移除的話，把整個資料夾刪掉就好。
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
CHECK = "import cv2, openpyxl, yt_dlp; from pickleball_analyzer import look; assert look.available(); print(look.Looker('cpu').by)"  # 兩個模型要真的打得開


def say(text: str = ""):
    print(text, flush=True)


def ask(cmd: list[str], **more) -> subprocess.CompletedProcess:
    """執行一個指令，把它說的話收回來。Windows 預設的編碼不是 UTF-8，所以要寫明；認不得的字換掉，不要當掉。"""
    return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", **more)


def tool() -> str:
    """uv：負責下載和安裝的工具。"""
    return os.environ.get("UV") or os.path.join(APP, "uv.exe")


def uv(*args: str) -> bool:
    """執行 uv。它自己會顯示進度。"""
    return subprocess.run([tool(), *args]).returncode == 0


def key() -> str:
    with open(NEED, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def here() -> bool:
    """裝好的東西認得自己的位置：整個資料夾搬家之後要重裝一次（下載過的還在，很快）。"""
    try:
        with open(WHERE, encoding="utf-8") as f:
            return f.read() == VENV and os.path.isfile(PY)
    except OSError:
        return False


def ready() -> bool:
    """裝好了嗎。還沒裝、換了版本、搬了家：要裝。"""
    try:
        with open(STAMP, encoding="utf-8") as f:
            return json.load(f)["key"] == key() and here()
    except (OSError, ValueError, KeyError):
        return False


def install():
    need = 1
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
    if not uv("pip", "install", "--python", PY, "-r", NEED):
        raise RuntimeError("下載或安裝沒有完成。")
    for f in glob.glob(os.path.join(BIN, "*140*.dll")):  # 微軟的執行檔：跑模型要用，很多電腦沒有裝或太舊。放在它旁邊就找得到，不用系統管理員權限
        shutil.copy(f, os.path.join(VENV, "Lib", "site-packages", "onnxruntime", "capi"))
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
    with open(STAMP, "w", encoding="utf-8") as f:
        json.dump({"key": key(), "by": r.stdout.strip().splitlines()[-1]}, f, ensure_ascii=False)


def env() -> dict:
    """每個程式都從 app 資料夾裡面找東西。"""
    return {**os.environ, "PATH": BIN + os.pathsep + os.environ.get("PATH", ""), "PYTHONPATH": APP, "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PICKLEBALL_MODELS": os.path.join(APP, "models"),
            "PICKLEBALL_UV": tool()}  # 貼連結的時候用它更新下載工具


def made_by(folder: str):
    """這一場的答案：(哪一版程式, 哪一個模型)、什麼時候算的。"""
    try:
        with open(os.path.join(folder, "found.json"), encoding="utf-8") as f:
            about = json.load(f)["about"]
        return (about.get("code"), about.get("models")), about.get("date") or ""
    except (OSError, ValueError, KeyError):
        return None, ""


def samples():
    """附的比賽（已經分析好的）：第一次放進 matches，刪掉的不會再放。以前放過的，只換上新版算好的答案，標過的不動（打開的時候會併進標記表）。

    附的影片是縮小過的，在這台電腦重算會比較不準，所以不能只叫人按「重新分析」。"""
    src = os.path.join(APP, "samples")
    for name in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        new, to = os.path.join(src, name), os.path.join(MATCHES, name)
        if os.path.exists(os.path.join(MATCHES, "已刪除", name)):
            continue
        if os.path.exists(to):
            try:
                (by, at), (was, then) = made_by(new), made_by(to)
                if by and (by != was or at > then):  # 同一版程式：附的比較新才換，在這台電腦自己重算過的（比較新）留著
                    shutil.rmtree(os.path.join(to, "look"), ignore_errors=True)
                    if os.path.isdir(os.path.join(new, "look")):
                        shutil.copytree(os.path.join(new, "look"), os.path.join(to, "look"), copy_function=shutil.copyfile, dirs_exist_ok=True)
                    shutil.copyfile(os.path.join(new, "found.json"), os.path.join(to, "found.json.part"))
                    os.replace(os.path.join(to, "found.json.part"), os.path.join(to, "found.json"))  # 最後才換：中間斷掉，下次會再來一次
                if os.path.isfile(os.path.join(new, "names.json")):  # 兩隊的名字：標記表裡自己寫過的還是照自己的
                    shutil.copyfile(os.path.join(new, "names.json"), os.path.join(to, "names.json.part"))
                    os.replace(os.path.join(to, "names.json.part"), os.path.join(to, "names.json"))
            except OSError as e:
                say(f"  附的比賽還沒有換成新版的答案（{e}）。先用原本的，下次打開會再試。")
            continue
        shutil.rmtree(to + ".part", ignore_errors=True)
        shutil.copytree(new, to + ".part", copy_function=shutil.copyfile)
        os.replace(to + ".part", to)


def main() -> int:
    say("\n  匹克球標記工具\n")
    try:
        ready() or install()
    except (RuntimeError, OSError) as e:
        say(f"\n  沒有裝好：{e}\n  請確認網路有通、硬碟空間夠，再點兩下「開始標記」重試一次；已經下載的會接著用。\n  還是不行的話，把這個視窗的畫面截圖給我。\n")
        return 1
    os.makedirs(MATCHES, exist_ok=True)
    samples()
    try:
        return subprocess.run([PY, "-m", "pickleball_analyzer", "mark", "--folder", MATCHES, *sys.argv[1:]], env=env(), cwd=ROOT).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
