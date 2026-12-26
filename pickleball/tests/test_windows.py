"""Windows 的「開始標記」：安裝的順序、沒有顯卡、驅動程式太舊、更新程式時不動到標記。這裡不是 Windows，安裝的動作是假的。"""
import importlib.util
import json
import os
import shutil
import subprocess
import zipfile
from types import SimpleNamespace

import pytest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "windows")


def load(name):
    spec = importlib.util.spec_from_file_location("win_" + name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """假的電腦：nvidia-smi 說什麼、哪些安裝會失敗，都可以改。"""
    s, box = load("start"), SimpleNamespace(card="", fail=lambda a: False, calls=[], cuda=True)

    def place(root):
        app = root / "app"
        for k, v in {"APP": app, "ROOT": root, "MATCHES": root / "matches", "VENV": app / ".venv", "BIN": app / ".venv/bin", "PY": app / ".venv/bin/python",
                     "NEED": app / "requirements.txt", "STAMP": app / ".venv/ready.json", "WHERE": app / ".venv/where.txt"}.items():
            monkeypatch.setattr(s, k, str(v))

    place(tmp_path)
    box.place = place
    os.mkdir(s.APP)
    with open(s.NEED, "w") as f:
        f.write("torch==9\n")

    def run(cmd, **more):
        assert not more.get("text") and (not more.get("capture_output") or more.get("errors") == "replace")  # 中文 Windows 的編碼不是 UTF-8
        tool, args, out = os.path.basename(cmd[0]), cmd[1:], ""
        box.calls.append(args)
        if "nvidia-smi" in tool:
            if not box.card:
                raise FileNotFoundError
            out = box.card
        elif args[0] == "venv":
            shutil.rmtree(s.VENV, ignore_errors=True)
            os.makedirs(s.BIN)
            open(s.PY, "w").close()
            os.makedirs(os.path.join(s.VENV, "lib/site-packages/imageio_ffmpeg/binaries"))
            open(os.path.join(s.VENV, "lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-v9.exe"), "w").close()
        elif args[0] == "-c":
            out = "9.0 " + ("cuda" if box.cuda else "cpu")
        return SimpleNamespace(returncode=int(box.fail(args)), stdout=out, stderr="DLL load failed: 找不到指定的模組")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(s.shutil, "disk_usage", lambda p: SimpleNamespace(free=box.__dict__.get("free", 100e9)))
    box.s = s
    return box


def installs(box):
    return [a for a in box.calls if a[:2] == ["pip", "install"]]


def test_without_a_graphics_card(pc, capsys):
    pc.cuda = False
    assert pc.s.main() == 0
    text = capsys.readouterr().out
    assert "沒有找到 NVIDIA 顯卡" in text and len(installs(pc)) == 1 and "--torch-backend" not in installs(pc)[0]
    assert pc.calls[-1][:4] == ["-m", "pickleball_analyzer", "mark", "--folder"] and os.path.isfile(os.path.join(pc.s.BIN, "ffmpeg"))
    assert pc.s.main() == 0 and len(installs(pc)) == 1  # 第二次打開：不用再裝


def test_with_a_graphics_card(pc, capsys):
    pc.card = "NVIDIA GeForce RTX 4060 Laptop GPU, 8188\n"
    assert pc.s.card() == ("NVIDIA GeForce RTX 4060 Laptop GPU", 8188) and pc.s.main() == 0
    assert "RTX 4060 Laptop GPU（8 GB）" in capsys.readouterr().out and installs(pc)[0][-2:] == ["--torch-backend", "auto"]
    pc.card = ""  # 換了一台沒有顯卡的電腦：重新裝
    assert pc.s.main() == 0 and len(installs(pc)) == 2


def test_an_old_driver_falls_back_to_the_processor(pc, capsys):
    pc.card, pc.cuda, pc.fail = "NVIDIA GeForce GTX 960, 2048", False, lambda a: "--torch-backend" in a
    assert pc.s.main() == 0 and len(installs(pc)) == 2 and "目前不能用來分析" in capsys.readouterr().out


@pytest.mark.parametrize("what, fail, free, want", [
    ("沒有網路", lambda a: a[0] == "pip", 100e9, "下載或安裝沒有完成"), ("打不開", lambda a: a[0] == "-c", 100e9, "找不到指定的模組"), ("硬碟滿了", lambda a: False, 1.5e9, "硬碟空間不夠")])
def test_when_it_goes_wrong_it_says_why_and_can_be_tried_again(pc, capsys, what, fail, free, want):
    pc.fail, pc.free = fail, free
    assert pc.s.main() == 1 and want in capsys.readouterr().out and not os.path.exists(pc.s.STAMP)
    assert not any(a[0] == "-m" for a in pc.calls)
    pc.fail, pc.free = lambda a: False, 100e9
    assert pc.s.main() == 0


def test_the_folder_can_be_moved(pc, tmp_path):
    made = lambda: [a[-1] for a in pc.calls if a[0] == "venv"]
    assert pc.s.main() == 0 and len(made()) == 1
    os.makedirs(tmp_path / "搬到這裡")
    shutil.move(pc.s.APP, tmp_path / "搬到這裡" / "app")
    pc.place(tmp_path / "搬到這裡")
    assert os.path.isfile(pc.s.PY) and pc.s.main() == 0  # 檔案都在，但位置不一樣了：重做
    assert len(made()) == 2 and made()[1] == pc.s.VENV != made()[0] and pc.s.main() == 0 and len(made()) == 2


def test_a_half_finished_installation_goes_on(pc):
    pc.fail = lambda a: a[0] == "pip"
    assert pc.s.main() == 1
    pc.fail = lambda a: False
    assert pc.s.main() == 0 and len([a for a in pc.calls if a[0] == "venv"]) == 1  # Python 已經裝好，不重來


def test_an_update_never_touches_the_marks(pc):
    src = os.path.join(pc.s.APP, "samples", "s1")
    os.makedirs(src)
    with open(os.path.join(src, "marks.json"), "w") as f:
        f.write("軟體的")
    pc.s.main()
    mine = os.path.join(pc.s.MATCHES, "s1", "marks.json")
    assert open(mine).read() == "軟體的"
    with open(mine, "w") as f:
        f.write("我改的")
    pc.s.main()
    assert open(mine).read() == "我改的"
    os.makedirs(os.path.join(pc.s.MATCHES, "已刪除"))
    os.rename(os.path.join(pc.s.MATCHES, "s1"), os.path.join(pc.s.MATCHES, "已刪除", "s1"))
    pc.s.main()
    assert not os.path.exists(mine)  # 刪掉的不會自己跑回來


def test_the_batch_file_is_what_windows_expects():
    raw = open(os.path.join(HERE, "start.bat"), "rb").read()
    assert raw.count(b"\n") == raw.count(b"\r\n") and not raw.startswith(b"\xef\xbb\xbf")
    lines = raw.decode("utf-8").split("\r\n")
    assert lines[:2] == ["@echo off", "chcp 65001 >nul"] and all(q.isascii() or q.startswith("echo") for q in lines)


def test_the_package(tmp_path, monkeypatch):
    p = load("pack")
    monkeypatch.setattr(p, "uv_exe", lambda: {"app/uv.exe": b"MZ"})
    models, match = tmp_path / "models", tmp_path / "0101-000000-abcd"
    for d in (models, match, match / "look"):
        d.mkdir()
    for n in p.MODELS:
        (models / n).write_bytes(b"x")
    (tmp_path / "s.mp4").write_bytes(b"video")
    (match / "look" / "key.json").write_text("{}")
    auto = {"serve": {"v": "A", "c": "高"}, "start": {"v": 1.0, "c": "高"}, "end": {"v": 5.0, "c": "高"}}
    (match / "found.json").write_text(json.dumps({"rallies": [{"id": "r1", "auto": auto, "shots": []}], "about": {"version": "1", "video": {"name": "s.mp4", "bytes": 5}}, "teams": {}}))
    (match / "match.json").write_text(json.dumps({"id": "0101-000000-abcd", "title": "範例", "source": "/home/me/s.mp4", "file": str(tmp_path / "s.mp4"), "state": "done"}))
    (match / "marks.json").write_text(json.dumps({"rallies": [{"id": "r1", "mine": {"serve": "B"}}]}))
    p.pack(str(tmp_path / "w.zip"), str(models), [(str(match), None, "https://example.com/v")])
    z = zipfile.ZipFile(tmp_path / "w.zip")
    get = lambda n: z.read(f"{p.TOP}/{n}")
    names = {n.split("/", 1)[1] for n in z.namelist()}
    assert {"開始標記.bat", "請先看.txt", "app/start.py", "app/requirements.txt", "app/uv.exe", "app/models/ball_eye.npz", "app/pickleball_analyzer/web/mark.js", "app/pickleball_analyzer/study.py"} <= names
    assert not any("__pycache__" in n or n.endswith("pickleball_analyzer/ball_eye.npz") for n in names)
    s = "app/samples/0101-000000-abcd/"
    m, sheet = json.loads(get(s + "match.json")), json.loads(get(s + "marks.json"))
    assert m["tuned"] is True and not m.get("note") and m["file"] == "video.mp4" and m["source"] == "https://example.com/v" and get(s + "video.mp4") == b"video"
    assert sheet["rallies"][0]["auto"] == auto and not sheet["rallies"][0]["mine"] and "/home/me" not in "".join(get(n).decode("utf-8", "ignore") for n in names if n.endswith(".json"))
    assert get("請先看.txt").startswith(b"\xef\xbb\xbf") and b"\r\n" in get("請先看.txt")
