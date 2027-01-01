"""Windows 的「開始標記」：安裝的順序、裝到一半、搬家、更新程式時不動到標記。這裡不是 Windows，安裝的動作是假的。"""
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
    """假的電腦：哪些安裝會失敗、硬碟剩多少，都可以改。"""
    s, box = load("start"), SimpleNamespace(fail=lambda a: False, calls=[])

    def place(root):
        app = root / "app"
        for k, v in {"APP": app, "ROOT": root, "MATCHES": root / "matches", "VENV": app / ".venv", "BIN": app / ".venv/bin", "PY": app / ".venv/bin/python",
                     "NEED": app / "requirements.txt", "STAMP": app / ".venv/ready.json", "WHERE": app / ".venv/where.txt"}.items():
            monkeypatch.setattr(s, k, str(v))

    place(tmp_path)
    box.place = place
    os.mkdir(s.APP)
    with open(s.NEED, "w") as f:
        f.write("onnxruntime==9\n")

    def run(cmd, **more):
        assert not more.get("text") and (not more.get("capture_output") or more.get("errors") == "replace")  # 中文 Windows 的編碼不是 UTF-8
        args, out = cmd[1:], ""
        box.calls.append(args)
        if args[0] == "venv":
            shutil.rmtree(s.VENV, ignore_errors=True)
            os.makedirs(s.BIN)
            open(s.PY, "w").close()
            os.makedirs(os.path.join(s.VENV, "lib/site-packages/imageio_ffmpeg/binaries"))
            open(os.path.join(s.VENV, "lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-v9.exe"), "w").close()
        elif args[0] == "-c":
            out = "處理器（ONNX Runtime 9）\n"
        return SimpleNamespace(returncode=int(box.fail(args)), stdout=out, stderr="DLL load failed: 找不到指定的模組")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(s.shutil, "disk_usage", lambda p: SimpleNamespace(free=box.__dict__.get("free", 100e9)))
    box.s = s
    return box


def installs(box):
    return [a for a in box.calls if a[:2] == ["pip", "install"]]


def test_the_first_time_and_the_next_time(pc):
    assert pc.s.main() == 0 and len(installs(pc)) == 1
    assert pc.calls[-1][:4] == ["-m", "pickleball_analyzer", "mark", "--folder"] and os.path.isfile(os.path.join(pc.s.BIN, "ffmpeg"))
    with open(pc.s.STAMP, encoding="utf-8") as f:
        assert json.load(f)["by"] == "處理器（ONNX Runtime 9）"
    assert pc.s.main() == 0 and len(installs(pc)) == 1  # 第二次打開：不用再裝
    with open(pc.s.NEED, "a") as f:
        f.write("numpy==9\n")
    assert pc.s.main() == 0 and len(installs(pc)) == 2  # 新版要的東西不一樣：再裝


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


def test_an_update_never_touches_the_marks(pc, capsys):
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

    def write(folder, by, look, at=""):  # 新版重算過的答案、細看的紀錄
        os.makedirs(os.path.join(folder, "look"), exist_ok=True)
        for name, v in (("found.json", json.dumps({"about": {"code": by, "models": {}, "date": at}, "rallies": []})), (os.path.join("look", look), "x")):
            with open(os.path.join(folder, name), "w") as f:
                f.write(v)
    my, answers = os.path.dirname(mine), lambda d: json.load(open(os.path.join(d, "found.json")))["about"]["code"]
    write(my, "舊", "old.npz")
    write(src, "新", "new.npz")
    pc.s.main()
    assert answers(my) == "新" and os.listdir(os.path.join(my, "look")) == ["new.npz"] and open(mine).read() == "我改的"  # 答案換新的，標過的還在
    write(src, "更新", "newer.npz")
    copy, shutil.copyfile = shutil.copyfile, lambda *a, **k: (_ for _ in ()).throw(PermissionError("被別的程式佔住"))
    try:
        assert pc.s.main() == 0 and answers(my) == "新" and "下次打開會再試" in capsys.readouterr().out  # 換不成也打得開
    finally:
        shutil.copyfile = copy
    pc.s.main()
    assert answers(my) == "更新"
    write(my, "更新", "again.npz")
    n = len(os.listdir(os.path.join(my, "look")))
    pc.s.main()
    assert n == len(os.listdir(os.path.join(my, "look")))  # 同一版：不動
    looks = lambda: os.listdir(os.path.join(my, "look"))  # noqa: E731
    write(src, "更新", "redone.npz", "2026-12-28 02:30")
    pc.s.main()
    assert "redone.npz" in looks() and "again.npz" not in looks()  # 同一版程式又重算了一次：附的比較新，換
    write(my, "更新", "own.npz", "2026-12-28 10:40")
    with open(os.path.join(src, "names.json"), "w") as f:  # 新版多附了兩隊的名字：以前放過的也補上
        f.write("名字")
    pc.s.main()
    assert "own.npz" in looks()  # 在自己的電腦重算過的比較新：留著
    assert open(os.path.join(my, "names.json")).read() == "名字" and open(mine).read() == "我改的" and not [f for f in os.listdir(my) if f.endswith(".part")]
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
    (match / "names.json").write_text(json.dumps({"A": "Alex Rivera / Sam Okafor", "B": "Kit Moreau / Lee Tanaka"}))
    p.pack(str(tmp_path / "w.zip"), str(models), [(str(match), None, "https://example.com/v")])
    old = json.loads((match / "found.json").read_text())
    with pytest.raises(SystemExit):  # 還沒算完的，不能只附結果
        p.pack(str(tmp_path / "x.zip"), str(models), [], [(str(match), "https://youtu.be/abcdefghijk")])
    (match / "found.json").write_text(json.dumps({**old, "rallies": [{**old["rallies"][0], "looked": True}], "about": {**old["about"], "code": p.code()}}))
    (match / "old.json").write_text(json.dumps([{"game": 1, "n": 1, "total": 5}]))
    p.pack(str(tmp_path / "l.zip"), str(models), [], [(str(match), "https://youtu.be/abcdefghijk")])
    info = (match / "match.json").read_text()
    (match / "match.json").write_text(json.dumps({**json.loads(info), "tuned": False}))  # 測試用的比賽：不能標成拿來調整程式的
    p.pack(str(tmp_path / "t.zip"), str(models), [], [(str(match), "https://youtu.be/abcdefghijk")])
    assert json.loads(zipfile.ZipFile(tmp_path / "t.zip").read(f"{p.TOP}/app/samples/0101-000000-abcd/match.json"))["tuned"] is False
    (match / "match.json").write_text(info)
    (match / "old.json").unlink()
    z = zipfile.ZipFile(tmp_path / "l.zip")
    assert json.loads(z.read(f"{p.TOP}/app/samples/0101-000000-abcd/old.json"))[0]["total"] == 5
    m, got, names = (json.loads(z.read(f"{p.TOP}/app/samples/0101-000000-abcd/{n}.json")) for n in ("match", "found", "names"))
    assert names["B"] == "Kit Moreau / Lee Tanaka"
    assert not any(n.endswith(".mp4") for n in z.namelist()) and m["tuned"] is True and m["file"] == "" and m["state"] == "stopped" and m["source"].endswith("abcdefghijk") and "只差影片" in m["message"]
    assert got["about"]["video"]["link"] == "abcdefghijk" and "s.mp4" not in json.dumps(got)
    (match / "found.json").write_text(json.dumps({**old, "about": {**old["about"], "code": "舊版"}}))
    with pytest.raises(SystemExit):  # 附的答案一定要是同一版程式算的
        p.pack(str(tmp_path / "x.zip"), str(models), [(str(match), None, None)])
    z = zipfile.ZipFile(tmp_path / "w.zip")
    get = lambda n: z.read(f"{p.TOP}/{n}")
    names = {n.split("/", 1)[1] for n in z.namelist()}
    assert {"開始標記.bat", "請先看.txt", "app/start.py", "app/requirements.txt", "app/uv.exe", "app/models/ball_eye.npz", "app/pickleball_analyzer/web/mark.js", "app/pickleball_analyzer/study.py"} <= names
    assert not any("__pycache__" in n or n.endswith("pickleball_analyzer/ball_eye.npz") for n in names)
    s = "app/samples/0101-000000-abcd/"
    m, sheet = json.loads(get(s + "match.json")), json.loads(get(s + "marks.json"))
    assert json.loads(get(s + "names.json"))["A"] == "Alex Rivera / Sam Okafor"
    assert m["tuned"] is True and not m.get("note") and m["file"] == "video.mp4" and m["source"] == "https://example.com/v" and get(s + "video.mp4") == b"video"
    assert sheet["rallies"][0]["auto"] == auto and not sheet["rallies"][0]["mine"] and "/home/me" not in "".join(get(n).decode("utf-8", "ignore") for n in names if n.endswith(".json"))
    assert get("請先看.txt").startswith(b"\xef\xbb\xbf") and b"\r\n" in get("請先看.txt")
