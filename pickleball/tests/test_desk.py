"""標記工具的伺服器：真的開起來，加一場合成的比賽，等它切好，改幾格，關掉再開。"""
import http.client
import json
import shutil
import threading
import time
from urllib.parse import quote

import cv2
import pytest

pytest.importorskip("PIL")
openpyxl = pytest.importorskip("openpyxl")
if shutil.which("ffmpeg") is None:
    pytest.skip("沒有 ffmpeg", allow_module_level=True)

from broadcast import make  # noqa: E402

from pickleball_analyzer import marks  # noqa: E402
from pickleball_analyzer.desk import Desk, Page  # noqa: E402
from pickleball_analyzer.serve import Server  # noqa: E402
from pickleball_analyzer.stamp import code  # noqa: E402


class Client:
    def __init__(self, folder):
        self.desk = Desk(str(folder))
        self.server = Server(("127.0.0.1", 0), type("P", (Page,), {"desk": self.desk}))
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def raw(self, method, path, body=None, **head):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, body, {"X-App": "pickle.replay", **{k.replace("_", "-"): v for k, v in head.items()}} if method == "POST" else {k.replace("_", "-"): v for k, v in head.items()})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data

    def get(self, path):
        r, data = self.raw("GET", path)
        assert r.status == 200, (r.status, data[:200])
        return json.loads(data)

    def post(self, path, value=None, status=200):
        r, data = self.raw("POST", path, json.dumps(value or {}).encode())
        assert r.status == status, (r.status, data.decode()[:200])
        return json.loads(data)

    def wait(self, i, seconds=90):
        for _ in range(seconds * 5):
            m = self.get(f"/api/m/{i}")
            if m["match"]["state"] not in ("queued", "running"):
                return m
            time.sleep(0.2)
        raise AssertionError(m["match"])

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("desk")
    return d, make(d / "我的 比賽.mp4", n=6, seed=11)


def test_from_a_video_file_to_a_marked_table(made):
    d, truth = made
    c = Client(d / "matches")
    c.post("/api/matches", {"source": "沒有這個檔.mp4"}, 400)
    i = c.post("/api/matches", {"source": f'"{d / "我的 比賽.mp4"}"'}, 201)["id"]  # Windows「複製為路徑」會加引號
    m = c.wait(i)
    assert m["match"]["state"] == "done", m["match"]
    rows = m["sheet"]["rallies"]
    assert m["match"]["title"] == "我的 比賽" and len(rows) == len(truth)
    assert [r["final"]["serve"] for r in rows] == ["AB"[q["row"]] for q in truth]

    assert m["match"]["fresh"]  # 還沒看過軟體的答案：打開之前會先問要不要做信度
    a, b = rows[0]["id"], rows[1]["id"]
    s = c.post(f"/api/m/{i}/edit", {"ops": [{"do": "set", "id": a, "field": "third", "value": "抽球"}, {"do": "state", "id": a, "state": "done"}, {"do": "place", "place": {"id": b}}]})
    assert s["sheet"]["rallies"][0]["final"]["third"] == "抽球" and s["match"]["seen"] == 1 and not s["match"]["fresh"]
    c.post(f"/api/m/{i}/edit", {"ops": [{"do": "set", "id": a, "field": "third", "value": "亂寫"}]}, 400)
    r, data = c.raw("GET", f"/m/{i}/video", Range="bytes=0-99")
    assert r.status == 206 and len(data) == 100
    r, data = c.raw("GET", f"/m/{i}/sheet.xlsx")
    assert r.status == 200 and data[:2] == b"PK"
    c.close()

    c = Client(d / "matches")  # 關掉再開：接著做
    m = c.get(f"/api/m/{i}")
    assert m["sheet"]["place"] == {"id": b} and m["sheet"]["rallies"][0]["mine"] == {"third": "抽球"}
    assert m["match"]["outdated"] is False
    c.desk.sheet(c.desk.matches[i])["about"]["code"] = "舊版"  # 程式更新了，這一場是以前算的
    assert c.get("/api/matches")["matches"][0]["outdated"] is True
    c.post(f"/api/m/{i}/start")  # 重新分析，自己標的不會不見
    m = c.wait(i)
    assert m["match"]["state"] == "done" and m["sheet"]["rallies"][0]["mine"] == {"third": "抽球"} and m["match"]["outdated"] is False

    # 信度：抽樣 → 隱藏答案 → 標完 → 報告
    assert "已經看過" in c.post("/api/draw", {"ids": [i], "n": len(truth)}, 400)["error"]
    seen = {rows[0]["id"], b}  # 前面改過的、翻到過的那兩分，軟體的答案已經看過了，不能抽
    draw = c.post("/api/draw", {"ids": [i], "n": 3, "seed": 7})
    now = c.get(f"/api/m/{i}")["sheet"]
    assert draw == {"seed": 7, "n": 3, "of": len(truth) - len(seen), "skipped": len(seen)} and len(now["sample"]["ids"]) == 3 and not seen & set(now["sample"]["ids"])
    assert now["blind"] and now["place"]["id"] == now["sample"]["ids"][0] and now["place"]["filter"] == "sample"  # 打開就能標，不會先看到軟體的答案
    for k in c.get(f"/api/m/{i}")["sheet"]["sample"]["ids"]:
        q = truth[[r["id"] for r in rows].index(k)]
        s = c.post(f"/api/m/{i}/edit", {"ops": [{"do": "blind", "on": True}, {"do": "set", "id": k, "field": "serve", "value": "AB"[q["row"]]}, {"do": "state", "id": k, "state": "done"}]})
    c.post("/api/draw", {"ids": [i], "n": 2}, 400)  # 開始標了就不能重抽
    rep = c.get(f"/api/report?{i}")
    assert rep["blind"]["fields"]["serve"]["n"] == 3 and rep["blind"]["fields"]["serve"]["agree"] == 1.0

    # 舊標記表（寫的是勝隊、負隊）
    wb = openpyxl.Workbook()
    wb.active.title = "回合記錄"
    wb.active.append(["場次編號", "局", "回合", "發球隊", "得分隊", "總拍數", "第三拍選擇", "備註"])
    for k, q in enumerate(truth, 1):
        wb.active.append(["T1-測試", 1, k, "負勝"[q["row"]] + "隊", "負勝"[q["won"]] + "隊", len(q["hits"]), "吊球", ""])
    wb.save(d / "old.xlsx")
    r, data = c.raw("POST", f"/api/m/{i}/old?{quote('T1')}", (d / "old.xlsx").read_bytes())
    old = json.loads(data)
    assert r.status == 200 and old["swapped"] and old["fields"]["serve"]["agree"] == 1.0 and old["fields"]["winner"]["agree"] == 1.0
    r, _ = c.raw("POST", f"/api/m/{i}/old?S9", (d / "old.xlsx").read_bytes())
    assert r.status == 400
    wb.active.append(["T10-另一場", 1, 1, "勝隊", "勝隊", 3, "吊球", ""])  # 一個檔案放好幾場：沒說是哪一場，或說得不夠清楚，不可以全部拿來比
    wb.save(d / "all.xlsx")
    for q in ("", "T1"):
        r, data = c.raw("POST", f"/api/m/{i}/old?{q}", (d / "all.xlsx").read_bytes())
        assert r.status == 400 and "2 場（T1-測試、T10-另一場）" in json.loads(data)["error"]
    r, data = c.raw("POST", f"/api/m/{i}/old?{quote('T1-')}", (d / "all.xlsx").read_bytes())
    assert r.status == 200 and json.loads(data)["fields"]["serve"]["n"] == len(truth)

    rep = c.get("/api/report")
    assert rep["old"]["fields"]["serve"]["n"] == len(truth) and rep["tuned"] == {"blind": None, "old": None, "peeked": 0, "teams": {"A": "A 隊", "B": "B 隊"}} and rep["teams"] == {"A": "計分板上面那一隊", "B": "計分板下面那一隊"} and rep["mixed"] is False
    j = c.desk.new("另一場", "x.mp4").id  # 不同版程式算的兩場，不可以合起來看
    assert [q["id"] for q in c.get("/api/report")["matches"]] == [i]  # 還沒有切出任何一分的，不列
    c.desk.sheets[j] = {**json.loads(json.dumps(c.desk.sheet(c.desk.matches[i]))), "about": {"code": "舊版"}}
    assert c.get(f"/api/report?{i},{j}")["mixed"] is True and c.get(f"/api/report?{i}")["mixed"] is False
    shutil.copy(d / "matches" / i / "old.json", d / "matches" / j / "old.json")
    n = lambda q: c.get("/api/report")[q]["fields"]["serve"]["n"]  # noqa: E731
    assert (n("old"), n("blind"), c.get("/api/report")["same"]) == (2 * len(truth), 6, [])
    link = "https://youtu.be/abcdefghij3"
    for q in (i, j):
        c.desk.set(c.desk.matches[q], source=link)
    c.desk.sheet(c.desk.matches[j])["rallies"] = c.desk.sheet(c.desk.matches[j])["rallies"][:2]
    assert (n("old"), n("blind")) == (len(truth), 3) and len(c.get("/api/report")["same"][0]) == 2  # 同一部影片加了兩次：同一分只算一次
    c.post(f"/api/m/{j}/delete")
    c.post(f"/api/m/{i}/tuned", {"on": True})  # 拿來調整過程式的比賽：數字分開放，不和測試的混在一起
    rep = c.get("/api/report")
    assert rep["old"] is rep["blind"] is None and rep["tuned"]["old"]["fields"]["serve"]["n"] == len(truth) and rep["matches"][0]["tuned"]
    c.post(f"/api/m/{i}/tuned", {"on": False})
    assert c.get("/api/matches")["matches"][0]["tuned"] is False
    five = c.desk.new("前五分鐘", "https://www.youtube.com/watch?v=abcdefghij1")
    c.desk.set(five, tuned=True)
    same, other, file = (c.desk.new("", s) for s in ("https://youtu.be/abcdefghij1?si=x&t=12", "https://www.youtube.com/watch?v=abcdefghij2", "x.mp4"))
    assert same.tuned and not other.tuned and not file.tuned  # 調整程式用的那一場，整場加進來也是同一場
    for q in (five, same, other, file):
        c.post(f"/api/m/{q.id}/delete")

    c.post(f"/api/m/{i}/delete")  # 不真的刪：搬走
    assert c.get("/api/matches") == {"matches": []} and (d / "matches" / "已刪除" / i / "marks.json").exists()
    c.close()


@pytest.mark.parametrize("state", ["done", "stopped"])  # stopped：答案附好了，影片還沒放進來
def test_new_answers_from_an_update_are_merged(tmp_path, state):
    """新版換掉 found.json（附的那一場就是這樣更新的）：打開的時候併進標記表，自己標過的還在，舊的答案另外存著。"""
    cell, about = lambda v: {"v": v, "c": "高"}, lambda c, at="早": {"version": "1", "code": c, "models": {}, "video": {"name": "v.mp4", "bytes": 1}, "date": at}
    rally = lambda total: {"id": "r1", "auto": {"start": cell(1.0), "end": cell(9.0), "total": cell(total)}, "shots": [], "looked": True}
    d = tmp_path / "m1"
    d.mkdir()
    sheet = marks.refresh(marks.fresh(), [rally(7)], about("舊"), {})
    sheet["rallies"][0]["mine"] = {"third": "抽球"}
    marks.save(str(d / "marks.json"), sheet)
    (d / "match.json").write_text(json.dumps({"id": "m1", "title": "附的", "source": "", "state": state}))
    write = lambda total, *c: (d / "found.json").write_text(json.dumps({"about": about(*c), "rallies": [rally(total)], "teams": {}, "note": ["提醒"], "length": 10.0, "fps": 60.0}))
    write(8, "新")
    desk = Desk(str(tmp_path))
    got, m = desk.sheet(desk.matches["m1"]), desk.matches["m1"]
    r = got["rallies"][0]
    assert r["auto"]["total"]["v"] == 8 and r["mine"] == {"third": "抽球"} and got["older"][0]["auto"]["r1"]["total"]["v"] == 7 and m.note == ["提醒"]
    assert json.loads((d / "marks.json").read_text())["about"]["code"] == "新"
    write(9, "新")  # 同一份：不重併
    assert Desk(str(tmp_path)).sheet(m)["rallies"][0]["auto"]["total"]["v"] == 8
    write(9, "新", "晚")  # 同一版程式重算過的另一份：要換
    r = Desk(str(tmp_path)).sheet(m)["rallies"][0]
    assert r["auto"]["total"]["v"] == 9 and r["mine"] == {"third": "抽球"}


def test_a_match_that_only_lacks_its_video(made, tmp_path):
    """答案都算好、只差影片的一場（附在 ZIP 裡的整場就是這樣）：可以自己放影片檔，不用重算；不是同一部就不收。"""
    d, truth = made
    cap = cv2.VideoCapture(str(d / "我的 比賽.mp4"))
    length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    cell = lambda v: {"v": v, "c": "高"}  # noqa: E731
    rally = {"id": "r1", "auto": {"start": cell(1.0), "end": cell(9.0), "total": cell(7)}, "shots": [], "looked": True}
    about = {"version": "1", "code": code(), "models": {}, "video": {"link": "abcdefghijk", "name": "從連結下載"}}
    for name, seconds in (("m1", length), ("m2", length + 30)):
        (tmp_path / name).mkdir()
        marks.save(str(tmp_path / name / "marks.json"), marks.refresh(marks.fresh(), [rally], about, {}))
        (tmp_path / name / "found.json").write_text(json.dumps({"about": about, "rallies": [rally], "teams": {}, "length": seconds, "fps": 60.0}))
        (tmp_path / name / "match.json").write_text(json.dumps({"id": name, "title": name, "source": "https://youtu.be/abcdefghijk", "state": "stopped", "length": seconds, "done": 1, "of": 1, "tuned": True}))
    c, data = Client(tmp_path), (d / "我的 比賽.mp4").read_bytes()
    assert c.get("/api/m/m1")["match"]["waiting"] is True and c.raw("GET", "/m/m1/video")[0].status == 404
    r, got = c.raw("POST", "/api/m/m2/video", data, X_File_Name=quote("我的 比賽.mp4"))
    assert r.status == 400 and "不是同一部" in json.loads(got)["error"] and not (tmp_path / "m2" / "video.mp4").exists() and c.get("/api/m/m2")["match"]["waiting"] is True
    r, got = c.raw("POST", "/api/m/m1/video", data, X_File_Name=quote("我的 比賽.mp4"))
    m = json.loads(got)
    assert r.status == 200 and m["state"] == "done" and m["file"] == "video.mp4" and m["waiting"] is False and m["rallies"] == 1
    assert c.raw("GET", "/m/m1/video")[0].status in (200, 206) and c.raw("POST", "/api/m/m1/video", b"x", X_File_Name="a.mp4")[0].status == 409
    c.close()


def test_upload_and_safety(made):
    d, truth = made
    c = Client(d / "up")
    data = (d / "我的 比賽.mp4").read_bytes()
    r, got = c.raw("POST", "/api/upload", data[: len(data) // 2], X_File_Name=quote("半支.mp4"))
    assert r.status == 201
    i = json.loads(got)["id"]
    c.post(f"/api/m/{i}/stop")
    assert c.get(f"/api/m/{i}")["match"]["state"] in ("stopped", "error")
    r, _ = c.raw("POST", "/api/upload", b"x", X_File_Name="a.exe")
    assert r.status == 415
    con = http.client.HTTPConnection("127.0.0.1", c.port, timeout=10)  # 別的網站不能借道
    con.request("POST", f"/api/m/{i}/delete", b"{}")
    assert con.getresponse().status == 403
    con = http.client.HTTPConnection("127.0.0.1", c.port, timeout=10)
    con.request("GET", "/api/matches", headers={"Host": "evil.example"})
    assert con.getresponse().status == 403
    for path in ("/static/../marks.py", "/m/none/", f"/m/{i}/../../x", "/static/desk.py"):
        assert c.raw("GET", path)[0].status == 404
    for path in ("/", f"/m/{i}/", "/static/mark.js", "/static/desk.js"):
        assert c.raw("GET", path)[0].status == 200
    c.close()
