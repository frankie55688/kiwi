"""網頁服務：工作流程、權限、Range、路徑檢查。分析本身換成假的，所以很快。"""
import http.client
import json
import os
import shutil
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from pickleball_analyzer import serve as S

APP = {"X-App": "pickle.replay"}


@pytest.fixture
def web(tmp_path, monkeypatch):
    """起一個真的伺服器；分析行程換成馬上完成（檔名含 bad 時失敗、含 slow 時要等取消）。"""
    def run(self, job):
        assert os.path.isfile(self.path(job.id, job.file))
        self._progress(job, "pose", 0.5)
        if "slow" in job.title:
            while job.state == "running":
                time.sleep(0.01)
            return
        if "bad" in job.title:
            raise RuntimeError("找不到球場")
        with open(self.path(job.id, "shots.csv"), "w") as f:
            f.write("rally,n\n1,1\n")
        if job.parent and self.make:
            with open(self.path(job.id, "replay.json"), "w") as f:
                json.dump(self.make(job), f)
        self.set(job, state="done", progress=1.0, ended=time.time(), result={"rallies": 1, "shots": 3})

    monkeypatch.setattr(S.Jobs, "make", None, raising=False)  # 長影片裡的一段：假的分析結果
    monkeypatch.setattr(S.Jobs, "_run", run)

    class Handler(S.Handler):
        jobs = S.Jobs(str(tmp_path / "replays"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request(method, path, body, {"Host": host or f"localhost:{server.server_port}", **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    call.handler = Handler
    yield call
    server.shutdown()
    server.server_close()


def upload(call, name="match.mp4", content=b"0123456789", **headers):
    status, _, body = call("POST", "/api/upload", content, {**APP, "X-File-Name": name, **headers})
    return status, json.loads(body)


def wait(call, job_id, *states):
    for _ in range(300):
        job = json.loads(call("GET", f"/api/jobs/{job_id}")[2])
        if job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(job)


def test_upload_runs_and_serves_the_result(web):
    status, job = upload(web)
    assert status == 201
    done = wait(web, job["id"], "done", "error")
    assert done["state"] == "done" and done["result"]["shots"] == 3 and done["progress"] == 1.0
    status, head, body = web("GET", f"/r/{job['id']}/shots.csv")
    assert status == 200 and "attachment" in head["Content-Disposition"] and body.startswith(b"rally")
    assert [j["id"] for j in json.loads(web("GET", "/api/jobs")[2])["jobs"]] == [job["id"]]


def test_video_ranges(web):
    """Safari 播放影片一定會用 Range。"""
    _, job = upload(web)
    path = f"/r/{job['id']}/video"
    status, head, body = web("GET", path, headers={"Range": "bytes=2-5"})
    assert (status, body, head["Content-Range"]) == (206, b"2345", "bytes 2-5/10")
    assert web("GET", path, headers={"Range": "bytes=-3"})[2] == b"789"
    assert web("GET", path, headers={"Range": "bytes=50-"})[0] == 416
    status, head, body = web("HEAD", path)
    assert status == 200 and head["Content-Length"] == "10" and body == b""


def test_failure_message_retry_cancel_and_delete(web):
    _, job = upload(web, "bad.mp4")
    failed = wait(web, job["id"], "error", "done")
    assert failed["state"] == "error" and "找不到球場" in failed["message"]
    assert web("POST", f"/api/jobs/{job['id']}/retry", b"{}", APP)[0] == 200
    wait(web, job["id"], "error")
    _, slow = upload(web, "slow.mp4")
    wait(web, slow["id"], "running")
    web("POST", f"/api/jobs/{slow['id']}/cancel", b"{}", APP)
    assert wait(web, slow["id"], "canceled")["state"] == "canceled"
    folder = web.handler.jobs.path(slow["id"])
    assert os.path.isdir(folder)
    web("POST", f"/api/jobs/{slow['id']}/delete", b"{}", APP)
    assert not os.path.exists(folder) and web("GET", f"/api/jobs/{slow['id']}")[0] == 404


def test_frame_by_frame_player_is_served(web):
    """畫面和數據要對得上，結果頁得拿得到逐格放映的解碼端。"""
    status, head, body = web("GET", "/static/player.js")
    assert status == 200 and head["Content-Type"].startswith("text/javascript") and len(body) > 100_000 and b"Mediabunny (MPL-2.0)" in body[:200]


def test_bad_requests(web):
    assert upload(web, "notes.txt")[0] == 415
    assert upload(web, **{"X-Start": "9:99:99:99"})[0] == 400
    assert web("POST", "/api/jobs", json.dumps({"url": "不是連結"}), APP)[0] == 400
    assert web("POST", "/api/jobs", b"{", APP)[0] == 400


def test_paths_cannot_escape(web):
    _, job = upload(web, "../../evil.mp4")
    assert os.path.dirname(os.path.realpath(web.handler.jobs.path(job["id"], json.loads(web("GET", f"/api/jobs/{job['id']}")[2])["file"]))) \
        .startswith(os.path.realpath(web.handler.jobs.root))
    for path in ("/static/../serve.py", "/r/%2e%2e/job.json", f"/r/{job['id']}/%2e%2e%2f%2e%2e%2fjob.json", f"/r/{job['id']}/job.json", "/etc/passwd"):
        assert web("GET", path)[0] == 404


def test_other_sites_cannot_drive_it(web):
    assert web("GET", "/api/jobs", host="evil.example")[0] == 403  # DNS rebinding
    assert web("POST", "/api/upload", b"x", {"X-File-Name": "a.mp4"})[0] == 403  # 沒有自訂標頭：跨站表單


def test_phone_needs_the_key(web):
    web.handler.key = "secret-key"
    host = "192.168.1.5:8000"
    assert web("GET", "/", host=host)[0] == 403
    assert web("GET", "/?k=wrong", host=host)[0] == 403
    status, head, _ = web("GET", "/?k=secret-key", host=host)
    assert status == 200 and "HttpOnly" in head["Set-Cookie"] and "SameSite=Strict" in head["Set-Cookie"]
    assert web("GET", "/api/jobs", headers={"Cookie": "k=secret-key"}, host=host)[0] == 200
    assert web("GET", "/api/jobs", headers={"Cookie": "k=nope"}, host=host)[0] == 403


def test_interrupted_jobs_are_reported_after_a_restart(tmp_path):
    root = tmp_path / "replays"
    (root / "0101-000000-abc").mkdir(parents=True)
    (root / "0101-000000-abc" / "job.json").write_text(json.dumps({"id": "0101-000000-abc", "title": "t", "source": "file", "state": "running"}))
    (root / "broken").mkdir()
    (root / "broken" / "job.json").write_text("{")
    jobs = S.Jobs(str(root))
    assert list(jobs.jobs) == ["0101-000000-abc"] and jobs.jobs["0101-000000-abc"].state == "error"


def test_phone_key_survives_restarts(tmp_path):
    assert S.access_key(str(tmp_path)) == S.access_key(str(tmp_path))
    if os.name != "nt":
        assert os.stat(tmp_path / ".access-key").st_mode & 0o077 == 0


@pytest.fixture
def real(tmp_path):
    """真的子行程，不換成假的。"""
    class Handler(S.Handler):
        jobs = S.Jobs(str(tmp_path / "replays"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        c.request(method, path, body, {"Host": f"localhost:{server.server_port}", **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    call.handler = Handler
    yield call
    server.shutdown()
    server.server_close()


def settle(call, job_id, *states):
    for _ in range(1500):
        job = json.loads(call("GET", f"/api/jobs/{job_id}")[2])
        if job["state"] in states:
            return job
        time.sleep(0.04)
    raise AssertionError(job)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="需要 ffmpeg")
def test_long_video_asks_which_rally(real, tmp_path):
    """長影片：先列出回合等人選；選了才分析那一段，而且同一段不會算兩次。"""
    import wave

    import numpy as np
    from noise import RATE, Hall

    hall = Hall(100, seed=1)
    truth = [hall.rally(8, 12), hall.rally(48, 9), hall.rally(78, 7)]
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes((np.clip(0.5 * hall.x, -1, 1) * 32767).astype("<i2").tobytes())
    video = tmp_path / "match.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=10:d=100", "-i", str(tmp_path / "a.wav"), "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-b:a", "160k", str(video)], check=True)
    status, job = upload(real, "match.mp4", video.read_bytes())
    assert status == 201
    asked = settle(real, job["id"], "choose", "error", "done")
    assert asked["state"] == "choose" and abs(asked["length"] - 100) < 1 and asked["full"] and not asked["deaf"]
    got = asked["rallies"]
    assert len(got) == 3 and all(g["start"] <= t[0] and g["end"] >= t[-1] for g, t in zip(got, truth))
    row = json.loads(real("GET", "/api/jobs")[2])["jobs"][0]
    assert row["rallies"] == 3 and 0 < row["still"] < 100
    status, head, body = real("GET", f"/r/{job['id']}/at-50000.jpg?h=90")
    assert status == 200 and head["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"

    pick = lambda body: real("POST", f"/api/jobs/{job['id']}/pick", json.dumps(body), APP)
    assert pick({"start": 5})[0] == 400 and pick({"start": 500, "end": 520})[0] == 400 and pick({"start": 9, "end": 5})[0] == 400
    span = {"start": got[1]["start"], "end": got[1]["end"]}
    status, _, body = pick(span)
    part = json.loads(body)
    assert status == 201 and part["parent"] == job["id"] and json.loads(pick(span)[2])["id"] == part["id"]
    folder = real.handler.jobs.path
    assert os.path.samefile(folder(job["id"], asked["file"]), folder(part["id"], part["file"]))  # 共用同一個檔案
    ended = settle(real, part["id"], "error", "done")  # 測試圖案裡沒有球場
    assert ended["state"] == "error" and "球場" in ended["message"], ended["message"]
    again = json.loads(pick(span)[2])
    assert again["id"] != part["id"] and [p["id"] for p in json.loads(real("GET", f"/api/jobs/{job['id']}")[2])["parts"]] == [again["id"]]  # 沒成功的重來一次，不會留兩筆
    real("POST", f"/api/jobs/{job['id']}/delete", b"{}", APP)
    assert not os.path.exists(folder(job["id"])) and not os.path.exists(folder(again["id"])) and json.loads(real("GET", "/api/jobs")[2])["jobs"] == []  # 選出來的那些段一起刪


def test_link_goes_to_the_worker(web, monkeypatch, tmp_path):
    """貼連結：網址、範圍原封不動交給分析行程；子行程說的話會更新紀錄。"""
    monkeypatch.undo()
    monkeypatch.setattr(S.sys, "executable", str(tmp_path / "fake"))
    (tmp_path / "fake").write_text(f"""#!/bin/sh
printf '%s\\n' "$@" > {tmp_path}/args
echo '{S.MARK}{{"long": 2763, "title": "Final"}}'
echo '{S.MARK}{{"stage": "download", "f": 0.5}}'
echo '{S.MARK}{{"choose": {{"file": "'$6'/video/a.mp4", "full": false, "length": 2763, "rallies": [{{"start": 1, "end": 9, "first": 2, "last": 8, "hits": 5}}], "deaf": "", "at": 83}}}}'
""")
    os.chmod(tmp_path / "fake", 0o755)
    url = "https://example.com/watch?v=abc&t=83"
    job = json.loads(web("POST", "/api/jobs", json.dumps({"url": f"看這個 {url}"}), APP)[2])
    asked = wait(web, job["id"], "choose", "error")
    args = (tmp_path / "args").read_text().split("\n")
    assert args[3] == url and "--ask" in args and not any(a.startswith(("--start", "--end")) for a in args)
    assert (asked["title"], asked["file"], asked["full"], asked["at"]) == ("Final", os.path.join("video", "a.mp4"), False, 83)
    part = json.loads(web("POST", f"/api/jobs/{job['id']}/pick", json.dumps({"start": 1, "end": 9}), APP)[2])
    wait(web, part["id"], "error", "choose", "done")
    args = (tmp_path / "args").read_text().split("\n")
    assert part["file"] == "" and args[3] == url and "--start=1.0" in args and "--end=9.0" in args and "--ask" not in args  # 小檔不夠清楚：重新下載那一段


def long_job(web, spans, **values):
    """一支已經找好回合的長影片。"""
    jobs = web.handler.jobs
    job = jobs.new(title="決賽", source="file", file="video.mp4")
    with open(jobs.path(job.id, "video.mp4"), "wb") as f:
        f.write(b"0123456789")
    jobs.set(job, state="choose", length=spans[-1][1] + 5, rallies=[{"start": a, "end": b, "first": a + 1, "last": b - 1, "hits": n} for a, b, n in spans], **values)
    return job


@pytest.fixture(scope="module")
def match3():
    """模擬的三個回合，各自單獨分析。→ (每一段的結果, [(起, 迄, 拍數)])"""
    from test_match import analysis

    from pickleball_analyzer.synthetic import simulate_tracks

    d = simulate_tracks(4021, n_rallies=3, foot_noise=0.0)
    fps, n, same = d["fps"], len(d["traj"]), {1: 1, 2: 2, 3: 3, 4: 4}
    cuts = [(max(0, int((r["t0"] - 1.2) * fps)), min(n, int((r["t1"] + 1.0) * fps))) for r in d["gt"]["rallies"]]
    parts = [analysis(d, a, b, same) for a, b in cuts]
    return parts, [(p["meta"]["source"]["start_s"], round(b / fps, 3), len(p["rallies"][0]["shots"])) for p, (_, b) in zip(parts, cuts)]


@pytest.fixture
def film(match3, monkeypatch):
    parts, spans = match3
    monkeypatch.setattr(S.Jobs, "make", lambda self, job: parts[min(range(3), key=lambda i: abs(spans[i][0] - job.start))])
    return match3


def test_whole_match_one_after_another(web, film, monkeypatch):
    """分析全部：一個接一個；做好的隨時可以合起來看；自己點的先做；停下來之後做好的都還在。"""
    parts, spans = film
    order, run = [], S.Jobs._run
    gate = threading.Semaphore(0)

    def slowly(self, job):
        order.append(job.start)
        gate.acquire(timeout=20)
        return run(self, job)

    monkeypatch.setattr(S.Jobs, "_run", slowly)
    job = long_job(web, spans)
    get = lambda: json.loads(web("GET", f"/api/jobs/{job.id}")[2])
    act = lambda what, body=b"{}": web("POST", f"/api/jobs/{job.id}/{what}", body, APP)

    def until(ok):
        for _ in range(500):
            if ok(d := get()):
                return d
            time.sleep(0.02)
        raise AssertionError(d)

    assert web("GET", f"/r/{job.id}/")[0] == 404  # 還沒有東西可以看
    status, _, body = act("all")
    assert status == 200 and json.loads(body)["whole"]
    until(lambda d: [p["state"] for p in d["parts"]] == ["running"])
    assert act("pick", json.dumps({"start": spans[2][0], "end": spans[2][1]}).encode())[0] == 201  # 自己先想看第三個
    gate.release()
    d = until(lambda d: sorted(p["state"] for p in d["parts"]) == ["done", "running"])
    assert [round(t, 2) for t in order] == [round(spans[0][0], 2), round(spans[2][0], 2)]
    page = web("GET", f"/r/{job.id}/")[2].decode()
    assert '"video": "video"' in page and f'"back": "/#{job.id}"' in page and '"have": 1' in page and '"player": "/static/player.js"' in page
    gate.release()
    until(lambda d: sum(p["state"] == "done" for p in d["parts"]) == 2 and any(p["state"] == "running" for p in d["parts"]))
    assert json.loads(act("stop")[2])["whole"] is False  # 第二個做到一半：停下來
    gate.release()
    d = until(lambda d: all(p["state"] == "done" for p in d["parts"]))
    assert len(d["parts"]) == 2
    got = json.loads(web("GET", f"/r/{job.id}/replay.json")[2])
    assert len(got["rallies"]) == 2 and got["meta"]["match"]["found"] == 3 and [p["order"] for p in got["meta"]["match"]["parts"]] == [0, 2]
    act("all"), gate.release()
    d = until(lambda d: not d["whole"])
    assert [p["state"] for p in d["parts"]] == ["done"] * 3 and len(order) == 4  # 做過的不重做
    got = json.loads(web("GET", f"/r/{job.id}/replay.json")[2])
    assert [len(r["shots"]) for r in got["rallies"]] == [n for *_, n in spans]
    for q, p, (a, *_) in zip(got["rallies"], parts, spans):  # 時間換成整支影片的
        assert [s["t"] for s in q["shots"]] == pytest.approx([s["t"] + a for s in p["rallies"][0]["shots"]], abs=0.002)
    rows = json.loads(web("GET", "/api/jobs")[2])["jobs"]
    assert len(rows) == 2 and rows[-1]["id"] == job.id and len(rows[-1]["parts"]) == 3  # 清單上一支影片一筆，加上最後做完的那一段
    assert web("GET", f"/r/{job.id}/shots.csv")[2].decode("utf-8-sig").count("\n") == 1 + sum(n for *_, n in spans)


def test_whole_match_skips_failures_and_retries_them(web, film, monkeypatch):
    """有一個回合分析不出來：跳過，繼續下一個；再按一次只重試失敗的。"""
    _, spans = film
    run, tries = S.Jobs._run, []

    def flaky(self, job):
        tries.append(round(job.start, 2))
        if abs(job.start - spans[1][0]) < 0.1 and tries.count(round(job.start, 2)) == 1:
            raise RuntimeError("找不到球場")
        return run(self, job)

    monkeypatch.setattr(S.Jobs, "_run", flaky)
    job = long_job(web, spans)
    get = lambda: json.loads(web("GET", f"/api/jobs/{job.id}")[2])

    def finish():
        web("POST", f"/api/jobs/{job.id}/all", b"{}", APP)
        for _ in range(500):
            if not (d := get())["whole"]:
                return [p["state"] for p in d["parts"]]
            time.sleep(0.02)

    assert finish() == ["done", "error", "done"]
    assert [bool(p["message"]) for p in get()["parts"]] == [False, True, False]  # 頁面要能說為什麼
    assert finish() == ["done"] * 3 and len(tries) == 4
    assert web("POST", f"/api/jobs/{upload(web)[1]['id']}/all", b"{}", APP)[0] == 400  # 不是長影片


def test_whole_match_goes_on_after_a_restart(tmp_path, monkeypatch):
    """整場分析到一半，服務被關掉：重開之後接著做。"""
    seen = []
    monkeypatch.setattr(S.Jobs, "_run", lambda self, job: (seen.append(job.start), self.set(job, state="done", result={"rallies": 1, "shots": 3})))
    rally = lambda a: {"start": a, "end": a + 8, "first": a, "last": a + 7, "hits": 6}
    for name, d in (("0101-000000-aaa", {"state": "choose", "whole": True, "length": 90, "rallies": [rally(5), rally(30), rally(60)]}),
                    ("0101-000001-bbb", {"state": "done", "parent": "0101-000000-aaa", "start": 5, "end": 13, "result": {"rallies": 1, "shots": 6}}),
                    ("0101-000002-ccc", {"state": "running", "parent": "0101-000000-aaa", "start": 30, "end": 38})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "job.json").write_text(json.dumps({"id": name, "title": "t", "source": "file", **d}))
    jobs = S.Jobs(str(tmp_path))
    for _ in range(300):
        if not jobs.jobs["0101-000000-aaa"].whole:
            break
        time.sleep(0.02)
    assert seen == [30, 60] and [j.state for j in jobs.parts(jobs.jobs["0101-000000-aaa"])] == ["done"] * 3
