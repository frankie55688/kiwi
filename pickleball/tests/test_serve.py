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
        self.set(job, state="done", progress=1.0, result={"rallies": 1, "shots": 3})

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
    real("POST", f"/api/jobs/{job['id']}/delete", b"{}", APP)
    assert os.path.isfile(folder(part["id"], part["file"]))  # 刪掉長影片，選出來的那一段還能看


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
