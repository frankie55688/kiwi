"""網頁服務：工作流程、權限、Range、路徑檢查。分析本身換成假的，所以很快。"""
import http.client
import json
import os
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
