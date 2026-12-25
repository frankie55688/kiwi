"""網頁服務：在手機或電腦的瀏覽器貼上影片連結、或上傳影片，看著進度跑完，直接打開疊好數據的影片。

  python -m pickleball_analyzer serve          # 只有這台電腦能開
  python -m pickleball_analyzer serve --lan    # 同一個 Wi-Fi 的手機也能開（掃終端機裡的 QR code）

長影片（整場比賽）先聽擊球聲列出每個回合，在網頁上點一個，才分析（貼連結的話也才下載）那一段。
按「分析全部」就一個接一個做完，做好的回合隨時可以合起來看成一場比賽（/r/<長影片>/）。

只用標準函式庫。每支影片在獨立的行程裡分析：可以隨時取消，出錯也不會影響網頁。結果都留在自己的電腦上。
"""
from __future__ import annotations

import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import asdict, dataclass, field
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .fetch import is_link, parse_time

WEB = os.path.join(os.path.dirname(__file__), "web")
VIDEO_TYPES = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".mpg", ".mpeg", ".ts", ".3gp")
SPAN = {"download": (0.0, 0.12), "track": (0.12, 0.5), "pose": (0.5, 0.84), "decode": (0.84, 0.99), "done": (1.0, 1.0)}  # 各階段佔整體進度
SPAN_LONG = {"download": (0.0, 0.7), "listen": (0.7, 1.0)}  # 長影片：先找回合
STILLS = threading.Semaphore(4)  # 同時最多從影片抓幾張圖
MARK = "@@progress "  # 分析行程印出進度時的行首


@dataclass
class Job:
    id: str
    title: str
    source: str  # "link" | "file"
    url: str = ""
    file: str = ""  # 影片檔名（在這個工作的資料夾裡）
    start: float | None = None  # 要分析原影片的哪一段（秒）
    end: float | None = None
    cut: list | None = None  # 從連結下載回來的檔案裡，要分析的是哪一段
    state: str = "queued"  # queued | running | choose（長影片：等人選要分析哪一段）| done | error | canceled
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    created: float = field(default_factory=time.time)
    began: float | None = None
    ended: float | None = None
    result: dict | None = None
    previews: int = 0
    parent: str = ""  # 這是從哪一支長影片裡選出來的
    length: float = 0.0  # 長影片有幾秒；0 = 不必先找回合
    rallies: list | None = None  # 長影片裡找到的回合，見 rallies.Ear.rallies()
    deaf: str = ""  # 為什麼聽不到："silent" | "ffmpeg"
    at: float | None = None  # 連結指定從第幾秒開始
    full: bool = True  # file 就是最好的畫質；False：只是找回合用的小檔
    whole: bool = False  # 整場分析中：沒有別的事，就接著分析這支長影片的下一個回合
    anim: bool = False  # 要不要做 3D 動畫（比較久）
    made: str = ""  # 合併好的那一份（replay.json）是由哪幾段做成的


class Jobs:
    """工作清單：存在硬碟上，一次分析一支（分析本身就會用滿所有核心）。"""

    def __init__(self, root: str, cookies: str | None = None):
        self.root, self.cookies = os.path.abspath(root), cookies
        os.makedirs(self.root, exist_ok=True)
        self.lock, self.todo, self.jobs, self.process, self.joining = threading.RLock(), queue.Queue(), {}, {}, threading.Lock()
        for name in sorted(os.listdir(self.root)):
            try:
                with open(self.path(name, "job.json"), encoding="utf-8") as f:
                    job = Job(**json.load(f))
            except (OSError, ValueError, TypeError):
                continue
            self.jobs[job.id] = job
        for job in self.jobs.values():
            if job.state in ("queued", "running"):
                if job.parent in self.jobs and self.jobs[job.parent].whole:  # 整場分析到一半：從這個回合接著做
                    self.start(job)
                else:
                    job.state, job.message = "error", "上次分析到一半時服務被關掉了，請再試一次。"
        threading.Thread(target=self._work, daemon=True).start()

    def path(self, job_id: str, *parts: str) -> str:
        return os.path.join(self.root, job_id, *parts)

    def _save(self, job: Job):
        tmp = self.path(job.id, "job.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(job), f, ensure_ascii=False)
        os.replace(tmp, self.path(job.id, "job.json"))

    def set(self, job: Job, save: bool = True, **values):
        with self.lock:
            for k, v in values.items():
                setattr(job, k, v)
            if save and os.path.isdir(self.path(job.id)):
                self._save(job)

    def new(self, **values) -> Job:
        """建立資料夾與紀錄，但還不開始（上傳時要先有地方放檔案）。"""
        job = Job(id=time.strftime("%m%d-%H%M%S-") + secrets.token_hex(3), **values)
        os.makedirs(self.path(job.id))
        with self.lock:
            self.jobs[job.id] = job
            self._save(job)
        return job

    def start(self, job: Job):
        self.set(job, state="queued", stage="", progress=0.0, message="", result=None, began=None, ended=None, previews=0)
        self.todo.put(job.id)

    def pick(self, job: Job, start: float, end: float) -> Job:
        """分析長影片裡的一段。同一段已經有了，就不再算一次。整場分析中也可以插隊：這一段會是下一個。"""
        with self.lock:
            for j in self.parts(job):
                if abs(j.start - start) < 0.5 and abs(j.end - end) < 0.5:
                    if j.state not in ("error", "canceled"):
                        return j
                    self.remove(j)  # 上次沒成功：重來
        file = os.path.join("..", job.id, job.file) if job.full and job.file else ""  # 手上的檔案就能分析：共用同一個檔案，不佔兩倍空間
        part = self.new(title=job.title, source=job.source, url=job.url, file=file, start=start, end=end, parent=job.id, anim=job.anim)
        self.start(part)
        return part

    # ---------------------------------------------------------------- 整場分析
    def parts(self, job: Job) -> list[Job]:
        """從這支長影片裡選出來的每一段，照時間排。"""
        with self.lock:
            return sorted((j for j in self.jobs.values() if j.parent == job.id), key=lambda j: j.start)

    def sweep(self, job: Job, on: bool):
        """整場分析：一個接一個，把還沒分析的回合都做完；或者停下來（做好的都留著）。"""
        with self.lock:
            self.set(job, whole=on)
            for j in self.parts(job):
                if j.state in (("error", "canceled") if on else ("queued", "running")):  # 失敗過的再給一次機會
                    self.remove(j)
        self.todo.put("")  # 背景執行緒可能正閒著

    def _more(self):
        """排隊的都做完了：有在整場分析的話，換下一個還沒做的回合。"""
        with self.lock:
            for job in sorted((j for j in self.jobs.values() if j.whole), key=lambda j: j.created):
                tried = [j.start for j in self.parts(job)]
                r = next((r for r in job.rallies or [] if all(abs(max(0.0, r["start"]) - t) >= 0.6 for t in tried)), None)
                if r:
                    return self.pick(job, max(0.0, r["start"]), min(r["end"], job.length))
                self.set(job, whole=False)

    def joined(self, job: Job) -> tuple[dict, list[Job]] | None:
        """這支長影片裡分析好的回合合併成一場：(結果, 每一段是哪個工作)。有新的回合才重做，不然用上次存好的。"""
        from . import match
        from .pipeline import write_events_csv

        done = [j for j in self.parts(job) if j.state == "done" and j.result and j.result.get("rallies")]
        if not done:
            return None
        with self.joining:
            path, key = self.path(job.id, "replay.json"), " ".join(j.id for j in done)
            if job.made == key and os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    result = json.load(f)
            else:
                results = []
                for j in done:
                    with open(self.path(j.id, "replay.json"), encoding="utf-8") as f:
                        results.append(json.load(f))
                at = [j.start + r["meta"]["source"]["start_s"] - (j.cut or [j.start])[0] for j, r in zip(done, results)]
                nth = [next((i for i, r in enumerate(job.rallies or []) if abs(max(0.0, r["start"]) - j.start) < 0.6), None) for j in done]
                result = match.merge(results, at, nth, job.title, len(job.rallies or []) or None, [j.id for j in done])
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
                os.replace(path + ".tmp", path)
                write_events_csv(result, self.path(job.id, "shots.csv"))
                self.set(job, made=key)
        return result, [self.jobs.get(p["id"]) for p in result["meta"]["match"]["parts"]]

    def view(self, job: Job) -> dict:
        with self.lock:
            d = asdict(job)
            if job.rallies is not None:  # 長影片：每一段做到哪裡
                d["parts"] = [{"id": j.id, "start": j.start, "state": j.state, "message": j.message, **{k: (j.result or {}).get(k) for k in ("rallies", "shots", "top_mph")}} for j in self.parts(job)]
        d["position"] = sum(1 for j in self.jobs.values() if j.state == "queued" and j.created < job.created) if job.state == "queued" else 0
        d["elapsed"] = round((job.ended or time.time()) - job.began, 1) if job.began else 0.0
        return d

    def listing(self) -> list[dict]:
        """清單：每支影片一筆。長影片裡選出來的那些段收在它的 parts 裡，另外只列正在忙的和剛做完的。"""
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: -j.created)
            under = [j for j in jobs if j.parent in self.jobs]
            fresh = {j.parent: j.id for j in sorted(under, key=lambda j: j.ended or 0.0) if j.ended}  # 每支長影片最後做完的那一段
            jobs = [j for j in jobs if j.parent not in self.jobs][:100] + [j for j in under if j.state in ("queued", "running") or j.id in fresh.values()]
        out = [self.view(j) for j in sorted(jobs, key=lambda j: -j.created)]
        for d in out:  # 清單會一直重新整理：回合只說有幾個，要看再問那一筆
            long = max(d["rallies"] or [], key=lambda r: r["hits"], default=None)
            d["still"] = (long["first"] + long["last"]) / 2 if long else d["length"] / 2  # 代表圖用第幾秒的畫面
            d["rallies"] = None if d["rallies"] is None else len(d["rallies"])
        return out

    def cancel(self, job: Job):
        with self.lock:
            if job.state not in ("queued", "running"):
                return
            self.set(job, state="canceled", message="已取消", ended=time.time())
            p = self.process.pop(job.id, None)
        if p is not None:
            _stop(p)

    def remove(self, job: Job):
        """刪掉。長影片連同從裡面選出來的每一段一起。"""
        with self.lock:
            for j in self.parts(job):
                self.remove(j)
            self.cancel(job)
            self.jobs.pop(job.id, None)
        shutil.rmtree(self.path(job.id), ignore_errors=True)

    # ---------------------------------------------------------------- 背景執行緒
    def _work(self):
        while True:
            if self.todo.empty():  # 自己點的先做
                self._more()
            job = self.jobs.get(self.todo.get())
            if job is None or job.state != "queued":
                continue
            self.set(job, state="running", began=time.time(), stage="")
            try:
                self._run(job)
            except Exception as e:  # noqa: BLE001 — 背景執行緒不能死掉
                self._fail(job, f"分析失敗：{e}")

    def _fail(self, job: Job, message: str):
        if job.state != "canceled":
            self.set(job, state="error", message=message[:400], ended=time.time())

    def _run(self, job: Job):
        folder = self.path(job.id)
        start, end = job.cut or (job.start, job.end)
        cmd = [sys.executable, "-m", "pickleball_analyzer", "analyze", os.path.join(folder, job.file) if job.file else job.url, "-o", folder, "--progress"]
        cmd += [f"--title={job.title}"] if job.title else []
        cmd += [] if job.anim else ["--no-animation"]
        cmd += [f"--start={start}"] if start is not None else []
        cmd += [f"--end={end}"] if end is not None else ["--ask"]  # 沒說到哪裡為止：太長的話先列出回合來問
        cmd += ["--cookies", self.cookies] if self.cookies and not job.file else []
        with self.lock:  # 同一支影片先做好的回合：機位之間的時間差可以沿用
            done = sorted((j for j in self.jobs.values() if j.parent and j.parent == job.parent and j.state == "done"), key=lambda j: abs(j.start - job.start))[:3]
        cmd += [f"--known={os.path.join(self.path(j.id), 'replay.json')}" for j in done]
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("PYTHONPATH", "")])}
        with self.lock:
            if job.state != "running":
                return
            p = self.process[job.id] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", env=env, **flags)
        tail, ask = [], None
        for line in p.stdout:
            if line.startswith(MARK):
                d = json.loads(line[len(MARK):])
                if "preview" in d:
                    self.set(job, previews=int(d["preview"]))
                elif "stage" in d:
                    self._progress(job, d["stage"], d["f"])
                elif "long" in d:
                    self.set(job, title=job.title or d["title"], length=d["long"] or 1.0)
                elif "file" in d:
                    self.set(job, title=job.title or d["title"], file=os.path.relpath(d["file"], folder), cut=d["cut"], length=0.0)
                else:
                    ask = d["choose"]
            else:
                tail = (tail + [line.rstrip()])[-60:]
        code = p.wait()
        with self.lock:
            self.process.pop(job.id, None)
        with open(os.path.join(folder, "log.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(tail))
        if job.state == "canceled":
            return
        if code:
            return self._fail(job, _reason(tail))
        if ask:
            return self.set(job, state="choose", progress=1.0, stage="", ended=time.time(), file=os.path.relpath(ask["file"], folder), **{k: ask[k] for k in ("full", "length", "rallies", "deaf", "at")})
        with open(os.path.join(folder, "replay.json"), encoding="utf-8") as f:
            self.set(job, state="done", progress=1.0, stage="done", ended=time.time(), result=brief(json.load(f)))

    def _progress(self, job: Job, stage: str, f: float):
        a, b = (SPAN_LONG if job.length else SPAN).get(stage, (0.0, 0.0))
        if stage == "listen" and job.source == "file":
            a = 0.0
        if job.state == "running":
            self.set(job, save=stage != job.stage, stage=stage, progress=round(a + (b - a) * min(max(f, 0.0), 1.0), 4))


def _stop(p: subprocess.Popen):
    """連同它開的工作行程一起結束。"""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, check=False)
        else:
            os.killpg(p.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass


def _reason(tail: list[str]) -> str:
    """分析行程最後印出的錯誤 → 給人看的一句話。"""
    last = next((s for s in reversed(tail) if s.strip()), "")
    last = re.sub(r"^\w*(Error|Exception):\s*", "", last.strip())
    return last[:300] or "分析失敗，原因不明（詳見 log.txt）"


def brief(result: dict) -> dict:
    """清單上顯示的摘要。"""
    shots = [s for r in result["rallies"] for s in r["shots"]]
    fast = max((s for s in shots if s["speed_mph"] is not None), key=lambda s: s["speed_mph"], default=None)
    return {"rallies": len(result["rallies"]), "shots": len(shots), "longest": max((len(r["shots"]) for r in result["rallies"]), default=0),
            "top_mph": fast and fast["speed_mph"], "winners": sum(r["reason"] in ("winner", "ace") for r in result["rallies"]),
            "clip_s": round(result["meta"]["frames"] / result["meta"]["fps"], 1), "processing_s": result["meta"].get("processing_s", 0.0)}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    jobs: Jobs
    key: str | None = None  # 開放給區網時的通行碼
    max_bytes = 8 << 30
    grant: str | None = None  # 這次回應要順便發的 cookie

    def log_message(self, *_):
        pass

    def end_headers(self):
        if self.grant:
            self.send_header("Set-Cookie", self.grant)
            self.grant = None
        super().end_headers()

    # ---- 回應
    def _send(self, code: int, body: bytes = b"", kind: str = "text/plain; charset=utf-8", **headers):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in {"Cache-Control": "no-store", **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, value, code: int = 200):
        self._send(code, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _error(self, code: int, message: str):
        self._json({"error": message}, code)

    def _file(self, path: str, download: str | None = None, cache: bool = False):
        """回傳檔案；支援 Range（Safari 播放影片一定要）。"""
        try:
            size = os.path.getsize(path)
            f = open(path, "rb")
        except OSError:
            return self._error(404, "找不到檔案")
        with f:
            a, b, code = 0, size - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if m and any(m.groups()):
                if m[1]:
                    a, b = int(m[1]), min(int(m[2]), size - 1) if m[2] else size - 1
                else:
                    a = max(0, size - int(m[2]))
                if a > b:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    return self.end_headers()
                code = 206
            kind = mimetypes.guess_type(path)[0] or "application/octet-stream"
            self.send_response(code)
            kind = "text/javascript" if path.endswith(".js") else kind  # Windows 常把 .js 登記成別的類型
            self.send_header("Content-Type", {"text/html": "text/html; charset=utf-8", "text/javascript": "text/javascript; charset=utf-8", "text/csv": "text/csv; charset=utf-8", "video/quicktime": "video/mp4"}.get(kind, kind))
            self.send_header("Content-Length", str(b - a + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            if code == 206:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(a)
            left = b - a + 1
            try:
                while left > 0 and (chunk := f.read(min(1 << 18, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):  # 瀏覽器拖動進度條時會中途斷線
                self.close_connection = True

    # ---- 權限
    def _allowed(self, url) -> bool:
        """本機模式：只接受 localhost（避免別的網站借道）。區網模式：要有通行碼（網址或 cookie）。"""
        if self.key is None:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if host in ("localhost", "127.0.0.1", "::1"):
                return True
            self._error(403, "只能從這台電腦開啟。要給手機用，請加上 --lan。")
            return False
        given = parse_qs(url.query).get("k", [""])[0]
        if given and secrets.compare_digest(given.encode(), self.key.encode()):  # 從 QR code 進來：記住通行碼
            self.grant = f"k={self.key}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000"
            return True  # 網址保留通行碼：iPhone「加入主畫面」的圖示有自己的 cookie，要靠網址再帶一次
        c = SimpleCookie()
        try:
            c.load(self.headers.get("Cookie", ""))
        except Exception:  # noqa: BLE001 — 別的程式留下的奇怪 cookie
            pass
        if "k" in c and secrets.compare_digest(c["k"].value.encode(), self.key.encode()):
            return True
        self._send(403, "請用電腦終端機上顯示的網址（或 QR code）開啟。".encode())
        return False

    # ---- 路由
    def do_GET(self):
        url = urlparse(self.path)
        if not self._allowed(url):
            return
        path = unquote(url.path)
        if path == "/":
            return self._file(os.path.join(WEB, "app.html"))
        if m := re.fullmatch(r"/static/(picker|player)\.js", path):
            return self._file(os.path.join(WEB, m[1] + ".js"))
        if m := re.fullmatch(r"/static/([\w.-]+)", path):
            return self._file(os.path.join(WEB, m[1]), cache=True) if m[1] in ("icon.png", "bc-SemiBold.woff2", "bc-Bold.woff2") else self._error(404, "找不到")
        if path == "/api/jobs":
            return self._json({"jobs": self.jobs.listing()})
        if m := re.fullmatch(r"/api/jobs/([\w-]+)", path):
            job = self.jobs.jobs.get(m[1])
            return self._json(self.jobs.view(job)) if job else self._error(404, "這筆紀錄已經不在了")
        if m := re.fullmatch(r"/r/([\w-]+)(?:/([\w.-]*))?", path):
            job, name = self.jobs.jobs.get(m[1]), m[2]
            if job is None:
                return self._error(404, "這筆紀錄已經不在了")
            if name is None:
                return self._send(301, Location=path + "/")
            if name == "":
                return self._replay(job)
            if name == "video":
                return self._file(self.jobs.path(job.id, job.file)) if job.file else self._error(404, "沒有影片")
            if m := re.fullmatch(r"at-(\d+)\.jpg", name):
                return self._still(job, int(m[1]) / 1000, parse_qs(url.query).get("h", ["160"])[0])
            if name in ("replay.json", "shots.csv"):
                if job.rallies is not None:
                    self.jobs.joined(job)
                return self._file(self.jobs.path(job.id, name), download=f"{job.id}-{name}")
            if re.fullmatch(r"preview\d+\.jpg", name):
                return self._file(self.jobs.path(job.id, name))
        self._error(404, "找不到這個頁面")

    do_HEAD = do_GET

    def _still(self, job: Job, t: float, height: str):
        """影片第 t 秒的畫面。用 ffmpeg 抓，瀏覽器播不了的格式也看得到。"""
        tool = shutil.which("ffmpeg")
        if not tool or not job.file:
            return self._error(404, "沒有圖片")
        h = min(max(int(height) if height.isdigit() else 160, 60), 720)
        with STILLS:
            got = subprocess.run([tool, "-v", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", self.jobs.path(job.id, job.file), "-frames:v", "1", "-vf", f"scale=-2:{h // 2 * 2}", "-q:v", "4", "-f", "mjpeg", "-"],
                                 capture_output=True, check=False).stdout
        return self._send(200, got, "image/jpeg", Cache_Control="max-age=86400") if got else self._error(404, "沒有圖片")

    def _replay(self, job: Job):
        from .viewer import render_viewer

        more, back = None, "/"
        try:
            if job.rallies is not None:  # 長影片：分析好的回合合起來看
                result, parts = self.jobs.joined(job) or (None, [])
                if not parts:
                    return self._error(404, "這支影片的回合都還沒有分析好")
                video = "video" if job.full else [f"/r/{j.id}/video" if j else None for j in parts]  # 貼連結的：每一段是各自下載的檔案
                back, more = f"/#{job.id}", {"url": f"/api/jobs/{job.id}", "have": len(parts)}
            else:
                with open(self.jobs.path(job.id, "replay.json"), encoding="utf-8") as f:
                    result = json.load(f)
                video, back = "video" if job.file else None, f"/#{job.parent}" if job.parent in self.jobs.jobs else "/"
        except OSError:
            return self._error(404, "這支影片還沒有分析完")
        self._send(200, render_viewer(result, video=video, back=back, more=more, player="/static/player.js").encode(), "text/html; charset=utf-8")

    def do_POST(self):
        url = urlparse(self.path)
        if not self._allowed(url):
            self.close_connection = True
            return
        if self.headers.get("X-App") != "pickle.replay":  # 自訂標頭：別的網站的表單送不出來
            self.close_connection = True
            return self._error(403, "請從網頁操作")
        path, size = unquote(url.path), int(self.headers.get("Content-Length") or 0)
        if path == "/api/upload":
            return self._upload(size)
        body = self.rfile.read(min(size, 1 << 16)) if size else b""
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            return self._error(400, "資料格式錯誤")
        if path == "/api/jobs":
            link = str(data.get("url") or "").strip()
            link = next(iter(re.findall(r"https?://\S+", link)), link)  # 分享時常常連文字一起貼
            if not is_link(link):
                return self._error(400, "這不是影片連結。連結應該以 https:// 開頭。")
            try:
                start, end = _span(data.get("start"), data.get("end"))
            except ValueError as e:
                return self._error(400, str(e))
            job = self.jobs.new(title="", source="link", url=link, start=start, end=end, anim=bool(data.get("anim")))
            self.jobs.start(job)
            return self._json(self.jobs.view(job), 201)
        if m := re.fullmatch(r"/api/jobs/([\w-]+)/(cancel|delete|retry|pick|all|stop)", path):
            job = self.jobs.jobs.get(m[1])
            if job is None:
                return self._error(404, "這筆紀錄已經不在了")
            if m[2] == "pick":
                try:
                    start, end = _span(data.get("start"), data.get("end"))
                except ValueError as e:
                    return self._error(400, str(e))
                if job.state != "choose" or start is None or end is None or start >= job.length:
                    return self._error(400, "請先選一段要分析的範圍")
                return self._json(self.jobs.view(self.jobs.pick(job, start, min(end, job.length))), 201)
            if m[2] in ("all", "stop"):
                if job.state != "choose" or not job.rallies:
                    return self._error(400, "這支影片沒有找到可以分析的回合")
                self.jobs.sweep(job, m[2] == "all")
                return self._json(self.jobs.view(job))
            if m[2] == "retry" and job.state in ("error", "canceled"):
                self.jobs.start(job)
            elif m[2] != "retry":
                (self.jobs.cancel if m[2] == "cancel" else self.jobs.remove)(job)
            return self._json({"ok": True})
        self._error(404, "找不到這個功能")

    def _upload(self, size: int):
        name = os.path.basename(unquote(self.headers.get("X-File-Name") or "video.mp4"))
        ext = os.path.splitext(name)[1].lower()
        self.close_connection = True  # 提早拒絕時，剩下的內容不讀了
        try:
            start, end = _span(self.headers.get("X-Start"), self.headers.get("X-End"))
        except ValueError as e:
            return self._error(400, str(e))
        if ext not in VIDEO_TYPES:
            return self._error(415, "請選影片檔（mp4、mov…）")
        if not 0 < size <= self.max_bytes:
            return self._error(413, "檔案是空的，或太大了")
        if shutil.disk_usage(self.jobs.root).free < size + (1 << 30):
            return self._error(507, "電腦的硬碟空間不夠")
        job = self.jobs.new(title=os.path.splitext(name)[0][:80], source="file", file="video" + ext, start=start, end=end, anim=bool(self.headers.get("X-Anim")))
        left = size
        try:
            with open(self.jobs.path(job.id, job.file), "wb") as f:
                while left > 0 and (chunk := self.rfile.read(min(1 << 20, left))):
                    f.write(chunk)
                    left -= len(chunk)
        except OSError:
            left = 1
        if left:
            self.jobs.remove(job)
            return self._error(400, "上傳中斷了，請再試一次")
        self.jobs.start(job)
        self.close_connection = False
        self._json(self.jobs.view(job), 201)


def _span(start, end) -> tuple[float | None, float | None]:
    a, b = parse_time(start), parse_time(end)
    if b is not None and b <= (a or 0.0) + 1:
        raise ValueError("終點要比起點晚至少 1 秒")
    return a, b


def lan_address() -> str:
    """這台電腦在區網裡的位址（不會真的送出任何資料）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def qr_text(text: str) -> str:
    """終端機裡的 QR code（用半格方塊字元，深色背景也掃得到）。"""
    import cv2
    import numpy as np

    m = cv2.QRCodeEncoder_create().encode(text)
    m = np.pad((m > 127)[(m == 0).any(1)][:, (m == 0).any(0)], 2, constant_values=True)
    if len(m) % 2:
        m = np.vstack([m, np.ones((1, m.shape[1]), bool)])
    return "\n".join("  " + "".join("█" if a and b else "▀" if a else "▄" if b else " " for a, b in zip(m[i], m[i + 1])) for i in range(0, len(m), 2))


def access_key(folder: str) -> str:
    """區網模式的通行碼：存在資料夾裡，重開服務後手機不用重掃。刪掉這個檔案就會換一組。"""
    path = os.path.join(folder, ".access-key")
    try:
        with open(path, encoding="utf-8") as f:
            if re.fullmatch(r"[\w-]{12,}", key := f.read().strip()):
                return key
    except OSError:
        pass
    key = secrets.token_urlsafe(9)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(key)
    return key


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """瀏覽器中途不要了（換頁、換一張圖）很平常，不必印出來。"""
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            super().handle_error(request, client_address)


def serve(folder: str = "replays", port: int = 8000, lan: bool = False, cookies: str | None = None, open_browser: bool = True):
    jobs = Jobs(folder, cookies)
    handler = type("BoundHandler", (Handler,), {"jobs": jobs, "key": access_key(jobs.root) if lan else None})
    server = None
    for p in range(port, port + 20):
        try:
            server = Server(("0.0.0.0" if lan else "127.0.0.1", p), handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"{port}–{port + 19} 的連接埠都被佔用了，請用 --port 換一個。")
    port, query = server.server_address[1], f"/?k={handler.key}" if lan else "/"
    here = f"http://127.0.0.1:{port}{query}"
    print(f"\n  匹克球分析已啟動：{here}\n  結果存放在：{os.path.abspath(folder)}")
    if lan:
        there = f"http://{lan_address()}:{port}{query}"
        print(f"\n  手機連同一個 Wi-Fi，掃描或輸入：{there}\n")
        try:
            print(qr_text(there))
        except Exception:  # noqa: BLE001 — 舊版 OpenCV 沒有 QR 編碼器，或終端機不支援這些字元
            pass
    print("\n  按 Ctrl+C 結束\n", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(here)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("  已結束")
    finally:
        for p in list(handler.jobs.process.values()):
            _stop(p)
        server.server_close()
