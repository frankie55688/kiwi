"""標記工具：軟體先切出每一分、填好標記表，人在網頁上確認和修正。

  python -m pickleball_analyzer mark

每一場比賽一個資料夾：影片（或影片在哪裡）、found.json（軟體的答案）、marks.json（標記表，含自己的答案）、marks.log.jsonl（每一次修改，只加不改）、names.json（附的比賽才有：兩隊的名字）。
只用標準函式庫，只有這台電腦能開。分析在獨立的行程裡一場一場做；做到一半關掉，下次打開會接著做。
"""
from __future__ import annotations

import json
import os
import queue
import random
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import asdict, dataclass, field
from urllib.parse import unquote, urlparse

from . import agree, marks
from .fetch import is_link, video_id
from .serve import MARK, VIDEO_TYPES, WEB, Handler, Server, _reason, _stop
from .stamp import code

STAGES = {"download": "下載影片", "cut": "切出每一分", "learn": "練習認這一場的球（練好才填每一拍）", "look": "細看每一分"}
FILES = {"video", "desk.js", "mark.js", "mark.css", "icon.png", "bc-SemiBold.woff2", "bc-Bold.woff2"}


def _awake(on: bool):
    """分析的時候不讓 Windows 自己睡著（螢幕照樣會關）。這個設定跟著執行緒走，開和關要在同一個執行緒。"""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


@dataclass
class Match:
    """一場比賽。"""

    id: str
    title: str
    source: str  # 影片連結，或影片檔原本在哪裡
    file: str = ""  # 影片檔：完整路徑，或在這一場的資料夾裡的檔名
    state: str = "queued"  # queued | running | done | error | stopped
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    note: list = field(default_factory=list)  # 軟體想提醒的事
    created: float = field(default_factory=time.time)
    length: float = 0.0
    fps: float = 0.0
    done: int = 0  # 細看完幾分
    of: int = 0
    tuned: bool = False  # 拿來調整過程式：和它比出來的數字一定偏高，不能算準確率


class Desk:
    """所有比賽和它們的標記表。"""

    def __init__(self, root: str, cookies: str | None = None):
        self.root, self.cookies, self.code = os.path.abspath(root), cookies, code()
        os.makedirs(self.root, exist_ok=True)
        self.lock, self.todo, self.matches, self.sheets, self.process = threading.RLock(), queue.Queue(), {}, {}, {}
        for name in sorted(os.listdir(self.root)):
            try:
                with open(self.path(name, "match.json"), encoding="utf-8") as f:
                    d = json.load(f)
                self.matches[d["id"]] = Match(**{k: v for k, v in d.items() if k in Match.__dataclass_fields__})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        for m in sorted(self.matches.values(), key=lambda m: m.created):
            if self.stale(m):  # 拿到新版的時候，附的那一場換了新算好的答案（影片還沒放進來的也要換）
                self.merge(m)
            if m.state in ("queued", "running"):  # 上次做到一半：接著做
                self.start(m)
        threading.Thread(target=self._work, daemon=True).start()

    def path(self, match_id: str, *parts: str) -> str:
        return os.path.join(self.root, match_id, *parts)

    def video(self, m: Match) -> str:
        return m.file if os.path.isabs(m.file) else self.path(m.id, m.file)

    def set(self, m: Match, save: bool = True, **values):
        with self.lock:
            for k, v in values.items():
                setattr(m, k, v)
            if save and os.path.isdir(self.path(m.id)):
                tmp = self.path(m.id, "match.json.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(asdict(m), f, ensure_ascii=False)
                os.replace(tmp, self.path(m.id, "match.json"))

    # ---------------------------------------------------------------- 比賽
    def new(self, title: str, source: str, file: str = "") -> Match:
        m = Match(time.strftime("%m%d-%H%M%S-") + secrets.token_hex(2), title[:120], source, file)
        os.makedirs(self.path(m.id))
        with self.lock:
            m.tuned = is_link(source) and any(o.tuned and video_id(o.source) == video_id(source) for o in self.matches.values())  # 附的是前幾分鐘，整場也是同一部影片：一樣不能算準確率
            self.matches[m.id] = m
            self.set(m)
        return m

    def start(self, m: Match):
        self.set(m, state="queued", message="", progress=0.0, stage="")
        self.todo.put(m.id)

    def stop(self, m: Match):
        with self.lock:
            if m.state in ("queued", "running"):
                self.set(m, state="stopped", message="已暫停。做好的都留著，按「繼續」會接著做。")
            p = self.process.pop(m.id, None)
        if p is not None:
            _stop(p)

    def remove(self, m: Match):
        """標記是花時間做的，所以不真的刪掉：搬到「已刪除」資料夾。"""
        self.stop(m)
        with self.lock:
            self.matches.pop(m.id, None)
            self.sheets.pop(m.id, None)
            os.makedirs(os.path.join(self.root, "已刪除"), exist_ok=True)
            shutil.move(self.path(m.id), os.path.join(self.root, "已刪除", m.id))

    def waiting(self, m: Match) -> bool:
        """每一分的答案都有了，只差影片（windows/pack.py --later 附的）。"""
        return m.state in ("stopped", "error") and not m.file and 0 < m.of == m.done and self.sheet(m)["about"].get("code") == self.code

    def give(self, m: Match, file: str) -> str | None:
        """把影片放進只差影片的那一場。長度不一樣就不是同一部 → 回傳原因。"""
        import cv2

        if not self.waiting(m):
            return "這一場已經在下載影片了"
        cap = cv2.VideoCapture(file)
        length = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 1.0)
        cap.release()
        if abs(length - m.length) >= 1.0:
            say = lambda s: f"{int(s) // 60} 分 {int(s) % 60} 秒"  # noqa: E731
            return f"這個影片長 {say(length)}，分析的那一部長 {say(m.length)}，不是同一部，或是有剪過。" if length > 0 else "這個影片檔打不開"
        self.set(m, file=os.path.basename(file), state="done", message="")
        return None

    def view(self, m: Match) -> dict:
        s = self.sheet(m)
        rows = marks.counted(s)
        return {**asdict(m), "waiting": self.waiting(m), "outdated": m.state == "done" and s["about"].get("code", self.code) != self.code, "rallies": len(rows), "seen": sum(r.get("state") == "done" for r in rows), "fresh": not any(marks.peeked(r) or r.get("locked") for r in rows), "stage_name": STAGES.get(m.stage, ""),
                "sample": s.get("sample") and {"n": len(s["sample"]["ids"]), "done": sum(bool(r.get("locked")) for r in rows if r["id"] in s["sample"]["ids"])}}

    # ---------------------------------------------------------------- 標記表
    def sheet(self, m: Match) -> dict:
        with self.lock:
            if m.id not in self.sheets:
                s = self.sheets[m.id] = marks.load(self.path(m.id, "marks.json")) or marks.fresh()
                for t, name in (marks.load(self.path(m.id, "names.json")) or {}).items():  # 附的比賽：兩隊的名字先寫好。自己改過、清掉的不動
                    s["teams"].setdefault(t, {}).setdefault("name", name)
            return self.sheets[m.id]

    def edit(self, m: Match, ops: list[dict]) -> dict:
        with self.lock:
            s = self.sheet(m)
            for op in ops:
                marks.save(self.path(m.id, "marks.json"), s, marks.edit(s, op))
            return marks.shown(s)

    def shown(self, m: Match) -> dict:
        with self.lock:
            return marks.shown(self.sheet(m))

    def stale(self, m: Match) -> bool:
        """標記表裡的答案，和這一場最後算好的不是同一份。"""
        try:
            with open(self.path(m.id, "found.json"), encoding="utf-8") as f:
                about = json.load(f)["about"]
        except (OSError, ValueError, KeyError):
            return False
        return [about.get(k) for k in ("code", "models", "date")] != [self.sheet(m)["about"].get(k) for k in ("code", "models", "date")]

    def merge(self, m: Match):
        """軟體有新的答案：放進標記表，自己標過的不動。"""
        with open(self.path(m.id, "found.json"), encoding="utf-8") as f:
            found = json.load(f)
        with self.lock:
            s = self.sheet(m)
            marks.refresh(s, found["rallies"], found["about"], found.get("teams") or {})
            marks.save(self.path(m.id, "marks.json"), s)
            self.set(m, length=found.get("length") or 0.0, fps=found.get("fps") or 0.0, note=found.get("note") or [], done=sum(bool(r.get("looked")) for r in found["rallies"]), of=len(found["rallies"]))

    def draw(self, ids: list[str], n: int, seed=None) -> dict:
        """從這幾場隨機抽 n 分來做信度。種子記下來，別人可以抽出一樣的。已經看過軟體答案的那幾分不放進去抽。
        抽好就把答案藏起來、停在抽到的第一分：打開就能標，不會先看到軟體的答案。"""
        with self.lock:
            ms = [self.matches[i] for i in ids if i in self.matches]
            rows = [(m.id, r) for m in ms for r in marks.counted(self.sheet(m))]
            pool = [(i, r["id"]) for i, r in rows if not marks.peeked(r)]
            left = len(rows) - len(pool)
            if not 1 <= n <= len(pool):
                raise ValueError(f"這幾場可以抽的有 {len(pool)} 分，沒辦法抽 {n} 分" + (f"（另外 {left} 分已經看過軟體的答案，不能拿來做信度）" if left else ""))
            if any(self.sheet(m).get("sample") and any(r.get("locked") for r in self.sheet(m)["rallies"]) for m in ms):
                raise ValueError("已經抽過、也開始標了，不能重抽")
            seed = int(seed) if seed else random.SystemRandom().randrange(1, 10 ** 6)
            got = set(random.Random(seed).sample(pool, n))
            for m in ms:
                s = self.sheet(m)
                s["sample"] = {"seed": seed, "n": n, "of": len(pool), "skipped": left, "from": [q.id for q in ms], "at": marks._now(), "ids": [r for q, r in pool if q == m.id and (q, r) in got]}
                if s["sample"]["ids"]:
                    s["blind"], s["place"] = True, {**s["place"], "id": s["sample"]["ids"][0], "filter": "sample"}
                marks.save(self.path(m.id, "marks.json"), s, ["", "sample", None, {k: s["sample"][k] for k in ("seed", "n", "of", "skipped", "from")}, ""])
            return {"seed": seed, "n": n, "of": len(pool), "skipped": left}

    # ---------------------------------------------------------------- 報告
    def old(self, m: Match, data: bytes, match: str | None = None) -> dict:
        """舊標記表（Excel）：存在這一場的資料夾，再和軟體原本的答案比。"""
        tmp = self.path(m.id, "old.xlsx")
        with open(tmp, "wb") as f:
            f.write(data)
        rows = agree.read_old(tmp, match or None)
        if not rows:
            raise ValueError("表裡沒有這一場的資料" + (f"（場次編號開頭是「{match}」的）" if match else ""))
        if len(which := list(dict.fromkeys(str(r["match"]) for r in rows if r.get("match")))) > 1:
            raise ValueError(f"這張表裡有 {len(which)} 場（{'、'.join(which[:6])}）。請先在旁邊那一格寫這一場的場次編號，再選一次檔案")
        with open(self.path(m.id, "old.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
        return self.against(m)

    def against(self, m: Match) -> dict | None:
        try:
            with open(self.path(m.id, "old.json"), encoding="utf-8") as f:
                rows = json.load(f)
        except FileNotFoundError:
            return None
        with self.lock:
            rep = agree.against(self.sheet(m), rows)
        return {k: v for k, v in rep.items() if k in ("rallies", "fields", "swapped")}

    def report(self, ids: list[str]) -> dict:
        """幾場合起來的一致性：隱藏答案時自己標的，和舊標記表，都和軟體原本的答案比。拿來調整過程式的那幾場分開算（tuned）。

        同一部影片加了兩次（附的前五分鐘和整場就是），同一分不能算兩次：每一種比較只用分數比較多的那一場。"""
        with self.lock:
            ms = [m for m in [self.matches[i] for i in ids if i in self.matches] or list(self.matches.values()) if marks.counted(self.sheet(m))]
            groups: dict = {}
            for m in ms:
                groups.setdefault(video_id(m.source) if is_link(m.source) else (m.source, round(m.length)), []).append(m)
            once = lambda q, get: agree.pool([max(r, key=lambda x: x["rallies"]["matched"]) for g in groups.values() if (r := [x for m in g if m in q and (x := get(m))])])
            both = lambda q: {"blind": once(q, lambda m: agree.blind(self.sheet(m))), "old": once(q, self.against), "peeked": sum(agree.peeked(self.sheet(m)) for m in q), "teams": marks.common([self.sheet(m) for m in q])}
            return {**both([m for m in ms if not m.tuned]), "tuned": both([m for m in ms if m.tuned]), "same": [[m.title or m.source for m in g] for g in groups.values() if len(g) > 1], "mixed": len({json.dumps([a.get("code"), a.get("models")], sort_keys=True) for m in ms if (a := self.sheet(m)["about"])}) > 1,
                    "matches": [{"id": m.id, "title": m.title or m.source, "tuned": m.tuned, "blind": agree.blind(self.sheet(m)), "old": self.against(m)} for m in ms]}

    # ---------------------------------------------------------------- 背景執行緒
    def _work(self):
        while True:
            m = self.matches.get(self.todo.get())
            if m is None or m.state != "queued":
                continue
            self.set(m, state="running")
            try:
                _awake(True)
                self._run(m)
            except Exception as e:  # noqa: BLE001 — 背景執行緒不能死掉
                if m.state == "running":
                    self.set(m, state="error", message=f"分析失敗：{e}"[:400])
            finally:
                _awake(False)

    def _run(self, m: Match):
        folder = self.path(m.id)
        cmd = [sys.executable, "-m", "pickleball_analyzer", "study", self.video(m) if m.file else m.source, "-o", folder, "--progress"]
        cmd += ["--cookies", self.cookies] if self.cookies and not m.file else []
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {"start_new_session": True}  # 標記的人正在看影片，分析要讓路
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("PYTHONPATH", "")])}
        with self.lock:
            if m.state != "running":
                return
            p = self.process[m.id] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", env=env, **flags)
        tail = []
        for line in p.stdout:
            if not line.startswith(MARK):
                tail = (tail + [line.rstrip()])[-200:]
                continue
            d = json.loads(line[len(MARK):])
            if m.state != "running":
                continue
            if "found" in d:
                self.merge(m)
            elif "file" in d:
                self.set(m, file=os.path.relpath(d["file"], folder) if os.path.dirname(os.path.abspath(d["file"])) == folder else d["file"], title=m.title or d.get("title") or "")
            elif "stage" in d:
                self.set(m, save=d["stage"] != m.stage, stage=d["stage"], progress=round(float(d["f"]), 4))
        code = p.wait()
        with self.lock:
            self.process.pop(m.id, None)
        with open(os.path.join(folder, "log.txt"), "a", encoding="utf-8") as f:
            f.write("\n".join([time.strftime("── %Y-%m-%d %H:%M:%S"), *tail, ""]))
        if m.state == "running":
            self.set(m, state="error", message=_reason(tail)) if code else self.set(m, state="done", progress=1.0, message="")


class Page(Handler):
    """網頁和資料。借用 serve.Handler 的回應、影片分段讀取、只准本機開啟的檢查。"""

    desk: Desk

    def _match(self, i: str) -> Match | None:
        m = self.desk.matches.get(i)
        if m is None:
            self._error(404, "找不到這一場")
        return m

    def do_GET(self):
        url = urlparse(self.path)
        if not self._allowed(url):
            return
        path = unquote(url.path)
        if path == "/":
            return self._file(os.path.join(WEB, "desk.html"))
        if m := re.fullmatch(r"/static/([\w.-]+)", path):
            return self._file(os.path.join(WEB, m[1]), cache=m[1].endswith((".woff2", ".png"))) if m[1] in FILES else self._error(404, "找不到")
        if path == "/api/matches":
            with self.desk.lock:
                return self._json({"matches": [self.desk.view(m) for m in sorted(self.desk.matches.values(), key=lambda m: m.created)]})
        if path == "/api/report":
            return self._json(self.desk.report([i for i in unquote(url.query).split(",") if i]))
        if m := re.fullmatch(r"/api/m/([\w-]+)", path):
            q = self._match(m[1])
            return q and self._json({"match": self.desk.view(q), "sheet": self.desk.shown(q)})
        if m := re.fullmatch(r"/m/([\w-]+)(?:/([^/]*))?", path):
            q = self._match(m[1])
            if q is None:
                return
            if m[2] is None:
                return self._send(301, Location=f"/m/{q.id}/")
            if m[2] == "":
                return self._file(os.path.join(WEB, "mark.html"))
            if m[2] == "video":
                return self._file(self.desk.video(q)) if q.file else self._error(404, "影片還沒有下載好")
            if m[2] == "sheet.xlsx":
                return self._excel(q)
        self._error(404, "找不到這個頁面")

    do_HEAD = do_GET

    def _excel(self, m: Match):
        from urllib.parse import quote

        try:
            from .sheet import book
        except ImportError:
            return self._error(500, "匯出 Excel 需要 openpyxl：pip install openpyxl")
        with self.desk.lock:
            data = book(self.desk.sheet(m), m.title, m.source)
        name = re.sub(r'[\\/:*?"<>|\s]+', " ", m.title).strip()[:60] or "標記表"
        self._send(200, data, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", Content_Disposition=f"attachment; filename=\"marks.xlsx\"; filename*=UTF-8''{quote(name + ' 標記表.xlsx')}")

    def do_POST(self):
        url = urlparse(self.path)
        if not self._allowed(url) or self.headers.get("X-App") != "pickle.replay":  # 自訂標頭：別的網站的表單送不出來
            self.close_connection = True
            return None if self.headers.get("X-App") == "pickle.replay" else self._error(403, "請從網頁操作")
        path, size = unquote(url.path), int(self.headers.get("Content-Length") or 0)
        if path == "/api/upload":
            return self._upload(size)
        if m := re.fullmatch(r"/api/m/([\w-]+)/video", path):
            q = self._match(m[1])
            return q and self._upload(size, q)
        if size > 32 << 20:
            self.close_connection = True
            return self._error(413, "檔案太大了")
        body = self.rfile.read(size) if size else b""
        try:
            if m := re.fullmatch(r"/api/m/([\w-]+)/old", path):
                q = self._match(m[1])
                return q and self._json(self.desk.old(q, body, unquote(url.query)))
            data = json.loads(body or b"{}")
            if path == "/api/matches":
                return self._add(data)
            if path == "/api/draw":
                return self._json(self.desk.draw([str(i) for i in data.get("ids") or []], int(data.get("n") or 0), data.get("seed")))
            if m := re.fullmatch(r"/api/m/([\w-]+)/(edit|start|stop|delete|title|tuned)", path):
                q = self._match(m[1])
                if q is None:
                    return
                if m[2] == "edit":
                    return self._json({"sheet": self.desk.edit(q, data["ops"]), "match": self.desk.view(q)})
                if m[2] == "title":
                    self.desk.set(q, title=str(data.get("title") or "")[:120])
                elif m[2] == "tuned":
                    self.desk.set(q, tuned=data.get("on") is True)
                elif m[2] == "start":
                    if q.state in ("error", "stopped", "done"):
                        self.desk.start(q)
                else:
                    (self.desk.stop if m[2] == "stop" else self.desk.remove)(q)
                return self._json({"ok": True})
        except (ValueError, KeyError, TypeError) as e:
            return self._error(400, str(e) if isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError) else "資料格式錯誤")
        except ImportError:
            return self._error(500, "讀 Excel 需要 openpyxl：pip install openpyxl")
        self._error(404, "找不到這個功能")

    def _add(self, data: dict):
        source = str(data.get("source") or "").strip().strip('"“”').strip()  # Windows「複製為路徑」會加引號
        title = str(data.get("title") or "").strip()
        if not source:
            raise ValueError("請貼上影片連結，或影片檔在電腦裡的位置")
        link = next(iter(re.findall(r"https?://\S+", source)), source)
        if is_link(link):
            m = self.desk.new(title, link)
        else:
            path = os.path.expanduser(source)
            if not os.path.isfile(path) or not path.lower().endswith(VIDEO_TYPES):
                raise ValueError("找不到這個影片檔。請在檔案上按右鍵選「複製為路徑」，再貼到這裡；或貼上影片連結。")
            m = self.desk.new(title or os.path.splitext(os.path.basename(path))[0], os.path.abspath(path), os.path.abspath(path))
        self.desk.start(m)
        self._json(self.desk.view(m), 201)

    def _upload(self, size: int, only: Match | None = None):
        """放影片檔進來，加成新的一場。only：答案都有了、只差影片的那一場，就放進那一場，不用重算。"""
        name = os.path.basename(unquote(self.headers.get("X-File-Name") or "video.mp4"))
        ext = os.path.splitext(name)[1].lower()
        self.close_connection = True  # 提早拒絕時，剩下的內容不讀了
        if ext not in VIDEO_TYPES:
            return self._error(415, "請選影片檔（mp4、mov…）")
        if size <= 0:
            return self._error(413, "檔案是空的")
        if shutil.disk_usage(self.desk.root).free < size + (1 << 30):
            return self._error(507, "電腦的硬碟空間不夠")
        if only and not self.desk.waiting(only):
            return self._error(409, "這一場不缺影片")
        m = only or self.desk.new(os.path.splitext(name)[0], name, "video" + ext)
        left, to = size, self.desk.path(m.id, "video" + ext)
        try:
            with open(to, "wb") as f:
                while left > 0 and (chunk := self.rfile.read(min(1 << 20, left))):
                    f.write(chunk)
                    left -= len(chunk)
        except OSError:
            left = 1
        if only:
            why = "上傳中斷了，請再試一次" if left else self.desk.give(m, to)
            if why:
                os.path.isfile(to) and os.remove(to)
                return self._error(400, why)
            self.close_connection = False
            return self._json(self.desk.view(m))
        if left:
            with self.desk.lock:
                self.desk.matches.pop(m.id, None)
                shutil.rmtree(self.desk.path(m.id), ignore_errors=True)  # 還沒有任何標記，只是傳到一半的檔案
            return self._error(400, "上傳中斷了，請再試一次")
        self.desk.start(m)
        self.close_connection = False
        self._json(self.desk.view(m), 201)


def run(folder: str = "matches", port: int = 8010, cookies: str | None = None, open_browser: bool = True):
    desk = Desk(folder, cookies)
    server = None
    for p in range(port, port + 20):
        try:
            server = Server(("127.0.0.1", p), type("BoundPage", (Page,), {"desk": desk}))
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"{port}–{port + 19} 的連接埠都被佔用了，請用 --port 換一個。")
    here = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"\n  標記工具已啟動：{here}\n  標記和影片存放在：{desk.root}\n\n  這個視窗要一直開著。要結束的話，直接關掉它就好，標記都已經存好了。\n", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(here)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("  已結束")
    finally:
        for p in list(desk.process.values()):
            _stop(p)
        server.server_close()
