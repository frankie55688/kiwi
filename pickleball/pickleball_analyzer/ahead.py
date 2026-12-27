"""看畫面（最花時間）放在另一個行程，一分一分照順序看；這一邊同時推算已經看好的那幾分。

看好的存成檔案，兩邊只傳一行一件的 JSON：交代的工作 → 看到哪裡、看好了、出錯了。
主要的行程不在了（關掉視窗、按了停止），這個行程的輸入就會結束，跟著停。

  python -m pickleball_analyzer.ahead 模組:類別        （study.py 會開，不用自己執行）
"""
from __future__ import annotations

import importlib
import json
import os
import queue
import subprocess
import sys
import threading
import traceback

LOOKER = "pickleball_analyzer.look:Looker"
MARK = "@@ahead "


class Broken(RuntimeError):
    """這台電腦跑不起來，不是哪一分的問題。"""


class Ahead:
    """jobs：{編號: 要看的一段}。照順序看，一開始就全部交代。"""

    def __init__(self, jobs: dict[int, dict]):
        self.jobs, self.done, self.p, self.good, self.falls = jobs, {}, None, 0, 0
        self.part = 0.0  # 正在看的這一分看了多少

    def _start(self):
        self.p = subprocess.Popen([sys.executable, "-m", "pickleball_analyzer.ahead", LOOKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", errors="replace",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.environ.get("PYTHONPATH", "")])})
        self.mail: queue.Queue = queue.Queue()
        threading.Thread(target=self._listen, args=(self.p, self.mail), daemon=True).start()
        try:
            for n, job in self.jobs.items():
                if n not in self.done:
                    self.p.stdin.write(json.dumps({"n": n, **job}) + "\n")
            self.p.stdin.flush()
        except OSError:  # 一開就停了：wait 會發現
            pass

    def add(self, n: int, job: dict):
        """再多交代一件，排在最後面。"""
        self.jobs[n] = job
        if self.p:
            try:
                self.p.stdin.write(json.dumps({"n": n, **job}) + "\n")
                self.p.stdin.flush()
            except OSError:  # 剛好停了：wait 會重開，重新交代還沒做的
                pass

    @staticmethod
    def _listen(p, mail):
        for line in p.stdout:
            if line.startswith(MARK):
                mail.put(json.loads(line[len(MARK):]))
            else:
                sys.stderr.write(line)
        mail.put(None)

    def wait(self, n: int, tell):
        """等第 n 件看好。看不成就丟出錯誤。tell()：有新的進度。"""
        if n not in self.done and self.p is None:
            self._start()
        while n not in self.done:
            d = self.mail.get()
            if d is None:  # 不是出錯，是整個行程停掉了（記憶體不夠、程式庫當掉）：這一分算看不成，其他的重開一個接著看
                code, self.falls = self.p.wait(), self.falls + 1
                if self.falls > 2 and not self.good:
                    raise Broken(f"看畫面的程式一開就停掉（代碼 {code}），這台電腦可能缺了什麼。細節在這一場資料夾的 log.txt。")
                self.done[n], self.part = f"看畫面的程式停掉了（代碼 {code}）", 0.0
                self._start()
            elif "f" in d:
                self.part = d["f"]
            else:
                self.done[d["n"]], self.part = d.get("error"), 0.0
                self.good += "error" not in d
            tell()
        if self.done[n]:
            raise RuntimeError(self.done[n])

    def close(self):
        if self.p:
            self.p.kill()
            self.p.wait()
            self.p.stdin.close(), self.p.stdout.close()


# ---------------------------------------------------------------- 另一個行程
def view(looker, path: str, a: float, b: float, fps: float, size: tuple, tell, board: str | None, old: str | None):
    """old：以前看的（存檔）：只重新找球。"""
    from .look import Raw

    return looker.again(Raw.load(old), path, a, b, fps, size, tell) if old else looker(path, a, b, fps, size, tell, board)


def watch(looker, *what):
    """看一分 → (看到的, 之後要用的 Looker)。顯卡算到一半不行了（記憶體不夠、驅動程式出錯）就改用處理器：慢，但看得完。"""
    try:
        return view(looker, *what), looker
    except Exception:  # noqa: BLE001
        if getattr(looker, "dev", "cpu") == "cpu":
            raise
        traceback.print_exc()
        slow = type(looker)("cpu", looker.own)
        return view(slow, *what), slow  # 處理器也出錯：不是顯卡的問題，下一分還是用顯卡


def main(name: str):
    module, cls = name.split(":")
    jobs: queue.Queue = queue.Queue()

    def listen():
        for line in sys.stdin:
            jobs.put(json.loads(line))
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    say = lambda **d: print(MARK + json.dumps(d), flush=True)
    looker = None
    while True:
        j = jobs.get()
        try:
            looker = looker or getattr(importlib.import_module(module), cls)(None, j.get("own"))
            raw, looker = watch(looker, j["path"], j["a"], j["b"], j["fps"], tuple(j["size"]), lambda x: say(n=j["n"], f=round(min(max(float(x), 0.0), 1.0), 4)), j.get("board"), j.get("old"))
            raw.save(j["file"])
            say(n=j["n"])
        except Exception as e:  # noqa: BLE001 — 一分看不成，不能讓整場停下來
            traceback.print_exc()
            say(n=j["n"], error=f"{type(e).__name__}：{e}"[:400])


if __name__ == "__main__":
    main(sys.argv[1])
