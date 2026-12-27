"""從影片連結下載要分析的片段：YouTube、Instagram、TikTok、X、Google Drive、直接的 .mp4 連結……（透過 yt-dlp）。

可以只抓其中一段（整場比賽常常超過一小時，分析一兩個回合不需要全部下載）；還不知道要哪一段時，先抓一份小的來找回合。
請只分析你有權使用的影片。
"""
from __future__ import annotations

import glob
import importlib
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

PROBLEMS = (  # (錯誤訊息裡的關鍵字, 給人看的說明)
    ("confirm you.re not a bot|sign in to confirm|login required|log in|cookies",
     "這個網站要求登入才能下載（在雲端主機上執行時常常會這樣）。請改用影片檔。"),
    ("private video|members-only|join this channel", "這是私人或會員限定的影片，無法下載。"),
    ("not available in your country|geo", "這支影片在這個地區不能播放。"),
    (r"unavailable|video is not available|removed|\b404\b|does not exist", "找不到這支影片，可能已被刪除或連結不完整。"),
    (r"no space left|not enough space|winerror 112\b", "硬碟空間不夠，沒辦法下載。請清出空間再試一次。"),
    (r"tunnel|proxy|allowlist|name ?resolution|failed to resolve|getaddrinfo|timed out|unreachable|refused|connection (aborted|reset)|winerror 100\d\d",
     "連不到這個網站。請確認網路有通，再試一次；還是不行就改用影片檔。"),
    (r"\b403\b|forbidden|format is not available|unable to extract|nsig|signature",
     "這個網站沒有給影片：可能是剛改版，下載工具還沒跟上。請過幾天再試，或改用影片檔。"),
    ("unsupported url|no video", "這個連結裡找不到影片。請確認是影片頁面的連結。"),
    ("drm", "這支影片有版權保護（DRM），無法下載。"),
)


class FetchError(RuntimeError):
    """給使用者看的下載錯誤；detail 是原始訊息。"""

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail


@dataclass
class Clip:
    path: str
    title: str
    url: str
    offset: float  # 檔案的第 0 秒是原影片的第幾秒
    start: float = 0.0  # 要分析檔案裡的哪一段（秒）
    end: float | None = None
    full: bool = True  # 這就是最好的畫質；False：只夠用來找回合


def is_link(text: str) -> bool:
    return bool(re.match(r"https?://\S+$", (text or "").strip(), re.I))


def video_id(url: str) -> str:
    """同一部影片有好幾種連結（短網址、後面帶時間的），要認得出來是同一部。"""
    m = re.search(r"(?:youtu\.be/|[?&]v=|/(?:shorts|live|embed)/)([\w-]{11})(?![\w-])", url or "")
    return m[1] if m else (url or "").strip()


def parse_time(text) -> float | None:
    """"90"、"1:30"、"1:02:03"、"1h2m3s" → 秒。"""
    if text is None or str(text).strip() == "":
        return None
    t = str(text).strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?s?", t):
        return float(t.rstrip("s"))
    if re.fullmatch(r"\d+(:\d{1,2}){1,2}(\.\d+)?", t):
        out = 0.0
        for part in t.split(":"):
            out = out * 60 + float(part)
        return out
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?", t)
    if m and any(m.groups()):
        h, mi, s = (int(g or 0) for g in m.groups())
        return float(h * 3600 + mi * 60 + s)
    raise ValueError(f"看不懂的時間：{text}（例：1:30）")


def link_start(url: str) -> float:
    """連結本身帶的起點（…?t=83 或 &start=83）。"""
    q = parse_qs(urlparse(url).query)
    for k in ("t", "start", "time_continue"):
        if q.get(k):
            try:
                return parse_time(q[k][0]) or 0.0
            except ValueError:
                pass
    return 0.0


def _public(url: str) -> bool:
    """網頁服務會替別人抓連結，所以不接受指向內部網路的位址。"""
    host = urlparse(url).hostname or ""
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        pass
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")) or "." not in host:
        return False
    try:
        return all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(host, None))
    except (OSError, ValueError):
        return True  # 在代理伺服器後面查不到 DNS 是正常的


class _Quiet:
    """yt-dlp 的訊息不直接印出來；錯誤會變成 FetchError。"""

    def debug(self, _):
        pass

    info = warning = error = debug


def explain(error: Exception | str) -> str:
    text = str(error)
    for pattern, message in PROBLEMS:
        if re.search(pattern, text, re.I):
            return message
    return "下載失敗：" + re.sub(r"\s+", " ", re.sub(r"\x1b\[[0-9;]*m|ERROR:\s*", "", text))[:200]


def fresh(*more: str):
    """影片網站常常改版，舊的下載工具會抓不到，或只抓得到很模糊的版本。所以每次下載前先換成最新的；已經是最新的話只要一兩秒。

    只有 Windows 安裝包會這樣做：PICKLEBALL_UV 是它附的安裝工具，東西都裝在它自己的資料夾裡。更新不了就用原本的。"""
    tool = os.environ.get("PICKLEBALL_UV")
    if not tool:
        return
    try:
        subprocess.run([tool, "pip", "install", "--quiet", "--python", sys.executable, "--upgrade-package", "yt-dlp", *more, "yt-dlp[default,deno]"],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    except (OSError, subprocess.SubprocessError):
        pass
    importlib.invalidate_caches()


def _library():
    """yt-dlp。這個行程第一次用到時先更新；上一次更新到一半被關掉、打不開的話，整個重裝。"""
    if "yt_dlp" not in sys.modules:
        fresh()
    try:
        import yt_dlp
    except ImportError:
        fresh("--reinstall-package", "yt-dlp")
        try:
            import yt_dlp
        except ImportError as e:
            raise FetchError('貼連結需要 yt-dlp：pip install "yt-dlp[default]"', str(e)) from e
    return yt_dlp


class _Site:
    """一個連結：先問資料，再下載。錯誤統一變成 FetchError。"""

    PICTURE = "bv*[vcodec!^=av01]/b[vcodec!^=av01]/bv*/b"  # AV1 很多環境解不開，盡量避開
    WITH_SOUND = "bv*[vcodec!^=av01]+ba/bv*[vcodec!^=av01]/bv*+ba/bv*/b"  # 畫面和聲音常常是分開的兩個檔案，要有 ffmpeg 才能合起來

    def __init__(self, url: str, cookies: str | None = None):
        self.url, self.info = url.strip(), None
        if not is_link(self.url) or not _public(self.url):
            raise FetchError("這不是可以下載的影片連結。")
        self.lib = _library()
        self.tool = shutil.which("ffmpeg")
        self.opts = {
            "format": self.WITH_SOUND if self.tool else self.PICTURE, "merge_output_format": "mp4/mkv", "outtmpl": "%(id).80s.%(ext)s",
            "restrictfilenames": True, "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True, "logger": _Quiet(),
            "retries": 3, "socket_timeout": 20, "cachedir": False, "js_runtimes": {"deno": {}, "node": {}}, **({"cookiefile": cookies} if cookies else {}),
        }

    def ask(self, sort: list[str], download: bool = False, folder: str = "", **more) -> dict:
        try:
            with self.lib.YoutubeDL({**self.opts, "format_sort": sort, **({"outtmpl": os.path.join(folder, self.opts["outtmpl"])} if folder else {}), **more}) as ydl:
                info = ydl.extract_info(self.url, download=download)
        except FetchError:
            raise
        except Exception as e:  # yt-dlp 的錯誤種類很多，統一翻成看得懂的說明
            raise FetchError(explain(e), str(e)) from e
        return next(iter(info["entries"])) if info.get("entries") else info

    def about(self) -> dict:
        self.info = self.info or self.ask(best(1080))
        return self.info

    def save(self, folder: str, sort: list[str], span: tuple[float, float | None] | None, progress=None) -> tuple[str, dict]:
        """下載（或只下載 span 那一段）到 folder。"""
        os.makedirs(folder, exist_ok=True)
        before, more = set(glob.glob(os.path.join(folder, "*"))), {}
        if span:
            from yt_dlp.utils import download_range_func

            more["download_ranges"] = download_range_func(None, [(span[0], span[1] if span[1] is not None else float("inf"))])
        with _Meter(self, folder, before, sort, span, progress) as meter:
            done = self.ask(sort, True, folder, progress_hooks=[meter.hook], **more)
        got = [d.get("filepath") for d in done.get("requested_downloads") or [] if d.get("filepath")]
        got = got or [p for p in glob.glob(os.path.join(folder, "*")) if p not in before]
        if not got or not os.path.getsize(got[0]):
            raise FetchError("下載完成但沒有拿到影片檔。")
        if progress:
            progress(1.0)
        return got[0], done


class _Meter:
    """下載到哪裡了。畫面和聲音是兩個檔案；只抓一段時由 ffmpeg 直接存檔，問不到進度。所以一律看檔案長多大了。"""

    def __init__(self, site: _Site, folder: str, before: set, sort: list[str], span, progress):
        self.folder, self.before, self.tell, self.total, self.stop, self.top = folder, before, progress, 0.0, threading.Event(), 0.0
        self.side = threading.Thread(target=self._watch, daemon=True)
        if progress:
            info = site.ask(sort)
            length = info.get("duration") or 0
            size = [f.get("filesize") or f.get("filesize_approx") or 125 * (f.get("tbr") or 0) * length for f in info.get("requested_formats") or [info]]
            part = ((span[1] if span[1] is not None else length) - span[0]) / length if span and length else 1.0
            self.total = sum(size) * part if all(size) else 0.0
            self.side.start()

    def hook(self, d: dict):
        if not self.total and d.get("status") == "downloading":  # 事先問不到大小的：下載時才知道
            self.total = float(d.get("total_bytes") or d.get("total_bytes_estimate") or 0)

    def _watch(self):
        while not self.stop.wait(0.4):
            size = 0
            for p in glob.glob(os.path.join(self.folder, "*")):
                try:
                    size += 0 if p in self.before else os.path.getsize(p)
                except OSError:  # 剛好被改名
                    pass
            if self.total and (f := min(0.99, size / self.total)) > self.top:
                self.top = f
                self.tell(f)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.side.is_alive():
            self.side.join()


def best(height: int) -> list[str]:
    """畫質優先、幀率其次：球很小又很快。"""
    return [f"res:{height}", "fps", "vcodec:h264", "acodec:aac", "br"]


def about(url: str, cookies: str | None = None) -> dict:
    """先不下載，只問影片的標題、長度（秒；有些網站不說）。"""
    info = _Site(url, cookies).about()
    return {"title": str(info.get("title") or ""), "length": info.get("duration")}


def sketch(url: str, out_dir: str, cookies: str | None = None, progress=None) -> Clip:
    """整支影片的小檔：360p 的畫面加聲音，用來找出每個回合在哪裡。網站只有一種畫質時，就是那一份。"""
    site = _Site(url, cookies)
    path, done = site.save(out_dir, ["res:360", "vcodec:h264", "acodec:aac"], None, progress)
    tall = lambda info: max([f.get("height") or 0 for f in info.get("requested_formats") or [info]])
    return Clip(path, str(done.get("title") or os.path.basename(path)), site.url, 0.0, full=tall(done) >= tall(site.about()))


def fetch(url: str, out_dir: str, start: float | None = None, end: float | None = None, max_seconds: float | None = None,
          max_height: int = 1080, cookies: str | None = None, progress=None) -> Clip:
    """下載影片（或其中 start..end 秒）。max_seconds：太長時只取開頭這麼多秒。"""
    site = _Site(url, cookies)
    start = link_start(site.url) if start is None else start
    length = site.about().get("duration")
    if length and start >= length:
        raise FetchError(f"起點超過影片長度（影片只有 {length:.0f} 秒）。")
    stop = end if end is not None else length
    if max_seconds and (stop is None or stop - start > max_seconds):
        stop = start + max_seconds
    cut = start > 0 or (stop is not None and (not length or stop < length - 1))
    if cut and site.tool:  # 只抓需要的那一段；從前一個關鍵幀開始，所以檔案會稍微早一點開始
        try:
            path, done = site.save(out_dir, best(max_height), (start, stop), progress)
            return Clip(path, str(done.get("title") or os.path.basename(path)), site.url, start)
        except FetchError as e:
            if "ffmpeg" not in e.detail:
                raise
    path, done = site.save(out_dir, best(max_height), None, progress)
    title = str(done.get("title") or os.path.basename(path))
    return Clip(path, title, site.url, 0.0, start, stop) if cut else Clip(path, title, site.url, start)
