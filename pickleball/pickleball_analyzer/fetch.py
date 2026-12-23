"""從影片連結下載要分析的片段：YouTube、Instagram、TikTok、X、Google Drive、直接的 .mp4 連結……（透過 yt-dlp）。

只抓畫面、不抓聲音；可以只抓其中一段（整場比賽常常超過一小時，分析一兩個回合不需要全部下載）。
請只分析你有權使用的影片。
"""
from __future__ import annotations

import glob
import ipaddress
import os
import re
import shutil
import socket
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

PROBLEMS = (  # (錯誤訊息裡的關鍵字, 給人看的說明)
    ("confirm you.re not a bot|sign in to confirm|login required|log in|cookies",
     "這個網站要求登入（雲端主機常被 YouTube／Instagram 擋下）。請改用「上傳檔案」，或在自己的電腦上執行。"),
    ("private video|members-only|join this channel", "這是私人或會員限定的影片，無法下載。"),
    ("not available in your country|geo", "這支影片在伺服器所在的地區不能播放。"),
    ("unavailable|removed|404|does not exist", "找不到這支影片，可能已被刪除或連結不完整。"),
    ("tunnel|proxy|allowlist|403 forbidden|name resolution|getaddrinfo|timed out|unreachable|refused",
     "伺服器的網路連不到這個網站。請改用「上傳檔案」，或允許這個網站的連線。"),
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


def is_link(text: str) -> bool:
    return bool(re.match(r"https?://\S+$", (text or "").strip(), re.I))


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


def fetch(url: str, out_dir: str, start: float | None = None, end: float | None = None, max_seconds: float | None = None,
          max_height: int = 1080, cookies: str | None = None, progress=None) -> Clip:
    """下載影片（或其中 start..end 秒）。max_seconds：太長時只取開頭這麼多秒。"""
    try:
        import yt_dlp
        from yt_dlp.utils import download_range_func
    except ImportError as e:
        raise FetchError('貼連結需要 yt-dlp：pip install "yt-dlp[default]"', str(e)) from e
    url = url.strip()
    if not is_link(url) or not _public(url):
        raise FetchError("這不是可以下載的影片連結。")
    start = link_start(url) if start is None else start
    os.makedirs(out_dir, exist_ok=True)
    before = set(glob.glob(os.path.join(out_dir, "*")))

    def hook(d):
        if progress and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            progress(min(0.99, d.get("downloaded_bytes", 0) / total) if total else 0.0)

    opts = {
        # 畫質優先、幀率其次：球很小又很快。AV1 很多環境解不開，盡量避開
        "format": "bv*[vcodec!^=av01]/b[vcodec!^=av01]/bv*/b",
        "format_sort": [f"res:{max_height}", "fps", "vcodec:h264", "br"],
        "outtmpl": os.path.join(out_dir, "%(id).80s.%(ext)s"),
        "restrictfilenames": True, "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True, "logger": _Quiet(),
        "progress_hooks": [hook], "retries": 3, "socket_timeout": 20, "cachedir": False,
        "js_runtimes": {"deno": {}, "node": {}},
    }
    if cookies:
        opts["cookiefile"] = cookies
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if info.get("entries"):
            info = next(iter(info["entries"]))
        length = info.get("duration")
        if length and start >= length:
            raise FetchError(f"起點超過影片長度（影片只有 {length:.0f} 秒）。")
        stop = end if end is not None else length
        if max_seconds and (stop is None or stop - start > max_seconds):
            stop = start + max_seconds
        cut = start > 0 or (stop is not None and (not length or stop < length - 1))
        done = None
        if cut and shutil.which("ffmpeg"):  # 只抓需要的那一段；從前一個關鍵幀開始，所以檔案會稍微早一點開始
            part = dict(opts, download_ranges=download_range_func(None, [(start, stop if stop is not None else float("inf"))]))
            try:
                with yt_dlp.YoutubeDL(part) as ydl:
                    done, cut = ydl.extract_info(url, download=True), False
            except yt_dlp.utils.DownloadError as e:
                if "ffmpeg" not in str(e):
                    raise
        if done is None:
            with yt_dlp.YoutubeDL(opts) as ydl:
                done = ydl.extract_info(url, download=True)
        if done.get("entries"):
            done = next(iter(done["entries"]))
    except FetchError:
        raise
    except Exception as e:  # yt-dlp 的錯誤種類很多，統一翻成看得懂的說明
        raise FetchError(explain(e), str(e)) from e
    got = [d.get("filepath") for d in done.get("requested_downloads") or [] if d.get("filepath")]
    got = got or [p for p in glob.glob(os.path.join(out_dir, "*")) if p not in before]
    if not got or not os.path.getsize(got[0]):
        raise FetchError("下載完成但沒有拿到影片檔。")
    if progress:
        progress(1.0)
    title = str(done.get("title") or os.path.basename(got[0]))
    return Clip(got[0], title, url, 0.0, start, stop) if cut else Clip(got[0], title, url, start)
