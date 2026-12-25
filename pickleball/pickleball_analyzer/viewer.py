"""產生自包含的檢視器網頁（實際影片疊上球路與數據＋3D 動畫）：單一 HTML，資料與程式都在裡面，不需伺服器、離線可用。

網頁本身由 viewer/（three.js）打包成 web/viewer.html；這裡只負責把分析結果放進去。
"""
from __future__ import annotations

import base64
import gzip
import html
import json
import os

TEMPLATE = os.path.join(os.path.dirname(__file__), "web", "viewer.html")


def render_viewer(result: dict, note: str = "", autoplay: bool = True, video: str | list | None = None, back: str | None = None, more: dict | None = None, player: str | None = None) -> str:
    """note：顯示在「說明」分頁最上面的一段話（例如資料來源）。video：原影片的網址（可以和 3D 畫面疊著比對）；合併的比賽可以一段一個。
    back：回上一頁的網址。more：整場還在分析時，去哪裡問有沒有新的回合 {"url", "have"（現在有幾段）}。
    player：web/player.js 的網址。有它才能逐格放映（畫面和數據一定對得上）；沒有就用瀏覽器自己的播放器。"""
    with open(TEMPLATE, encoding="utf-8") as f:
        page = f.read()
    raw = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
    data = "gz:" + base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()
    meta, summary = result.get("meta", {}), result.get("summary", {})
    title = html.escape(meta.get("title") or "匹克球比賽分析")
    desc = html.escape(f"匹克球比賽的 3D 重建回放：{summary.get('rallies', 0)} 回合、{summary.get('shots', 0)} 拍，"
                       "每一拍的球速、過網高度、擊球點與落點，可以自由換視角觀看。")
    options = json.dumps({"auto": autoplay, **{k: v for k, v in (("video", video), ("back", back), ("more", more), ("player", player)) if v}}).replace("</", "<\\/") + ";window.__NOTE__=" + json.dumps(note, ensure_ascii=False).replace("</", "<\\/")
    return (page.replace("__TITLE__", title, 1).replace("__DESC__", desc, 1)
            .replace("<script id=\"replay\"", f"<script>window.__OPTS__={options}</script>\n<script id=\"replay\"", 1)
            .replace("__DATA__", data, 1))


def write_viewer(result: dict, path: str, **options) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_viewer(result, **options))
    return path
