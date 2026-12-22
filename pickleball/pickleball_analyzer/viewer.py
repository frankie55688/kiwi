"""產生自包含的 3D 回放網頁（資料直接嵌入，不需伺服器或外部函式庫）。"""
from __future__ import annotations

import html
import json
import os

TEMPLATE = os.path.join(os.path.dirname(__file__), "viewer_template.html")


def render_viewer(result: dict) -> str:
    with open(TEMPLATE, encoding="utf-8") as f:
        tpl = f.read()
    data = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    title = html.escape(result.get("meta", {}).get("title", "Pickleball replay"))
    return tpl.replace("__TITLE__", title).replace("__DATA__", data)


def write_viewer(result: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_viewer(result))
    return path
