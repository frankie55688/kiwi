"""標記表 → Excel。第一頁一分一列，欄位順序和標記規則的表一樣；後面幾頁放軟體原本的答案、每一拍、設定和版本。"""
from __future__ import annotations

import io
import time

from . import marks
from .marks import FIELDS, JUDGED, UNSURE

HEAD = ["局", "回合", *(FIELDS[f][0] for f in FIELDS if f != "note"), "備註", "在第幾拍結束", "由哪一隊結束", "第三拍效果", "發球的是哪一對（英文全名）"]
STATE = {"": "還沒看", "done": "看過了", "skip": "不是一分"}


def _clock(t) -> str:
    """時:分:秒（到小數一位）。"""
    if not isinstance(t, (int, float)):
        return ""
    t = round(float(t), 1)
    return f"{int(t) // 3600:02d}:{int(t) // 60 % 60:02d}:{t % 60:04.1f}"


def book(sheet: dict, title: str = "", source: str = "") -> bytes:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()
    num, held = marks.number(sheet), lambda r, f: not sheet["fill"].get(f, True) and marks.own(r, f) is None
    names = marks.called(sheet)  # 兩隊的名字都寫了，就用名字；沒有就是 A、B
    side, told = lambda v: names.get(v, v), lambda t: marks.told(t, names) if t else t
    show = lambda f, v: "" if v is None else _clock(v) if f in ("start", "end") else side(v) if f in ("serve", "winner") else v
    wide = max([9, *(1.2 * len(n) + 2 for n in names.values())])
    bold, gray, warn, bad = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="44546A"), PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="F8CBAD")
    plain = Font(name="Arial")

    def page(ws, head, rows, width=None, tint=None):
        ws.append(head)
        for r in rows:
            ws.append(["" if v is None else v for v in r])
        for c in ws[1]:
            c.font, c.fill, c.alignment = bold, gray, Alignment(horizontal="center", vertical="center", wrap_text=True)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font = plain
                c.alignment = Alignment(horizontal="left" if (width or {}).get(c.column, 0) > 20 else "center", vertical="top", wrap_text=(width or {}).get(c.column, 0) > 20)
        for (i, j), fill in (tint or {}).items():
            ws.cell(i, j).fill = fill
        for k in range(1, len(head) + 1):
            ws.column_dimensions[get_column_letter(k)].width = (width or {}).get(k) or max(wide if any(r[k - 1] in names.values() for r in rows) else 9, 2.1 * max(len(str(head[k - 1])), 4) + 2)
        ws.freeze_panes, ws.auto_filter.ref = "C2", ws.dimensions

    rows = marks.counted(sheet)
    out, tint = [], {}
    for i, r in enumerate(rows, 2):
        last, who = marks.ending(r) or ("", "")
        vals = {f: None if held(r, f) else marks.answer(r, f) for f in FIELDS}
        out.append([*num[r["id"]], *(show(f, vals[f]) for f in FIELDS), last, side(who), marks.effect(r), sheet["teams"][vals["serve"]]["name"] if vals["serve"] in names else None])
        for j, f in enumerate(FIELDS, 3):  # 還沒確認過、又沒有把握的：上色提醒
            a = r["auto"].get(f) or {}
            if f in JUDGED and marks.own(r, f) is None and r.get("state") != "done":
                if vals[f] is None or vals[f] == UNSURE or a.get("c") == "低":
                    tint[(i, j)] = bad
                elif a.get("c") == "中":
                    tint[(i, j)] = warn
    ws = wb.active
    ws.title = "標記表"
    page(ws, HEAD, out, {3: 13, 4: 13, 13: 34, len(HEAD): 38}, tint)

    head = ["局", "回合", "狀態"]
    for f in JUDGED:
        head += [FIELDS[f][0] + "　軟體", "信心", "理由", "隱藏答案時標的", "看過答案後改的", "最後採用"]
    out = []
    for r in rows:
        line = [*num[r["id"]], STATE[r.get("state") or ""]]
        for f in JUDGED:
            a = r["auto"].get(f) or {}
            line += [side(a.get("v")), a.get("c"), told(a.get("why")), side(r["blind"].get(f)), side(r["mine"].get(f)), None if held(r, f) else side(marks.answer(r, f))]
        out.append(line)
    page(wb.create_sheet("軟體和我的答案"), head, out, {k: 26 for k in range(6, len(head) + 1, 6)})

    out = [[*num[r["id"]], s["n"], _clock(s["t"]), side(s.get("team")), s.get("side"), s.get("x"), s.get("y"), s.get("c"), told(s.get("why"))] for r in rows for s in r.get("shots", [])]
    page(wb.create_sheet("每一拍"), ["局", "回合", "第幾拍", "時間", "擊球隊", "近端／遠端", "擊球位置：離左邊線（公尺）", "擊球位置：離球網（公尺）", "信心", "理由"], out, {4: 13, 7: 18, 8: 18, 10: 34})

    about, s = sheet.get("about") or {}, sheet.get("sample")
    lines = [("影片", title), ("影片來源", source), ("匯出時間", time.strftime("%Y-%m-%d %H:%M")), ("軟體版本", " ".join(x for x in (about.get("version"), f"（程式識別碼 {about['code']}）" if about.get("code") else "") if x)), ("分析日期", about.get("date")),
             ("做了哪些階段", "、".join({"cut": "切出每一分", "look": "細看每一分"}.get(k, k) for k in about.get("stages") or [])), *((f"模型：{k}", v) for k, v in (about.get("models") or {}).items()), *((f"套件：{k}", v) for k, v in (about.get("packages") or {}).items()),
             *((f"設定：{k}", str(v)) for k, v in (about.get("settings") or {}).items()), *((f"這一場量到的：{k}", str(v)) for k, v in (about.get("measured") or {}).items()), *((names.get(t) or f"{t} 隊", "，".join(x for x in ((sheet["teams"].get(t) or {}).get("name"), (sheet["teams"].get(t) or {}).get("where")) if x)) for t in marks.TEAMS),
             ("由軟體先填的欄位", "、".join(FIELDS[f][0] for f in JUDGED if sheet["fill"].get(f, True))), ("由自己標的欄位", "、".join(FIELDS[f][0] for f in JUDGED if not sheet["fill"].get(f, True)) or "無"),
             ("信度抽樣", f"從 {s['of']} 分裡隨機抽 {s['n']} 分，亂數種子 {s['seed']}，{s['at']}；這一場抽到 {len(s['ids'])} 分" + (f"（另外 {s['skipped']} 分抽之前就看過軟體的答案，沒有放進去抽）" if s.get("skipped") else "") if s else "還沒抽"),
             ("第一頁的顏色", "紅色：還沒確認，而且無法判斷或信心低。黃色：還沒確認，信心中。看過之後就沒有顏色"), ("場地座標", "場地寬 6.10 公尺、半場 6.71 公尺（球網到底線）。擊球位置是擊球球員兩腳中間的地面位置；正負號：近端為正，遠端為負")]
    page(wb.create_sheet("設定與版本"), ["項目", "內容"], [[k, v] for k, v in lines], {1: 26, 2: 90})
    f = io.BytesIO()
    wb.save(f)
    return f.getvalue()
