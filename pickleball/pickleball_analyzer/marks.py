"""標記表：一分一列。每一格分開記三份答案，誰也不蓋掉誰。

  auto   軟體的答案 {"v": 值, "c": "高"|"中"|"低", "why": 理由}。看不出來：v 是「無法判斷」，why 寫原因。
         重新分析時，舊的那一份收進 older，不刪。
  blind  「隱藏軟體答案」時自己先標的。按下「標完」就鎖住，不能再改。做信度只用這一份。
  mine   看得到軟體答案的時候，自己改的。
  標完之前就在畫面上看過軟體答案的那幾分記成 peeked：不算「隱藏」，不能拿來做信度。

最後採用的答案：mine → blind → 照規則推得出來的（自己改了總拍數，例如只有 4 拍，第五拍就一定是「無」）→ auto。
每改一次就在 marks.log.jsonl 多寫一行，只加不改。
"""
from __future__ import annotations

import json
import os
import re
import time

UNSURE = "無法判斷"
EMPTY = "空著"  # 沒有第三拍：舊標記表的規則是空著
TEAMS = ("A", "B")
LEVELS = ("高", "中", "低")
# 欄位（順序就是標記表的順序）→ (名稱, 可以填的值)。沒有列出值的填數字或文字
FIELDS = {
    "start": ("開始時間", None),
    "end": ("結束時間", None),
    "serve": ("發球隊", TEAMS),
    "second": ("第二拍落點", ("中", "後", "無")),
    "third": ("第三拍球種", ("吊球", "抽球", "其他", EMPTY)),
    "fourth": ("第四拍", ("高", "低", "高擋", "低擋", "落地", "結束")),
    "fifth": ("第五拍球種", ("吊球", "抽球", "其他", "無")),
    "net": ("第幾拍到網前", ("沒到", "無")),  # 或 5、7、9……
    "total": ("總拍數", None),
    "winner": ("得分隊", TEAMS),
    "note": ("備註", None),
}
JUDGED = ("serve", "second", "third", "fourth", "fifth", "net", "total", "winner")  # 要判斷的欄位：有信心程度，也要做信度
SAME = 0.5  # 兩段時間重疊超過這個比例，就是同一分


def other(team: str) -> str:
    return "B" if team == "A" else "A"


# ---------------------------------------------------------------- 兩隊的名字（存的一律是 A、B，給人看的時候才換成名字）
def surnames(name: str) -> str:
    """兩位球員的全名 → 姓，和轉播的計分板一樣：Alex Rivera / Sam Okafor → Rivera / Okafor。只有一個名字的照原樣。"""
    who = [p.split()[-1] for p in re.split(r"[/／&＆、,，+＋]|(?i:\band\b)", name) if p.strip()]
    return " / ".join(who) if len(who) > 1 else name.strip()


def called(sheet: dict) -> dict[str, str]:
    """畫面和 Excel 上怎麼叫這兩隊：{"A": 姓, "B": 姓}。兩隊的名字都寫了才有；沒有就是空的，照樣用 A、B。"""
    full = {t: (sheet["teams"].get(t) or {}).get("name") or "" for t in TEAMS}
    if not all(full.values()):
        return {}
    short = {t: surnames(n) for t, n in full.items()}
    return short if short["A"] != short["B"] else full


def told(text: str, names: dict) -> str:
    """句子裡的「A 隊」換成名字。"""
    return re.sub(r" ([AB]) 隊", lambda m: f" {names[m[1]]} ", text) if names else text


def common(sheets: list[dict]) -> dict[str, str]:
    """幾場放在一起看的時候怎麼叫：都是同樣兩隊就用名字，不然說是計分板上的哪一隊。"""
    names, where = [called(s) for s in sheets], [{t: (s["teams"].get(t) or {}).get("where") for t in TEAMS} for s in sheets]
    for q in (names, where):
        if q and q[0] and all(q[0].values()) and all(x == q[0] for x in q):
            return q[0]
    return {t: f"{t} 隊" for t in TEAMS}


def valid(field: str, v) -> bool:
    """這一格可不可以填 v。"""
    if field not in FIELDS:
        return False
    if field == "note":
        return isinstance(v, str) and len(v) <= 500
    if field in ("start", "end"):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1e6
    if v == UNSURE:
        return True
    if isinstance(v, bool):
        return False
    if field == "total":
        return isinstance(v, int) and 1 <= v <= 200
    if field == "net" and isinstance(v, int):
        return v >= 5 and v % 2 == 1 and v <= 199
    return isinstance(v, str) and v in FIELDS[field][1]


# ---------------------------------------------------------------- 答案
def implied(total, serve=None, winner=None) -> dict:
    """總拍數已經決定的欄位（標記規則：沒有第三拍就空著，沒打到第四拍是「結束」，沒有第五拍填「無」）。"""
    if not isinstance(total, int):
        return {}
    out = {"third": EMPTY} if total < 3 else {}
    if total < 4 or (total == 4 and serve in TEAMS and serve == winner):  # 第四拍沒打，或沒打回去
        out["fourth"] = "結束"
    if total < 5:
        out["fifth"] = out["net"] = "無"
    return out


def own(r: dict, field: str, who: tuple = ("mine", "blind")):
    """自己標的答案（包括自己標的總拍數已經決定的那幾格）；沒標過是 None。"""
    get = lambda f: next((r[w][f] for w in who if f in r.get(w, {})), None)
    v = get(field)
    if v is None and get("total") is not None:
        other_ = lambda f: get(f) if get(f) is not None or who == ("blind",) else (r["auto"].get(f) or {}).get("v")
        v = implied(get("total"), other_("serve"), other_("winner")).get(field)
    return v


def answer(r: dict, field: str):
    """最後採用的答案；沒有人填過就是 None。看過、按了確認的那幾分，用確認當時軟體的答案，之後軟體重算也不會變。"""
    v = own(r, field)
    if v is None and field in r.get("kept", {}):
        return r["kept"][field]
    return (r["auto"].get(field) or {}).get("v") if v is None else v


def known(r: dict, field: str):
    """同 answer()，但「無法判斷」也當成 None。"""
    v = answer(r, field)
    return None if v == UNSURE else v


def ending(r: dict) -> tuple[int, str] | None:
    """這一分在第幾拍、由哪一隊結束（失誤的那一拍也算一拍）。"""
    k, sv = known(r, "total"), known(r, "serve")
    return None if k is None or sv is None else (k, sv if k % 2 else other(sv))


def effect(r: dict) -> str:
    """第三拍效果。沒有第三拍：空字串；缺資料：無法判斷。"""
    k, sv, won, fourth = (known(r, f) for f in ("total", "serve", "winner", "fourth"))
    if k is None:
        return UNSURE
    if k < 3:
        return ""
    if k <= 4 and (sv is None or won is None):
        return UNSURE
    if k == 3:
        return "直接得分" if won == sv else "直接失誤"
    if k == 4 and won == sv:
        return "直接得分"
    return {"高": "遭受攻擊", "低": "未遭受攻擊", "高擋": "未遭受攻擊", "低擋": "未遭受攻擊", "落地": "未遭受攻擊"}.get(fourth, UNSURE)


def clashes(r: dict) -> list[str]:
    """同一分裡互相對不起來的答案。"""
    k, out = known(r, "total"), []
    if k is None:
        return out
    third, fourth, fifth, net = (known(r, f) for f in ("third", "fourth", "fifth", "net"))
    sv, won = known(r, "serve"), known(r, "winner")
    if third is not None and (third == EMPTY) != (k < 3):
        out.append(f"總共 {k} 拍，第三拍{'應該空著' if k < 3 else '不應該空著'}")
    if fourth is not None:
        gone = k < 4 or (k == 4 and None not in (sv, won) and won == sv)  # 第四拍沒打，或沒打回去
        if gone and fourth != "結束":
            out.append(f"總共 {k} 拍{'，發球隊得分' if k == 4 else ''}，第四拍應該是「結束」")
        if fourth == "結束" and k > 4:
            out.append(f"總共 {k} 拍，第四拍不會是「結束」")
        if fourth == "結束" and k == 4 and None not in (sv, won) and won != sv:
            out.append("第四拍就得分了，所以有打回去，不是「結束」")
    for v, name in ((fifth, "第五拍球種"), (net, "第幾拍到網前")):
        if v is not None and (v == "無") != (k < 5):
            out.append(f"總共 {k} 拍，{name}{'應該填「無」' if k < 5 else '不應該是「無」'}")
    if isinstance(net, int) and net > k:
        out.append(f"總共只有 {k} 拍，不會在第 {net} 拍到網前")
    return out


# ---------------------------------------------------------------- 有沒有先看過軟體的答案
def peeked(r: dict) -> bool:
    """標完之前，這一分的軟體答案是不是已經在畫面上看過了。"""
    return bool(r.get("peeked") or (not r.get("locked") and (r.get("seen") or any(f in r["mine"] for f in JUDGED))))


def _peek(sheet: dict, i: str | None):
    """第 i 分現在就在畫面上：看得到軟體的答案就記下來。"""
    r = next((q for q in sheet["rallies"] if q["id"] == i), None)
    if r is not None and not sheet["blind"] and not r.get("locked") and any(f in r["auto"] for f in JUDGED):
        r["peeked"] = True


# ---------------------------------------------------------------- 整張表
def fresh(about: dict | None = None) -> dict:
    return {"v": 1, "about": about or {}, "teams": {}, "rallies": [], "blind": False, "place": {}, "fill": {f: True for f in JUDGED}, "sample": None, "older": []}


def counted(sheet: dict) -> list[dict]:
    """算數的每一分，照時間排。標成「不是一分」的不算。"""
    return sorted((r for r in sheet["rallies"] if r.get("state") != "skip"), key=lambda r: known(r, "start") or 0.0)


def number(sheet: dict) -> dict[str, tuple[int, int]]:
    """每一分是第幾局第幾回合。自己說過「這一分是新的一局」就照自己的，不然照軟體的。"""
    out, game, n = {}, 1, 0
    for i, r in enumerate(counted(sheet)):
        if i and r.get("new_game", r["auto"].get("new_game", {}).get("v", False)):
            game, n = game + 1, 0
        n += 1
        out[r["id"]] = (game, n)
    return out


def score(sheet: dict) -> dict[str, tuple[int, int] | None]:
    """每一分打完之後，這一局的比分 (A, B)：發球隊贏了才加分。前面有一分不知道，這一局後面就都不知道。"""
    num, out, at, pts = number(sheet), {}, None, None
    for r in counted(sheet):
        game = num[r["id"]][0]
        if game != at:
            at, pts = game, (0, 0)
        sv, won = known(r, "serve"), known(r, "winner")
        if sv is None or won is None:
            pts = None
        elif pts and sv == won:
            pts = (pts[0] + (won == "A"), pts[1] + (won == "B"))
        out[r["id"]] = pts
    return out


def order(sheet: dict) -> dict[str, str]:
    """照雙打的發球規則，不該輪到這一隊發球的那幾分 → 為什麼。多半是前面漏了一分、多切一分，或有一格標錯。
    每一隊有兩位發球員，輸一分換一位，兩位都輸了才換隊；只有每一局最先發球的那一隊只有一位。"""
    num, out, game, may = number(sheet), {}, None, set()  # may：現在可能是（哪一隊, 第幾位發球員）
    for r in counted(sheet):
        sv, won, first = known(r, "serve"), known(r, "winner"), num[r["id"]][0] != game
        game = num[r["id"]][0]
        if first:
            may = {(t, 2) for t in TEAMS}
        if sv is not None:
            now = {q for q in may if q[0] == sv}
            if not now:
                out[r["id"]] = f"照發球順序，這一分應該是 {other(sv)} 隊發球：前面可能漏了一分，或有一格標錯"
                now = {(sv, 1), (sv, 2)}
            may = now
        lost = {(other(t), 1) if k == 2 else (t, 2) for t, k in may}
        may = may | lost if sv is None or won is None else may if won == sv else lost
    return out


# ---------------------------------------------------------------- 改一格
def edit(sheet: dict, op: dict) -> list:
    """照 op 改這張表，回傳要記進紀錄檔的一行 [分, 做了什麼, 原本, 改成, 方式]。不合理的就 ValueError。"""
    do = op.get("do")
    if do in ("place", "blind"):  # 換到另一分、打開或關掉隱藏：換之前和換之後，畫面上的是哪一分
        _peek(sheet, sheet["place"].get("id"))
        if do == "place":  # 看到哪裡了（下次打開從這裡繼續）
            sheet["place"] = {k: v for k, v in (op.get("place") or {}).items() if k in ("id", "filter", "slow", "hint") and isinstance(v, (str, bool, int, float))}
        else:
            sheet["blind"] = bool(op.get("on"))
        _peek(sheet, sheet["place"].get("id"))
        return [] if do == "place" else ["", "blind", None, sheet["blind"], ""]
    if do == "fill":
        if op.get("field") not in JUDGED:
            raise ValueError("沒有這個欄位")
        sheet["fill"][op["field"]] = bool(op.get("on"))
        return ["", "fill", op["field"], bool(op.get("on")), ""]
    if do == "team":
        name = " ".join(str(op.get("name") or "").split())[:80]
        if op.get("team") not in TEAMS:
            raise ValueError("只有 A 隊和 B 隊")
        if name and name == (sheet["teams"].get(other(op["team"])) or {}).get("name"):
            raise ValueError("兩隊的名字一樣，分不出來")
        old = sheet["teams"].get(op["team"], {}).get("name")
        sheet["teams"].setdefault(op["team"], {})["name"] = name
        return ["", "team " + op["team"], old, name, ""]
    if do == "add":
        a, b = op.get("start"), op.get("end")
        if not (valid("start", a) and valid("end", b) and b > a):
            raise ValueError("結束時間要比開始時間晚")
        r = {"id": op.get("id") or f"m{round(a * 1000)}", "auto": {}, "blind": {}, "mine": {"start": round(float(a), 3), "end": round(float(b), 3)}, "state": "", "shots": [], "added": True}
        if any(q["id"] == r["id"] for q in sheet["rallies"]):
            raise ValueError("這一分已經加過了")
        sheet["rallies"].append(r)
        return [r["id"], "add", None, [r["mine"]["start"], r["mine"]["end"]], ""]
    r = next((q for q in sheet["rallies"] if q["id"] == op.get("id")), None)
    if r is None:
        raise ValueError("找不到這一分")
    _peek(sheet, r["id"])
    if do == "state":  # "" 還沒看 | done 看過了 | skip 不是一分
        new, old = op.get("state"), r.get("state", "")
        if new not in ("", "done", "skip"):
            raise ValueError("沒有這種狀態")
        r["state"] = new
        if new == "done" and sheet["blind"] and not r.get("locked"):
            r["peeked"] = peeked(r)
            r["locked"] = _now()  # 自己先標的答案從這裡開始不能再改
            if old_ := {f: r["mine"].pop(f) for f in JUDGED if f in r["mine"]}:  # 隱藏之前改過的：另外收著，最後採用的是剛剛標的
                r["earlier"] = {**r.get("earlier", {}), **old_}
        r.pop("kept", None)
        if new == "done":
            r["seen"], r["kept"] = _now(), {f: a["v"] for f, a in r["auto"].items() if f in FIELDS}
        return [r["id"], "state", old, new, "blind" if sheet["blind"] else ""]
    if do == "game":
        old = r.get("new_game")
        r["new_game"] = bool(op.get("on"))
        return [r["id"], "game", old, r["new_game"], ""]
    if do == "set":
        f, v = op.get("field"), op.get("value")
        into = "blind" if sheet["blind"] and not r.get("locked") and f in JUDGED else "mine"
        old = r[into].get(f)
        if v is None:  # 拿掉自己的答案，回到軟體的
            r[into].pop(f, None)
        elif not valid(f, v):
            raise ValueError(f"「{FIELDS[f][0]}」不能填 {v}" if f in FIELDS else "沒有這個欄位")
        else:
            r[into][f] = round(float(v), 3) if f in ("start", "end") else v
        return [r["id"], f, old, r[into].get(f), into]
    raise ValueError("不知道要做什麼")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# ---------------------------------------------------------------- 重新分析之後
def _overlap(a: tuple, b: tuple) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / max(1e-6, min(a[1] - a[0], b[1] - b[0]))


def _span(r: dict) -> tuple[float, float]:
    a = known(r, "start") or 0.0
    return a, max(known(r, "end") or a, a + 0.1)


def refresh(sheet: dict, found: list[dict], about: dict, teams: dict) -> dict:
    """軟體重新算好的每一分（{"id", "auto", "shots", …}）放進來。自己標過的都留著，用時間對到同一分；軟體上一次的答案收進 older。"""
    same = lambda q: {k: v for k, v in q.items() if k != "measured"}  # 邊做邊量出來的，不算換了一次分析
    if sheet["rallies"] and same(sheet["about"]) != same(about):
        sheet["older"].append({"about": sheet["about"], "auto": {r["id"]: r["auto"] for r in sheet["rallies"] if r["auto"]}})
    old, out = list(sheet["rallies"]), []
    for q in found:
        a = _span(q)
        r = next((r for r in old if r["id"] == q["id"]), None) or max(old, key=lambda r: _overlap(_span(r), a), default=None)
        if r is not None and (r["id"] == q["id"] or _overlap(_span(r), a) > SAME):
            old.remove(r)
            q = {**{k: v for k, v in r.items() if k not in ("auto", "shots", "play", "heard", "looked", "trail")}, **{k: v for k, v in q.items() if k != "id"}}
        out.append({"blind": {}, "mine": {}, "state": "", **q})
    for r in old:  # 這次軟體沒找到的：自己動過的留著
        if r["mine"] or r["blind"] or r.get("state") or r.get("added"):
            out.append({**r, "auto": {}, "shots": r.get("shots", [])})
    sheet["rallies"] = sorted(out, key=lambda r: _span(r)[0])
    sheet["about"] = about
    for t, v in teams.items():
        sheet["teams"][t] = {**v, **{k: x for k, x in sheet["teams"].get(t, {}).items() if k == "name"}}
    return sheet


# ---------------------------------------------------------------- 存檔
def load(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def save(path: str, sheet: dict, line: list | None = None):
    """先寫到旁邊再換過去：寫到一半斷電，原本的還在。"""
    if line:
        with open(os.path.splitext(path)[0] + ".log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps([_now(), *line], ensure_ascii=False) + "\n")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(sheet, f, ensure_ascii=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def _jumps(r: dict) -> list[dict]:
    """隱藏模式：只給前五拍可以跳的時間。軟體找到的不到五拍也補滿，才不會洩漏它數到幾拍。"""
    out = [{"n": s["n"], "t": s["t"]} for s in r.get("shots", [])[:5]]
    t = out[-1]["t"] if out else known(r, "start") or 0.0
    while len(out) < 5:
        t += 1.1 if out else 0.0
        out.append({"n": len(out) + 1, "t": round(t, 2)})
    return out


def shown(sheet: dict) -> dict:
    """給畫面看的：加上編號、比分、對不起來的地方。隱藏模式下還沒標完的那幾分，只送隱藏的時候自己標的；
    軟體的答案（包括以前按過確認、照著改過的）根本不送出去。"""
    num, pts, odd, names = number(sheet), score(sheet), order(sheet), called(sheet)
    rows = []
    for r in sorted(sheet["rallies"], key=lambda r: _span(r)[0]):
        hide = sheet["blind"] and not r.get("locked")
        if hide:
            r = {**{k: v for k, v in r.items() if k not in ("kept", "seen", "peeked", "earlier", "heard", "trail")}, "shots": _jumps(r),
                 "auto": {k: {"v": v["v"]} for k, v in r["auto"].items() if k in ("start", "end", "new_game")}, "mine": {k: v for k, v in r["mine"].items() if k not in JUDGED}}
        q = {**r, "n": num.get(r["id"]), "score": None if hide else pts.get(r["id"]), "effect": effect(r), "ending": ending(r),
             "clash": clashes(r) + ([told(odd[r["id"]], names)] if r["id"] in odd and not hide else [])}
        if names:
            q["auto"] = {f: {**a, "why": told(a["why"], names)} if a.get("why") else a for f, a in r["auto"].items()}
        if hide:
            q["hidden"] = True
        elif not all(sheet["fill"].values()):  # 沒達到標準的欄位：不先填，由自己標
            q["held"] = [f for f in JUDGED if not sheet["fill"].get(f, True) and f not in r["mine"] and f not in r["blind"]]
        q["final"] = {f: answer(r, f) for f in FIELDS}
        q["own"] = {f: own(r, f) for f in JUDGED}
        rows.append(q)
    teams = {t: {**(sheet["teams"].get(t) or {}), "short": names.get(t, "")} for t in TEAMS}
    return {**{k: v for k, v in sheet.items() if k not in ("rallies", "older")}, "teams": teams, "rallies": rows}
