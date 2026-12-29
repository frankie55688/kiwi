"""一致性：軟體的答案和人標的答案，一個欄位一個欄位比。

先把兩邊的每一分對起來（軟體可能漏掉幾分、多切幾分），再算一致百分比、Cohen's kappa、混淆矩陣和「無法判斷」的比例。
「無法判斷」和漏掉的分都算進去，不會只挑有把握的來報告；只算有判斷的那幾分的數字另外列。
"""
from __future__ import annotations

import collections
import re

from . import marks
from .marks import EMPTY, FIELDS, JUDGED, UNSURE, other

MISS = 2.2  # 對齊時，漏一分或多切一分的代價
OUTSIDE = 0.1  # 標記表前後多出來的分超過這個比例，就是影片只有比賽的一部分
TITLES = {"場次編號": "match", "局": "game", "回合": "n", "發球隊": "serve", "得分隊": "winner", "總拍數": "total", "第三拍選擇": "third", "第三拍球種": "third", "備註": "note",
          "第二拍落點": "second", "第四拍": "fourth", "第五拍球種": "fifth", "第幾拍到網前": "net", "開始時間": "start", "結束時間": "end"}


def kappa(pairs: list[tuple]) -> float | None:
    """Cohen's kappa。兩邊從頭到尾都只有同一個答案時沒有定義：None。"""
    n = len(pairs)
    if not n:
        return None
    a, b = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
    po, pe = sum(x == y for x, y in pairs) / n, sum(a[k] * b[k] for k in a) / n ** 2
    return None if pe > 1 - 1e-12 else (po - pe) / (1 - pe)


def confusion(pairs: list[tuple], first: tuple = ()) -> dict:
    """混淆矩陣：{"labels": […], "rows": {人的答案: {軟體的答案: 幾分}}}。first：先列哪些。"""
    seen = {v for p in pairs for v in p}
    labels = [v for v in first if v in seen] + sorted((v for v in seen if v not in first), key=lambda v: (isinstance(v, str), v))
    rows = {t: {v: 0 for v in labels} for t in labels}
    for mine, auto in pairs:
        rows[mine][auto] += 1
    return {"labels": labels, "rows": rows}


# ---------------------------------------------------------------- 兩邊的每一分對起來
def _cost(a: dict, b: dict) -> float:
    """a、b 不是同一分的跡象有多少。兩邊都有時間就看時間。"""
    if None not in (a.get("start"), b.get("start")) and None not in (a.get("end"), b.get("end")):
        both = min(a["end"], b["end"]) - max(a["start"], b["start"])
        return 0.0 if both > marks.SAME * min(a["end"] - a["start"], b["end"] - b["start"]) else 9.0
    c = sum(1.0 for f in ("serve", "winner") if a.get(f) not in (None, UNSURE) and b.get(f) not in (None, UNSURE) and a[f] != b[f])
    if isinstance(a.get("total"), int) and isinstance(b.get("total"), int):
        c += min(1.0, abs(a["total"] - b["total"]) / 6)
    return c + (0.5 if a.get("game") and b.get("game") and a["game"] != b["game"] else 0.0)


def _best(auto: list[dict], truth: list[dict], head: float = MISS) -> list[list[float]]:
    """best[i][j]：軟體的前 i 分和人的前 j 分配起來最少要多少代價。head：人標的開頭每少一分的代價。"""
    n, m = len(auto), len(truth)
    best = [[i * MISS + j * (head if i == 0 else MISS) for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[i][j] = min(best[i - 1][j - 1] + _cost(auto[i - 1], truth[j - 1]), best[i - 1][j] + MISS, best[i][j - 1] + MISS)
    return best


def within(auto: list[dict], truth: list[dict]) -> tuple[int, int]:
    """影片只有比賽的一部分時，標記表的哪一段在影片裡：truth[lo:hi]。
    開頭或結尾沒對到的比 OUTSIDE 還多，才當成影片沒拍到；沒那麼多的，照樣算漏掉。"""
    n, m = len(auto), len(truth)
    if not n:
        return 0, m
    end = _best(auto, truth, 0.0)[n]
    hi = min(range(m + 1), key=lambda j: (end[j], j))
    top = _best(auto[::-1], truth[:hi][::-1])[n]
    lo = hi - min(range(hi + 1), key=lambda j: (top[j], j))
    return lo if lo > OUTSIDE * m else 0, hi if m - hi > OUTSIDE * m else m


def align(auto: list[dict], truth: list[dict]) -> list[tuple[int | None, int | None]]:
    """照順序把兩邊的每一分配成對：[(軟體的第幾個, 人的第幾個)]。None：漏掉的、多切的。"""
    best, out, i, j = _best(auto, truth), [], len(auto), len(truth)
    while i or j:
        if i and j and best[i][j] == best[i - 1][j - 1] + _cost(auto[i - 1], truth[j - 1]):
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and best[i][j] == best[i - 1][j] + MISS:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def price(auto: list[dict], truth: list[dict]) -> float:
    return _best(auto, truth)[len(auto)][len(truth)]


# ---------------------------------------------------------------- 報告
def compare(auto: list[dict], truth: list[dict], fields=JUDGED, pairs: list | None = None) -> dict:
    """auto、truth：[{欄位: 答案}]。truth 沒標的欄位（None）不比。pairs：已經知道誰對誰的話，直接給。"""
    pairs = align(auto, truth) if pairs is None else pairs
    both = [(auto[i], truth[j]) for i, j in pairs if None not in (i, j)]
    out = {"rallies": {"auto": len(auto), "truth": len(truth), "matched": len(both), "missed": [j for i, j in pairs if i is None], "extra": [i for i, j in pairs if j is None]}, "fields": {}}
    for f in fields:
        q = [(t[f], a.get(f) if a.get(f) is not None else UNSURE) for a, t in both if t.get(f) is not None]
        if q:
            out["fields"][f] = _field(f, q)
    return out


def _field(f: str, q: list[tuple]) -> dict:
    """一個欄位的 [(人的答案, 軟體的答案)] → 一致百分比、kappa、無法判斷的比例、混淆矩陣。"""
    sure = [(t, a) for t, a in q if UNSURE not in (t, a)]
    r = {"n": len(q), "agree": sum(t == a for t, a in q) / len(q), "kappa": kappa(q), "unsure": sum(a == UNSURE for _, a in q) / len(q),
         "judged": {"n": len(sure), "agree": sum(t == a for t, a in sure) / len(sure) if sure else None, "kappa": kappa(sure)}, "pairs": q}
    if f == "total":
        d = [a - t for t, a in sure]
        r["diff"] = {"mean": sum(d) / len(d), "abs": sum(map(abs, d)) / len(d), "within1": sum(abs(x) <= 1 for x in d) / len(d), "sum": [sum(t for t, _ in sure), sum(a for _, a in sure)]} if d else None
    else:
        r["table"] = confusion(q, (*(FIELDS[f][1] or ()), UNSURE))
    return r


def pool(reps: list[dict]) -> dict | None:
    """幾場的報告合成一份：把每一分的配對放在一起重算，不是把幾個 kappa 平均。"""
    reps = [r for r in reps if r["rallies"]["matched"]]
    if not reps:
        return None
    size = lambda v: v if isinstance(v, int) else len(v)
    out = {"rallies": {k: sum(size(r["rallies"].get(k, 0)) for r in reps) for k in ("auto", "truth", "matched", "missed", "extra", "outside")}, "fields": {}}
    for f in JUDGED:
        q = [tuple(p) for r in reps if f in r["fields"] for p in r["fields"][f]["pairs"]]
        if q:
            out["fields"][f] = _field(f, q)
    return out


def flat(sheet: dict, who: str = "auto") -> list[dict]:
    """標記表 → [{欄位: 答案}]。who：auto（軟體原本的）| blind（隱藏答案時自己標的）| final（最後採用的）。"""
    num, out = marks.number(sheet), []
    for r in marks.counted(sheet):
        get = {"auto": lambda f: (r["auto"].get(f) or {}).get("v"), "blind": lambda f: marks.own(r, f, ("blind",)), "final": lambda f: marks.answer(r, f)}[who]
        out.append({"id": r["id"], "game": num[r["id"]][0], "n": num[r["id"]][1], "start": marks.known(r, "start"), "end": marks.known(r, "end"), **{f: get(f) for f in JUDGED}})
    return out


def blind(sheet: dict) -> dict:
    """隱藏軟體答案時標完的那幾分，和軟體原本的答案比。標之前就看過軟體答案的不算。"""
    mine, auto = flat(sheet, "blind"), flat(sheet)
    done = [k for k, r in enumerate(marks.counted(sheet)) if r.get("locked") and r["blind"] and not marks.peeked(r)]
    return compare([auto[k] for k in done], [mine[k] for k in done], pairs=[(k, k) for k in range(len(done))])


def peeked(sheet: dict) -> int:
    """隱藏答案標完了，可是標之前就看過軟體答案的有幾分。"""
    return sum(bool(r.get("locked") and r["blind"] and marks.peeked(r)) for r in marks.counted(sheet))


# ---------------------------------------------------------------- 舊的標記表
def read_old(path: str, match: str | None = None, teams: dict | None = None) -> list[dict]:
    """人工標記的 Excel（「回合記錄」或新的「標記表」分頁）→ [{欄位: 答案}]。
    match：只要哪一場（場次編號開頭，例如 S1）。teams：{"勝隊": "A", "負隊": "B"}；沒給就先照這個，之後可以用 swap() 對調。
    寫隊名的表也可以：每一場先出現的那一隊當成 A。"""
    import openpyxl

    book, teams = openpyxl.load_workbook(path, data_only=True, read_only=True), teams or {"勝隊": "A", "負隊": "B"}
    try:
        name = next((n for n in ("回合記錄", "標記表") if n in book.sheetnames), book.sheetnames[0])
        rows = book[name].iter_rows(values_only=True)
        head = [TITLES.get(re.sub(r"\s|（.*", "", str(v or ""))) for v in next(rows)]
        if "serve" not in head and "total" not in head:
            raise ValueError("找不到「發球隊」「總拍數」這些欄位，請確認是「回合記錄」標記表")
        out = []
        for row in rows:
            q = {k: v for k, v in zip(head, row) if k and v not in (None, "")}
            if not q.get("n") or not q.get("serve") or "範例" in str(q.get("match", "")) or (match and not str(q.get("match", "")).startswith(match)):
                continue
            q = {k: " ".join(str(v).split()) if k in ("serve", "winner") else int(v) if k in ("game", "n", "total") else _seconds(v) if k in ("start", "end") else v for k, v in q.items()}
            if isinstance(q.get("net"), float):
                q["net"] = int(q["net"])
            if "third" in head and "total" in q:
                q.setdefault("third", EMPTY)  # 舊表的規則：沒有第三拍就空著
            out.append(q)
    finally:
        book.close()
    for name in dict.fromkeys(q.get("match") for q in out):
        rows, to = [q for q in out if q.get("match") == name], teams
        seen = list(dict.fromkeys(q[k] for q in rows for k in ("serve", "winner") if q.get(k, UNSURE) != UNSURE))
        if not any(v in teams or v in marks.TEAMS for v in seen):
            if len(seen) > 2:
                raise ValueError(f"發球隊、得分隊寫了 {len(seen)} 種名字（{'、'.join(seen[:4])}{'…' if len(seen) > 4 else ''}），一場只能有兩隊")
            to = dict(zip(seen, marks.TEAMS))
        for q in rows:
            q.update({k: to.get(q[k], q[k]) for k in ("serve", "winner") if k in q})
    return out


def _seconds(v) -> float | None:
    if hasattr(v, "hour"):
        return v.hour * 3600 + v.minute * 60 + v.second + v.microsecond / 1e6
    if hasattr(v, "total_seconds"):
        return v.total_seconds()
    if isinstance(v, (int, float)):
        return float(v) * 86400 if v < 1 else float(v)
    p = [float(x) for x in re.findall(r"[\d.]+", str(v))]
    return sum(x * 60 ** k for k, x in enumerate(reversed(p))) if p else None


def swap(rows: list[dict]) -> list[dict]:
    """A、B 對調。"""
    return [{k: other(v) if k in ("serve", "winner") and v in marks.TEAMS else v for k, v in r.items()} for r in rows]


def against(sheet: dict, truth: list[dict]) -> dict:
    """軟體原本的答案和舊標記表比。舊表寫的是勝隊／負隊或隊名，先看哪一隊是 A：兩種都對一次，對得上比較多的那一種。"""
    auto, ways = flat(sheet), [truth, swap(truth)]
    if not any("start" in t for t in truth):
        auto = [{k: v for k, v in r.items() if k not in ("start", "end")} for r in auto]
    seen = [way[slice(*within(auto, way))] for way in ways]
    same = lambda way: sum(auto[i].get(f) == way[j].get(f) for i, j in align(auto, way) if None not in (i, j) for f in ("serve", "winner"))
    k = min((0, 1), key=lambda k: (price(auto, seen[k]), -same(seen[k])))  # 兩邊都有時間的話，是用時間對的，代價一樣大：看發球隊、得分隊
    pairs, rep = align(auto, seen[k]), compare(auto, seen[k])
    rep["rallies"]["outside"] = len(truth) - len(seen[k])
    return {**rep, "pairs": pairs, "swapped": bool(k), "truth": seen[k]}


def lines(rep: dict) -> list[str]:
    """報告 → 一行一行的文字。"""
    pct = lambda v: "—" if v is None else f"{100 * v:.0f}%"
    dec = lambda v: "—" if v is None else f"{v:.2f}"
    r = rep["rallies"]
    size = lambda v: v if isinstance(v, int) else len(v)
    out = [f"回合：人標 {r['truth']} 個，軟體切出 {r['auto']} 個；漏掉 {size(r['missed'])} 個，多切 {size(r['extra'])} 個" + (f"（標記表另外有 {r['outside']} 個不在這段影片裡，沒有比）" if r.get("outside") else "")]
    for f, q in rep["fields"].items():
        out.append(f"{FIELDS[f][0]}：{q['n']} 個，一致 {pct(q['agree'])}，kappa {dec(q['kappa'])}，無法判斷 {pct(q['unsure'])}；只看有判斷的 {q['judged']['n']} 個：一致 {pct(q['judged']['agree'])}，kappa {dec(q['judged']['kappa'])}")
        if q.get("diff"):
            d = q["diff"]
            out.append(f"  平均差 {d['mean']:+.2f} 拍，平均差多少（不看正負）{d['abs']:.2f} 拍，差 1 拍以內 {pct(d['within1'])}，總和 人 {d['sum'][0]} 軟體 {d['sum'][1]}")
    return out
