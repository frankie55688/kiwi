"""標記表：三份答案分開記、規則推得出來的格子、隱藏答案、一致性、Excel。"""
import json

import pytest

from pickleball_analyzer import agree, marks
from pickleball_analyzer.marks import EMPTY, UNSURE


def cell(v, c="高", why=""):
    return {"v": v, "c": c, "why": why}


def rally(k, serve="A", winner="B", total=9, start=None, **more):
    a = 20.0 * k if start is None else start
    auto = {"start": cell(a), "end": cell(a + 9), "serve": cell(serve), "winner": cell(winner), "total": cell(total, "中"), "second": cell("後"), "third": cell("吊球", "中"),
            "fourth": cell("低", "低"), "fifth": cell("吊球"), "net": cell(7), "new_game": cell(k == 0)}
    return {"id": f"r{k:03d}", "auto": {**auto, **{f: cell(v) for f, v in more.items()}}, "shots": [{"n": n + 1, "t": a + 1.1 * n, "team": "AB"[n % 2], "c": "高"} for n in range(total)], "heard": [a, a + 1]}


def table(rows, **about):
    return marks.refresh(marks.fresh(), rows, {"version": "9", "date": "2026-01-01", **about}, {"A": {"where": "上面"}, "B": {"where": "下面"}})


def put(s, i, f, v):
    return marks.edit(s, {"do": "set", "id": i, "field": f, "value": v})


def view(s, i):
    return next(r for r in marks.shown(s)["rallies"] if r["id"] == i)


def test_three_answers_are_kept_apart():
    s = table([rally(0), rally(1)])
    put(s, "r000", "third", "抽球")
    r = view(s, "r000")
    assert r["auto"]["third"]["v"] == "吊球" and r["mine"] == {"third": "抽球"} and r["final"]["third"] == "抽球"
    put(s, "r000", "third", None)
    assert view(s, "r000")["final"]["third"] == "吊球"
    with pytest.raises(ValueError):
        put(s, "r000", "third", "高吊球")
    with pytest.raises(ValueError):
        put(s, "r000", "net", 6)  # 發球方只會是單數拍


@pytest.mark.parametrize("total, serve, winner, want", [
    (1, "A", "B", {"third": EMPTY, "fourth": "結束", "fifth": "無", "net": "無"}),
    (2, "A", "A", {"third": EMPTY, "fourth": "結束", "fifth": "無", "net": "無"}),
    (3, "A", "B", {"fourth": "結束", "fifth": "無", "net": "無"}),
    (4, "A", "A", {"fourth": "結束", "fifth": "無", "net": "無"}),  # 第四拍沒打回去
    (4, "A", "B", {"fifth": "無", "net": "無"}),  # 第四拍直接得分：是哪一種打法還是要標
    (5, "A", "B", {})])
def test_cells_decided_by_the_number_of_shots(total, serve, winner, want):
    assert marks.implied(total, serve, winner) == want
    s = table([rally(0, serve, winner)])
    put(s, "r000", "total", total)
    r = view(s, "r000")
    assert {f: r["final"][f] for f in want} == want
    assert bool(r["clash"]) == (total == 5)  # 只有 5 拍，軟體說的「第 7 拍到網前」就對不起來了


@pytest.mark.parametrize("total, serve, winner, fourth, want", [
    (2, "A", "A", None, ""), (3, "A", "A", "結束", "直接得分"), (3, "A", "B", "結束", "直接失誤"), (4, "A", "A", "結束", "直接得分"),
    (4, "A", "B", "高", "遭受攻擊"), (9, "A", "B", "高", "遭受攻擊"), (9, "A", "B", "高擋", "未遭受攻擊"), (9, "A", "B", "落地", "未遭受攻擊"), (9, "A", "B", UNSURE, UNSURE)])
def test_effect_of_the_third_shot(total, serve, winner, fourth, want):
    s = table([rally(0, serve, winner, total, **({"fourth": fourth} if fourth else {}))])
    assert marks.effect(s["rallies"][0]) == want


def test_who_hit_last():
    s = table([rally(0, "A", "B", 9), rally(1, "A", "B", 8)])
    assert [marks.ending(r) for r in s["rallies"]] == [(9, "A"), (8, "B")]


def test_games_scores_and_serving_order():
    seq = [("A", "B"), ("B", "B"), ("B", "A"), ("B", "A"), ("A", "A")]  # 先發的那一隊只有一位發球員
    s = table([rally(k, sv, w) for k, (sv, w) in enumerate(seq)])
    v = marks.shown(s)["rallies"]
    assert [r["score"] for r in v] == [(0, 0), (0, 1), (0, 1), (0, 1), (1, 1)] and not any(r["clash"] for r in v)
    marks.edit(s, {"do": "state", "id": "r002", "state": "skip"})  # 少算一分，後面的發球順序就不對
    assert "發球順序" in view(s, "r004")["clash"][0]
    marks.edit(s, {"do": "state", "id": "r002", "state": ""})
    marks.edit(s, {"do": "game", "id": "r003", "on": True})
    assert [r["n"] for r in marks.shown(s)["rallies"]] == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]


def test_hidden_answers_do_not_leak():
    s = table([rally(0, total=2), rally(1, total=31)])
    marks.edit(s, {"do": "blind", "on": True})
    for i in ("r000", "r001"):
        r = view(s, i)
        assert set(r["auto"]) <= {"start", "end", "new_game"} and all(set(v) == {"v"} for v in r["auto"].values())
        assert r["hidden"] and len(r["shots"]) == 5 and all(set(q) == {"n", "t"} for q in r["shots"]) and "heard" not in r and r["score"] is None
        assert all(r["final"][f] is None for f in marks.JUDGED)
    text = json.dumps(view(s, "r001"), ensure_ascii=False)
    assert "31" not in text and "吊球" not in text
    put(s, "r001", "third", "抽球")
    marks.edit(s, {"do": "state", "id": "r001", "state": "done"})
    r = view(s, "r001")
    assert r["auto"]["third"]["v"] == "吊球" and r["blind"] == {"third": "抽球"} and r["locked"]
    put(s, "r001", "third", "其他")  # 標完才改的，另外記
    r = view(s, "r001")
    assert r["blind"] == {"third": "抽球"} and r["mine"] == {"third": "其他"} and r["final"]["third"] == "其他"


def test_answers_seen_before_hiding_do_not_come_back():
    """先用一般模式確認過、改過的分，再打開隱藏：以前的答案也不能送出去；標完之後採用剛標的，而且不算信度。"""
    s = table([rally(0, total=31), rally(1), rally(2)])
    marks.edit(s, {"do": "place", "place": {"id": "r000"}})
    put(s, "r000", "third", "抽球")
    marks.edit(s, {"do": "state", "id": "r000", "state": "done"})
    marks.edit(s, {"do": "place", "place": {"id": "r001"}})  # 只是翻到，沒有按確認：畫面上一樣看得到
    marks.edit(s, {"do": "blind", "on": True})
    marks.edit(s, {"do": "place", "place": {"id": "r002"}})
    text = json.dumps(view(s, "r000"), ensure_ascii=False)
    assert "31" not in text and "球" not in text and all(view(s, "r000")["final"][f] is None for f in marks.JUDGED)
    for i in ("r000", "r001", "r002"):
        put(s, i, "third", "其他")
        marks.edit(s, {"do": "state", "id": i, "state": "done"})
    r = view(s, "r000")
    assert r["final"]["third"] == "其他" and r["mine"] == {} and r["earlier"] == {"third": "抽球"} and r["auto"]["third"]["v"] == "吊球"
    assert [marks.peeked(q) for q in s["rallies"]] == [True, True, False]
    assert agree.blind(s)["fields"]["third"]["n"] == 1 and agree.peeked(s) == 2
    old = table([rally(0), rally(1)])  # 舊版存的檔案沒有記：按過確認的就是看過
    old["rallies"][0]["seen"] = "2026-12-27T01:07:02+0000"
    assert [marks.peeked(q) for q in old["rallies"]] == [True, False]


def test_a_new_analysis_never_touches_my_answers():
    s = table([rally(0), rally(1), rally(2)])
    put(s, "r001", "fourth", "高")
    put(s, "r002", "note", "重播遮住")
    marks.edit(s, {"do": "add", "start": 70.0, "end": 78.0})
    again = [rally(0), {**rally(1, start=21.0), "id": "x9", "auto": {**rally(1, start=21.0)["auto"], "third": cell("抽球")}}]  # 時間差一點、編號不同；第三分這次沒找到
    marks.refresh(s, again, {"version": "10"}, {})
    r = {q["id"]: q for q in s["rallies"]}
    assert set(r) == {"r000", "r001", "r002", "m70000"}
    assert r["r001"]["mine"] == {"fourth": "高"} and r["r001"]["auto"]["third"]["v"] == "抽球" and r["r002"]["mine"] == {"note": "重播遮住"}
    assert s["older"][0]["auto"]["r001"]["third"]["v"] == "吊球"  # 軟體舊的答案也留著


def test_saved_and_logged(tmp_path):
    path, s = str(tmp_path / "marks.json"), table([rally(0)])
    marks.save(path, s, put(s, "r000", "second", "中"))
    marks.save(path, s, put(s, "r000", "second", "後"))
    assert marks.load(path) == json.loads(json.dumps(s))
    log = [json.loads(q) for q in open(tmp_path / "marks.log.jsonl", encoding="utf-8")]
    assert [q[2:5] for q in log] == [["second", None, "中"], ["second", "中", "後"]]


# ---------------------------------------------------------------- 一致性
def test_kappa_by_hand():
    pairs = [("吊球", "吊球")] * 20 + [("吊球", "抽球")] * 5 + [("抽球", "吊球")] * 10 + [("抽球", "抽球")] * 15
    assert agree.kappa(pairs) == pytest.approx(0.4)  # 0.7 對 0.5
    assert agree.kappa([("A", "A")] * 5) is None and agree.kappa([]) is None
    assert agree.confusion(pairs, ("吊球", "抽球"))["rows"] == {"吊球": {"吊球": 20, "抽球": 5}, "抽球": {"吊球": 10, "抽球": 15}}


def test_missed_and_extra_rallies_are_reported():
    truth = [{"serve": s, "winner": w, "total": t, "third": x} for s, w, t, x in (("A", "B", 9, "吊球"), ("B", "B", 8, "抽球"), ("B", "A", 19, "吊球"), ("A", "A", 2, EMPTY), ("A", "B", 5, "其他"))]
    auto = [dict(q) for q in truth]
    del auto[2]
    auto.insert(1, {"serve": "A", "winner": "A", "total": 30, "third": "抽球"})
    auto[0]["third"] = UNSURE
    rep = agree.compare(auto, truth)
    assert rep["rallies"]["missed"] == [2] and rep["rallies"]["extra"] == [1] and rep["rallies"]["matched"] == 4
    q = rep["fields"]["third"]
    assert q["n"] == 4 and q["agree"] == 0.75 and q["unsure"] == 0.25 and q["judged"]["agree"] == 1.0  # 無法判斷算不一致，另外列有判斷的
    assert rep["fields"]["total"]["diff"]["abs"] == 0


def test_blind_marks_against_the_software_and_pooling():
    s = table([rally(k, third="吊球" if k % 2 else "抽球") for k in range(6)])
    marks.edit(s, {"do": "blind", "on": True})
    for k in range(4):
        put(s, f"r{k:03d}", "third", "吊球" if k in (1, 3, 0) else "抽球")
        marks.edit(s, {"do": "state", "id": f"r{k:03d}", "state": "done"})
    rep = agree.blind(s)
    assert rep["fields"]["third"]["n"] == 4 and rep["fields"]["third"]["agree"] == 0.75 and "second" not in rep["fields"]  # 沒標的格子不比
    both = agree.pool([rep, rep])
    assert both["fields"]["third"]["n"] == 8 and both["fields"]["third"]["kappa"] == pytest.approx(rep["fields"]["third"]["kappa"])


def test_the_team_on_top_is_found_from_an_old_table():
    s = table([rally(k, sv, w, t) for k, (sv, w, t) in enumerate((("A", "B", 9), ("B", "B", 8), ("B", "A", 7), ("A", "A", 12)))])
    old = [{"game": 1, "n": k + 1, "serve": sv, "winner": w, "total": t} for k, (sv, w, t) in enumerate((("B", "A", 9), ("A", "A", 8), ("A", "B", 7), ("B", "B", 12)))]
    rep = agree.against(s, old)
    assert rep["swapped"] and rep["fields"]["serve"]["agree"] == rep["fields"]["winner"]["agree"] == 1.0


def test_a_clip_that_shows_only_part_of_the_match():
    """影片只有一段：標記表裡沒拍到的不算漏掉，但要說有幾分沒比；影片裡面漏掉的還是要算。"""
    import random

    dice = random.Random(3)
    whole = [{"serve": dice.choice("AB"), "winner": dice.choice("AB"), "total": dice.randint(2, 20), "game": 1 + k // 40} for k in range(120)]
    sheet = lambda rows: table([rally(k, q["serve"], q["winner"], q["total"]) for k, q in enumerate(rows)])
    for lo, hi in ((0, 15), (50, 70), (100, 120)):
        rows = [dict(q) for q in whole[lo:hi]]
        del rows[6]  # 影片裡漏掉一分
        rep = agree.against(sheet(rows), whole)
        r = rep["rallies"]
        assert (r["truth"], r["outside"], r["matched"], len(r["missed"]), len(r["extra"])) == (hi - lo, 120 - (hi - lo), hi - lo - 1, 1, 0), (lo, hi)
        assert rep["fields"]["total"]["agree"] == 1.0 and "不在這段影片裡" in agree.lines(rep)[0]
    whole_but_ends = [dict(q) for q in whole[3:115]]  # 開頭漏 3 分、結尾漏 5 分：不能說成影片沒拍到
    r = agree.against(sheet(whole_but_ends), whole)["rallies"]
    assert r["outside"] == 0 and len(r["missed"]) == 8
    assert agree.pool([agree.against(sheet(whole[:15]), whole)] * 2)["rallies"]["outside"] == 210


# ---------------------------------------------------------------- 兩隊的名字
FULL = {"A": "Alex Rivera / Sam Okafor", "B": "Kit Moreau / Lee Tanaka"}


def name(s, **who):
    for t, n in (who or FULL).items():
        marks.edit(s, {"do": "team", "team": t, "name": n})
    return s


@pytest.mark.parametrize("full, short", [
    (FULL["A"], "Rivera / Okafor"), ("Alex Rivera/Sam Okafor", "Rivera / Okafor"), ("Alex Rivera ＆ Sam Okafor", "Rivera / Okafor"), ("Alex Rivera and Sam Okafor", "Rivera / Okafor"),
    ("Rivera / Okafor", "Rivera / Okafor"), ("Andy Brand / Sandy Landon", "Brand / Landon"), ("王小明、李大華", "王小明 / 李大華"), ("Red Team", "Red Team")])
def test_the_short_name_is_what_the_scoreboard_shows(full, short):
    assert marks.surnames(full) == short


def test_the_teams_are_called_by_their_names():
    s = table([rally(0), rally(1, "B", "B"), rally(2, "A", "A")])  # 第 3 分應該還是 B 發球
    s["rallies"][0]["auto"]["end"]["why"] = "照球路看是 A 隊得分，和計分板不一樣"
    short = lambda: {t: q["short"] for t, q in marks.shown(s)["teams"].items()}  # noqa: E731
    why, odd = lambda: view(s, "r000")["auto"]["end"]["why"], lambda: view(s, "r002")["clash"][0]  # noqa: E731
    name(s, A="  Alex  Rivera / Sam Okafor ")
    assert short() == {"A": "", "B": ""} and "A 隊得分" in why() and "應該是 B 隊發球" in odd()  # 只寫了一隊：還是 A、B，不要混著用
    name(s, B=FULL["B"])
    assert short() == {"A": "Rivera / Okafor", "B": "Moreau / Tanaka"} and marks.shown(s)["teams"]["A"]["name"] == FULL["A"]
    assert "是 Rivera / Okafor 得分" in why() and "應該是 Moreau / Tanaka 發球" in odd()
    assert view(s, "r000")["final"]["serve"] == "A" and "A 隊" in s["rallies"][0]["auto"]["end"]["why"]  # 存的一律是 A、B
    with pytest.raises(ValueError):
        name(s, B=FULL["A"])
    marks.edit(s, {"do": "blind", "on": True})
    assert "Okafor" not in json.dumps(marks.shown(s)["rallies"])  # 隱藏的時候，理由和順序的提醒都不送出去
    marks.edit(s, {"do": "blind", "on": False})
    marks.refresh(s, [rally(0)], {"version": "10"}, {"A": {"where": "上面"}, "B": {"where": "下面"}})
    assert short()["B"] == "Moreau / Tanaka"
    name(s, A="")
    marks.refresh(s, [rally(0)], {"version": "11"}, {"A": {"where": "上面"}, "B": {"where": "下面"}})
    assert s["teams"]["A"] == {"where": "上面", "name": ""} and short() == {"A": "", "B": ""}  # 自己清掉的，不會又跑回來
    assert marks.called(name(table([]), A="Alex Moreau / Sam Tanaka", B=FULL["B"])) == {"A": "Alex Moreau / Sam Tanaka", "B": FULL["B"]}  # 兩隊的姓一樣：用全名


def test_what_to_call_them_when_matches_are_put_together():
    one, two = name(table([rally(0)])), name(table([rally(0)]), A="Bo Lindqvist / Ty Marsh", B=FULL["A"])
    assert marks.common([one, one]) == marks.called(one) and marks.common([one, two]) == {"A": "上面", "B": "下面"}
    assert marks.common([]) == marks.common([marks.fresh()]) == {"A": "A 隊", "B": "B 隊"}


# ---------------------------------------------------------------- Excel
def test_excel_round_trip(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from pickleball_analyzer.sheet import HEAD, book

    s = table([rally(0), rally(1, "A", "A", 2, second="無", third=EMPTY, fourth="結束", fifth="無", net="無"), rally(2, fourth=UNSURE)], models={"認球": "v1"}, settings={"每秒看幾張": 30})
    put(s, "r000", "third", "抽球")
    marks.edit(s, {"do": "state", "id": "r000", "state": "done"})
    marks.edit(s, {"do": "fill", "field": "fourth", "on": False})  # 沒達到標準的欄位：不先填
    path = tmp_path / "out.xlsx"
    path.write_bytes(book(s, "測試", "test.mp4"))
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["標記表", "軟體和我的答案", "每一拍", "設定與版本"]
    rows = list(wb["標記表"].iter_rows(values_only=True))
    assert list(rows[0]) == HEAD == ["局", "回合", "開始時間", "結束時間", "發球隊", "第二拍落點", "第三拍球種", "第四拍", "第五拍球種", "第幾拍到網前", "總拍數", "得分隊", "備註", "在第幾拍結束", "由哪一隊結束", "第三拍效果", "發球的是哪一對（英文全名）"]
    assert rows[1][:7] == (1, 1, "00:00:00.0", "00:00:09.0", "A", "後", "抽球") and rows[1][7] is None and rows[1][10] == 9
    assert rows[2][13:16] == (2, "B", None)
    both = list(wb["軟體和我的答案"].iter_rows(values_only=True))
    k = both[0].index("第三拍球種　軟體")
    assert both[1][k] == "吊球" and both[1][k + 1] == "中" and both[1][k + 4] == "抽球" and both[1][k + 5] == "抽球"
    assert wb["每一拍"].max_row == 1 + 9 + 2 + 9
    text = " ".join(str(v) for r in wb["設定與版本"].iter_rows(values_only=True) for v in r)
    assert "認球" in text and "v1" in text and "每秒看幾張" in text
    again = agree.read_old(str(path))  # 自己匯出的表也讀得回來
    assert [(q["serve"], q["winner"], q["total"], q["third"]) for q in again] == [("A", "B", 9, "抽球"), ("A", "A", 2, EMPTY), ("A", "B", 9, "吊球")]
    assert again[0]["start"] == 0.0 and again[1]["start"] == 20.0


def test_excel_uses_the_names(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from pickleball_analyzer.sheet import book

    s = name(table([rally(0, "B", "B", 4, fourth="結束", fifth="無", net="無"), rally(1, "B", "A", 7), rally(2, "B", UNSURE), rally(3, "A", "A")]))
    s["rallies"][1]["auto"]["total"]["why"] = s["rallies"][1]["shots"][0]["why"] = "照球路看是 A 隊得分"
    put(s, "r003", "note", "A")
    path = tmp_path / "out.xlsx"
    path.write_bytes(book(s))
    wb = openpyxl.load_workbook(path)
    rows = list(wb["標記表"].iter_rows(values_only=True))
    assert [(r[4], r[11], r[14], r[16]) for r in rows[1:4]] == [("Moreau / Tanaka", "Moreau / Tanaka", "Rivera / Okafor", FULL["B"]), ("Moreau / Tanaka", "Rivera / Okafor", "Moreau / Tanaka", FULL["B"]), ("Moreau / Tanaka", UNSURE, "Moreau / Tanaka", FULL["B"])]
    assert rows[4][12] == "A"  # 自己寫的備註不動
    assert [c for w in wb for r in w.iter_rows(values_only=True) for c in r if c in ("A", "B") or " A 隊" in str(c)] == ["A"]  # 四頁裡只剩那一格備註
    again = agree.read_old(str(path))  # 讀回來：先出現的那一隊當 A，比的時候會自己對調
    assert [(q["serve"], q["winner"]) for q in again] == [("A", "A"), ("A", "B"), ("A", UNSURE), ("B", "B")]
    rep = agree.against(s, again)
    assert rep["swapped"] and rep["fields"]["serve"]["agree"] == 1.0 and rep["fields"]["winner"]["agree"] == 1.0
    wb = openpyxl.Workbook()
    wb.active.append(["場次編號", "局", "回合", "發球隊", "得分隊", "總拍數"])
    for m, k, sv, w in (("T1", 1, "Rivera / Okafor", "Moreau / Tanaka"), ("T1", 2, "Moreau  / Tanaka ", "Rivera / Okafor"), ("T2", 1, "Moreau / Tanaka", "Lindqvist / Marsh"), ("T3", 1, "勝隊", "負隊")):  # 一個檔案放好幾場，每一場各自配
        wb.active.append([m, 1, k, sv, w, 5])
    wb.save(path)
    assert [(q["serve"], q["winner"]) for q in agree.read_old(str(path))] == [("A", "B"), ("B", "A"), ("A", "B"), ("A", "B")]
    wb.active.append(["T1", 1, 3, "Rivera / Okafor", "Lindqvist / Marsh", 5])
    wb.save(path)
    with pytest.raises(ValueError, match="3 種名字"):
        agree.read_old(str(path), "T1")
