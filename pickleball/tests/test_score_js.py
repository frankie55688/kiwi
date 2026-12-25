"""整場的分局和比分（web/score.js）：照規則打幾場比賽，把看得到的東西弄髒（看漏、看錯、漏掉回合），看推不推得回來。"""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from pickleball_analyzer import analytics

WEB = Path(analytics.__file__).with_name("web")
RUN = """
import { games, hinted, csv, finish, totals } from "./score.mjs"; import fs from "node:fs";
const all = JSON.parse(fs.readFileSync(process.argv[2]));
console.log(JSON.stringify(all.map((m) => { const d = games(m.rallies, m.match ?? null, hinted(m.rallies, m.saved)); return { ...d, csv: csv(m.rallies, d), said: m.rallies.map((r, i) => finish(r, d.points[i])), totals: totals(m.rallies) }; })));
"""
TEAMS, SIDES = ([1, 2], [3, 4]), ("near", "far")
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="沒有 node")


def read(tmp_path, matches: list[dict]) -> list[dict]:
    for name in ("tactics", "score"):
        (tmp_path / f"{name}.mjs").write_text((WEB / f"{name}.js").read_text(encoding="utf-8").replace('"./tactics.js"', '"./tactics.mjs"'), encoding="utf-8")
    (tmp_path / "run.mjs").write_text(RUN, encoding="utf-8")
    (tmp_path / "in.json").write_text(json.dumps(matches), encoding="utf-8")
    return json.loads(subprocess.run(["node", "run.mjs", "in.json"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=True, timeout=120).stdout)


def rally(t: float, serving: int, server: int, right: bool, winner: int | None, seconds: float = 9.0) -> dict:
    """一個回合看得到的東西。right：發球的人站在自己的右半場"""
    side = (1 if serving == 0 else -1) * (1 if right else -1)
    serve = {"n": 1, "t": t, "role": "serve", "type": "serve", "side": SIDES[serving], "player": server, "contact": [10 + 4 * side, 0, 3], "contact_sd_ft": 1.0, "landing": [10 - 5 * side, 5], "landing_sd_ft": 0.3, "speed_mph": 45.0}
    rest = [{"n": 2 + k, "t": t + 1 + k, "role": None, "type": "volley", "side": SIDES[(serving + 1 + k) % 2], "player": TEAMS[(serving + 1 + k) % 2][k // 2 % 2]} for k in range(4)]
    return {"start_t": round(t, 2), "end_t": round(t + seconds, 2), "serving": SIDES[serving], "server": server, "winner": None if winner is None else SIDES[winner], "reason": "unknown" if winner is None else "winner",
            "partial": False, "shots": [serve, *rest]}


def play(seed: int, noise: float = 0.0, best_of: int = 3) -> dict:
    """照規則打一場（雙打、發球得分、11 分贏 2 分）。noise = 1：8 % 沒看到發球、20 % 沒看到結果、7 % 輸贏看反、5 % 的回合根本沒分析出來"""
    rng = random.Random(seed)
    first, t, won, seen, truth, order = rng.randrange(2), 5.0, [0, 0], [], [], 0
    turned = False
    for game in range(1, best_of + 1):
        points, serving, number, right = [0, 0], first, 2, [rng.choice(q) for q in TEAMS]  # right：現在站右邊的人
        server, flipped = right[serving], False
        while max(points) < 11 or abs(points[0] - points[1]) < 2:
            winner = serving if rng.random() < 0.47 else 1 - serving
            r = rally(t, serving, server, server == right[serving], winner, rng.uniform(4, 22))
            answer = {"game": game, "before": list(points), "serving": SIDES[serving], "server": number, "winner": SIDES[winner]}
            if rng.random() < 0.08 * noise:
                r.update(partial=True, serving=None, server=None)
                r["shots"][0]["role"] = None
            u = rng.random()
            if u < 0.27 * noise:
                r["winner"], r["reason"] = (None, "unknown") if u < 0.2 * noise else (SIDES[1 - winner], "winner")
            if rng.random() >= 0.05 * noise:
                seen.append((r, order, turned))
                truth.append(answer)
            order += 1
            if winner == serving:
                points[serving] += 1
                right[serving] = sum(TEAMS[serving]) - right[serving]
            elif number == 1:
                number, server = 2, sum(TEAMS[serving]) - server
            else:
                serving, number = 1 - serving, 1
                server = right[serving]
            t = r["end_t"] + rng.uniform(9, 26)
            if game == best_of and not flipped and max(points) == 6:
                flipped, turned, t = True, not turned, t + 20
        won[points[1] > points[0]] += 1
        first, turned, t = 1 - first, not turned, t + rng.uniform(60, 150)
        if max(won) > best_of // 2:
            break
    return {"rallies": [r for r, *_ in seen], "truth": truth, "match": {"parts": [{"rallies": [i, 1], "order": n, "turned": u, "unsure": []} for i, (_, n, u) in enumerate(seen)]}}


def test_everything_is_right_when_nothing_was_missed(tmp_path):
    matches = [play(s) for s in range(5)]
    for m, d in zip(matches, read(tmp_path, matches)):
        assert [{k: p[k] for k in ("game", "before", "serving", "server", "winner")} for p in d["points"]] == m["truth"]
        assert len(d["games"]) == m["truth"][-1]["game"] and all(g["winner"] and max(g["after"]) >= 11 for g in d["games"])
        assert sum(g["count"] for g in d["games"]) == len(m["rallies"])


def test_most_scores_survive_a_messy_video(tmp_path):
    matches = [play(s, noise=1.0) for s in range(10, 22)]
    right = wins = seen = total = sure = sure_right = 0
    for m, d in zip(matches, read(tmp_path, matches)):
        for r, p, a in zip(m["rallies"], d["points"], m["truth"]):
            ok = p["game"] == a["game"] and p["before"] == a["before"]
            total, right, wins, seen = total + 1, right + ok, wins + (p["winner"] == a["winner"]), seen + (r["winner"] == a["winner"])
            if p["sure"] > 0.8:
                sure, sure_right = sure + 1, sure_right + ok
    assert right / total > 0.78 and wins / total > 0.9 > seen / total  # 用規則補過之後，輸贏比原本看到的準
    assert sure / total > 0.6 and sure_right / sure > 0.92  # 說有把握的，真的對


def test_an_unseen_result_is_read_from_the_next_serve(tmp_path):
    # 綠隊先發（第二發），沒看到誰贏，下一球換橘隊發 → 橘隊拿下，沒有得分。橘隊接著得一分，換邊再發
    seen = [rally(5, 1, 3, True, None), rally(30, 0, 1, True, 0), rally(55, 0, 1, False, None)]
    d, = read(tmp_path, [{"rallies": seen}])
    a, b, c = d["points"]
    assert (a["winner"], a["how"], a["point"], a["server"]) == ("near", "rule", False, 2) and d["said"][0] == "從下一球的發球權看出來"
    assert (b["before"], b["after"], b["winner"], b["how"], b["point"], b["server"]) == ([0, 0], [1, 0], "near", "seen", True, 1)
    assert (c["before"], c["after"], c["winner"], c["point"]) == ([1, 0], [1, 0], None, False)  # 最後一球沒看到結果：不要替它加分
    assert d["games"] == [{"n": 1, "first": 0, "count": 3, "before": [0, 0], "after": [1, 0], "whole": True, "sure": d["games"][0]["sure"], "winner": None}]


def test_one_correction_carries_on(tmp_path):
    m = play(3)
    cut = m["rallies"][12:30]  # 從一局的中間拍起
    before = [m["truth"][12 + i]["before"] for i in range(18)]
    fixed = {"rallies": cut, "saved": {"fix": {f"{cut[4]['start_t'] + 0.3:.2f}": {"score": before[4]}}}}  # 照時間記的
    d, = read(tmp_path, [fixed])
    same = [p["before"] == q for p, q in zip(d["points"], before)]
    assert all(same[4:]) and d["points"][4]["sure"] > 0.99


def test_the_table_has_one_row_per_rally(tmp_path):
    m = play(1, noise=1.0)
    d, = read(tmp_path, [m])
    assert d["csv"].startswith("\ufeff局,回合,影片時間,")  # 有 BOM，Excel 才不會變成亂碼
    head, *rows = d["csv"].lstrip("\ufeff").strip().split("\r\n")
    assert len(rows) == len(m["rallies"]) and {len(r.split(",")) for r in rows} == {len(head.split(","))}
    assert d["totals"]["shots"] == 5 * len(m["rallies"])
