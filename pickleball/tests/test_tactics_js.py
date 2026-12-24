"""戰術紀錄有兩份程式：analytics.py（分析時算）和 web/tactics.js（檢視器替以前的紀錄補算）。結果必須一樣。"""
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from pickleball_analyzer import analytics

JS = Path(analytics.__file__).with_name("web") / "tactics.js"
RUN = """
import { tactics, tally, story, caption } from "./tactics.mjs"; import fs from "node:fs";
const rallies = JSON.parse(fs.readFileSync(process.argv[2])), all = rallies.map(tactics), t = tally(rallies);
for (const r of rallies) { const list = story(r); if (list.some((q) => !q.s)) throw new Error("找不到那一拍"); for (let s = r.start_t - 1; s < r.end_t + 5; s += 0.1) { const c = caption(r, s); if (c && !(c.kind && c.s)) throw new Error("字幕少了東西"); } }
console.log(JSON.stringify({ all, players: t.players, teams: t.teams, longest: t.longest }));
"""


def _match(seed: int, rallies: int = 60) -> list[dict]:
    rng, out = random.Random(seed), []
    for i in range(rallies):
        n, partial, t, side, shots = rng.randint(1, 16), rng.random() < 0.3, 5.0 + 60 * i, rng.choice(["near", "far"]), []
        for k in range(1, n + 1):
            role = None if partial or k > 2 else ("serve", "return")[k - 1]
            kind = role or rng.choice([q for q in analytics.SHOT_TYPES if q not in ("serve", "return")] + ["dink"] * 14)
            y = rng.uniform(-1.0, 45.0)
            shots.append({"n": k, "t": t, "side": side, "player": rng.choice([1, 2, None] if side == "near" else [3, 4]), "type": kind, "speed_mph": rng.choice([None, *[round(rng.uniform(8, 60), 1)] * 9]),
                          "net_clearance_in": round(rng.uniform(-2, 40), 1), "landing": rng.choice([None, [10.0, y]]), "landing_in": 0 <= y <= 44, "incoming_mph": rng.choice([None, round(rng.uniform(5, 40), 1)]), "reaction_s": rng.choice([None, round(rng.uniform(0.2, 1.6), 2)])})
            t, side = t + rng.uniform(0.4, 1.6), "far" if side == "near" else "near"
        reason = rng.choice(["winner", "ace", "net", "out", "kitchen_fault", "unknown"])
        last = shots[-1]
        won = None if reason == "unknown" else last["side"] if reason in ("winner", "ace") else analytics.other_side(last["side"])
        out.append({"start_t": 5.0 + 60 * i, "end_t": t + 1, "partial": partial, "shots": shots, "winner": won, "reason": reason, "decided_by": last["n"] if won else None})
    return out


@pytest.mark.skipif(not shutil.which("node"), reason="沒有 node")
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_same_tactics_in_python_and_javascript(tmp_path, seed):
    rallies = _match(seed)
    (tmp_path / "in.json").write_text(json.dumps(rallies))
    shutil.copy(JS, tmp_path / "tactics.mjs")
    (tmp_path / "run.mjs").write_text(RUN)
    p = subprocess.run(["node", "run.mjs", "in.json"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    got, whole = json.loads(p.stdout), analytics.tactics(rallies)
    for r, q in zip(rallies, got["all"]):
        if q["serve"] and q["serve"]["depth_ft"] is not None:
            assert q["serve"]["depth_ft"] == pytest.approx(r["tactics"]["serve"]["depth_ft"], abs=0.051)
            q["serve"]["depth_ft"] = r["tactics"]["serve"]["depth_ft"]
        assert q == r["tactics"]
    assert got["longest"] == whole["longest_exchange"]
    keys = ("serves", "third", "dinks", "broke", "winners", "errors", "shots")
    for box in ("players", "teams"):
        assert {k: {q: v[q] for q in keys} for k, v in got[box].items()} == {k: {q: v[q] for q in keys} for k, v in whole[box].items()}
    assert sum(len(r["tactics"]["exchanges"]) for r in rallies) > 20 and any(x["broken_by"] for r in rallies for x in r["tactics"]["exchanges"])
