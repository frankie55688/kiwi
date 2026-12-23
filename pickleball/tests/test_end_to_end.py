"""一支真的影片檔走完整條流程：自動找球場 → 追蹤 → 3D 重建 → 回放網頁。"""
import csv
import json
import re

import pytest

from pickleball_analyzer.evaluate import evaluate
from pickleball_analyzer.pipeline import analyze
from pickleball_analyzer.synthetic import generate


@pytest.fixture(scope="module")
def match(tmp_path_factory):
    folder = tmp_path_factory.mktemp("match")
    truth = generate(str(folder / "match.mp4"), n_rallies=1, seed=33)
    stages, pictures = [], []
    result = analyze(str(folder / "match.mp4"), out_dir=str(folder), detector="motion", title="</script><b>測試</b>", verbose=False,
                     progress=lambda stage, f: stages.append((stage, f)), preview=pictures.append)
    return folder, truth, result, stages, pictures


def test_events_match_the_truth(match):
    _, truth, result, _, _ = match
    r = evaluate(result, truth)
    assert r["rallies"] == {"detected": 1, "truth": 1}
    assert r["hits"]["f1"] >= 0.85 and r["bounces"]["f1"] >= 0.8 and r["hitter_accuracy"] >= 0.85
    assert r["speed_error_mph"]["median"] < 1.5 and r["landing_error_ft"]["median"] < 0.4
    assert result["meta"]["calibration"]["lines_matched"] > 0.8  # 沒有給角點，球場是自動找到的


def test_progress_and_previews(match):
    *_, stages, pictures = match
    order = ["track", "pose", "decode", "done"]
    names = [s for s, _ in stages]
    assert names[-1] == "done" and [n for n in order if n in names] == sorted(set(names), key=order.index)
    assert all(0 <= f <= 1 for _, f in stages) and len(pictures) >= 1 and pictures[0].ndim == 3


def test_outputs(match):
    folder, _, result, _, _ = match
    saved = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
    assert len(saved["rallies"]) == 1 and saved["meta"]["title"] == "</script><b>測試</b>"
    rows = list(csv.DictReader((folder / "shots.csv").open(encoding="utf-8-sig")))
    assert len(rows) == len(result["rallies"][0]["shots"]) and all(r["player"] for r in rows)


def test_replay_page_is_one_safe_offline_file(match):
    folder, *_ = match
    page = (folder / "viewer.html").read_text(encoding="utf-8")
    assert "</script><b>" not in page  # 標題不能變成網頁內容
    assert not re.search(r"""<(?:script|link|img)[^>]+(?:src|href)=["']?https?://""", page)
