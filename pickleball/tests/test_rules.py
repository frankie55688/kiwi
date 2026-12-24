"""規則：發球、雙彈跳、廚房截擊、界外、掛網、比分。"""
import numpy as np
import pytest

from pickleball_analyzer import analytics
from pickleball_analyzer.analytics import judge, score_match


def shot(n, side, t, volley=False, off_kitchen=2.0, landing=None, x=15.0):
    return {"n": n, "side": side, "t": t, "player": 1 if side == "near" else 3, "volley": volley, "off_kitchen_ft": off_kitchen,
            "landing": landing, "contact": [x, 44.0 if side == "near" else 0.0, 2.0]}


def bounce(t, x, y):
    return {"t": t, "pos": [x, y], "sd_ft": 0.1}


def rally(shots, bounces=(), nets=()):
    return {"shots": list(shots), "bounces": list(bounces), "nets": list(nets), "exit": None}


SERVE = shot(1, "near", 0.0, landing=[5.0, 10.0])
RETURN = shot(2, "far", 1.0, landing=[10.0, 38.0])
THIRD = shot(3, "near", 2.0)


def test_empty_rally_is_not_judged():
    assert judge(rally([]))["winner"] is None


@pytest.mark.parametrize("landing, fault", [([5.0, 18.0], True), ([15.0, 8.0], True), ([5.0, 8.0], False), ([5.0, 15.3], True), ([10.05, 8.0], False)])
def test_serve_must_land_in_the_diagonal_box(landing, fault):
    """落在廚房（含線）、或另一邊的發球區都算失誤；壓到其他線是好球。差距在量測誤差（0.15 ft）以內時不判失誤。"""
    r = judge(rally([shot(1, "near", 0.0, landing=landing)], [bounce(0.8, *landing)]))
    assert (r["reason"] == "serve_fault") == fault
    assert r["winner"] == ("far" if fault else "near")


def test_two_bounce_rule():
    r = judge(rally([SERVE, RETURN, {**THIRD, "volley": True}]))
    assert (r["reason"], r["winner"]) == ("two_bounce_fault", "far")


def test_kitchen_volley():
    r = judge(rally([SERVE, RETURN, THIRD, shot(4, "far", 3.0, volley=True, off_kitchen=-1.0)]))
    assert (r["reason"], r["winner"]) == ("kitchen_fault", "near")
    # 站在廚房裡，但球先落地：合法
    r = judge(rally([SERVE, RETURN, THIRD, shot(4, "far", 3.0, volley=False, off_kitchen=-1.0)], [bounce(3.6, 10, 30), bounce(4.1, 10, 36)]))
    assert (r["reason"], r["winner"]) == ("winner", "far")


def test_net_out_and_winner():
    last = shot(4, "far", 3.0)
    base = [SERVE, RETURN, THIRD, last]
    assert judge(rally(base, nets=[{"t": 3.3}]))["reason"] == "net"
    r = judge(rally(base, [bounce(3.7, 10, 46.0)]))
    assert (r["reason"], r["winner"]) == ("out", "near")
    r = judge(rally(base, [bounce(3.7, 10, 41.0)]))
    assert (r["reason"], r["winner"], r["decided_by"]) == ("winner", "far", 4)
    for x in (10, 22.5):  # 落在自己這邊，場內場外都是沒過網，不是出界
        r = judge(rally(base, [bounce(3.7, x, 12.0)]))
        assert (r["reason"], r["winner"]) == ("net", "near")


def test_partial_rally_does_not_guess_the_server():
    r = judge({**rally([RETURN, THIRD], [bounce(2.8, 10, 5.0)]), "partial": True})
    assert r["serving"] is None and r["reason"] == "winner"


def test_side_out_scoring_and_inference_from_the_next_serve():
    def result(serving, server, winner):
        return {"serving": serving, "server": server, "winner": winner}

    r = [result("near", 1, "near"), result("near", 1, None), result("far", 3, "far"), result("far", 3, None)]
    score_match(r)
    assert r[1]["winner"] == "far" and r[1]["inferred"]  # 換遠端發球 → 上一球是遠端贏
    assert r[-1]["score_after"] == {"near": 1, "far": 1}  # 只有發球方得分
    r = [result("near", 1, "far"), result("far", 3, "far")]
    score_match(r, rally_scoring=True)
    assert r[-1]["score_after"] == {"near": 0, "far": 2}


def _played(*kinds, reason="net", partial=False, mph=None):
    """球種清單 → 一個回合（單數拍是近端 1 號，雙數拍是遠端 3 號）。"""
    shots = [{"n": i + 1, "player": 1 if i % 2 == 0 else 3, "side": "near" if i % 2 == 0 else "far", "type": k, "speed_mph": (mph or {}).get(i + 1, 15.0), "net_clearance_in": 10.0,
              "landing": [10.0, 5.0 if i % 2 == 0 else 39.0], "landing_in": True, "landing_zone": "far_kitchen" if k in ("dink", "drop") else "far_deep", "incoming_mph": 12.0, "reaction_s": 1.0}
             for i, k in enumerate(kinds)]
    last = shots[-1]["side"]
    won = None if reason == "unknown" else last if reason in ("winner", "ace") else "far" if last == "near" else "near"
    return {"shots": shots, "partial": partial, "reason": reason, "winner": won, "decided_by": None if won is None else len(shots)}


def test_tactics_of_a_rally():
    r = _played("serve", "return", "drop", "dink", "dink", "dink", "dink", "speed-up", "volley", mph={1: 45.0, 3: 24.0, 8: 34.0})
    t = analytics.tactics([r]); q = r["tactics"]
    assert q["shots"] == 9 and q["serve"] == {"shot": 1, "player": 1, "side": "near", "speed_mph": 45.0, "depth_ft": 5.0}
    assert q["third"]["kind"] == "drop" and q["third"]["player"] == 1 and q["third"]["won"] is False
    assert [(x["from"], x["to"], x["count"]) for x in q["exchanges"]] == [(4, 7, 4)]
    assert q["exchanges"][0]["broken_by"] == {"shot": 8, "player": 3, "side": "far", "type": "speed-up", "speed_mph": 34.0, "won": True}  # 遠端 3 號先打破丁克，也拿下這一分
    assert q["end"] == {"shot": 9, "player": 1, "side": "near", "kind": "error", "how": "net", "type": "volley", "forced": True}  # 被加速球逼出來的失誤
    assert t["players"]["3"]["broke"] == {"n": 1, "won": 1} and t["teams"]["near"]["errors"] == {"unforced": 0, "forced": 1}
    assert t["longest_exchange"] == {"rally": 1, "from": 4, "to": 7, "count": 4} and t["players"]["1"]["third"]["drop"] == {"n": 1, "won": 0}


def _type(speed, kd, deep, volley=False, incoming=10.0, z=2.0, apex=4.0):
    """deep：會落在對方廚房線後幾呎（負的是廚房裡，None 是沒過網）。"""
    return analytics.classify_shot({"role": "rally", "contact": [10.0, 30.0, z], "_speed": speed, "incoming_mph": incoming, "off_kitchen_ft": kd, "_aim_kitchen": deep is not None and deep < 1.0,
                                    "_deep": deep, "apex_ft": apex, "volley": volley, "side": "near"}, 2.0)


def test_shot_types_on_shots_checked_by_eye():
    assert _type(18.5, 2.5, 1.3) == "dink" and _type(15.2, -1.9, 1.2) == "dink"  # 網前輕輕推過去，放深了一點
    assert _type(12.0, 2.1, None) == "dink"  # 丁克打進網子
    assert _type(18.3, 4.4, -1.3) == "dink" and _type(20.3, 5.6, 1.9) == "drop"  # 退一步放小球還是丁克；從中場放的是掉球
    assert _type(28.0, 18.6, -1.8, apex=5.4) == "drop" and _type(26.1, 17.0, 2.2, apex=6.8) == "drop" and _type(31.7, 17.6, 12.0) == "drive"
    assert _type(17.4, 0.7, 4.0, volley=True, incoming=18.0) == "volley"  # 把掉球推回對方腳邊
    assert _type(36.3, 0.9, 9.0) == "speed-up" and _type(20.5, 1.0, 6.0) == "speed-up"
    assert _type(31.6, 1.6, 10.0, volley=True, incoming=23.0) == "counter" and _type(15.7, 5.0, -4.0, volley=True, incoming=27.7) == "reset"
    assert _type(5.8, 0.5, None, volley=True, incoming=27.5) == "block"


def test_a_net_cord_does_not_turn_a_speed_up_into_a_dink():
    """在網前加速、擦到網帶之後掉進廚房附近：球種看的是原本想打到哪裡，不是被網子改過的落點。"""
    from pickleball_analyzer.decoder import Event, Flight
    from pickleball_analyzer.events import RallyTrack
    g = np.array([0.0, 0.0, -32.17])

    def leg(t0, t1, a, b):
        a, b, d = np.array(a, float), np.array(b, float), t1 - t0
        return Flight(t0, t1, a, (b - a) / d - g * d / 2, 0.0, g)

    fl = [leg(0.5, 0.63, [7.0, 28.0, 2.4], [8.0, 22.0, 2.85]), leg(0.63, 1.2, [8.0, 22.0, 2.85], [12.0, 15.5, 0.0]), leg(1.2, 1.5, [12.0, 15.5, 0.0], [13.0, 13.0, 1.0])]
    hit = lambda t, p, side, i, player: Event("hit", t, np.array(p, float), v_out=fl[i].vel(t) if i < 3 else None, v_in=np.array([0.0, 12.0, 0.0]), side=side, player=player, role="rally")
    ev = [Event("start", 0.4, np.array([7.0, 26.0, 2.4])), hit(0.5, [7.0, 28.0, 2.4], "near", 0, 1), Event("cord", 0.63, np.array([8.0, 22.0, 2.85])), Event("bounce", 1.2, np.array([12.0, 15.5, 0.0])), Event("end", 1.5, np.array([13.0, 13.0, 1.0]))]
    r = analytics.build_rally(RallyTrack(0.4, 1.5, ev, [leg(0.4, 0.5, [7.0, 26.0, 2.4], [7.0, 28.0, 2.4]), *fl]), {1: np.tile([7.0, 30.0], (200, 1))}, 60.0)
    (s,) = r["shots"]
    assert s["net_cord"] == 0.63 and s["landing_zone"] == "far_kitchen" and s["aim"][1] < 12 and s["type"] == "speed-up"


def _ending(land, then, sd=0.1, role="rally"):
    """遠端 3 號打到 land，近端 2 號又碰了一下，球接著到 then。"""
    from pickleball_analyzer.decoder import Event
    hit = lambda t, p, side, player, role="rally": Event("hit", t, np.array(p, float), side=side, player=player, role=role)
    return [hit(1.0, [5.0, 44.5, 2.5], "near", 1, "serve"), Event("bounce", 1.9, np.array([15.0, 6.0, 0.0])), hit(2.5, [15.0, 0.0, 2.0], "far", 3, role),
            Event("bounce", 3.4, np.array([*land, 0.0]), pos_sd=np.array([sd, 0.0, 0.0])), hit(3.8, [land[0] + 1, land[1] + 1.5, 2.0], "near", 2), Event("bounce", 4.0, np.array([*then, 0.0]))]


def test_touching_a_dead_ball_is_not_a_shot():
    """實際影片的第 4 回合：球擦網後落在邊線外 0.38 呎，2 號用拍子把死球擋下來。這一分是 3 號出界，不是 2 號失誤。"""
    shots = lambda ev: sum(e.kind == "hit" for e in analytics.played_out(ev))
    assert shots(_ending([20.38, 28.8], [22.3, 30.7], 0.13)) == 2 and shots(_ending([10.0, 45.0], [10.0, 5.0])) == 2  # 擋下來；打回對面給人撿
    assert shots(_ending([20.05, 28.8], [22.3, 30.7])) == 3 and shots(_ending([18.0, 40.0], [18.0, 39.0])) == 3  # 壓線、界內：照樣算第 3 拍
    assert shots(_ending([20.38, 28.8], [10.0, 5.0], 0.4)) == 3  # 量得不準，而且他好好地打過去了：不能說是死球
    ev = _ending([20.6, 28.8], [10.0, 5.0])
    assert shots(ev[:-1] + [ev[2].__class__("hit", 4.6, np.array([10.0, 3.0, 2.0]), side="far", player=4), ev[2].__class__("hit", 5.6, np.array([10.0, 40.0, 2.0]), side="near", player=1)]) == 5  # 大家都繼續打：當作界內


def test_third_shot_drop_or_drive():
    kind = lambda k, v, zone="far_deep": analytics.third_shot({"type": k, "speed_mph": v, "landing_zone": zone})
    assert kind("drop", 26.0, "far_kitchen") == "drop" and kind("drive", 43.0) == "drive" and kind("lob", 30.0) == "lob"
    assert kind("groundstroke", 18.0) == "drop" and kind("groundstroke", 27.0) == "drive" and kind("drive", 40.0, "far_kitchen") == "drive"


def test_a_soft_push_does_not_break_the_dinks():
    r = _played("serve", "return", "drop", "dink", "dink", "volley", "dink", "drive", "block", mph={6: 16.0, 8: 33.0})
    analytics.tactics([r])
    (x,) = r["tactics"]["exchanges"]
    assert (x["from"], x["to"], x["count"], x["broken_by"]["shot"], x["broken_by"]["type"]) == (4, 7, 4, 8, "drive")
    r = _played("serve", "return", "drop", "dink", "dink", "volley", "volley", mph={6: 24.0})  # 同樣是截擊，打得快就是先攻擊的人
    analytics.tactics([r])
    assert r["tactics"]["exchanges"][0]["broken_by"]["shot"] == 6


def test_tactics_are_honest_about_missing_starts_and_ends():
    r = _played("dink", "dink", "dink", reason="unknown", partial=True)  # 開頭和結尾都沒拍到
    t = analytics.tactics([r])
    assert r["tactics"]["serve"] is None and r["tactics"]["third"] is None and r["tactics"]["end"] is None
    assert r["tactics"]["exchanges"] == [{"from": 1, "to": 3, "count": 3, "broken_by": None}] and t["teams"]["near"]["serves"] == 0
    w = _played("serve", "return", "drive", "volley", "smash", reason="winner", mph={3: 40.0})
    assert analytics.tactics([w])["players"]["1"]["winners"] == 1 and w["tactics"]["third"]["kind"] == "drive" and w["tactics"]["end"]["forced"] is None


def test_tactics_in_the_csv_and_the_printed_summary(tmp_path, capsys):
    import csv

    from pickleball_analyzer.__main__ import _print_summary
    from pickleball_analyzer.pipeline import write_events_csv
    r = _played("serve", "return", "drop", "dink", "dink", "dink", "speed-up", "block", reason="net", mph={1: 45.0, 3: 22.0, 7: 36.0})
    for s in r["shots"]:
        s.update(t=float(s["n"]), contact=[10.0, 20.0, 2.0], net_clearance_in=4.0)
    res = {"rallies": [r], "players": [{"id": k, "name": n, "team": t} for k, n, t in ((1, "Player A", "near"), (2, "小明", "near"), (3, "Player C", "far"), (4, "Player D", "far"))], "summary": {"rallies": 1, "shots": 8, "avg_shots_per_rally": 8.0, "avg_speed_mph": 20.0}, "tactics": analytics.tactics([r])}
    write_events_csv(res, tmp_path / "shots.csv")
    rows = [q["tactic"] for q in csv.DictReader((tmp_path / "shots.csv").open(encoding="utf-8-sig"))]
    assert rows == ["serve", "", "third_drop", "dinks_1", "dinks_2", "dinks_3", "broke_dinks", "forced_error"]
    _print_summary(res)
    text = capsys.readouterr().out
    for line in ("橘隊：1 號、小明", "綠隊：3 號、4 號", "第 1 個回合：8 拍，丁克 3 拍", "72 km/h", "第三拍：1 號 掉球 35 km/h", "第 4–6 拍，連續 3 拍", "第 7 拍加速 58 km/h 先打破", "掛網（受迫失誤）"):
        assert line in text, (line, text)
