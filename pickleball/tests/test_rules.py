"""規則：發球、雙彈跳、廚房截擊、界外、掛網、比分。"""
import pytest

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
