"""「找回合」準不準：合成很多段十分鐘的球場聲音，和標準答案比。只有聲音，沒有畫面可以幫忙。

  python tests/halls.py [第一個種子] [每種幾段]
"""
import multiprocessing as mp
import sys

from noise import Hall, energy

from pickleball_analyzer import rallies

KINDS = ("轉播", "公園", "安靜", "擊球小聲", "只有講話", "只有配樂")


def scene(kind: str, seed: int, seconds: float = 600):
    """→ (聲音, 每個回合每一拍的時間)"""
    h = Hall(seconds, seed)
    rng, truth = h.rng, []
    if kind == "轉播":  # 解說不停，每一分後觀眾歡呼
        truth = h.match(dead=(12, 25))
        h.talk(0, seconds, -20)
        for r in truth:
            h.cheer(r[-1] + 0.6, rng.uniform(2, 5), rng.uniform(-18, -8))
    elif kind == "公園":  # 旁邊還有三個球場在打
        truth = h.match(dead=(8, 20), other=0.5)
        h.talk(0, seconds, -26)
        for _ in range(3):
            h.match(start=rng.uniform(3, 9), dead=(6, 15), db=rng.uniform(-27, -20))
    elif kind == "安靜":
        truth = h.match(dead=(8, 16), other=0.2)
    elif kind == "擊球小聲":  # 麥克風很遠，解說比擊球大聲
        truth = h.match(dead=(12, 22), db=-10)
        h.talk(0, seconds, -20)
    elif kind == "只有講話":
        h.talk(0, seconds, -10)
        for t in rng.uniform(0, seconds - 5, 12):
            h.cheer(t, 4, -8)
    else:
        h.music(0, seconds, rng.uniform(90, 140))
    return h, truth


def score(job):
    kind, seed = job
    h, truth = scene(kind, seed)
    got = rallies.find(energy(h.x))
    meet = lambda r, t: r["last"] > t[0] - 0.1 and r["first"] < t[-1] + 0.1
    long = [t for t in truth if len(t) >= 4]  # 三拍以內的不要求找到，但找到了也不算錯
    hit = [[r for r in got if meet(r, t)] for t in long]
    whole = sum(len(k) == 1 and k[0]["start"] <= t[0] - 0.05 and k[0]["end"] >= t[-1] + 0.5 for k, t in zip(hit, long))
    return kind, len(long), sum(map(bool, hit)), whole, sum(sum(meet(r, t) for t in long) > 1 for r in got), sum(not any(meet(r, t) for t in truth) for r in got)


if __name__ == "__main__":
    first, count = (int(x) for x in (sys.argv[1:] + ["300", "16"][len(sys.argv) - 1:]))
    with mp.Pool() as pool:
        rows = pool.map(score, [(k, s) for k in KINDS for s in range(first, first + count)], 1)
    for kind in KINDS:
        n, hit, whole, merged, extra = (sum(r[i] for r in rows if r[0] == kind) for i in range(1, 6))
        print(f"{kind}：{count} 段共 {count * 10} 分鐘，4 拍以上的回合 {n} 個，找到 {hit}，頭尾都包住 {whole}，兩個併成一個 {merged}，多報 {extra}")
