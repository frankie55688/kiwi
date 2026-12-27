"""合成一場有計分板的轉播：知道每一分誰發球、誰得分、什麼時候打的。畫面、隊名、聲音全是程式畫的。"""
import subprocess
import wave

import cv2
import numpy as np
from noise import RATE, Hall
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 960, 540, 6


def rules(n, rng, row=0, points=(0, 0), server=2):
    """雙打換邊計分，打 n 分：[{row 發球隊, server 第幾位, points 打之前的分數, won 得分隊, game 第幾局, after 打完之後計分板的樣子}]"""
    out, game = [], 1
    for _ in range(n):
        won = int(rng.random() < 0.5)
        q = {"row": row, "server": server, "points": points, "won": won, "game": game, "final": None}
        if won == row:
            points = (points[0] + (row == 0), points[1] + (row == 1))
        elif server == 1:
            server = 2
        else:
            row, server = 1 - row, 1
        if max(points) >= 11 and abs(points[0] - points[1]) >= 2:
            q["final"] = (row, server, points)  # 這一局最後的比分
            points, server, row, game = (0, 0), 2, 1 - row, game + 1
        q["after"] = (row, server, points)
        out.append(q)
    return out


def scoreboard(state, dots=True, past=(), box=(38, 92, 70)):
    """計分板的小圖。past：打完的那幾局的比分，每一局一欄，這一局的那一欄往右移。box：這一局分數的底色。
    dots：發球記號。True：第幾位發球員就幾個點；"number"：寫 1 或 2；"one"：只標哪一隊，永遠一個點；"bar"：只標哪一隊，左邊一條色塊；False：沒有。"""
    row, server, points = state
    img = Image.new("RGB", (250 + 36 * len(past), 62), (24, 34, 52))
    d, big, small = ImageDraw.Draw(img), ImageFont.load_default(23), ImageFont.load_default(17)
    d.rectangle((200 + 36 * len(past), 0, 250 + 36 * len(past), 62), fill=box)
    for r, name in enumerate(("REDWOOD/FERN", "GRANITE/POND")):
        y = 16 + 30 * r
        d.text((12, y), name, (235, 238, 240), small, anchor="lm")
        for g, q in enumerate((*past, points)):
            d.text((225 + 36 * g, y), str(q[r]), (250, 250, 250), big, anchor="mm")
        if r == row and dots == "number":
            d.text((180, y), str(server), (250, 214, 60), small, anchor="mm")
        if r == row and dots == "bar":
            d.rectangle((0, y - 13, 4, y + 13), fill=(250, 214, 60))
        for k in range({True: server, "one": 1}.get(dots, 0) if r == row else 0):
            d.ellipse((168 + 13 * k, y - 4, 176 + 13 * k, y + 4), fill=(250, 214, 60))
    return np.array(img)[:, :, ::-1]


def make(path, n=10, seed=0, points=(9, 8), dots=True, box=(38, 92, 70), lag=(0.8, 2.5), sound=True, gap=2, tail=5.0, rest=0.0, grow=False, replay=(), over=False):
    """寫出影片，回傳 [{"hits": 每一拍的時間, row, won, …}]。lag：打完之後計分板幾秒才變。gap：隔幾秒一張關鍵幀。tail：最後一次變了之後，影片還有幾秒。
    rest：一局打完，計分板停在最後的比分幾秒才歸零。grow：每打完一局，計分板就往右多一欄。replay：第幾分之後插播重播（計分板不見，畫面和打球的時候同一個鏡頭）。over：打完最後一分整場就結束，計分板停在最後的比分。"""
    rng = np.random.default_rng(seed)
    truth, t = rules(n, rng, points=points), 6.0
    for q in truth:
        shots = int(rng.integers(5, 13))
        q["hits"] = [t := t + float(rng.uniform(0.55, 1.35)) for _ in range(shots)]
        q["change"] = q["hits"][-1] + 0.9 + float(rng.uniform(*lag))
        q["reset"] = q["change"] + (float("inf") if over and q is truth[-1] else rest if q["final"] else 0.0)
        t = q["hits"][-1] + float(rng.uniform(9, 14)) + (rest if q["final"] else 0.0)
    seconds = truth[-1]["change"] + tail
    away = [(truth[k]["hits"][-1] + 1.5, truth[k]["hits"][-1] + 6.5) for k in replay]
    views = [cv2.resize(rng.integers(0, 255, (9, 16, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC) for _ in range(5)]
    for v in views:  # 每個鏡頭有自己的線條
        for _ in range(12):
            a, b = rng.integers(0, [W, H], (2, 2))
            cv2.line(v, tuple(map(int, a)), tuple(map(int, b)), tuple(map(int, rng.integers(0, 255, 3))), 3)
    hall = Hall(seconds, seed)
    for q in truth:
        for k, h in enumerate(q["hits"]):
            hall.pop(h, (-5.0 if k % 2 else 0.0) + float(rng.normal(0, 2)))
    wav = str(path) + ".wav"
    with wave.open(wav, "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE)
        f.writeframes((np.clip(hall.x * 0.5, -1, 1) * 32767).astype(np.int16).tobytes())
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *(["-i", wav, "-c:a", "aac"] if sound else []),
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-g", str(gap * FPS), "-pix_fmt", "yuv420p", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        view, until, board = 0, 0.0, scoreboard((truth[0]["row"], truth[0]["server"], truth[0]["points"]), dots, (), box)
        past, coming = [], []  # 計分板要變的時刻和變成什麼樣子
        for q in truth:
            if q["final"]:
                stay = q["reset"] > q["change"]
                coming.append((q["change"], scoreboard(q["final"] if stay else q["after"], dots, past if stay or not grow else [*past, q["final"][2]], box)))
                past += [q["final"][2]] * grow
            if q["reset"] > q["change"] or not q["final"]:
                coming.append((q["reset"], scoreboard(q["after"], dots, past, box)))
        for i in range(int(seconds * FPS)):
            t = i / FPS
            if t >= until:
                view, until = int((view + rng.integers(1, 5)) % 5), t + float(rng.uniform(4, 10))
            while coming and t >= coming[0][0]:
                board = coming.pop(0)[1]
            f = np.roll(views[view], int(6 * np.sin(t)), 1)
            if not any(a <= t < b for a, b in away):
                f[24:86, 40:40 + board.shape[1]] = board
            p.stdin.write(f.tobytes())
        p.stdin.close()
    assert p.returncode == 0
    return truth
