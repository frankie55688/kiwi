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
        q = {"row": row, "server": server, "points": points, "won": won, "game": game}
        if won == row:
            points = (points[0] + (row == 0), points[1] + (row == 1))
        elif server == 1:
            server = 2
        else:
            row, server = 1 - row, 1
        if max(points) >= 11 and abs(points[0] - points[1]) >= 2:
            points, server, row, game = (0, 0), 2, 1 - row, game + 1
        q["after"] = (row, server, points)
        out.append(q)
    return out


def scoreboard(state, dots=True):
    """計分板的小圖。"""
    row, server, points = state
    img = Image.new("RGB", (250, 62), (24, 34, 52))
    d, big, small = ImageDraw.Draw(img), ImageFont.load_default(23), ImageFont.load_default(17)
    d.rectangle((200, 0, 250, 62), fill=(38, 92, 70))
    for r, name in enumerate(("REDWOOD/FERN", "GRANITE/POND")):
        y = 16 + 30 * r
        d.text((12, y), name, (235, 238, 240), small, anchor="lm")
        d.text((225, y), str(points[r]), (250, 250, 250), big, anchor="mm")
        for k in range(server if dots and r == row else 0):
            d.ellipse((168 + 13 * k, y - 4, 176 + 13 * k, y + 4), fill=(250, 214, 60))
    return np.array(img)[:, :, ::-1]


def make(path, n=10, seed=0, points=(9, 8), dots=True, lag=(0.8, 2.5), sound=True):
    """寫出影片，回傳 [{"hits": 每一拍的時間, row, won, …}]。lag：打完之後計分板幾秒才變。"""
    rng = np.random.default_rng(seed)
    truth, t = rules(n, rng, points=points), 6.0
    for q in truth:
        shots = int(rng.integers(5, 13))
        q["hits"] = [t := t + float(rng.uniform(0.55, 1.35)) for _ in range(shots)]
        q["change"] = q["hits"][-1] + 0.9 + float(rng.uniform(*lag))
        t = q["hits"][-1] + float(rng.uniform(9, 14))
    seconds = truth[-1]["change"] + 5.0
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
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-g", str(2 * FPS), "-pix_fmt", "yuv420p", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        view, until, board = 0, 0.0, scoreboard((truth[0]["row"], truth[0]["server"], truth[0]["points"]), dots)
        left = list(truth)
        for i in range(int(seconds * FPS)):
            t = i / FPS
            if t >= until:
                view, until = int((view + rng.integers(1, 5)) % 5), t + float(rng.uniform(4, 10))
            if left and t >= left[0]["change"]:
                board = scoreboard(left.pop(0)["after"], dots)
            f = np.roll(views[view], int(6 * np.sin(t)), 1)
            f[24:86, 40:290] = board
            p.stdin.write(f.tobytes())
        p.stdin.close()
    assert p.returncode == 0
    return truth
