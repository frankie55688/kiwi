"""命令列：
  python -m pickleball_analyzer mark                                      # 標記工具：軟體先切出每一分、填好標記表，人來確認和修正
  python -m pickleball_analyzer serve --lan                               # 打開網頁：貼連結或上傳影片（手機也能用）
  python -m pickleball_analyzer analyze VIDEO -o out/                     # 影片檔，球場自動校正
  python -m pickleball_analyzer analyze https://youtu.be/… --start 1:20 --end 1:50 -o out/
  python -m pickleball_analyzer rallies VIDEO                             # 長影片：聽擊球聲，列出每個回合在哪裡
  python -m pickleball_analyzer analyze VIDEO --rally 3 -o out/           # 只分析第 3 個回合（longest = 最長的）
  python -m pickleball_analyzer analyze VIDEO --rally all -o out/         # 整場：每個回合都分析，合併成一份（中斷了再執行一次會接著做）
  python -m pickleball_analyzer synth out.mp4 --gt out.json
  python -m pickleball_analyzer evaluate            # 合成影片 → 分析 → 與標準答案比對
  python -m pickleball_analyzer evaluate --matches 24   # 只評估 3D 重建，一次很多場
  python -m pickleball_analyzer viewer replay.json -o viewer.html
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # 矩陣都很小，多個執行緒只是互相等；要在 numpy 載入之前設好，之後開的行程也一樣

import numpy as np  # noqa: E402


TYPES = {"serve": "發球", "return": "接發球", "drop": "掉球", "drive": "抽球", "dink": "丁克", "speed-up": "加速", "counter": "反擊", "block": "擋球", "reset": "重置",
         "volley": "截擊", "lob": "高吊球", "smash": "扣殺", "groundstroke": "落地球"}
SIDES = {"near": "橘隊", "far": "綠隊"}  # 和影片上的顏色一樣
REASONS = {"winner": "致勝球", "ace": "發球得分", "net": "掛網", "out": "出界", "serve_fault": "發球失誤", "two_bounce_fault": "違反兩跳規則", "kitchen_fault": "踩進廚房", "unknown": "沒拍到結果"}


def _tactics_text(r: dict, name) -> list[str]:
    """一個回合的戰術紀錄，一行一件事。"""
    t, out = r["tactics"], []
    pace = lambda e: "" if e.get("speed_mph") is None else f" {e['speed_mph'] * 1.609344:.0f} km/h"
    won = lambda e: "" if e.get("won") is None else "，這一回合拿下" if e["won"] else "，這一回合沒拿下"
    if t["serve"]:
        out.append(f"發球：{name(t['serve'])}{pace(t['serve'])}")
    if t["third"]:
        out.append(f"第三拍：{name(t['third'])} {TYPES[t['third']['kind']]}{pace(t['third'])}{won(t['third'])}")
    for x in t["exchanges"]:
        b = x["broken_by"]
        out.append(f"丁克對打：第 {x['from']}–{x['to']} 拍，連續 {x['count']} 拍" + (f"；{name(b)} 第 {b['shot']} 拍{TYPES[b['type']]}{pace(b)} 先打破{won(b)}" if b else "，沒有人打破"))
    if t["end"]:
        e = t["end"]
        out.append(f"結束：{name(e)} 第 {e['shot']} 拍{TYPES[e['type']]}" + ("致勝" if e["kind"] == "winner" else f"{REASONS[e['how']]}（{'受迫' if e['forced'] else '非受迫'}失誤）"))
    return out


def _print_summary(res: dict):
    s, names = res["summary"], {p["id"]: f"{p['id']} 號" if re.fullmatch("Player [A-H]", p["name"]) else p["name"] for p in res["players"]}
    name = lambda e: names.get(e.get("player"), "不明")
    kmh = lambda v: "—" if v is None else f"{v * 1.609344:.0f}"
    print(f"\n{s['rallies']} 個回合，共 {s['shots']} 拍，平均每回合 {s['avg_shots_per_rally']} 拍，平均球速 {kmh(s['avg_speed_mph'])} km/h")
    print("；".join(f"{SIDES[t]}：{'、'.join(names[p['id']] for p in sorted(res['players'], key=lambda p: p['id']) if p['team'] == t)}（{'靠近鏡頭' if t == 'near' else '對面'}）" for t in SIDES))
    for i, r in enumerate(res["rallies"], 1):
        won = f"{SIDES[r['winner']]}拿下（{REASONS[r['reason']]}）" if r["winner"] else "結果沒拍到"
        print(f"\n第 {i} 個回合：{len(r['shots'])} 拍，丁克 {r['tactics']['dinks']} 拍，{won}")
        for line in _tactics_text(r, name):
            print(f"  {line}")
        for sh in r["shots"]:
            net = "" if sh["net_clearance_in"] is None else f"  過網 {sh['net_clearance_in'] * 2.54:.0f} cm"
            print(f"    {sh['t']:7.2f} 秒  第 {sh['n']} 拍  {name(sh)}  {TYPES[sh['type']]}  {kmh(sh['speed_mph'])} km/h{net}")


def cmd_analyze(a):
    from .court import Court
    from .fetch import Clip, FetchError, parse_time
    from .intake import survey, take
    from .pipeline import analyze

    court = Court.from_string(a.corners) if a.corners else None
    names = a.names.split(",") if a.names else None
    start, end, clip, found = parse_time(a.start), parse_time(a.end), None, None
    tell, note = _teller(a.out) if a.progress else ({}, lambda _: None)
    get = {"cookies": a.cookies, "progress": tell.get("progress")}
    try:
        if a.rally or (a.ask and end is None):
            if not a.progress:
                print("找回合中…")
            clip, found = survey(a.video, a.out, start, **get, always=bool(a.rally), know=lambda title, n: note({"long": n, "title": title}))
        if found and a.rally == "all":
            return _whole(a, clip, found, get, court=court, detector=a.detector, names=names, focal=a.focal, fps=a.fps, annotate=a.annotate, skeletons=a.animation)
        if found and not a.rally:  # 給網頁服務：太長了，先問要哪一段
            return note({"choose": {"file": clip.path, "full": clip.full, "length": found.length, "rallies": found.rallies, "deaf": found.deaf, "at": found.at}})
        if found:
            r = found.pick(a.rally)
            start, end = r["start"], r["end"]
            print(f"第 {found.rallies.index(r) + 1} 個回合：{_clock(start)} 到 {_clock(end)}，約 {r['hits']} 拍")
        if clip and clip.full:  # 手上的檔案就能分析
            clip = Clip(clip.path, clip.title, clip.url, 0.0, start or 0.0, end)
        else:
            if not a.progress and a.video.startswith("http"):
                print("下載影片中…")
            clip = take(a.video, a.out, start, end, **get)
        note({"file": clip.path, "title": clip.title, "cut": [clip.start, clip.end]})
        res = analyze(clip.path, court=court, out_dir=a.out, detector=a.detector, names=names, start=clip.start, end=clip.end,
                      title=a.title or clip.title or "匹克球回放", annotate=a.annotate, focal=a.focal, fps=a.fps,
                      track_cache=a.track_cache, rally_scoring=a.rally_scoring, known=_known(a.known), skeletons=a.animation, **tell)
    except FetchError as e:
        sys.exit(f"{e}\n（{e.detail[:300]}）" if e.detail and not a.progress else str(e))
    except (RuntimeError, ValueError) as e:  # 讀不到影片、找不到球場：訊息本身就是給人看的
        sys.exit(str(e))
    _print_summary(res)


def _known(files: list[str]) -> list:
    """同一支影片的其他片段的 replay.json → 那時量到的機位時間差。讀不到的略過。"""
    from .sync import remember

    out = []
    for path in files:
        try:
            with open(path, encoding="utf-8") as f:
                out.append(remember(json.load(f)["meta"]))
        except (OSError, ValueError, KeyError):
            continue
    return [q for q in out if q]


def _whole(a, clip, found, get: dict, **how):
    """整場：一個接一個分析每個回合，再合併成一份。做過的不重做，所以中斷了可以接著做。"""
    from .fetch import Clip, FetchError
    from .intake import take
    from .match import merge
    from .pipeline import analyze, write_events_csv
    from .sync import remember
    from .viewer import write_viewer

    if not found.rallies:
        found.pick("1")  # 說明為什麼沒有
    size, n, title = os.path.getsize(clip.path) if clip.full else 0, len(found.rallies), a.title or clip.title or os.path.splitext(os.path.basename(clip.path))[0]
    print(f"找到 {n} 個回合，一個接一個分析。")
    results, at, order = [], [], []
    for i, r in enumerate(found.rallies):
        folder = os.path.join(a.out, "rallies", f"{i + 1:03d}")
        start, end, note, path = max(0.0, r["start"]), min(r["end"], found.length), os.path.join(folder, "part.json"), os.path.join(folder, "replay.json")
        key = {"video": a.video, "size": size, "start": start, "end": end}
        try:
            with open(note, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}
        if {k: old.get(k) for k in key} != key or not os.path.isfile(path):
            print(f"\n第 {i + 1}/{n} 個回合，{_clock(r['first'])} 開始，約 {r['hits']} 拍")
            try:
                piece = Clip(clip.path, title, clip.url, 0.0, start, end) if clip.full else take(a.video, folder, start, end, **get)
                analyze(piece.path, out_dir=folder, start=piece.start, end=piece.end, title=title, known=[q for r in results if (q := remember(r["meta"]))][-3:], **how)
            except (FetchError, RuntimeError, ValueError) as e:
                print(f"  跳過這個回合：{e}")
                continue
            old = {**key, "cut": piece.start}
            with open(note, "w", encoding="utf-8") as f:
                json.dump(old, f, ensure_ascii=False)
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        results.append(res), at.append(start + res["meta"]["source"]["start_s"] - old["cut"]), order.append(i)
    if not any(r["rallies"] for r in results):
        sys.exit("每個回合都沒有分析成功。請確認畫面看得到整個球場。")
    res = merge(results, at, order, title, n)
    with open(os.path.join(a.out, "replay.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, separators=(",", ":"))
    write_events_csv(res, os.path.join(a.out, "shots.csv"))
    write_viewer(res, os.path.join(a.out, "viewer.html"))
    _print_summary(res)
    print(f"\n整場的報告：{os.path.join(a.out, 'viewer.html')}")


def _clock(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def cmd_rallies(a):
    import tempfile

    from .fetch import FetchError
    from .intake import survey

    with tempfile.TemporaryDirectory() as tmp:
        try:
            _, found = survey(a.video, a.out or tmp, cookies=a.cookies, always=True)
        except (FetchError, RuntimeError) as e:
            sys.exit(str(e))
    if a.json:
        return print(json.dumps({"length": found.length, "deaf": found.deaf, "rallies": found.rallies}, ensure_ascii=False))
    if found.deaf:
        sys.exit("這台電腦沒有 ffmpeg，所以聽不到聲音。請先安裝 ffmpeg。" if found.deaf == "ffmpeg" else "這支影片沒有聲音，沒辦法用擊球聲找回合。")
    print(f"影片 {_clock(found.length)}，找到 {len(found.rallies)} 個回合（拍數是聽聲音估的）：")
    for i, r in enumerate(found.rallies, 1):
        print(f"  {i:3d}   {_clock(r['first']):>6} – {_clock(r['last'])}   約 {r['hits']} 拍")
    if found.rallies:
        print(f"\n分析其中一個：python -m pickleball_analyzer analyze {a.video if ' ' not in a.video else repr(a.video)} --rally 1 -o out/（全部：--rally all）")


def _teller(folder: str) -> tuple[dict, object]:
    """給網頁服務看的進度：每行一個 JSON，預覽圖存成 preview0.jpg、preview1.jpg……。回傳 (給 analyze 的回報函式, 說一件事)。"""
    import cv2

    from .serve import MARK

    last, count = {}, [0]

    def note(d):
        print(MARK + json.dumps(d), flush=True)

    def progress(stage, f):
        if stage != last.get("stage") or f - last["f"] >= 0.01:
            last.update(stage=stage, f=f)
            note({"stage": stage, "f": round(float(f), 3)})

    def preview(image):
        k = min(1.0, 1280 / image.shape[1])
        path = os.path.join(folder, f"preview{count[0]}.jpg")
        cv2.imwrite(path, cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        count[0] += 1
        note({"preview": count[0]})

    os.makedirs(folder, exist_ok=True)
    return {"progress": progress, "preview": preview}, note


def cmd_serve(a):
    from .serve import serve

    serve(a.folder, a.port, a.lan, a.cookies, not a.no_browser)


def cmd_mark(a):
    from .desk import run

    run(a.folder, a.port, a.cookies, not a.no_browser)


def cmd_study(a):
    from .fetch import FetchError
    from .serve import MARK
    from .study import study

    tell = (lambda d: print(MARK + json.dumps(d), flush=True)) if a.progress else None
    try:
        found = study(a.video, a.out, tell, a.cookies, only=a.only)
    except FetchError as e:
        sys.exit(f"{e}\n（{e.detail[:300]}）" if e.detail and not a.progress else str(e))
    except (RuntimeError, ValueError) as e:  # 訊息本身就是給人看的
        sys.exit(str(e))
    if not a.progress:
        for i, r in enumerate(found["rallies"], 1):
            q = r["auto"]
            get = lambda f: "—" if f not in q else f"{q[f]['v']}（{q[f]['c']}）"
            print(f"第 {i} 分　{_clock(q['start']['v'])}–{_clock(q['end']['v'])}　發球 {get('serve')}　得分 {get('winner')}　總拍數 {get('total')}　第三拍 {get('third')}")


def cmd_synth(a):
    from .synthetic import generate

    gt = generate(a.video, a.gt, n_rallies=a.rallies, seed=a.seed)
    corners = ";".join(f"{x:.1f},{y:.1f}" for x, y in gt["corners"])
    print(f"已產生 {a.video}（{gt['frames']} 幀）。球場角點：--corners \"{corners}\"")


def cmd_viewer(a):
    from .viewer import write_viewer

    with open(a.replay, encoding="utf-8") as f:
        write_viewer(json.load(f), a.out)
    print(f"已輸出 {a.out}")


def _print_report(rep: dict):
    print("\n=== 與標準答案比對 ===")
    for k, v in rep.items():
        print(f"  {k}: {v}")


def cmd_evaluate(a):
    from .court import Court
    from .evaluate import evaluate, evaluate_many

    if a.matches:
        return _print_report(evaluate_many(a.matches, a.seed, a.long, a.two_cameras))
    from .pipeline import analyze
    from .synthetic import generate

    os.makedirs(a.out, exist_ok=True)
    video, gtp = os.path.join(a.out, "synthetic.mp4"), os.path.join(a.out, "synthetic_gt.json")
    rng = (14, 27) if a.long else (5, 9)
    gt = generate(video, gtp, n_rallies=a.rallies, seed=a.seed, shots_range=rng)
    res = analyze(video, court=Court(np.array(gt["corners"])), out_dir=a.out, title=a.title,
                  detector="motion", annotate=a.annotate, names=a.names.split(",") if a.names else None)
    _print_summary(res)
    rep = evaluate(res, gt)
    with open(os.path.join(a.out, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    _print_report(rep)


def main(argv=None):
    p = argparse.ArgumentParser(prog="pickleball_analyzer", description="匹克球比賽分析模型")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze", help="分析比賽影片")
    s.add_argument("video", help="影片檔或影片連結")
    s.add_argument("--start", help="只分析一段：起點（例 1:20）")
    s.add_argument("--end", help="終點（例 1:50）")
    s.add_argument("--rally", metavar="N", help="長影片：先聽擊球聲找出每個回合，只分析第 N 個；longest = 最長的那個；all = 全部，合併成一場")
    s.add_argument("--cookies", help="需要登入的網站：cookies.txt 路徑（給下載器使用）")
    s.add_argument("--corners", help="球場四角影像座標：遠左;遠右;近右;近左，例如 \"493,265;787,265;1018,681;262,681\"；預設自動找")
    s.add_argument("-o", "--out", default="out")
    s.add_argument("--detector", default="auto", choices=["auto", "yolo", "mediapipe", "motion"],
                   help="球員偵測器：auto 依序嘗試 yolo、mediapipe，都沒安裝時用 motion（不需模型）")
    s.add_argument("--names", help="球員名字（近左,近右,遠左,遠右），以逗號分隔")
    s.add_argument("--title")
    s.add_argument("--annotate", action="store_true", help="輸出標註影片 annotated.mp4")
    s.add_argument("--animation", action=argparse.BooleanOptionalAction, default=True, help="要不要做 3D 動畫；--no-animation 只要影片和數據，快很多")
    s.add_argument("--focal", type=float, help="焦距（像素）；預設由球場自動推算")
    s.add_argument("--rally-scoring", action="store_true", help="每球得分制（預設為發球方得分制）")
    s.add_argument("--fps", type=float, help="強制指定幀率（預設由時間戳推算）")
    s.add_argument("--track-cache", help="偵測/追蹤結果快取檔（.pkl）：存在就直接讀取，方便調整後續參數")
    s.add_argument("--known", action="append", default=[], metavar="REPLAY.JSON", help="同一支影片的其他片段分析好的結果：沿用那時量到的機位時間差（可以給好幾個）")
    s.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--ask", action="store_true", help=argparse.SUPPRESS)  # 太長又沒說要哪一段：只列出回合，不分析
    s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("rallies", help="長影片：聽擊球聲，列出每個回合在哪裡（需要 ffmpeg）")
    s.add_argument("video", help="影片檔或影片連結")
    s.add_argument("-o", "--out", help="連結：找回合用的小檔要留在哪個資料夾（預設用完就刪）")
    s.add_argument("--cookies", help="需要登入的網站：cookies.txt 路徑（給下載器使用）")
    s.add_argument("--json", action="store_true", help="輸出 JSON")
    s.set_defaults(fn=cmd_rallies)
    s = sub.add_parser("serve", help="打開網頁：貼連結或上傳影片就能分析")
    s.add_argument("--lan", action="store_true", help="讓同一個 Wi-Fi 的手機也能開（會顯示 QR code）")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--folder", default="replays", help="影片與結果存放的資料夾")
    s.add_argument("--cookies", help="需要登入的網站：cookies.txt 路徑（給下載器使用）")
    s.add_argument("--no-browser", action="store_true", help="不要自動打開瀏覽器")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("mark", help="標記工具：軟體先切出每一分、填好標記表，在網頁上確認和修正")
    s.add_argument("--port", type=int, default=8010)
    s.add_argument("--folder", default="matches", help="影片與標記存放的資料夾")
    s.add_argument("--cookies", help="需要登入的網站：cookies.txt 路徑（給下載器使用）")
    s.add_argument("--no-browser", action="store_true", help="不要自動打開瀏覽器")
    s.set_defaults(fn=cmd_mark)
    s = sub.add_parser("study", help="不開網頁，只做標記工具的分析：切出每一分、填標記表（結果在 found.json）")
    s.add_argument("video", help="影片檔或影片連結")
    s.add_argument("-o", "--out", default="out_study")
    s.add_argument("--only", type=int, nargs="+", metavar="N", help="只細看第幾分（試做用）")
    s.add_argument("--cookies", help="需要登入的網站：cookies.txt 路徑（給下載器使用）")
    s.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_study)
    s = sub.add_parser("synth", help="產生合成比賽影片與標準答案")
    s.add_argument("video")
    s.add_argument("--gt")
    s.add_argument("--rallies", type=int, default=4)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_synth)
    s = sub.add_parser("evaluate", help="合成影片端到端評估")
    s.add_argument("-o", "--out", default="out_eval")
    s.add_argument("--rallies", type=int, default=4)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--matches", type=int, help="不產生影片，直接用模擬的軌跡評估這麼多場（每場約 10 秒）")
    s.add_argument("--two-cameras", action="store_true", help="搭配 --matches：兩個機位輪流切換，延遲不同")
    s.add_argument("--annotate", action="store_true")
    s.add_argument("--long", action="store_true", help="長回合（14–26 拍）")
    s.add_argument("--title", default="Synthetic match")
    s.add_argument("--names", help="球員名字（近左,近右,遠左,遠右）")
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("viewer", help="由 replay.json 產生檢視器網頁")
    s.add_argument("replay")
    s.add_argument("-o", "--out", default="viewer.html")
    s.set_defaults(fn=cmd_viewer)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
