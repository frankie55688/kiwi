"""命令列：
  python -m pickleball_analyzer analyze VIDEO -o out/                     # 影片檔，球場自動校正
  python -m pickleball_analyzer analyze https://youtu.be/… --start 1:20 --end 1:50 -o out/
  python -m pickleball_analyzer synth out.mp4 --gt out.json
  python -m pickleball_analyzer evaluate            # 合成影片 → 分析 → 與標準答案比對
  python -m pickleball_analyzer viewer replay.json -o viewer.html
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def _print_summary(res: dict):
    s = res["summary"]
    names = {p["id"]: p["name"] for p in res["players"]}
    dash = lambda v, fmt="{:.1f}": "—" if v is None else fmt.format(v)
    print(f"\n回合 {s['rallies']}，總拍數 {s['shots']}，平均每回合 {s['avg_shots_per_rally']} 拍，"
          f"平均球速 {s['avg_speed_mph']} mph，平均過網高度 {s['avg_net_clearance_in']} in")
    for i, r in enumerate(res["rallies"], 1):
        print(f"  回合 {i}: {len(r['shots'])} 拍，勝方 {r['winner']}（{r['reason']}），比分 "
              f"{r['score_after']['near']}-{r['score_after']['far']}")
        for sh in r["shots"]:
            nc = "" if sh["net_clearance_in"] is None else f"  過網 {sh['net_clearance_in']:+.1f}in"
            print(f"     [{sh['t']:6.2f}] {names.get(sh['player'], '?')}.{sh['type']}  {dash(sh['speed_mph'])} mph{nc}")


def cmd_analyze(a):
    from .court import Court
    from .fetch import FetchError, fetch, is_link, parse_time
    from .pipeline import analyze

    court = Court.from_string(a.corners) if a.corners else None
    names = a.names.split(",") if a.names else None
    start, end, video, title = parse_time(a.start), parse_time(a.end), a.video, a.title
    if is_link(video):
        print("下載影片中…")
        try:
            clip = fetch(video, os.path.join(a.out, "video"), start, end, cookies=a.cookies)
        except FetchError as e:
            sys.exit(f"{e}\n（{e.detail[:300]}）" if e.detail else str(e))
        video, title, start, end = clip.path, title or clip.title, clip.start, clip.end
    res = analyze(video, court=court, out_dir=a.out, detector=a.detector, names=names, start=start or 0.0, end=end,
                  title=title or "Pickleball replay", annotate=a.annotate, focal=a.focal, fps=a.fps,
                  track_cache=a.track_cache, rally_scoring=a.rally_scoring)
    _print_summary(res)


def cmd_synth(a):
    from .synthetic import generate

    gt = generate(a.video, a.gt, n_rallies=a.rallies, seed=a.seed)
    corners = ";".join(f"{x:.1f},{y:.1f}" for x, y in gt["corners"])
    print(f"已產生 {a.video}（{gt['frames']} 幀）。球場角點：--corners \"{corners}\"")


def cmd_viewer(a):
    from .viewer import write_viewer

    with open(a.replay) as f:
        write_viewer(json.load(f), a.out)
    print(f"已輸出 {a.out}")


def cmd_evaluate(a):
    from .court import Court
    from .evaluate import evaluate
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
    with open(os.path.join(a.out, "evaluation.json"), "w") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print("\n=== 與標準答案比對 ===")
    for k, v in rep.items():
        print(f"  {k}: {v}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="pickleball_analyzer", description="匹克球比賽分析模型")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("analyze", help="分析比賽影片")
    s.add_argument("video", help="影片檔或影片連結")
    s.add_argument("--start", help="只分析一段：起點（例 1:20）")
    s.add_argument("--end", help="終點（例 1:50）")
    s.add_argument("--cookies", help="需要登入的網站：cookies.txt 路徑（給下載器使用）")
    s.add_argument("--corners", help="球場四角影像座標：遠左;遠右;近右;近左，例如 \"493,265;787,265;1018,681;262,681\"；預設自動找")
    s.add_argument("-o", "--out", default="out")
    s.add_argument("--detector", default="auto", choices=["auto", "yolo", "mediapipe", "motion"],
                   help="球員偵測器：auto 依序嘗試 yolo、mediapipe，都沒安裝時用 motion（不需模型）")
    s.add_argument("--names", help="球員名字（近左,近右,遠左,遠右），以逗號分隔")
    s.add_argument("--title")
    s.add_argument("--annotate", action="store_true", help="輸出標註影片 annotated.mp4")
    s.add_argument("--focal", type=float, help="焦距（像素）；預設由球場自動推算")
    s.add_argument("--rally-scoring", action="store_true", help="每球得分制（預設為發球方得分制）")
    s.add_argument("--fps", type=float, help="強制指定幀率（預設由時間戳推算）")
    s.add_argument("--track-cache", help="偵測/追蹤結果快取檔（.pkl）：存在就直接讀取，方便調整後續參數")
    s.set_defaults(fn=cmd_analyze)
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
    s.add_argument("--annotate", action="store_true")
    s.add_argument("--long", action="store_true", help="長回合（14–26 拍）")
    s.add_argument("--title", default="Synthetic match")
    s.add_argument("--names", help="球員名字（近左,近右,遠左,遠右）")
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("viewer", help="由 replay.json 產生 3D 回放網頁")
    s.add_argument("replay")
    s.add_argument("-o", "--out", default="viewer.html")
    s.set_defaults(fn=cmd_viewer)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
