# 匹克球比賽分析 · pickle.replay

丟一段匹克球影片進去，得到**每一拍的數據**和**可以自由旋轉的 3D 回放**。

- 誰打的、哪種球（發球、接發、第三拍、網前小球、突襲、反擊、重置、高吊……）
- 球速、過網高度、擊球高度、離廚房線多遠、反應時間
- 落點、界內外、犯規、回合勝負、比分、每位球員的統計
- 原片疊圖：球路、每一拍的球速、球員腳下的光圈直接貼在原影片上；精彩球定格時，3D 世界從擊球點打開，繞著看完再收回來
- 真人動作的 3D 重現（從影片追蹤骨架），電影感的自動導播：慢動作、定格量測、環繞鏡頭
- AI 教練用中文講評，提到的每一拍都可以點，3D 回放會倒回去慢動作定格給你看
- 一鍵做成 1080 × 1920 的直式短影片：原片疊圖或 3D 回放、慢動作大數字、影片原本的聲音，直接能發限時動態、Reels、Shorts

不需要在球場裝任何設備，一台相機就夠；轉播會切換的多個機位也支援。

## 四種用法

### 1. 只用手機（不必開電腦，影片不上傳）

`browser/` 是一個靜態網頁：選一支影片，整套分析就在瀏覽器裡跑完，影片不會離開這台裝置。過程中會即時畫出它看到的東西（球場線、球、骨架、俯視圖），完成後直接在原影片上疊出球路和數據，也可以換成 3D 回放自由環繞。球場線認不出來時，會請你把四個點拖到球場的角上，放開後自動貼齊白線。可以存成直式短影片、海報或單一網頁檔，紀錄留在瀏覽器裡。

```bash
cd browser && npm install && ./build_cv.sh && node build.mjs    # → dist/（約 66 MB），放到任何靜態網頁空間
```

**AI 教練**：這個網頁放在 Claude 裡（做成 artifact，並開啟 `sample` 功能）時，結果頁會多一個「AI 教練」：把這一段的數字（球速、過網、落點、站位，沒有影片也沒有檔名）交給 Claude 講評，可以指定講給哪位球員聽，也可以追問。要使用者自己按下去、並同意之後才會送出。放在別的地方時，這一塊不會出現。

用的是同一份 Python 程式（Pyodide）、編譯成 WebAssembly 的 OpenCV、LiteRT 神經網路和瀏覽器內建的影片解碼器。需要 iOS 16.4 以上的 Safari，或新版的 Chrome、Edge。瀏覽器不能讀別的網站的影片，所以這個版本不能貼連結；YouTube、Instagram 的影片請先螢幕錄影。

### 2. 網頁（在自己的電腦上跑，可以貼連結）

```bash
pip install -r requirements.txt ultralytics "yt-dlp[default]"
python -m pickleball_analyzer serve          # 自動打開瀏覽器
python -m pickleball_analyzer serve --lan    # 同一個 Wi-Fi 的手機也能開：掃終端機裡的 QR code
```

貼上影片連結，或選一支影片，選好要分析的段落就會開始。過程中會看到球場、球和球員被認出來的畫面，完成後直接打開 3D 回放。影片和結果都只留在你的電腦裡。

> 連結的下載由 yt-dlp 處理，請只分析你有權使用的影片。YouTube、Instagram 常會擋下雲端主機，所以貼連結請在自己家裡的電腦上用；下載不了時，改用「上傳影片」。

### 3. 命令列

```bash
python -m pickleball_analyzer analyze match.mp4 -o out/                                   # 影片檔
python -m pickleball_analyzer analyze https://youtu.be/… --start 1:20 --end 1:50 -o out/  # 連結的其中一段
```

產生 `out/viewer.html`（3D 回放，單一檔案、離線可開；在「說明」裡選同一支影片就有原片疊圖）、`replay.json`（全部資料）、`shots.csv`（每拍一列）；加上 `--annotate` 會多一支畫上骨架與球路的影片。

### 4. 當成 Python 套件

```python
from pickleball_analyzer.pipeline import analyze

result = analyze("match.mp4")
for rally in result["rallies"]:
    print(rally["winner"], rally["reason"], [(s["player"], s["type"], s["speed_mph"]) for s in rally["shots"]])
```

## 存成短影片

3D 回放的工具列和手機版的結果頁都有「存成影片」。影片在自己的裝置上一格一格重畫再編碼（不是側錄螢幕，所以手機再慢也不會掉格），過程不需要網路。字卡避開了限時動態和 Reels 自己的按鈕與說明文字。

- **原片疊圖**：直式構圖會自己推拉，四位球員和球都留在畫面裡。手持晃動的影片會先穩定住，標記才貼得牢。
- **3D 回放**：先放一小段原影片，畫面化成 3D，倒帶之後由自動導播接手。
- **聲音**：mp4、mov 裡的 AAC 音軌會保留下來，慢動作時跟著變慢變低，錄音裡聽得到的擊球聲會稍微提亮。沒有可用的聲音時，改用合成的擊球聲。

需要瀏覽器能編 H.264（iOS 16.4 以上的 Safari、新版 Chrome 或 Edge）。瀏覽器不能編音訊時會做成沒有聲音的影片。

## 什麼樣的影片效果好

- 看得到整個球場，相機固定（手持的輕微晃動可以，會自動對齊）
- 1080p、30 fps 以上；越高幀率，快球越準
- 手機螢幕錄影也可以：重複的幀、黑邊、播放器的按鈕都會處理掉

## 怎麼做到的

```
影片 → 找出現場機位、去掉重播 → 自動校正球場與相機 → 找球、找人 → 3D 骨架
     → 規則約束的 3D 解碼 → 球種與規則判定 → 3D 回放
```

1. **機位與球場**（`view.py`、`finder.py`、`calibrate.py`）：整段影片取樣、分群，找出每個機位；從白線的消失點列出所有可能的球場，挑出真的那一個，再求出相機的位置、焦距與鏡頭變形。站在底線後面、場邊、角落都可以，通常不需要手動點四個角；真的要點時，手指歪一點也會自動貼齊附近的白線。
2. **球**（`ball.py`）：不靠預先訓練的球偵測器，而是從這支影片裡學球的顏色和大小，再用整段影片的資訊一次決定軌跡，所以靜止的球、鞋子、商標不會被誤認。
3. **球員**（`players.py`、`pose.py`）：YOLO 找人、BlazePose 求骨架，再利用相機幾何放回球場上，統一不同機位的球員編號。
4. **3D 解碼**（`decoder.py`）：這是核心。一顆球在兩個事件之間必須符合重力、空氣阻力與旋轉；事件只能是擊球、落地、觸網，而且要遵守匹克球的規則（輪流擊球、最多落地一次、擊球者就在旁邊……）。用動態規劃在所有可能的解釋中找出機率最高的一種，再做非線性最佳化。單一相機的深度就是這樣解出來的。每個數字都有不確定度，太不確定的不顯示。
5. **多機位對時**（`sync.py`）：轉播的每台攝影機延遲不同，由跨越切換點的飛行自動算出來；切換時球剛好被擋住，就改用每台攝影機的擊球和錄音差多少來算。
6. **規則**（`analytics.py`）：發球區、雙彈跳、廚房區截擊、出界、掛網、計分。
7. **用聲音核對**（`sound.py`）：每一拍都只從畫面算出來，最後再拿錄音裡的「啪」聲檢查。兩種證據互相獨立，時刻對得起來，就表示這一拍真的發生過。

## 準確度

**有標準答案的模擬比賽**（球路含空氣阻力、旋轉、擦網、死球；追蹤加上雜訊、漏失、遮擋。種子都是開發時沒用過的）：

| | 單機位，24 場 | 長回合，12 場 | 雙機位切換，16 場 | 完整影片¹，6 場 |
| --- | --- | --- | --- | --- |
| 擊球 找到的／應有的 | 477 / 478 | 706 / 710 | 310 / 312 | 114 / 114 |
| 多報的擊球 | 4 | 2 | 0 | 0 |
| 擊球者正確 | 99.2% | 99.7% | 99.7% | 99.1% |
| 球速誤差（中位數／九成以內） | 0.4 / 1.3 mph | 0.3 / 1.2 mph | 0.4 / 1.1 mph | 0.4 / 1.1 mph |
| 過網高度誤差 | 0.6 / 2.1 in | 0.6 / 2.6 in | 0.3 / 1.2 in | 0.5 / 2.2 in |
| 落點誤差 | 0.04 / 0.09 ft | 0.04 / 0.10 ft | 0.05 / 0.15 ft | 0.03 / 0.09 ft |
| 回合勝方正確 | 69 / 72 | 34 / 36 | 45 / 48 | 18 / 18 |

¹ 從畫出來的影片檔開始，走完整條流程（自動找球場、找球、找人）。其他三欄直接從 2D 軌跡開始，只評估 3D 解碼與規則。

重現：`python -m pickleball_analyzer evaluate --matches 24 --seed 3000`（長回合：`--matches 12 --seed 5000 --long`；雙機位：`--matches 16 --seed 4000 --two-cameras`）。

**真實的職業賽轉播**（兩個機位、有切換；逐拍用眼睛核對）：

| | 90 秒，5 個回合 | 23 秒，1 個回合（手機螢幕錄影） |
| --- | --- | --- |
| 報出的擊球都是真的 | 57 / 57 | 22 / 22 |
| 擊球者正確 | 56 / 57 | 22 / 22 |
| 判出勝負的回合 | 4，都和下一球的發球權相符；1 個不判 | 1 |

**用擊球聲獨立核對**（程式找擊球時完全沒用到聲音，所以這是另一份證據）：

| | 90 秒，57 拍 | 23 秒，22 拍 |
| --- | --- | --- |
| 錄音裡聽得到、時刻相差 25 毫秒以內 | 51 / 57 | 22 / 22 |
| 如果隨便挑時刻，會碰巧對上 | 10% | 2% |
| 時刻差的標準差 | 10 毫秒 | 9 毫秒 |
| 兩台攝影機的時間差：用球路算／只用聲音算 | 156 / 162 毫秒 | 142 / 143 毫秒 |

聽不到的 6 拍用眼睛看都是真的，可能是聲音被解說或觀眾蓋過。每一支影片都會自動做這項核對，結果寫在 `replay.json` 的 `meta.sound` 和 `shots.csv` 的 `sound_ms`；沒有聲音或太吵的時候會直接說聽不出來。電腦版讀錄音需要 `ffmpeg`，沒有裝就略過。

真實影片沒有 3D 標準答案，所以球速、過網高度、落點**無法直接驗證**，只能確認重建的球路投影回畫面後和看到的球相差 1–2 個像素。樣本也只有一場比賽，換場地、換角度的表現可能不同。

**自動找球場**（400 張電腦畫出來的照片，每張的鏡位、焦距、鏡頭變形、顏色都不同，很多還有隔壁的球場、網球線、圍網、影子和人影；找對 = 整個球場的誤差都在畫面寬度的 0.6% 以內）：

| 全部 | 站在底線後面 | 場邊、角落 | 旁邊有別的球場 | 和網球線畫在一起 | 廣角變形 | 線很淡 |
| --- | --- | --- | --- | --- | --- | --- |
| **98.8%** | 98.6% | 49 / 49 | 98.9% | 95.1% | 95.0% | 98.2% |

重現：`python tests/scenes.py 5000 400`。沒找對的 5 張裡，3 張把旁邊的網球線當成底線（差 1 呎），2 張選到隔壁的球場。真實的場地只試過一座球館的兩個機位，都找對了。

真的找不到時可以手動指定四個角：手機版直接在畫面上拖，命令列用 `--corners`。拖得不準也沒關係：在另外 200 張同樣方法產生的照片上，四個角各歪掉畫面寬度的 0.6%（1280 寬的畫面約 8 個像素），有 98.5% 會自己貼到對的線上；歪 1.2% 時是 96%（100 張）。附近沒有對得上的白線時，就完全照你放的位置分析。

**瀏覽器版和電腦版的差別**（同一支真實影片，畫面縮到 1280 寬）：

| | 90 秒，57 拍 | 27 秒螢幕錄影，22 拍 |
| --- | --- | --- |
| 找到相同的擊球 | 57 / 57 | 22 / 22 |
| 回合勝方、原因 | 相同 | 相同 |
| 球種不同 | 2 拍 | 0 |
| 球速差（中位數／最大） | 0.1 / 2.6 mph | 0.1 / 2.0 mph |
| 過網高度差 | 0.2 / 3.3 in | 0.1 / 1.7 in |

同隊兩人的編號有時會和電腦版相反（某些回合的 1、2 或 3、4 對調）。在 Chromium 和 WebKitGTK（和 Safari 同一套引擎）上都跑過整個流程；**還沒有在真正的 iPhone 上量過時間與記憶體**。

## 已知限制

- 球速、過網高度是由影像推算的，不是雷達或球場感測器；單一長鏡頭的深度最不確定，差距小於誤差時不應該當成判決依據。
- 廚房區截擊（腳有沒有踩線）最容易判錯；勝負的錯誤也多半來自這裡。
- 球被身體、記分板或播放器按鈕擋住超過大約一秒，那一段會標成「部分回合」。
- 只測試過雙打；單打的程式路徑存在，但沒有真實影片驗證過。
- 分析時間大約是影片長度的 3–4 倍（4 核心、沒有 GPU）。

## 開發

```bash
pip install -e ".[all,dev]"
python -m pytest                                         # 約一分鐘
cd viewer && npm install && npm run build                # 重新打包 3D 檢視器
cd browser && npm install && ./build_cv.sh && npm run build   # 瀏覽器版（第一次要編譯 OpenCV，約 6 分鐘）
```

```
pickleball_analyzer/
  view.py finder.py calibrate.py              機位、自動找球場、相機校正
  camera.py court.py                          相機、球場座標
  ball.py players.py pose.py vision.py        球、球員、骨架
  decoder.py events.py sync.py physics.py     3D 解碼、多機位對時
  sound.py                                    用擊球聲核對
  analytics.py                                球種、規則、統計
  pipeline.py                                 整條流程
  serve.py fetch.py web/app.html              網頁服務、下載
  viewer.py web/viewer.html visualize.py      3D 回放、標註影片
  synthetic.py evaluate.py                    模擬比賽與評估
tests/                                        測試；scenes.py 產生隨機的球場畫面
viewer/                                       3D 檢視器的原始碼（three.js）；ar.js、warp.js 是原片疊圖與防手震，reel.js、mp4.js、track.js、studio.js 是短影片輸出
browser/                                      瀏覽器版
  index.html app.js style.css                   頁面
  live.js corners.js store.js title_font.py     即時畫面、手動指角、紀錄、標題字型
  coach.js                                      AI 教練：把數字排成文字、把講評裡的「第 12 拍」變成按鈕
  crew.js engine.js net.js film.js              Worker：Python、神經網路、影片解碼
  browser.py fast.py cv2.py                     和 pipeline.py 相同的步驟，改成非同步
  cvlite.cpp cvbind.mjs build_cv.sh build.mjs   OpenCV 的一小部分、打包
```

## 授權與第三方元件

| 元件 | 授權 | 用途 |
| --- | --- | --- |
| [three.js](https://threejs.org) | MIT | 3D 檢視器（已打包在 `web/viewer.html`） |
| [Barlow Condensed](https://github.com/jpt/barlow) | OFL 1.1 | 數字字型（已打包） |
| [Dela Gothic One](https://github.com/syakuzen/DelaGothic) | OFL 1.1 | 瀏覽器版的標題字型（只留用得到的字） |
| [Pyodide](https://pyodide.org)、[NumPy](https://numpy.org) | MPL-2.0、BSD-3 | 瀏覽器版：在 WebAssembly 裡執行 Python |
| [OpenCV](https://opencv.org) | Apache-2.0 | 影像處理 |
| [LiteRT.js](https://ai.google.dev/edge/litert)、[EfficientDet-Lite2](https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector) | Apache-2.0 | 瀏覽器版：神經網路、找人 |
| [Mediabunny](https://mediabunny.dev) | MPL-2.0 | 瀏覽器版：讀影片檔 |
| [BlazePose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Apache-2.0 | 骨架模型，第一次使用時下載 |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | 選用，球員偵測。要用在閉源或商業服務，請先看它的授權條款；也可以改用 `--detector mediapipe`（EfficientDet-Lite2，Apache-2.0；在兩段真實轉播上，拍數、時間、勝負都和 YOLO 相同，但隊友偶爾會互換）或 `--detector motion`（不需模型） |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | Unlicense | 選用，從連結下載 |

點子來自網路上「把職業賽一分重建成 3D」的影片；程式、模型、視覺設計都是重新做的，沒有使用任何職業賽事或球員的名稱、標誌與影像。
