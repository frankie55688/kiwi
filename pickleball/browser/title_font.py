"""標題字型：從 Dela Gothic One（SIL OFL 1.1）只留用得到的字 → title.woff2

    npm pack @fontsource/dela-gothic-one && tar xf fontsource-dela-gothic-one-*.tgz
    python title_font.py package/files/dela-gothic-one-japanese-400-normal.woff2

（需要 fonttools、brotli。日文字型沒有「錄檔擊你」這些字，標題要避開。）
"""
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

TEXT = """把比賽影片變成3D回放準備中讀找球場認追與員連成路看動作還原完成拍回合勝方遠近端打開停下來了這段沒有到選一分析好拿個共平手總最快慢長短速公里時過網高度低落點
逐記紀存海報新上次今天再試請稍等的我他先後左右第局贏輸得失誤漂亮精彩截發接殺吊小推直斜線角指出四教練怎麼教打法建議強弱項該做不對放心製作片全自由換視保留和數據畫在上實際丁克致戰術
 0123456789.D，。！：、×/%－—（）？km/hABCEFGHIJKLNOPQRSTUVWXYZabcdefgijlnopqrstuvwxyz"""

font = TTFont(sys.argv[1])
missing = "".join(c for c in dict.fromkeys(TEXT) if c != "\n" and ord(c) not in font.getBestCmap())
if missing:
    print("字型裡沒有：", missing)
opt = subset.Options()
opt.flavor, opt.layout_features, opt.name_IDs, opt.notdef_outline = "woff2", ["palt", "kern"], ["*"], True
s = subset.Subsetter(opt)
s.populate(text=TEXT)
s.subset(font)
font.flavor = "woff2"
out = Path(__file__).with_name("title.woff2")
font.save(out)
print(out, out.stat().st_size, "bytes")
