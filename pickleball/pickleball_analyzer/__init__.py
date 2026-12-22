"""匹克球比賽分析模型 (Pickleball match analyzer).

從固定機位的比賽影片中：
  * 校正球場（單應矩陣 + 由單應矩陣推算出的 3D 相機）
  * 偵測與追蹤 4 名球員、追蹤球
  * 以 3D 拋物線物理模型擬合球的軌跡，辨識擊球 (hit) 與落地 (bounce)
  * 套用匹克球規則：發球區、雙彈跳規則、廚房區 (NVZ) 截擊犯規、界內/界外
  * 輸出回合 (rally) 勝負、比分、每位球員統計與熱區圖
"""

__version__ = "0.1.0"

from .court import Court, COURT_WIDTH, COURT_LENGTH, NET_Y, NVZ_DEPTH  # noqa: F401
from .camera import Camera  # noqa: F401
