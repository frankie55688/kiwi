"""球場幾何與校正。

球場座標系（單位：英尺，地面 z=0）：
  x：0..20，影像左 → 右
  y：0..44，遠端底線 (far) → 近端底線 (near，靠近攝影機)
  網子在 y = 22，廚房區 (Non-Volley Zone, NVZ) 為網子兩側各 7 英尺。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

COURT_WIDTH = 20.0
COURT_LENGTH = 44.0
NET_Y = COURT_LENGTH / 2
NVZ_DEPTH = 7.0
NET_HEIGHT_CENTER = 34 / 12  # 34 英吋
NET_HEIGHT_POST = 36 / 12  # 36 英吋

FAR, NEAR = "far", "near"

# 四個角落的球場座標，順序：遠左、遠右、近右、近左
COURT_CORNERS = np.array(
    [[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, COURT_LENGTH], [0, COURT_LENGTH]],
    dtype=np.float64,
)


def side_of(y: float) -> str:
    return FAR if y < NET_Y else NEAR


def other_side(side: str) -> str:
    return NEAR if side == FAR else FAR


def in_kitchen(x: float, y: float, margin: float = 0.0) -> bool:
    """是否在廚房區內（含線）。margin > 0 代表放寬。"""
    return (-margin <= x <= COURT_WIDTH + margin) and abs(y - NET_Y) <= NVZ_DEPTH + margin


def in_bounds(x: float, y: float, margin: float = 0.1) -> bool:
    """壓線算界內；margin 用於容忍量測誤差。"""
    return -margin <= x <= COURT_WIDTH + margin and -margin <= y <= COURT_LENGTH + margin


def zone_of(x: float, y: float) -> str:
    if not in_bounds(x, y, margin=0.0):
        return "out"
    side = side_of(y)
    return f"{side}_kitchen" if in_kitchen(x, y) else f"{side}_backcourt"


def service_box(receiver_side: str, server_x: float) -> tuple[float, float, float, float]:
    """回傳 (x0, x1, y0, y1)：對角線發球區（不含廚房區）。"""
    # 斜對角：發球者在左半場，就要發到對方的「右半場」。由於兩方面向相反，
    # 在固定球場座標中，對角線發球區 x 範圍與發球者位於不同的半邊。
    half = COURT_WIDTH / 2
    x0, x1 = (half, COURT_WIDTH) if server_x < half else (0.0, half)
    if receiver_side == FAR:
        y0, y1 = 0.0, NET_Y - NVZ_DEPTH
    else:
        y0, y1 = NET_Y + NVZ_DEPTH, COURT_LENGTH
    return x0, x1, y0, y1


def court_lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """球場上所有畫線（球場座標）。"""
    w, L, n, k = COURT_WIDTH, COURT_LENGTH, NET_Y, NVZ_DEPTH
    return [
        ((0, 0), (w, 0)),
        ((0, L), (w, L)),
        ((0, 0), (0, L)),
        ((w, 0), (w, L)),
        ((0, n - k), (w, n - k)),
        ((0, n + k), (w, n + k)),
        ((w / 2, 0), (w / 2, n - k)),
        ((w / 2, n + k), (w / 2, L)),
    ]


@dataclass
class Court:
    """以影像中四個角點建立的地面單應矩陣。"""

    image_corners: np.ndarray  # (4,2)：遠左、遠右、近右、近左

    def __post_init__(self) -> None:
        self.image_corners = np.asarray(self.image_corners, dtype=np.float64).reshape(4, 2)
        self.H = cv2.getPerspectiveTransform(
            COURT_CORNERS.astype(np.float32), self.image_corners.astype(np.float32)
        ).astype(np.float64)  # 球場 → 影像
        self.Hinv = np.linalg.inv(self.H)  # 影像 → 球場

    # ---- 座標轉換 -------------------------------------------------------
    @staticmethod
    def _apply(Hm: np.ndarray, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        ph = np.hstack([p, np.ones((len(p), 1))]) @ Hm.T
        return ph[:, :2] / ph[:, 2:3]

    def to_court(self, pts) -> np.ndarray:
        return self._apply(self.Hinv, pts)

    def to_image(self, pts) -> np.ndarray:
        return self._apply(self.H, pts)

    # ---- 建構方式 -------------------------------------------------------
    @classmethod
    def from_string(cls, s: str) -> "Court":
        """'x1,y1;x2,y2;x3,y3;x4,y4'（遠左、遠右、近右、近左）。"""
        pts = [tuple(float(v) for v in p.split(",")) for p in s.strip().split(";")]
        if len(pts) != 4:
            raise ValueError("需要剛好 4 個角點：遠左;遠右;近右;近左")
        return cls(np.array(pts))

    @classmethod
    def auto_detect(cls, frame: np.ndarray, white_thresh: int = 190) -> "Court":
        """從白色球場線自動找出球場外框（適合乾淨的固定機位畫面）。

        作法：白色像素遮罩 → 最大輪廓的凸包 → 近似為四邊形。
        若失敗會丟出 RuntimeError，此時請改用 --corners 手動指定。
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, white_thresh), (180, 60, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RuntimeError("找不到白色球場線")
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps in np.linspace(0.01, 0.08, 15):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float64)
                break
        if quad is None:
            raise RuntimeError("無法把球場外框近似為四邊形")
        return cls(order_corners(quad))

    def polygon_image(self, margin_ft: float = 0.0) -> np.ndarray:
        m = margin_ft
        c = np.array(
            [[-m, -m], [COURT_WIDTH + m, -m], [COURT_WIDTH + m, COURT_LENGTH + m], [-m, COURT_LENGTH + m]]
        )
        return self.to_image(c)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """把 4 個點排成：遠左、遠右、近右、近左（影像 y 小的是遠端）。"""
    pts = np.asarray(pts, dtype=np.float64)
    by_y = pts[np.argsort(pts[:, 1])]
    far = by_y[:2][np.argsort(by_y[:2, 0])]
    near = by_y[2:][np.argsort(by_y[2:, 0])]
    return np.array([far[0], far[1], near[1], near[0]])
