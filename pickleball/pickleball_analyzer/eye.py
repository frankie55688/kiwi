"""找球的小神經網路：連續三張畫面（前後各隔約 1/30 秒）→ 這一張的每個地方像不像飛行中的球。

球很小、會糊、常和鞋子同色，單看一張畫面的顏色認不出來；前後三張一起看，會動的小東西才分得出來。
權重檔（ball_eye.npz）不附在程式碼裡：它是用轉播畫面訓練的，另外給。放在程式的資料夾、或 PICKLEBALL_MODELS 指定的資料夾都找得到。
用處理器算的時候走 fast.py（ONNX Runtime）；裝了 PyTorch、又有它能用的顯卡，就用顯卡。
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from . import fast
from .players import CACHE

NAME = "ball_eye.npz"
KEEP, LEAST = 4, 0.05  # 每一張最多留幾個候選、分數最低多少


def weights() -> str | None:
    for d in (os.path.dirname(os.path.abspath(__file__)), CACHE):
        if os.path.isfile(os.path.join(d, NAME)):
            return os.path.join(d, NAME)
    return None


def device() -> str:
    """用什麼算：cuda（NVIDIA 顯卡）、mps（Mac）或 cpu（處理器）。

    顯卡要真的算得動才用：太舊的顯卡，PyTorch 會說找得到，一算就出錯。沒有安裝 PyTorch 就是用處理器。"""
    try:
        import torch
    except ImportError:
        return "cpu"

    mps = getattr(torch.backends, "mps", None)
    for name, there in (("cuda", torch.cuda.is_available()), ("mps", mps is not None and mps.is_available())):
        if there:
            try:
                x = torch.ones(1, 1, 8, 8, device=name)
                if float(torch.nn.functional.conv2d(x, x[..., :3, :3]).sum()) == 324.0:
                    return name
            except Exception:  # noqa: BLE001 — 什麼原因都一樣：這張顯卡不能用
                pass
    return "cpu"


def named(dev: str, quick: bool = False) -> str:
    """寫在紀錄裡的名字。"""
    from importlib.metadata import version

    if quick:
        return f"處理器（ONNX Runtime {version('onnxruntime')}）"
    import torch

    where = {"cpu": "處理器", "cuda": "顯卡"}.get(dev, dev) + (f" {torch.cuda.get_device_name(0)}" if dev == "cuda" else "")
    return f"{where}（PyTorch {version('torch')}、ultralytics {version('ultralytics')}）"


def _net():
    """網路的結構（17 萬個參數）：每 2 像素一格的「這裡是球」，加上格子裡的細部位移。"""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def cbr(a, b, k=3, st=1, d=1):
        return nn.Sequential(nn.Conv2d(a, b, k, st, d * (k // 2), dilation=d, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self, a=16, b=32, c=64):
            super().__init__()
            self.stem, self.e1, self.d1, self.e2, self.d2 = cbr(9, a, 5, 2), cbr(a, a), cbr(a, b, 3, 2), nn.Sequential(cbr(b, b), cbr(b, b)), cbr(b, c, 3, 2)
            self.e3 = nn.Sequential(cbr(c, c), cbr(c, c, d=2), cbr(c, c))
            self.l2, self.u2, self.l1, self.u1, self.h = nn.Conv2d(c, b, 1, bias=False), cbr(b, b), nn.Conv2d(b, a, 1, bias=False), cbr(a, a), nn.Conv2d(a, 3, 1)

        def forward(self, x):
            up = lambda q, r: F.interpolate(q, size=r.shape[2:], mode="nearest")  # noqa: E731
            a = self.e1(self.stem(x))
            b = self.e2(self.d1(a))
            b = self.u2(b + up(self.l2(self.e3(self.d2(b))), b))
            return self.h(self.u1(a + up(self.l1(b), a)))

    assert torch
    return Net()


class Eye:
    """一次看一批連續的畫面。"""

    def __init__(self, path: str | None = None, dev: str | None = None, plain: bool = False):
        """plain：一定用 PyTorch。"""
        path, self.dev = path or weights(), dev or device()
        self.quick = fast.load(path) if self.dev == "cpu" and not plain else None
        if self.quick:
            return
        import torch

        self.torch = torch
        with np.load(path) as d:  # 只有數字的檔案，不會執行任何東西
            state = {k: torch.from_numpy(d[k]) for k in d.files if k != "about"}
        self.net = _net()
        self.net.load_state_dict(state)
        self.net.eval().to(self.dev, memory_format=torch.channels_last)
        self.half = self.dev == "cuda"
        if self.half:
            self.net.half()

    def __call__(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """frames：連續的 n + 2 張（BGR，一樣大）→ 中間 n 張的候選 [(x, y, 分數)…]，分數高的在前面。"""
        return self._quick(frames) if self.quick else self._torch(frames)

    def _quick(self, frames):
        h, w = frames[0].shape[:2]
        one = [cv2.dnn.blobFromImage(cv2.copyMakeBorder(f, 0, -h % 32, 0, -w % 32, cv2.BORDER_REPLICATE), 1 / 255)[0] - np.float32(0.45) for f in frames]
        out = []
        for k in range(1, len(frames) - 1):  # 處理器一次算一張和一次算好幾張一樣快
            y = self.quick(np.concatenate(one[k - 1:k + 2])[None])[0]
            p = 1 / (1 + np.exp(-y[0]))
            i, j = np.nonzero((p == cv2.dilate(p, np.ones((7, 7), np.uint8))) & (p > LEAST))
            s = np.argsort(-p[i, j], kind="stable")[:KEEP]
            i, j = i[s], j[s]
            out.append(np.column_stack([(j + y[1, i, j] + 0.5) * 2 - 0.5, (i + y[2, i, j] + 0.5) * 2 - 0.5, p[i, j]]).astype(np.float32))
        return out

    def _torch(self, frames):
        torch, F = self.torch, self.torch.nn.functional
        x = np.stack([np.concatenate(frames[k - 1:k + 2], 2) for k in range(1, len(frames) - 1)])
        with torch.inference_mode():
            x = torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2)
            x = (x.half() if self.half else x.float()) / 255 - 0.45
            h, w = x.shape[2:]
            y = self.net(F.pad(x, (0, -w % 32, 0, -h % 32), mode="replicate").contiguous(memory_format=torch.channels_last)).float()
            p = torch.sigmoid(y[:, :1])
            on = ((p == F.max_pool2d(p, 7, 1, 3)) & (p > LEAST))[:, 0]
            at = torch.nonzero(on)
            v = torch.cat([at.float(), p[:, 0][on][:, None], y[:, 1][on][:, None], y[:, 2][on][:, None]], 1).cpu().numpy()
        out = []
        for k in range(len(x)):
            q = v[v[:, 0] == k]
            q = q[np.argsort(-q[:, 3])[:KEEP]]
            out.append(np.column_stack([(q[:, 2] + q[:, 4] + 0.5) * 2 - 0.5, (q[:, 1] + q[:, 5] + 0.5) * 2 - 0.5, q[:, 3]]).astype(np.float32))
        return out
