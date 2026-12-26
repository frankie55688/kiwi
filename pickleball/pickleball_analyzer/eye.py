"""找球的小神經網路：連續三張畫面（前後各隔約 1/30 秒）→ 這一張的每個地方像不像飛行中的球。

球很小、會糊、常和鞋子同色，單看一張畫面的顏色認不出來；前後三張一起看，會動的小東西才分得出來。
權重檔（ball_eye.npz）不附在程式碼裡：它是用轉播畫面訓練的，另外給。放在程式的資料夾、或 PICKLEBALL_MODELS 指定的資料夾都找得到。
沒有權重檔、或沒有安裝 PyTorch：available() 是 False，study 就只切出每一分，不細看每一拍，並在畫面上說明缺什麼。
"""
from __future__ import annotations

import os

import numpy as np

from .players import CACHE

NAME = "ball_eye.npz"
KEEP, LEAST = 4, 0.05  # 每一張最多留幾個候選、分數最低多少


def weights() -> str | None:
    for d in (os.path.dirname(os.path.abspath(__file__)), CACHE):
        if os.path.isfile(os.path.join(d, NAME)):
            return os.path.join(d, NAME)
    return None


def available() -> bool:
    from importlib.util import find_spec

    return weights() is not None and find_spec("torch") is not None


def device() -> str:
    """用什麼算：cuda（NVIDIA 顯卡）、mps（Mac）或 cpu（處理器）。

    顯卡要真的算得動才用：太舊的顯卡，PyTorch 會說找得到，一算就出錯。"""
    import torch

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


def named(dev: str) -> str:
    """寫在紀錄裡的名字。"""
    import torch

    return f"顯卡 {torch.cuda.get_device_name(0)}" if dev == "cuda" else "處理器" if dev == "cpu" else dev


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

    def __init__(self, path: str | None = None, dev: str | None = None):
        import torch

        self.torch, self.dev = torch, dev or device()
        with np.load(path or weights()) as d:  # 只有數字的檔案，不會執行任何東西
            state = {k: torch.from_numpy(d[k]) for k in d.files if k != "about"}
            self.about = str(d["about"]) if "about" in d.files else ""
        self.net = _net()
        self.net.load_state_dict(state)
        self.net.eval().to(self.dev, memory_format=torch.channels_last)
        self.half = self.dev == "cuda"
        if self.half:
            self.net.half()

    def __call__(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """frames：連續的 n + 2 張（BGR，一樣大）→ 中間 n 張的候選 [(x, y, 分數)…]，分數高的在前面。"""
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
