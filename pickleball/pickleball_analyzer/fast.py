"""沒有顯卡的時候，用 ONNX Runtime 在處理器上跑神經網路：同樣的權重、同樣的答案，比 PyTorch 快，也不必安裝 PyTorch。

轉好的模型檔和原來的放在一起，檔名一樣、副檔名是 .onnx：

  python -m pickleball_analyzer.fast ball_eye.npz yolo26n-pose.pt        （做這一步的電腦要有 torch、ultralytics、onnx）

沒有轉好的檔、和旁邊的權重對不上、或沒有安裝 onnxruntime：load() 是 None，照舊用 PyTorch。
"""
from __future__ import annotations

import hashlib
import os
import sys

import cv2
import numpy as np

FROM = "weights"  # 記在模型檔裡：是從哪一份權重轉來的


def _mark(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def onnx_of(path: str) -> str:
    return os.path.splitext(path)[0] + ".onnx"


def ready(path: str) -> bool:
    """有轉好的模型檔，也安裝了 onnxruntime。"""
    from importlib.util import find_spec

    return os.path.isfile(onnx_of(path)) and find_spec("onnxruntime") is not None


def load(path: str | None):
    """權重檔 → 可以直接叫的函式（輸入陣列 → 輸出陣列）；不能用就是 None。

    一次只用一個核心，可以好幾個執行緒同時叫：這樣比每一張都用全部的核心算省（不用互相等，核心有快有慢也沒關係），
    而且每一台電腦算的順序都一樣。"""
    if not path or not ready(path):
        return None
    import onnxruntime as ort

    ort.disable_telemetry_events()
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = 1, 3
    try:
        s = ort.InferenceSession(onnx_of(path), o, providers=["CPUExecutionProvider"])
    except Exception:  # noqa: BLE001 — 檔案壞了、處理器太舊：用原來的方法
        return None
    if os.path.isfile(path) and s.get_modelmeta().custom_metadata_map.get(FROM) != _mark(path):
        return None
    name = s.get_inputs()[0].name
    return lambda x: s.run(None, {name: x})[0]


# ---------------------------------------------------------------- 姿勢模型的前後處理
SCORE, OVERLAP = 0.15, 0.5  # 分數最低多少、兩個框重疊多少算同一個人（用 PyTorch 時也一樣）


def fit(im: np.ndarray, step: int = 32) -> tuple[np.ndarray, tuple[float, float, int, int]]:
    """畫面 → (1, 3, H, W)：長邊放到 step 的倍數，短邊補灰色。→ 陣列、(x、y 的倍率, 左、上補了多少)"""
    h, w = im.shape[:2]
    r = int(np.ceil(max(h, w) / step)) * step / max(h, w)
    nw, nh = max(round(w * r), 1), max(round(h * r), 1)
    if (nw, nh) != (w, h):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dx, dy = -nw % step, -nh % step
    left, top = round(dx / 2 - 0.1), round(dy / 2 - 0.1)
    im = cv2.copyMakeBorder(im, top, dy - top, left, dx - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return cv2.dnn.blobFromImage(im, 1 / 255, swapRB=True), (nw / w, nh / h, left, top)


def people(y: np.ndarray, was: tuple, size: tuple[int, int]) -> np.ndarray:
    """姿勢模型的輸出 (56, n)：中心、寬高、分數、17 個關節 × 3 → 原來畫面上的人 (k, 56)：外框 4、分數、關節，分數高的在前。"""
    y = y[:, y[4] > SCORE].T
    y = y[np.argsort(-y[:, 4], kind="stable")]
    a, b = y[:, :2] - y[:, 2:4] / 2, y[:, :2] + y[:, 2:4] / 2
    area, left, keep = (b - a).prod(1), np.ones(len(y), bool), []
    for i in range(len(y)):  # 重疊太多的只留分數最高的
        if left[i]:
            keep.append(i)
            both = np.clip(np.minimum(b[i], b) - np.maximum(a[i], a), 0, None).prod(1)
            left &= both <= OVERLAP * (area[i] + area - both)
    kx, ky, x0, y0 = was
    back = lambda x, y: (np.clip((x - x0) / kx, 0, size[0]), np.clip((y - y0) / ky, 0, size[1]))  # noqa: E731
    out = np.empty((len(keep), 56), np.float32)
    out[:, 0], out[:, 1] = back(a[keep, 0], a[keep, 1])
    out[:, 2], out[:, 3] = back(b[keep, 0], b[keep, 1])
    out[:, 4], out[:, 7::3] = y[keep, 4], y[keep, 7::3]
    out[:, 5::3], out[:, 6::3] = back(y[keep, 5::3], y[keep, 6::3])
    return out


# ---------------------------------------------------------------- 轉檔
def convert(src: str) -> str:
    """ball_eye.npz 或 yolo26n-pose.pt → 旁邊同名的 .onnx。"""
    import tempfile

    import onnx
    import torch

    ball = src.endswith(".npz")
    if ball:
        from .eye import Eye

        net, x = Eye(src, "cpu", plain=True).net.to(memory_format=torch.contiguous_format), torch.zeros(1, 9, 64, 96)
    else:
        from .players import pose

        net, x = pose(src).model.fuse().eval(), torch.zeros(1, 3, 64, 96)
        net.model[-1].export, net.model[-1].dynamic = True, True
    with tempfile.TemporaryDirectory() as d, torch.inference_mode():
        tmp = os.path.join(d, "m.onnx")
        torch.onnx.export(net, (x,), tmp, input_names=["x"], output_names=["y"], opset_version=17, dynamo=False,
                          dynamic_axes={"x": {0: "n", 2: "h", 3: "w"}, "y": {0: "n", **({2: "h", 3: "w"} if ball else {2: "k"})}})
        m = onnx.load(tmp)
    onnx.helper.set_model_props(m, {FROM: _mark(src)})
    onnx.save(m, onnx_of(src))
    return onnx_of(src)


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(convert(file))
