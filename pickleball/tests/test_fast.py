"""在處理器上跑神經網路的快的做法：轉檔前後答案一樣；檔案不對就不用；姿勢模型的前後處理。"""
import os

import numpy as np
import pytest

from pickleball_analyzer import eye, fast


def person(x, y, w, h, s):
    """姿勢模型的一個輸出：外框、分數，17 個關節都在外框的中心。"""
    return np.r_[x, y, w, h, s, np.tile([x, y, 0.9], 17)]


def test_a_picture_is_fitted_and_people_are_put_back():
    im = np.zeros((100, 300, 3), np.uint8)
    im[40:60, 140:160] = (255, 0, 0)  # 藍色
    x, was = fast.fit(im)
    assert x.shape == (1, 3, 128, 320) and x.dtype == np.float32  # 長邊放到 32 的倍數，短邊補到 32 的倍數
    assert x[0, 2, 64, 160] == 1 and x[0, 0, 64, 160] == 0  # 模型要的是 RGB
    assert np.allclose(x[0, :, 0, 0], 114 / 255)  # 補的地方是灰色
    k, top = 320 / 300, was[3]
    at = lambda u, v: (u * k, v * k + top)
    rows = [person(*at(50, 50), 20 * k, 60 * k, 0.8), person(*at(52, 50), 20 * k, 60 * k, 0.9), person(*at(150, 50), 20 * k, 60 * k, 0.5),
            person(*at(250, 50), 20 * k, 60 * k, 0.1), person(*at(295, 90), 20 * k, 60 * k, 0.3)]
    got = fast.people(np.array(rows, np.float32).T, was, (300, 100))
    assert got.shape == (3, 56) and np.allclose(got[:, 4], [0.9, 0.5, 0.3])  # 同一個人只留一個，分數太低的不要
    assert np.allclose(got[0, :4], [42, 20, 62, 80], atol=0.6) and np.allclose(got[0, 5:8], [52, 50, 0.9], atol=0.6)
    assert np.allclose(got[2, :4], [285, 60, 300, 100], atol=0.6)  # 超出畫面的裁掉
    assert fast.people(np.zeros((56, 0), np.float32), was, (300, 100)).shape == (0, 56)


@pytest.fixture(scope="module")
def ball(tmp_path_factory):
    """亂數的權重：答案沒有意義，但是兩種算法要一樣。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch.manual_seed(3)
    path = str(tmp_path_factory.mktemp("net") / eye.NAME)
    w = {k: v.numpy() for k, v in eye._net().state_dict().items()}
    r = np.random.default_rng(3)
    w = {k: v + r.normal(0, 0.1, v.shape).astype(np.float32) if k.endswith(".1.bias") else v for k, v in w.items()}  # 內容一樣的，轉檔會合成一份
    np.savez(path, **w)
    fast.convert(path)
    return path


def test_both_ways_give_the_same_answer(ball):
    slow, quick = eye.Eye(ball, "cpu", plain=True), eye.Eye(ball, "cpu")
    assert slow.quick is None and quick.quick
    r = np.random.default_rng(5)
    frames = [r.integers(0, 255, (100, 150, 3), np.uint8) for _ in range(5)]
    a, b = slow(frames), quick(frames)
    assert len(a) == len(b) == 3 and sum(map(len, a)) > 3
    for p, q in zip(a, b):
        assert p.shape == q.shape and np.abs(p - q).max() < 1e-3


def test_a_converted_file_of_other_weights_is_not_used(ball, tmp_path):
    with np.load(ball) as d:
        state = {k: d[k] for k in d.files}
    other = str(tmp_path / eye.NAME)
    np.savez(other, **{k: v + 0 if k != list(state)[0] else v * 1.01 for k, v in state.items()})
    assert not fast.ready(other) and fast.load(other) is None  # 沒有轉
    with open(fast.onnx_of(ball), "rb") as f, open(fast.onnx_of(other), "wb") as g:
        g.write(f.read())
    assert fast.ready(other) and fast.load(other) is None  # 是別的權重轉的
    with open(fast.onnx_of(other), "wb") as g:
        g.write(b"broken")
    assert fast.load(other) is None and eye.Eye(other, "cpu").quick is None  # 壞了：用 PyTorch
    assert os.path.isfile(other)


def test_new_weights_go_into_the_model_file(ball, tmp_path):
    """不用 PyTorch 也能把練好的權重放進模型檔：答案要和 PyTorch 用新權重算的一樣。"""
    with np.load(ball) as d:
        r = np.random.default_rng(2)
        new = {k: (d[k] * r.uniform(0.7, 1.3, d[k].shape) + (0.1 if "running_var" in k else 0)).astype(np.float32) if d[k].dtype.kind == "f" else d[k] for k in d.files}
    path = str(tmp_path / eye.NAME)
    fast.refit(fast.onnx_of(ball), new, path)
    x = r.normal(0, 0.3, (1, 9, 64, 96)).astype(np.float32)
    want = eye.Eye(path, "cpu", plain=True)
    with want.torch.inference_mode():
        y = want.net(want.torch.from_numpy(x)).numpy()
    assert np.abs(fast.load(path)(x) - y).max() < 1e-4 < np.abs(fast.load(ball)(x) - y).max()
    del new["l2.weight"]
    with pytest.raises((KeyError, ValueError)):
        fast.refit(fast.onnx_of(ball), new, str(tmp_path / "bad.npz"))
