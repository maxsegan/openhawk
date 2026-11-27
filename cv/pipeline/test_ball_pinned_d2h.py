import numpy as np
import pytest

from cv.pipeline import ball_trt

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pinned_copy_is_the_same_bytes(monkeypatch):
    x = torch.rand((3, 3, 288, 512), device="cuda").sigmoid()
    monkeypatch.delenv(ball_trt.PINNED_D2H, raising=False)
    plain = ball_trt.to_host(x)
    monkeypatch.setenv(ball_trt.PINNED_D2H, "1")
    pinned = ball_trt.to_host(x)
    assert pinned.dtype == plain.dtype and pinned.shape == plain.shape
    assert np.array_equal(pinned, plain)


def test_cpu_tensor_passes_through(monkeypatch):
    monkeypatch.setenv(ball_trt.PINNED_D2H, "1")
    x = torch.arange(6.0).view(2, 3)
    assert np.array_equal(ball_trt.to_host(x), x.numpy())
