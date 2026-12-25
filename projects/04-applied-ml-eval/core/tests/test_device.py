"""The device choice in `labcore.device`. No GPU is needed: the hardware check is replaced."""

import pytest

pytest.importorskip("torch")

from labcore import device as dv  # noqa: E402


@pytest.mark.parametrize("gpus, asked, expected", [
    ((), "auto", "cpu"), (("cuda",), "auto", "cuda"), (("mps",), "auto", "cpu"),
    (("mps",), "gpu", "mps"), (("cuda",), "cuda:1", "cuda:1"), (("cuda",), "cpu", "cpu")])
def test_choice(monkeypatch, gpus, asked, expected):
    monkeypatch.delenv("LABCORE_DEVICE", raising=False)
    monkeypatch.setattr(dv, "gpu_ok", lambda name: name.split(":")[0] in gpus)
    assert str(dv.pick_device(asked)) == expected


def test_missing_gpu_warns_and_the_environment_wins(monkeypatch):
    monkeypatch.delenv("LABCORE_DEVICE", raising=False)
    monkeypatch.setattr(dv, "gpu_ok", lambda name: False)
    with pytest.warns(UserWarning, match="using the cpu"):
        assert dv.pick_device("cuda").type == "cpu"
    monkeypatch.setattr(dv, "gpu_ok", lambda name: True)
    monkeypatch.setenv("LABCORE_DEVICE", "cpu")
    assert dv.pick_device("cuda").type == "cpu"
