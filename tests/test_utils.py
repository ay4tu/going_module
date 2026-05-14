from pathlib import Path

import pytest
import torch
from torch import nn

import utils


class _TinyClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_save_then_load_round_trip(tmp_path: Path) -> None:
    src = _TinyClassifier()
    target = tmp_path / "weights"
    saved = utils.save_model(src, target_dir=target, model_name="m.pth")
    assert saved.is_file()

    dst = _TinyClassifier()
    # Verify weights differ before loading.
    assert not torch.equal(src.fc.weight, dst.fc.weight)

    utils.load_model(dst, saved, device="cpu")
    assert torch.equal(src.fc.weight, dst.fc.weight)
    assert torch.equal(src.fc.bias, dst.fc.bias)


def test_load_model_missing_path(tmp_path: Path) -> None:
    model = _TinyClassifier()
    with pytest.raises(FileNotFoundError):
        utils.load_model(model, tmp_path / "missing.pth")


def test_save_model_rejects_bad_extension(tmp_path: Path) -> None:
    model = _TinyClassifier()
    with pytest.raises(AssertionError):
        utils.save_model(model, target_dir=tmp_path, model_name="m.bin")


def test_plot_loss_curves_writes_png(tmp_path: Path) -> None:
    fake = {
        "train_loss": [1.0, 0.7, 0.5],
        "test_loss": [1.1, 0.8, 0.6],
        "train_acc": [0.4, 0.6, 0.8],
        "test_acc": [0.3, 0.55, 0.7],
    }
    target = tmp_path / "out" / "curves.png"
    written = utils.plot_loss_curves(fake, save_path=target, title="unit test")
    assert written.is_file()
    assert written.stat().st_size > 0
