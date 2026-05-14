from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import torch
from torch.utils.tensorboard.writer import SummaryWriter


def save_model(
    model: torch.nn.Module,
    target_dir: Union[str, Path],
    model_name: str,
) -> Path:
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt"), \
        "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)
    return model_save_path


def load_model(
    model: torch.nn.Module,
    checkpoint_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> torch.nn.Module:
    """Load a state_dict into `model` in place and return it."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    map_location = device if device is not None else "cpu"
    state_dict = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(state_dict)
    if device is not None:
        model.to(device)
    model.eval()
    return model


def plot_loss_curves(
    results: Dict[str, List[float]],
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
) -> Path:
    epochs = range(1, len(results["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, results["train_loss"], label="train_loss")
    axes[0].plot(epochs, results["test_loss"], label="test_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, results["train_acc"], label="train_acc")
    axes[1].plot(epochs, results["test_acc"], label="test_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    if title:
        fig.suptitle(title)

    save_path = Path(save_path) if save_path else Path("loss_curves.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Loss curves saved to: {save_path}")
    return save_path


def create_writer(
    experiment_name: str,
    model_name: str,
    extra: Optional[str] = None,
    root: Union[str, Path] = "experiments",
) -> SummaryWriter:
    """Create a SummaryWriter logging to experiments/<date>/<exp>/<model>/<extra>."""
    timestamp = datetime.now().strftime("%Y-%m-%d")
    parts = [str(root), timestamp, experiment_name, model_name]
    if extra:
        parts.append(extra)
    log_dir = Path(*parts)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] TensorBoard log dir: {log_dir}")
    return SummaryWriter(log_dir=str(log_dir))
