"""Task 2.6 — fine-tune EfficientNet-B0 on pizza/steak/sushi.

Loads pretrained EfficientNet-B0, freezes the convolutional features, replaces
the classifier head for 3 classes, and trains for `--epochs` epochs (default
10). Reports final test accuracy and approximate per-image inference latency.
"""
import argparse
import time
from pathlib import Path

import torch

import data_setup
import engine
import model_builder
import utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNet-B0.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--train_dir", type=str, default="data/pizza_steak_sushi/train")
    parser.add_argument("--test_dir", type=str, default="data/pizza_steak_sushi/test")
    parser.add_argument("--experiment_name", type=str, default="transfer_learning")
    parser.add_argument("--model_save_dir", type=str, default="models")
    parser.add_argument("--model_name", type=str, default="efficientnet_b0_finetuned.pth")
    parser.add_argument("--curves_path", type=str, default="loss_curves_efficientnet.png")
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def measure_latency(model: torch.nn.Module, sample_batch: torch.Tensor, device: torch.device,
                    repeats: int = 30) -> float:
    """Return mean per-image inference time in milliseconds."""
    model.eval()
    sample_batch = sample_batch.to(device)
    with torch.inference_mode():
        for _ in range(3):
            model(sample_batch)
        start = time.perf_counter()
        for _ in range(repeats):
            model(sample_batch)
        elapsed = time.perf_counter() - start
    per_image_ms = (elapsed / (repeats * sample_batch.size(0))) * 1000
    return per_image_ms


def main() -> None:
    args = parse_args()
    device = select_device()
    print(f"Using device: {device}")

    model, weights = model_builder.build_efficientnet_b0(num_classes=3, freeze_features=True)
    model = model.to(device)

    auto_transforms = weights.transforms()

    train_loader, test_loader, class_names = data_setup.create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        train_transform=auto_transforms,
        test_transform=auto_transforms,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Classes: {class_names}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / Total params: {total:,}")

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
    )
    writer = utils.create_writer(
        experiment_name=args.experiment_name,
        model_name="EfficientNet_B0",
        extra=f"frozen_lr{args.lr}",
    )

    results = engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=test_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
        writer=writer,
    )

    utils.plot_loss_curves(
        results,
        save_path=args.curves_path,
        title="EfficientNet-B0 (frozen features)",
    )
    utils.save_model(
        model=model,
        target_dir=args.model_save_dir,
        model_name=args.model_name,
    )

    sample_batch, _ = next(iter(test_loader))
    latency_ms = measure_latency(model, sample_batch, device)
    print(f"[RESULT] Final test accuracy: {results['test_acc'][-1]:.4f}")
    print(f"[RESULT] Approx inference latency: {latency_ms:.2f} ms/image (batch={sample_batch.size(0)})")


if __name__ == "__main__":
    main()
