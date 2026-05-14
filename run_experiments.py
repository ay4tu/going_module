"""Task 2.5 — hyperparameter sweep for TinyVGG.

Trains 3 configurations on the same train/test split, logs each as a separate
TensorBoard run, and writes a comparison plot + a JSON summary.
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import torch

import data_setup
import engine
import model_builder
import utils


CONFIGS: List[Dict[str, Any]] = [
    {"hidden_units": 10, "lr": 0.001},
    {"hidden_units": 10, "lr": 0.0005},
    {"hidden_units": 32, "lr": 0.001},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TinyVGG hyperparameter sweep.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--train_dir", type=str, default="data/pizza_steak_sushi/train")
    parser.add_argument("--test_dir", type=str, default="data/pizza_steak_sushi/test")
    parser.add_argument("--experiment_name", type=str, default="hp_sweep")
    parser.add_argument("--comparison_path", type=str, default="experiment_comparison.png")
    parser.add_argument("--summary_path", type=str, default="experiments_summary.json")
    parser.add_argument("--model_save_dir", type=str, default="models")
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def plot_comparison(all_results: Dict[str, Dict[str, List[float]]], save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for run_name, results in all_results.items():
        epochs = range(1, len(results["test_loss"]) + 1)
        axes[0].plot(epochs, results["test_loss"], label=run_name)
        axes[1].plot(epochs, results["test_acc"], label=run_name)

    axes[0].set_title("Test Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].set_title("Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Comparison plot saved to: {save_path}")


def main() -> None:
    args = parse_args()
    device = select_device()
    print(f"Using device: {device}")

    train_tf = data_setup.build_train_transform(image_size=args.image_size)
    test_tf = data_setup.build_eval_transform(image_size=args.image_size)
    train_loader, test_loader, class_names = data_setup.create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        train_transform=train_tf,
        test_transform=test_tf,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    all_results: Dict[str, Dict[str, List[float]]] = {}
    summary: List[Dict[str, Any]] = []

    for cfg in CONFIGS:
        run_name = f"hu{cfg['hidden_units']}_lr{cfg['lr']}"
        print(f"\n=== Running config: {run_name} ===")

        model = model_builder.TinyVGG(
            input_shape=3,
            hidden_units=cfg["hidden_units"],
            output_shape=len(class_names),
            image_size=args.image_size,
        ).to(device)

        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        writer = utils.create_writer(
            experiment_name=args.experiment_name,
            model_name="TinyVGG",
            extra=run_name,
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
        all_results[run_name] = results

        utils.save_model(
            model=model,
            target_dir=args.model_save_dir,
            model_name=f"tinyvgg_{run_name}.pth",
        )

        summary.append({
            "run_name": run_name,
            "hidden_units": cfg["hidden_units"],
            "lr": cfg["lr"],
            "epochs": args.epochs,
            "final_train_acc": results["train_acc"][-1],
            "final_test_acc": results["test_acc"][-1],
            "best_test_acc": max(results["test_acc"]),
            "final_train_loss": results["train_loss"][-1],
            "final_test_loss": results["test_loss"][-1],
        })

    plot_comparison(all_results, Path(args.comparison_path))

    with open(args.summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[INFO] Summary written to: {args.summary_path}")

    print("\n=== Final results ===")
    for entry in summary:
        print(f"  {entry['run_name']:<20s} test_acc={entry['final_test_acc']:.4f} "
              f"best={entry['best_test_acc']:.4f}")


if __name__ == "__main__":
    main()
