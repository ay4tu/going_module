"""Task 2 baseline training entry point.

Trains TinyVGG on the pizza/steak/sushi dataset for `--epochs` epochs (default
30), logs train/test loss + accuracy to TensorBoard, plots loss curves, and
saves the trained model checkpoint.
"""
import argparse

import torch

import data_setup
import engine
import model_builder
import utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TinyVGG on pizza/steak/sushi.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden_units", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--augment", choices=["trivial", "light", "none"], default="trivial")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--train_dir", type=str, default="data/pizza_steak_sushi/train")
    parser.add_argument("--test_dir", type=str, default="data/pizza_steak_sushi/test")
    parser.add_argument("--experiment_name", type=str, default="baseline")
    parser.add_argument("--run_name", type=str, default=None,
                        help="Optional extra tag appended to the TensorBoard run dir")
    parser.add_argument("--model_save_dir", type=str, default="models")
    parser.add_argument("--model_name", type=str, default="tinyvgg_baseline.pth")
    parser.add_argument("--curves_path", type=str, default="loss_curves.png")
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    device = select_device()
    print(f"Using device: {device}")
    print(f"Hyperparameters: epochs={args.epochs} batch={args.batch_size} "
          f"hidden={args.hidden_units} lr={args.lr} image_size={args.image_size}")

    train_tf = data_setup.build_train_transform(image_size=args.image_size, augment=args.augment)
    test_tf = data_setup.build_eval_transform(image_size=args.image_size)

    train_loader, test_loader, class_names = data_setup.create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        train_transform=train_tf,
        test_transform=test_tf,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Classes: {class_names}")

    model = model_builder.TinyVGG(
        input_shape=3,
        hidden_units=args.hidden_units,
        output_shape=len(class_names),
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_extra = args.run_name or f"hu{args.hidden_units}_lr{args.lr}"
    writer = utils.create_writer(
        experiment_name=args.experiment_name,
        model_name="TinyVGG",
        extra=run_extra,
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
        title=f"TinyVGG ({run_extra})",
    )
    utils.save_model(
        model=model,
        target_dir=args.model_save_dir,
        model_name=args.model_name,
    )

    final_test_acc = results["test_acc"][-1]
    print(f"[RESULT] Final test accuracy: {final_test_acc:.4f}")


if __name__ == "__main__":
    main()
