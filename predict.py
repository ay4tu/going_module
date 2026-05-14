"""Inference entry point for Task 2.7.

Loads a trained checkpoint and predicts top-1 label + confidence for each
input image.

Example:
    python predict.py --image data/pizza_steak_sushi/test/pizza/2124728.jpg \
                      --image data/pizza_steak_sushi/test/steak/100135.jpg \
                      --image data/pizza_steak_sushi/test/sushi/107865.jpg
"""
import argparse
from pathlib import Path
from typing import List

import torch
from PIL import Image

import data_setup
import model_builder
import utils


DEFAULT_CLASSES = ["pizza", "steak", "sushi"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict class for input images.")
    parser.add_argument("--image", action="append", required=True,
                        help="Path to an input image. Repeat for multiple images.")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--model_kind", choices=["tinyvgg", "efficientnet"], default="tinyvgg")
    parser.add_argument("--hidden_units", type=int, default=10,
                        help="Hidden units for TinyVGG (must match the trained checkpoint).")
    parser.add_argument("--image_size", type=int, default=64,
                        help="Image size used at training time (TinyVGG only).")
    parser.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES,
                        help="Class label names in label-index order.")
    return parser.parse_args()


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model_and_transform(args: argparse.Namespace, num_classes: int):
    if args.model_kind == "tinyvgg":
        model = model_builder.TinyVGG(
            input_shape=3,
            hidden_units=args.hidden_units,
            output_shape=num_classes,
            image_size=args.image_size,
        )
        transform = data_setup.build_eval_transform(image_size=args.image_size)
    else:
        model, weights = model_builder.build_efficientnet_b0(num_classes=num_classes)
        transform = weights.transforms()
    return model, transform


def predict_one(
    model: torch.nn.Module,
    transform,
    image_path: Path,
    classes: List[str],
    device: torch.device,
) -> dict:
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        confidence, idx = torch.max(probs, dim=0)

    return {
        "image": str(image_path),
        "label": classes[int(idx.item())],
        "confidence": float(confidence.item()),
        "all_probs": {classes[i]: float(probs[i].item()) for i in range(len(classes))},
    }


def main() -> None:
    args = parse_args()
    device = select_device()
    print(f"Using device: {device}")

    model, transform = build_model_and_transform(args, num_classes=len(args.classes))
    utils.load_model(model, args.checkpoint, device=device)

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Classes: {args.classes}\n")

    for image_path in args.image:
        result = predict_one(model, transform, Path(image_path), args.classes, device)
        print(f"Image: {result['image']}")
        print(f"  Top-1: {result['label']} ({result['confidence']*100:.2f}%)")
        for cls, p in result["all_probs"].items():
            print(f"    {cls:<10s} {p*100:6.2f}%")
        print()


if __name__ == "__main__":
    main()
