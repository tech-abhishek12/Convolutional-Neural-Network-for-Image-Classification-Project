"""Train the CNN on CIFAR-10 and evaluate it on the held-out test set.

Usage:
    python main.py                  # train, then evaluate
    python main.py --evaluate-only  # evaluate the saved model
"""

import argparse
import json
from pathlib import Path

import torch

from cnn_classifier.data import build_dataloaders
from cnn_classifier.evaluation import (
    compute_metrics,
    plot_confusion_matrix,
    plot_history,
    predict,
)
from cnn_classifier.model import ImageCNN
from cnn_classifier.training import EarlyStopping, fit

MIN_EPOCHS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CIFAR-10 CNN classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=40, help="maximum epochs")
    parser.add_argument("--patience", type=int, default=6, help="early-stopping patience")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-samples", type=int, help="limit images per split for a quick check"
    )
    parser.add_argument(
        "--evaluate-only", action="store_true", help="skip training, load saved model"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "best_model.pt"

    loaders, class_names = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        seed=args.seed,
        max_samples=args.max_samples,
    )
    model = ImageCNN(num_classes=len(class_names)).to(device)
    num_parameters = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | parameters: {num_parameters:,}")
    print(" | ".join(f"{name}: {len(dl.dataset):,}" for name, dl in loaders.items()))

    if args.evaluate_only:
        model.load_state_dict(
            torch.load(model_path, map_location=device, weights_only=True)
        )
    else:
        early_stopping = EarlyStopping(args.patience, min_epochs=MIN_EPOCHS)
        history = fit(
            model,
            loaders["train"],
            loaders["val"],
            device,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            early_stopping=early_stopping,
        )
        torch.save(model.state_dict(), model_path)
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
        plot_history(
            history, early_stopping.best_epoch, args.output_dir / "training_curves.png"
        )

    y_true, y_pred = predict(model, loaders["test"], device)
    report_text, report, matrix = compute_metrics(y_true, y_pred, class_names)
    print(f"\nTest accuracy: {report['accuracy']:.4f}\n\n{report_text}")

    (args.output_dir / "classification_report.txt").write_text(report_text)
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"report": report, "confusion_matrix": matrix.tolist()}, indent=2)
    )
    plot_confusion_matrix(
        matrix, class_names, args.output_dir / "confusion_matrix.png"
    )
    print(f"Saved results to {args.output_dir}/")


if __name__ == "__main__":
    main()
