"""Train, evaluate, and save the Phishing Email Detection model.

Usage:
    python train.py
    python train.py --algorithm random_forest
    python train.py --data data/emails.csv --model models/phishing_model.joblib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from detector import train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "emails.csv"
DEFAULT_MODEL = BASE_DIR / "models" / "phishing_model.joblib"
DEFAULT_CM_PNG = BASE_DIR / "reports" / "confusion_matrix.png"


def _print_ascii_cm(cm: list[list[int]]) -> None:
    tn, fp = cm[0]
    fn, tp = cm[1]
    print("\nConfusion Matrix (Test Set):")
    print("                     Predicted Safe   Predicted Phishing")
    print(f"  Actual Safe       :      {tn:<6}            {fp:<6}")
    print(f"  Actual Phishing   :      {fn:<6}            {tp:<6}")


def _save_confusion_matrix_plot(cm: list[list[int]], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Safe", "Phishing"])
    ax.set_yticks([0, 1], labels=["Safe", "Phishing"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if arr[i, j] > thresh else "#0f172a",
            )

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the phishing email detection model.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to CSV email dataset.")
    parser.add_argument(
        "--algorithm",
        choices=("logistic_regression", "random_forest"),
        default="logistic_regression",
        help="Classifier algorithm (default: logistic_regression).",
    )
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Output path for trained joblib model.")
    parser.add_argument("--plot", default=str(DEFAULT_CM_PNG), help="Output path for confusion matrix PNG.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving the confusion matrix PNG.")
    args = parser.parse_args()

    result = train_and_evaluate(
        csv_path=args.data,
        algorithm=args.algorithm,
        save_model_path=args.model,
    )

    print("=" * 62)
    print("  PHISHING EMAIL DETECTION MODEL — EVALUATION REPORT")
    print("=" * 62)
    print(f"  Algorithm          : {result['algorithm']}")
    print(f"  Dataset Size       : {result['dataset_size']} emails (train: {result['train_size']}, test: {result['test_size']})")
    print(f"  Test Set Accuracy  : {result['test_accuracy'] * 100:.2f}%")
    print(f"  5-Fold CV Accuracy : {result['cv_mean_accuracy'] * 100:.2f}% (+/- {result['cv_std_accuracy'] * 100:.2f}%)")
    print("=" * 62)

    _print_ascii_cm(result["confusion_matrix"])
    print("\nClassification Report:\n" + result["classification_report"])
    print(f"[+] Trained model saved to: {args.model}")

    if not args.no_plot:
        title = f"Confusion Matrix ({result['algorithm'].replace('_', ' ').title()})"
        _save_confusion_matrix_plot(result["confusion_matrix"], Path(args.plot), title)
        print(f"[+] Confusion matrix plot saved to: {args.plot}")


if __name__ == "__main__":
    main()
