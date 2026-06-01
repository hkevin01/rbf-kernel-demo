"""
main.py
-------
Entry point. Run with:
    python main.py --task classification
    python main.py --task regression
    python main.py --task both          (default)
"""

from __future__ import annotations

import argparse
import os
import sys

# Ensure src/ is on the path when run as a script
sys.path.insert(0, os.path.dirname(__file__))

from data import make_classification_dataset, make_regression_dataset
from train import train_classifier, train_regressor
from evaluate import (
    evaluate_classifier,
    plot_decision_boundary,
    evaluate_regressor,
    plot_regression_curve,
)
from utils import print_header, get_device


def run_classification(output_dir: str) -> None:
    print_header("RBF Kernel Classifier  (two-moons dataset)")

    X_train, X_test, y_train, y_test = make_classification_dataset(
        dataset="moons", n_samples=800, noise=0.25
    )

    model = train_classifier(
        X_train, y_train,
        n_components=300,
        gamma=0.5,
        epochs=400,
        lr=5e-3,
    )

    evaluate_classifier(model, X_test, y_test)

    plot_decision_boundary(
        model, X_test, y_test,
        title="RBF Kernel Classifier — Two Moons",
        save_path=os.path.join(output_dir, "classification_boundary.png"),
    )


def run_regression(output_dir: str) -> None:
    print_header("RBF Kernel Regressor  (noisy sinusoid)")

    X_train, X_test, y_train, y_test = make_regression_dataset(
        n_samples=600, noise=0.3
    )

    model = train_regressor(
        X_train, y_train,
        n_components=300,
        gamma=1.0,
        epochs=600,
        lr=5e-3,
    )

    evaluate_regressor(model, X_test, y_test)

    plot_regression_curve(
        model, X_train, y_train, X_test, y_test,
        title="RBF Kernel Regression — Noisy Sinusoid",
        save_path=os.path.join(output_dir, "regression_curve.png"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RBF Kernel Demo")
    parser.add_argument(
        "--task",
        choices=["classification", "regression", "both"],
        default="both",
        help="Which task to run (default: both)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "outputs"),
        help="Directory for saved plots",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = get_device()
    print(f"Device: {device}")

    if args.task in ("classification", "both"):
        run_classification(args.output_dir)

    if args.task in ("regression", "both"):
        run_regression(args.output_dir)


if __name__ == "__main__":
    main()
