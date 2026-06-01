"""
evaluate.py
-----------
Metrics and visualization for classification and regression.
"""

from __future__ import annotations

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report

from model import RBFKernelClassifier, RBFKernelRegressor
from utils import to_device


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def evaluate_classifier(
    model: RBFKernelClassifier,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> float:
    """
    Compute and print accuracy + classification report.

    Returns:
        accuracy (float)
    """
    model.eval()
    device = model.device_str
    with torch.no_grad():
        logits = model(to_device(X_test, device))
        preds = logits.argmax(dim=1).cpu().numpy()

    y_np = y_test.cpu().numpy()
    acc = accuracy_score(y_np, preds)
    print(f"\nTest Accuracy : {acc:.4f}")
    print(classification_report(y_np, preds, digits=4))
    return acc


def plot_decision_boundary(
    model: RBFKernelClassifier,
    X: torch.Tensor,
    y: torch.Tensor,
    title: str = "RBF Kernel Classifier — Decision Boundary",
    save_path: str | None = None,
) -> None:
    """
    Plot the 2-D decision boundary of the classifier.
    Only works for 2-feature input.
    """
    model.eval()
    device = model.device_str

    X_np = X.cpu().numpy()
    y_np = y.cpu().numpy()

    x_min, x_max = X_np[:, 0].min() - 0.5, X_np[:, 0].max() + 0.5
    y_min, y_max = X_np[:, 1].min() - 0.5, X_np[:, 1].max() + 0.5
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)

    with torch.no_grad():
        logits = model(to_device(grid, device))
        Z = logits.argmax(dim=1).cpu().numpy().reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    scatter = ax.scatter(X_np[:, 0], X_np[:, 1], c=y_np, cmap=plt.cm.RdYlBu, edgecolors="k", s=30)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    plt.colorbar(scatter, ax=ax, label="Class")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Decision boundary saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def evaluate_regressor(
    model: RBFKernelRegressor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> float:
    """
    Compute and print RMSE.

    Returns:
        rmse (float)
    """
    model.eval()
    device = model.device_str
    with torch.no_grad():
        preds = model(to_device(X_test, device)).cpu()

    mse = torch.mean((preds - y_test) ** 2).item()
    rmse = mse ** 0.5
    print(f"\nTest RMSE : {rmse:.4f}")
    return rmse


def plot_regression_curve(
    model: RBFKernelRegressor,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    title: str = "RBF Kernel Regression",
    save_path: str | None = None,
) -> None:
    """
    Plot predicted vs. true regression curve (1-D input only).
    """
    model.eval()
    device = model.device_str

    X_all = torch.cat([X_train, X_test], dim=0)
    x_min, x_max = X_all[:, 0].min().item() - 0.1, X_all[:, 0].max().item() + 0.1
    x_line = torch.linspace(x_min, x_max, 400).unsqueeze(1)

    with torch.no_grad():
        y_line = model(to_device(x_line, device)).cpu().numpy()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(X_train.numpy(), y_train.numpy(), s=15, alpha=0.5, label="Train", color="steelblue")
    ax.scatter(X_test.numpy(), y_test.numpy(), s=15, alpha=0.5, label="Test", color="tomato")
    ax.plot(x_line.numpy(), y_line, color="black", linewidth=2, label="RBF prediction")
    ax.set_title(title)
    ax.set_xlabel("x (standardised)")
    ax.set_ylabel("y")
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Regression curve saved → {save_path}")
    else:
        plt.show()
    plt.close(fig)
