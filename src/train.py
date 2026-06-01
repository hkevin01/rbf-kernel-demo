"""
train.py
--------
Training pipelines for classification and regression.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import RBFKernelClassifier, RBFKernelRegressor
from utils import set_seed, to_device


def train_classifier(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_components: int = 200,
    gamma: float = 1.0,
    epochs: int = 300,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> RBFKernelClassifier:
    """
    Train the RBF-kernel classifier with cross-entropy loss.

    Returns:
        Trained RBFKernelClassifier.
    """
    set_seed(seed)
    n_classes = int(y_train.max().item()) + 1

    model = RBFKernelClassifier(
        n_components=n_components,
        gamma=gamma,
        n_classes=n_classes,
    )
    device = model.device_str

    X_train = to_device(X_train, device)
    y_train = to_device(y_train, device)

    # Fit the feature mapper once (no gradient needed)
    model.fit_mapper(X_train)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if verbose and (epoch % 50 == 0 or epoch == 1):
            acc = (logits.argmax(dim=1) == y_train).float().mean().item()
            print(f"  [Epoch {epoch:4d}/{epochs}]  loss={loss.item():.4f}  train_acc={acc:.4f}")

    return model


def train_regressor(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    n_components: int = 200,
    gamma: float = 1.0,
    epochs: int = 500,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> RBFKernelRegressor:
    """
    Train the RBF-kernel regressor with MSE loss.

    Returns:
        Trained RBFKernelRegressor.
    """
    set_seed(seed)

    model = RBFKernelRegressor(n_components=n_components, gamma=gamma)
    device = model.device_str

    X_train = to_device(X_train, device)
    y_train = to_device(y_train, device)

    model.fit_mapper(X_train)

    criterion = nn.MSELoss()
    optimizer = Adam(model.head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        preds = model(X_train)
        loss = criterion(preds, y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if verbose and (epoch % 100 == 0 or epoch == 1):
            rmse = loss.item() ** 0.5
            print(f"  [Epoch {epoch:4d}/{epochs}]  MSE={loss.item():.4f}  RMSE={rmse:.4f}")

    return model
