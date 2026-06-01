"""
data.py
-------
Dataset generation utilities for classification and regression tasks.
"""

from __future__ import annotations

import torch
import numpy as np
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def make_classification_dataset(
    dataset: str = "moons",
    n_samples: int = 600,
    noise: float = 0.2,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a 2-D classification dataset.

    Args:
        dataset: 'moons' or 'circles'.
        n_samples: Total number of samples.
        noise: Noise level.
        test_size: Fraction held out for testing.
        random_state: RNG seed.

    Returns:
        X_train, X_test, y_train, y_test — all as float32 / long tensors.
    """
    if dataset == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=random_state)
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}. Choose 'moons' or 'circles'.")

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return (
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(X_te, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long),
        torch.tensor(y_te, dtype=torch.long),
    )


def make_regression_dataset(
    n_samples: int = 500,
    noise: float = 0.3,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a 1-D sinusoidal regression dataset.

    Returns:
        X_train, X_test, y_train, y_test — all as float32 tensors.
    """
    rng = np.random.RandomState(random_state)
    X = rng.uniform(-3 * np.pi, 3 * np.pi, size=(n_samples, 1)).astype(np.float32)
    y = (np.sin(X).squeeze() + noise * rng.randn(n_samples)).astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return (
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(X_te, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
        torch.tensor(y_te, dtype=torch.float32),
    )
