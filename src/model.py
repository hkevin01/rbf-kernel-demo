"""
model.py
--------
RBF kernel-based models for classification and regression.

Both models follow the same pattern:
  1. Project input into the RBF feature space via RBFFeatureMapper.
  2. Apply a linear head (logistic regression or ridge regression) in that space.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rbf_kernel import RBFFeatureMapper


class RBFKernelClassifier(nn.Module):
    """
    RBF-kernel linear classifier (SVM-style via hinge loss, or cross-entropy).

    Architecture:
        x  -->  RBFFeatureMapper  -->  Linear(n_components, n_classes)

    Args:
        n_components: Number of RBF anchor points.
        gamma: RBF bandwidth.
        n_classes: Number of output classes.
        device: Target device.
    """

    def __init__(
        self,
        n_components: int = 200,
        gamma: float = 1.0,
        n_classes: int = 2,
        device: str | None = None,
    ):
        super().__init__()
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mapper = RBFFeatureMapper(n_components=n_components, gamma=gamma, device=self.device_str)
        self.head = nn.Linear(n_components, n_classes).to(self.device_str)

    def fit_mapper(self, X: torch.Tensor) -> None:
        """Fit the RBF feature mapper on training data."""
        self.mapper.fit(X)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: (n, d) input tensor.

        Returns:
            logits: (n, n_classes)
        """
        Z = self.mapper(X)           # (n, n_components)
        return self.head(Z)          # (n, n_classes)


class RBFKernelRegressor(nn.Module):
    """
    RBF-kernel ridge regressor.

    Architecture:
        x  -->  RBFFeatureMapper  -->  Linear(n_components, 1)

    Args:
        n_components: Number of RBF anchor points.
        gamma: RBF bandwidth.
        device: Target device.
    """

    def __init__(
        self,
        n_components: int = 200,
        gamma: float = 1.0,
        device: str | None = None,
    ):
        super().__init__()
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.mapper = RBFFeatureMapper(n_components=n_components, gamma=gamma, device=self.device_str)
        self.head = nn.Linear(n_components, 1).to(self.device_str)

    def fit_mapper(self, X: torch.Tensor) -> None:
        """Fit the RBF feature mapper on training data."""
        self.mapper.fit(X)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: (n, 1) or (n, d) input tensor.

        Returns:
            preds: (n,) predictions.
        """
        Z = self.mapper(X)           # (n, n_components)
        return self.head(Z).squeeze(-1)  # (n,)
