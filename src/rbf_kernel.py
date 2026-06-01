"""
rbf_kernel.py
-------------
Standalone RBF kernel function and a class-based RBF feature mapper (Nystroem-style).
Supports CPU and GPU via PyTorch.
"""

import torch
import torch.nn as nn


def rbf_kernel(X: torch.Tensor, Y: torch.Tensor, gamma: float) -> torch.Tensor:
    """
    Compute the RBF (Gaussian) kernel matrix between rows of X and Y.

    K(x, y) = exp(-gamma * ||x - y||^2)

    Args:
        X: Tensor of shape (n, d)
        Y: Tensor of shape (m, d)
        gamma: Bandwidth parameter (> 0)

    Returns:
        K: Tensor of shape (n, m)
    """
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x @ y.T
    X_norm = (X ** 2).sum(dim=1, keepdim=True)   # (n, 1)
    Y_norm = (Y ** 2).sum(dim=1, keepdim=True)   # (m, 1)
    dist_sq = X_norm + Y_norm.T - 2.0 * X @ Y.T  # (n, m)
    dist_sq = dist_sq.clamp(min=0.0)              # numerical safety
    return torch.exp(-gamma * dist_sq)


class RBFFeatureMapper(nn.Module):
    """
    Nystroem-style RBF feature mapper.

    Projects input X into an approximate RKHS feature space defined by a set
    of landmark (anchor) points selected from the training data.

    z(x) = [k(x, a_1), k(x, a_2), ..., k(x, a_D)]

    where k is the RBF kernel evaluated against D anchor points.

    Args:
        n_components: Number of landmark points (feature dimensionality).
        gamma: RBF bandwidth parameter.
        device: 'cpu' or 'cuda' (auto-detected if None).
    """

    def __init__(self, n_components: int = 100, gamma: float = 1.0, device: str | None = None):
        super().__init__()
        self.n_components = n_components
        self.gamma = gamma
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.anchors: torch.Tensor | None = None

    def fit(self, X: torch.Tensor) -> "RBFFeatureMapper":
        """
        Select anchor points uniformly at random from X.

        Args:
            X: Training data tensor of shape (n_samples, n_features).

        Returns:
            self
        """
        X = X.to(self.device)
        n = X.shape[0]
        idx = torch.randperm(n, device=self.device)[: self.n_components]
        self.anchors = X[idx].detach().clone()
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """
        Map X to the RBF feature space.

        Args:
            X: Tensor of shape (n_samples, n_features).

        Returns:
            Z: Tensor of shape (n_samples, n_components).
        """
        if self.anchors is None:
            raise RuntimeError("RBFFeatureMapper must be fitted before calling transform().")
        X = X.to(self.device)
        return rbf_kernel(X, self.anchors, self.gamma)

    def fit_transform(self, X: torch.Tensor) -> torch.Tensor:
        """Fit and transform in one call."""
        return self.fit(X).transform(X)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """nn.Module forward — alias for transform."""
        return self.transform(X)
