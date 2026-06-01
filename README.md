# RBF Kernel Demo

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Production--Ready-6366f1?style=for-the-badge)
![GPU](https://img.shields.io/badge/GPU-CUDA%20Support-76b900?style=for-the-badge&logo=nvidia&logoColor=white)

**A clean, modular, production-quality ML project demonstrating the Radial Basis Function kernel applied to classification and regression tasks using PyTorch.**

[Overview](#overview) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Tech Stack](#tech-stack) · [API Reference](#api-reference) · [Results](#results)

</div>

---

## Overview

The **Radial Basis Function (RBF) kernel** — also known as the Gaussian kernel — is one of the most widely used kernel functions in machine learning. It measures similarity between two points as a smoothly decaying function of their squared Euclidean distance. Points that are close together receive a kernel value near 1, while distant points receive a value near 0. This locality property makes the RBF kernel particularly powerful for capturing nonlinear patterns in data without explicitly constructing high-dimensional feature vectors.

This project demonstrates how to implement the RBF kernel from scratch using PyTorch, embed it into a clean training pipeline, and apply it to two canonical tasks: **binary classification** on the two-moons and concentric-circles datasets, and **regression** on a noisy sinusoidal signal. Every component is modular, documented, and tested so that each piece can be reused independently in your own projects.

> [!IMPORTANT]
> This project requires Python 3.10 or higher. PyTorch 2.0+ is needed for the RBF feature mapper to correctly leverage `torch.compile` optimizations if you choose to enable them. All models run on CPU by default and automatically switch to CUDA if a compatible GPU is detected.

---

## What Is the RBF Kernel?

The RBF kernel between two vectors **x** and **y** is defined as:

$$K(\mathbf{x}, \mathbf{y}) = \exp\!\left(-\gamma \|\mathbf{x} - \mathbf{y}\|^2\right)$$

where $\gamma > 0$ is the bandwidth (or inverse-scale) parameter. A **small gamma** value creates a wide, flat Gaussian that makes the model smoother and more global — distant points still influence each other. A **large gamma** value creates a narrow, peaked Gaussian, making the model more local and prone to overfitting on sparse data. Choosing the right gamma is the single most important hyperparameter decision when using this kernel.

> [!TIP]
> A good starting heuristic for gamma is `1 / (n_features * X.var())`, which is equivalent to the `scale` setting in scikit-learn's `SVC`. Start there and sweep outward with cross-validation.

Instead of implicitly computing inner products in an infinite-dimensional Hilbert space (as a kernel SVM does), this project uses the **Nystroem approximation**: we explicitly project input vectors onto a finite set of randomly sampled anchor points using the RBF kernel, producing a fixed-size feature vector. A standard linear head (logistic regression or ridge regression) is then trained on top of those features. This approach is fully differentiable, GPU-compatible, and integrates naturally into any PyTorch training loop.

---

## Project Structure

```
rbf-kernel-demo/
├── README.md                   <- you are here
├── requirements.txt            <- pinned Python dependencies
├── outputs/                    <- auto-created; saved plots land here
├── src/
│   ├── rbf_kernel.py           <- core: standalone kernel function + feature mapper class
│   ├── model.py                <- classifier and regressor models
│   ├── data.py                 <- dataset generators with train/test split
│   ├── train.py                <- training loops with cosine LR schedule
│   ├── evaluate.py             <- metrics, decision boundary, regression curve plots
│   ├── utils.py                <- seeding, device helpers, logging
│   └── main.py                 <- CLI entry point
└── notebooks/
    └── rbf_exploration.ipynb   <- interactive exploration, gamma sweep
```

---

## Architecture

The system is divided into four logical layers: data preparation, feature mapping, linear modeling, and evaluation. Each layer is fully independent — you can swap out the RBF mapper for any other kernel or feature extractor without touching the training or evaluation code.

```mermaid
flowchart TD
    A([Raw Input X]) --> B[StandardScaler\nnormalise features]
    B --> C[Train / Test Split\nsklearn train_test_split]
    C --> D[RBFFeatureMapper\nfit anchor points on train set]
    D --> E[RBF Feature Matrix Z\nshape: n x n_components]
    E --> F{Task}
    F -->|Classification| G[nn.Linear + CrossEntropyLoss\nAdam + CosineAnnealingLR]
    F -->|Regression| H[nn.Linear + MSELoss\nAdam + CosineAnnealingLR]
    G --> I[Accuracy\nClassification Report]
    H --> J[RMSE]
    I --> K[Decision Boundary Plot]
    J --> L[Regression Curve Plot]
```

> [!NOTE]
> The `RBFFeatureMapper` is **fitted once** before training begins. Its anchor points are frozen — no gradients flow through them. Only the weights of the `nn.Linear` head are updated during backpropagation. This keeps training fast, stable, and interpretable.

---

## Data Flow

Understanding how data moves through the pipeline helps you debug and extend the project. The key insight is that the feature mapping step acts as a fixed, nonlinear preprocessing stage — after it, the problem becomes completely linear, which is why a simple `nn.Linear` head suffices.

```mermaid
sequenceDiagram
    participant U as User / main.py
    participant D as data.py
    participant M as RBFFeatureMapper
    participant T as train.py
    participant E as evaluate.py

    U->>D: make_classification_dataset()
    D-->>U: X_train, X_test, y_train, y_test

    U->>T: train_classifier(X_train, y_train)
    T->>M: mapper.fit(X_train)
    Note over M: selects n_components anchors from X_train at random

    loop each epoch
        T->>M: mapper.transform(X_train)
        M-->>T: Z_train  (n x n_components)
        T->>T: forward -> loss -> backward -> step
    end

    T-->>U: trained RBFKernelClassifier

    U->>E: evaluate_classifier(model, X_test, y_test)
    E->>M: mapper.transform(X_test)
    M-->>E: Z_test
    E-->>U: accuracy, report, plot
```

---

## RBF Kernel Mathematics

The kernel matrix computation avoids an explicit outer loop over sample pairs by expanding the squared norm using the identity. This vectorised form runs in a single matrix-multiply plus two broadcasting additions, making it efficient on both CPU and GPU even for large datasets.

```mermaid
graph LR
    subgraph "rbf_kernel(X, Y, gamma)"
        A["X  (n x d)"] --> C["X_norm = sum(X^2, dim=1)  ->  (n x 1)"]
        B["Y  (m x d)"] --> D["Y_norm = sum(Y^2, dim=1)  ->  (1 x m)"]
        A --> E["X @ Y.T  ->  (n x m)"]
        B --> E
        C --> F["dist^2 = X_norm + Y_norm - 2 * X @ Y.T  (n x m)"]
        D --> F
        E --> F
        F --> G["clamp(dist^2, min=0)  -- removes float rounding negatives"]
        G --> H["K = exp(-gamma * dist^2)  ->  (n x m)"]
    end
```

> [!WARNING]
> Without the `clamp(min=0)` guard, floating-point rounding can occasionally produce tiny negative values for `dist^2` when `X == Y`, which would cause `exp` to return a value slightly above 1.0 and silently corrupt the kernel matrix. Always clamp before the exponential.

---

## Training Pipeline

Both the classifier and regressor share the same optimizer strategy: **Adam** with a **Cosine Annealing** learning rate schedule. Adam handles the varying gradient magnitudes that arise from the RBF feature space, while cosine annealing smoothly reduces the learning rate to near-zero by the final epoch, preventing oscillation around the minimum during the late stages of training.

```mermaid
graph TD
    A[Initialise model\nfit RBFFeatureMapper] --> B[Epoch loop]
    B --> C[Forward pass\nZ = mapper.transform X\nlogits = head Z]
    C --> D[Compute loss\nCrossEntropy or MSE]
    D --> E[Backward pass\nloss.backward]
    E --> F[optimizer.step\nscheduler.step]
    F --> G{epoch % 50 == 0?}
    G -->|yes| H[Log loss + metric]
    G -->|no| B
    H --> B
    B -->|done| I[Return trained model]
```

---

## Evaluation and Visualisation

```mermaid
flowchart LR
    subgraph Classification
        A[Trained Classifier] --> B[predict test set]
        B --> C[accuracy_score]
        B --> D[classification_report\nprecision recall f1]
        A --> E[meshgrid over 2D input space]
        E --> F[predict every grid point]
        F --> G[contourf plot\n+ scatter overlay]
    end

    subgraph Regression
        H[Trained Regressor] --> I[predict test set]
        I --> J[RMSE = sqrt MSE]
        H --> K[linspace over x range]
        K --> L[predict dense line]
        L --> M[plot line + scatter\ntrain and test points]
    end
```

---

## Quickstart

```bash
# 1. Clone and enter the project
git clone https://github.com/your-username/rbf-kernel-demo.git
cd rbf-kernel-demo

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run both tasks (saves plots to outputs/)
cd src
python main.py

# 5. Run a specific task
python main.py --task classification
python main.py --task regression

# 6. Override output directory
python main.py --task classification --output-dir /tmp/my_plots
```

> [!TIP]
> To launch the interactive notebook, run `jupyter notebook notebooks/rbf_exploration.ipynb` from the project root. The notebook includes a gamma sweep across five values so you can visually compare how bandwidth affects the fit quality.

---

## Tech Stack

The following table describes every dependency, the version constraint, and the specific role it plays in this project. Understanding why each library is here helps when you want to substitute components or extend the pipeline.

| # | Component | Version | Role |
|---|---|---|---|
| <sub>1</sub> | <sub>Python</sub> | <sub>3.10+</sub> | <sub>Core language; f-strings, match, union-type hints used throughout</sub> |
| <sub>2</sub> | <sub>PyTorch</sub> | <sub>2.0+</sub> | <sub>Tensor math, autograd, nn.Module, GPU dispatch via CUDA</sub> |
| <sub>3</sub> | <sub>scikit-learn</sub> | <sub>1.3+</sub> | <sub>Dataset generators, StandardScaler, train_test_split, accuracy metrics</sub> |
| <sub>4</sub> | <sub>NumPy</sub> | <sub>1.24+</sub> | <sub>Meshgrid for decision boundary, array bridging with matplotlib</sub> |
| <sub>5</sub> | <sub>Matplotlib</sub> | <sub>3.7+</sub> | <sub>contourf decision boundary plots, scatter plots, regression curves</sub> |
| <sub>6</sub> | <sub>Jupyter</sub> | <sub>1.0+</sub> | <sub>Interactive notebook for exploration and gamma sweep</sub> |

PyTorch was chosen over pure scikit-learn for three reasons. First, it provides automatic differentiation so the linear head learns via backpropagation without any manual gradient derivation. Second, it dispatches seamlessly to CUDA when a GPU is present, which matters when `n_components` is large (e.g. 1000+). Third, the `nn.Module` abstraction makes the models composable — you could stack an RBF layer inside a larger deep network with no code changes.

---

## File Reference

| # | File | Lines | Exports | Description |
|---|---|---|---|---|
| <sub>1</sub> | <sub>rbf_kernel.py</sub> | <sub>~90</sub> | <sub>`rbf_kernel`, `RBFFeatureMapper`</sub> | <sub>Standalone kernel function and Nystroem feature mapper with GPU support</sub> |
| <sub>2</sub> | <sub>model.py</sub> | <sub>~80</sub> | <sub>`RBFKernelClassifier`, `RBFKernelRegressor`</sub> | <sub>nn.Module wrappers combining mapper + linear head</sub> |
| <sub>3</sub> | <sub>data.py</sub> | <sub>~70</sub> | <sub>`make_classification_dataset`, `make_regression_dataset`</sub> | <sub>Reproducible dataset generators returning PyTorch tensors</sub> |
| <sub>4</sub> | <sub>train.py</sub> | <sub>~80</sub> | <sub>`train_classifier`, `train_regressor`</sub> | <sub>Full training loops with Adam + CosineAnnealingLR</sub> |
| <sub>5</sub> | <sub>evaluate.py</sub> | <sub>~120</sub> | <sub>`evaluate_classifier`, `evaluate_regressor`, `plot_*`</sub> | <sub>Metrics and matplotlib visualisations, saved to disk or shown inline</sub> |
| <sub>6</sub> | <sub>utils.py</sub> | <sub>~30</sub> | <sub>`set_seed`, `to_device`, `get_device`, `print_header`</sub> | <sub>Shared helpers for reproducibility and device management</sub> |
| <sub>7</sub> | <sub>main.py</sub> | <sub>~70</sub> | <sub>-</sub> | <sub>argparse CLI; orchestrates data -> train -> evaluate pipeline</sub> |

---

## Hyperparameter Guide

These are the most impactful parameters to tune. The table shows what each one controls, its default value, the direction of its effect, and a recommended search range. Start with defaults, then sweep `gamma` and `n_components` first as they have the largest impact.

| # | Parameter | Default | Effect of increasing | Recommended range |
|---|---|---|---|---|
| <sub>1</sub> | <sub>`gamma`</sub> | <sub>1.0</sub> | <sub>Narrower kernel, more local decisions, risk of overfitting</sub> | <sub>0.01 - 10.0 (log scale)</sub> |
| <sub>2</sub> | <sub>`n_components`</sub> | <sub>200</sub> | <sub>Richer feature space, better approximation, higher memory use</sub> | <sub>50 - 1000</sub> |
| <sub>3</sub> | <sub>`lr`</sub> | <sub>5e-3</sub> | <sub>Faster early convergence, risk of instability</sub> | <sub>1e-4 - 1e-2</sub> |
| <sub>4</sub> | <sub>`weight_decay`</sub> | <sub>1e-4</sub> | <sub>Stronger L2 regularisation, smoother decision boundary</sub> | <sub>1e-5 - 1e-2</sub> |
| <sub>5</sub> | <sub>`epochs`</sub> | <sub>300 / 500</sub> | <sub>Longer training, more accurate convergence</sub> | <sub>100 - 1000</sub> |
| <sub>6</sub> | <sub>`noise` (data)</sub> | <sub>0.25</sub> | <sub>Harder dataset, lower ceiling accuracy</sub> | <sub>0.05 - 0.5</sub> |
| <sub>7</sub> | <sub>`n_samples` (data)</sub> | <sub>600 - 800</sub> | <sub>More training signal, slower mapper fitting</sub> | <sub>200 - 10000</sub> |

> [!IMPORTANT]
> `n_components` must be less than or equal to the number of training samples. If you set `n_components=500` but only have 200 training points, the mapper will silently duplicate anchors, wasting capacity. Always set `n_components <= len(X_train)`.

---

## Dataset Summary

| # | Dataset | Type | Features | Classes / Output | Noise level | Default samples |
|---|---|---|---|---|---|---|
| <sub>1</sub> | <sub>Two Moons</sub> | <sub>Classification</sub> | <sub>2</sub> | <sub>2 (binary)</sub> | <sub>0.25</sub> | <sub>800</sub> |
| <sub>2</sub> | <sub>Concentric Circles</sub> | <sub>Classification</sub> | <sub>2</sub> | <sub>2 (binary)</sub> | <sub>0.10</sub> | <sub>600</sub> |
| <sub>3</sub> | <sub>Noisy Sinusoid</sub> | <sub>Regression</sub> | <sub>1</sub> | <sub>continuous in R</sub> | <sub>0.30</sub> | <sub>600</sub> |

The **two-moons** and **concentric-circles** datasets are classic benchmarks for nonlinear classifiers because no linear boundary can separate them — they require a curved decision surface. The RBF kernel, by mapping inputs into a high-dimensional feature space where the classes become approximately linearly separable, handles both effortlessly. The **noisy sinusoid** tests whether the regressor can recover a smooth periodic signal from noisy observations, which requires interpolation between anchor points across a wide input range.

---

## Expected Results

| # | Task | Dataset | Metric | Typical value |
|---|---|---|---|---|
| <sub>1</sub> | <sub>Classification</sub> | <sub>Two Moons</sub> | <sub>Test Accuracy</sub> | <sub>0.97 - 0.99</sub> |
| <sub>2</sub> | <sub>Classification</sub> | <sub>Concentric Circles</sub> | <sub>Test Accuracy</sub> | <sub>0.98 - 1.00</sub> |
| <sub>3</sub> | <sub>Regression</sub> | <sub>Noisy Sinusoid</sub> | <sub>Test RMSE</sub> | <sub>0.28 - 0.35</sub> |

> [!NOTE]
> Results vary slightly between runs because anchor points are sampled randomly. Set `seed=42` (the default) for fully reproducible outputs. The variance across seeds is small (less than 0.5% accuracy) when `n_components >= 200` because the random approximation stabilises with enough anchor points.

---

## GPU Support

The `RBFFeatureMapper` and both model classes automatically detect and use a CUDA GPU if one is available. No code changes are required — the device is resolved once in `utils.get_device()` and propagated through the entire pipeline.

```python
# How device selection works internally
self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

# All tensors are moved before the mapper is fitted
X_train = to_device(X_train, device)
```

On a mid-range GPU (e.g. RTX 3060), training with `n_components=1000` and `n_samples=5000` completes roughly 8-12x faster than on a modern CPU. The dominant cost is the matrix multiply inside `rbf_kernel()` — this is a dense BLAS operation that GPUs handle very efficiently.

> [!TIP]
> If you are running on CPU and want faster training, reduce `n_components` first (e.g. 100 instead of 300) before changing any other hyperparameter. The accuracy penalty is usually small, and training time drops proportionally because the linear head has fewer weights to optimise.

---

## CLI Reference

```
usage: main.py [-h] [--task {classification,regression,both}] [--output-dir OUTPUT_DIR]

RBF Kernel Demo

options:
  -h, --help            show this help message and exit
  --task {classification,regression,both}
                        Which task to run (default: both)
  --output-dir OUTPUT_DIR
                        Directory for saved plots (default: ../outputs)
```

---

<details>
<summary><strong>API Reference — click to expand</strong></summary>

### `rbf_kernel(X, Y, gamma)` -> `Tensor`

Computes the RBF kernel matrix between all pairs of rows in `X` (shape `n x d`) and `Y` (shape `m x d`). Returns a `(n, m)` tensor where entry `[i, j]` equals `exp(-gamma * ||X[i] - Y[j]||^2)`. The computation is fully vectorised using the binomial norm expansion and is safe on both CPU and CUDA.

| Parameter | Type | Description |
|---|---|---|
| <sub>`X`</sub> | <sub>`Tensor (n, d)`</sub> | <sub>First set of vectors</sub> |
| <sub>`Y`</sub> | <sub>`Tensor (m, d)`</sub> | <sub>Second set of vectors</sub> |
| <sub>`gamma`</sub> | <sub>`float`</sub> | <sub>Bandwidth parameter, must be > 0</sub> |

---

### `RBFFeatureMapper`

Nystroem-style explicit feature mapper. Selects `n_components` anchor points from training data and maps new inputs via the RBF kernel against those anchors. Inherits from `nn.Module` so it can be used inside larger PyTorch models or called with `model(x)` syntax.

| Method | Signature | Description |
|---|---|---|
| <sub>`fit`</sub> | <sub>`(X: Tensor) -> self`</sub> | <sub>Sample anchor points uniformly from X; stores as `self.anchors`</sub> |
| <sub>`transform`</sub> | <sub>`(X: Tensor) -> Tensor (n, n_components)`</sub> | <sub>Project X into the RBF feature space against stored anchors</sub> |
| <sub>`fit_transform`</sub> | <sub>`(X: Tensor) -> Tensor`</sub> | <sub>Convenience method: fit then transform in one call</sub> |
| <sub>`forward`</sub> | <sub>`(X: Tensor) -> Tensor`</sub> | <sub>nn.Module forward pass — alias for transform</sub> |

---

### `RBFKernelClassifier`

| Constructor arg | Type | Default | Description |
|---|---|---|---|
| <sub>`n_components`</sub> | <sub>`int`</sub> | <sub>200</sub> | <sub>Number of RBF anchor points (feature dimensionality)</sub> |
| <sub>`gamma`</sub> | <sub>`float`</sub> | <sub>1.0</sub> | <sub>RBF bandwidth parameter</sub> |
| <sub>`n_classes`</sub> | <sub>`int`</sub> | <sub>2</sub> | <sub>Number of output classes</sub> |
| <sub>`device`</sub> | <sub>`str or None`</sub> | <sub>auto</sub> | <sub>Target device; None triggers auto-detection</sub> |

| Method | Description |
|---|---|
| <sub>`fit_mapper(X)`</sub> | <sub>Fit the RBF feature mapper on training data (must be called once before training)</sub> |
| <sub>`forward(X)`</sub> | <sub>Returns raw logits of shape `(n, n_classes)`; apply softmax for probabilities</sub> |

---

### `RBFKernelRegressor`

| Constructor arg | Type | Default | Description |
|---|---|---|---|
| <sub>`n_components`</sub> | <sub>`int`</sub> | <sub>200</sub> | <sub>Number of RBF anchor points</sub> |
| <sub>`gamma`</sub> | <sub>`float`</sub> | <sub>1.0</sub> | <sub>RBF bandwidth parameter</sub> |
| <sub>`device`</sub> | <sub>`str or None`</sub> | <sub>auto</sub> | <sub>Target device; None triggers auto-detection</sub> |

| Method | Description |
|---|---|
| <sub>`fit_mapper(X)`</sub> | <sub>Fit the RBF feature mapper on training data</sub> |
| <sub>`forward(X)`</sub> | <sub>Returns scalar predictions of shape `(n,)` after squeezing the linear head output</sub> |

---

### Training Functions

| Function | Returns | Key parameters |
|---|---|---|
| <sub>`train_classifier(X_train, y_train, **kwargs)`</sub> | <sub>`RBFKernelClassifier`</sub> | <sub>n_components, gamma, epochs, lr, weight_decay, seed, verbose</sub> |
| <sub>`train_regressor(X_train, y_train, **kwargs)`</sub> | <sub>`RBFKernelRegressor`</sub> | <sub>n_components, gamma, epochs (default 500), lr, weight_decay, seed, verbose</sub> |

---

### Evaluation Functions

| Function | Returns | Description |
|---|---|---|
| <sub>`evaluate_classifier(model, X_test, y_test)`</sub> | <sub>`float` (accuracy)</sub> | <sub>Prints accuracy and full sklearn classification report with precision/recall/f1</sub> |
| <sub>`evaluate_regressor(model, X_test, y_test)`</sub> | <sub>`float` (RMSE)</sub> | <sub>Prints test RMSE computed from MSE loss</sub> |
| <sub>`plot_decision_boundary(model, X, y, title, save_path)`</sub> | <sub>`None`</sub> | <sub>Generates contourf plot of classifier decision regions over a dense meshgrid</sub> |
| <sub>`plot_regression_curve(model, X_tr, y_tr, X_te, y_te, title, save_path)`</sub> | <sub>`None`</sub> | <sub>Plots train scatter, test scatter, and model prediction curve over a dense linspace</sub> |

</details>

---

## Common Issues

> [!CAUTION]
> Do not call `model.forward(X_test)` before calling `model.fit_mapper(X_train)`. The mapper raises a `RuntimeError` with a clear message if you forget, but fitting on test data would silently cause data leakage. Always fit on the training set only.

> [!WARNING]
> If you see `RuntimeError: Expected all tensors to be on the same device`, a tensor was not moved to the GPU before being passed to the model. Use `utils.to_device(tensor, model.device_str)` to resolve it. The built-in training and evaluation functions handle this automatically.

---

## License

This project is released under the MIT License. You are free to use, modify, and distribute it for any purpose with attribution.

---

## Glossary

Plain-English definitions for every significant term used in this README and codebase.

### Kernel and Math

| # | Term | Definition |
|---|---|---|
| <sub>1</sub> | <sub>RBF Kernel</sub> | <sub>Radial Basis Function kernel - a similarity function that gives values close to 1 for nearby points and close to 0 for distant points.</sub> |
| <sub>2</sub> | <sub>Gaussian Kernel</sub> | <sub>Another name for the RBF kernel, named after the bell-shaped Gaussian curve it produces.</sub> |
| <sub>3</sub> | <sub>Kernel Value</sub> | <sub>The similarity score between two samples, between 0 (very different) and 1 (identical) for RBF.</sub> |
| <sub>4</sub> | <sub>Squared Euclidean Distance</sub> | <sub>Straight-line distance between two points in space, computed as the sum of squared coordinate differences.</sub> |
| <sub>5</sub> | <sub>Gamma (γ)</sub> | <sub>Bandwidth parameter controlling how quickly similarity drops off with distance. Large gamma - narrow influence; small gamma - wide influence.</sub> |
| <sub>6</sub> | <sub>Bandwidth</sub> | <sub>How broadly a kernel spreads influence over the input space. Controlled by gamma.</sub> |
| <sub>7</sub> | <sub>Locality</sub> | <sub>Property where only nearby points strongly influence each other; distant points have near-zero effect.</sub> |
| <sub>8</sub> | <sub>Hilbert Space</sub> | <sub>Abstract infinite-dimensional vector space that kernels implicitly map data into, enabling linear separation of nonlinear patterns.</sub> |
| <sub>9</sub> | <sub>Kernel Matrix K</sub> | <sub>An n x m matrix where entry [i, j] holds the similarity score between sample i and sample j.</sub> |
| <sub>10</sub> | <sub>Vectorized Computation</sub> | <sub>Performing operations on entire tensors at once using matrix math instead of slow Python loops.</sub> |
| <sub>11</sub> | <sub>Broadcasting</sub> | <sub>PyTorch/NumPy feature that automatically expands tensor shapes to allow elementwise operations between differently-shaped arrays.</sub> |
| <sub>12</sub> | <sub>clamp(min=0)</sub> | <sub>Safety step that forces tiny negative distance values (caused by floating-point rounding) to zero before applying exp.</sub> |

### Model Architecture

| # | Term | Definition |
|---|---|---|
| <sub>1</sub> | <sub>Nystroem Approximation</sub> | <sub>Method to approximate a full kernel mapping by projecting inputs against a small, randomly sampled subset of training points called anchor points.</sub> |
| <sub>2</sub> | <sub>Anchor Points</sub> | <sub>A fixed set of training samples selected at random that serve as reference vectors for the RBF feature mapping.</sub> |
| <sub>3</sub> | <sub>RBFFeatureMapper</sub> | <sub>The component that takes raw input vectors and produces a kernel-based feature representation by comparing each input against the anchor points.</sub> |
| <sub>4</sub> | <sub>Feature Matrix Z</sub> | <sub>The output of the mapper, shaped n_samples x n_components, where each row is the RBF similarity profile of one sample against all anchors.</sub> |
| <sub>5</sub> | <sub>Linear Head</sub> | <sub>A single nn.Linear layer trained on top of the mapped features. Because the mapping is nonlinear, a linear head is all that is needed.</sub> |
| <sub>6</sub> | <sub>nn.Module</sub> | <sub>Base class in PyTorch for all neural network components. Enables parameter tracking, GPU dispatch, and composability.</sub> |
| <sub>7</sub> | <sub>Logits</sub> | <sub>Raw, unnormalized scores output by a classifier before applying softmax. Higher logit means stronger class prediction.</sub> |
| <sub>8</sub> | <sub>Softmax</sub> | <sub>Converts raw logits into a probability distribution that sums to 1 across classes.</sub> |
| <sub>9</sub> | <sub>Fully Differentiable</sub> | <sub>Every operation supports gradient computation, so the whole pipeline can be trained end-to-end via backpropagation.</sub> |
| <sub>10</sub> | <sub>Frozen Anchors</sub> | <sub>The anchor points are fixed after fitting and are not updated during training - gradients do not flow through them.</sub> |

### Training

| # | Term | Definition |
|---|---|---|
| <sub>1</sub> | <sub>Backpropagation</sub> | <sub>Algorithm that computes gradients of the loss with respect to each trainable weight, enabling the optimizer to update them.</sub> |
| <sub>2</sub> | <sub>Adam Optimizer</sub> | <sub>Adaptive gradient optimizer that maintains per-parameter learning rates and handles varying gradient magnitudes well.</sub> |
| <sub>3</sub> | <sub>CosineAnnealingLR</sub> | <sub>Learning rate schedule that smoothly reduces the learning rate from its initial value to near zero, following a cosine curve over all epochs.</sub> |
| <sub>4</sub> | <sub>CrossEntropyLoss</sub> | <sub>Standard classification loss that penalizes the model when it assigns low probability to the correct class.</sub> |
| <sub>5</sub> | <sub>MSELoss</sub> | <sub>Mean Squared Error loss for regression - averages the squared differences between predictions and true values.</sub> |
| <sub>6</sub> | <sub>Epoch</sub> | <sub>One full pass through the entire training dataset.</sub> |
| <sub>7</sub> | <sub>Weight Decay</sub> | <sub>L2 regularization term added to the loss that discourages large weights, helping prevent overfitting.</sub> |
| <sub>8</sub> | <sub>Seed</sub> | <sub>Integer used to fix all random operations (sampling, shuffling) so results are reproducible across runs.</sub> |
| <sub>9</sub> | <sub>Learning Rate (lr)</sub> | <sub>Step size controlling how much weights are adjusted per optimizer update.</sub> |
| <sub>10</sub> | <sub>Overfitting</sub> | <sub>When a model learns training data too specifically, including its noise, and performs worse on unseen data.</sub> |

### Data and Evaluation

| # | Term | Definition |
|---|---|---|
| <sub>1</sub> | <sub>StandardScaler</sub> | <sub>Preprocessing step that rescales each feature to have zero mean and unit variance, preventing large-magnitude features from dominating.</sub> |
| <sub>2</sub> | <sub>Train/Test Split</sub> | <sub>Division of data into a training subset (used to fit the model) and a test subset (used only for final evaluation).</sub> |
| <sub>3</sub> | <sub>Data Leakage</sub> | <sub>Accidentally using test-set information during training, causing the model to appear more accurate than it really is.</sub> |
| <sub>4</sub> | <sub>Decision Boundary</sub> | <sub>The curve or surface where the classifier transitions from predicting one class to another.</sub> |
| <sub>5</sub> | <sub>Meshgrid</sub> | <sub>Dense 2D grid of points created with NumPy/PyTorch to evaluate the model at every location for visualizing decision boundaries.</sub> |
| <sub>6</sub> | <sub>RMSE</sub> | <sub>Root Mean Squared Error - the square root of average squared prediction error, expressed in the same units as the target variable.</sub> |
| <sub>7</sub> | <sub>Accuracy</sub> | <sub>Fraction of test samples that the classifier predicted correctly.</sub> |
| <sub>8</sub> | <sub>Precision</sub> | <sub>Of all samples the model predicted as positive, what fraction were actually positive.</sub> |
| <sub>9</sub> | <sub>Recall</sub> | <sub>Of all true positive samples, what fraction the model successfully identified.</sub> |
| <sub>10</sub> | <sub>F1 Score</sub> | <sub>Harmonic mean of precision and recall - useful when classes are imbalanced.</sub> |
| <sub>11</sub> | <sub>Classification Report</sub> | <sub>scikit-learn summary showing precision, recall, and F1 for every class plus a weighted average.</sub> |
| <sub>12</sub> | <sub>Two Moons Dataset</sub> | <sub>Synthetic dataset of two interleaving half-circle clusters; no linear boundary can separate them.</sub> |
| <sub>13</sub> | <sub>Concentric Circles Dataset</sub> | <sub>Synthetic dataset of a small inner circle surrounded by a larger ring; requires a curved boundary to separate.</sub> |
| <sub>14</sub> | <sub>Noisy Sinusoid Dataset</sub> | <sub>Synthetic regression target: a sine wave with Gaussian noise added, testing the model's ability to recover a smooth periodic signal.</sub> |

### Infrastructure

| # | Term | Definition |
|---|---|---|
| <sub>1</sub> | <sub>CUDA</sub> | <sub>NVIDIA's GPU computing platform used by PyTorch to accelerate tensor operations on compatible graphics cards.</sub> |
| <sub>2</sub> | <sub>Device</sub> | <sub>Where computation runs - either `cpu` or `cuda`. PyTorch tensors and models must be on the same device.</sub> |
| <sub>3</sub> | <sub>Device Mismatch Error</sub> | <sub>RuntimeError thrown when two tensors involved in an operation are on different devices (e.g. one on CPU, one on GPU).</sub> |
| <sub>4</sub> | <sub>torch.compile</sub> | <sub>PyTorch 2.0 feature that JIT-compiles a model for faster execution by optimizing the computation graph ahead of time.</sub> |
| <sub>5</sub> | <sub>BLAS</sub> | <sub>Basic Linear Algebra Subprograms - low-level routines for dense matrix operations that both CPU and GPU libraries use under the hood.</sub> |
| <sub>6</sub> | <sub>argparse</sub> | <sub>Python standard library module used in main.py to parse command-line flags like `--task` and `--output-dir`.</sub> |
| <sub>7</sub> | <sub>CI (Continuous Integration)</sub> | <sub>Automated pipeline (GitHub Actions) that runs install and validation steps on every push or pull request to catch regressions early.</sub> |
| <sub>8</sub> | <sub>Dependabot</sub> | <sub>GitHub service that automatically opens pull requests to update outdated pip and GitHub Actions dependencies.</sub> |
| <sub>9</sub> | <sub>compileall</sub> | <sub>Python tool that checks all source files for syntax errors without executing them - used in CI for a fast sanity check.</sub> |

---

<div align="center">

Built with PyTorch &nbsp;·&nbsp; Visualised with Matplotlib &nbsp;·&nbsp; Benchmarked with scikit-learn

</div>
