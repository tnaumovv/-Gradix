"""Batch-first numeric tensors used by the forward pass."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]


def as_batch(inputs: ArrayLike) -> Matrix:
    """Convert a nonempty real-valued feature matrix to float64."""
    values = np.asarray(inputs)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("Expected a nonempty (batch, features) matrix")
    if values.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric features")
    batch = np.asarray(values, dtype=np.float64)
    if not np.isfinite(batch).all():
        raise ValueError("Features must be finite")
    return batch


def checked_gradient(gradient: ArrayLike, shape: tuple[int, ...]) -> Matrix:
    """Reject accidental broadcasting in a vector-Jacobian product."""
    values = as_batch(gradient)
    if values.shape != shape:
        raise ValueError(f"Expected gradient shape {shape}, got {values.shape}")
    return values
