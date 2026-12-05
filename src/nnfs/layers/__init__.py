"""Trainable transformations."""

import numpy as np
from numpy.typing import ArrayLike

from nnfs.tensors import Matrix, as_batch, checked_gradient


class Dense:
    """Apply one affine transformation to each row of a batch."""

    def __init__(self, inputs: int, units: int, *, seed: int | None = None) -> None:
        for size in (inputs, units):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("Layer dimensions must be positive integers")
        rng = np.random.default_rng(seed)
        self.weights: Matrix = rng.normal(0.0, 0.01, size=(inputs, units))
        self.biases: Matrix = np.zeros(units, dtype=np.float64)

    def forward(self, inputs: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        if batch.shape[1] != self.weights.shape[0]:
            raise ValueError(f"Expected {self.weights.shape[0]} input features")
        return batch @ self.weights + self.biases

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        """Store parameter derivatives and return the input derivative."""
        batch = as_batch(inputs)
        if batch.shape[1] != self.weights.shape[0]:
            raise ValueError(f"Expected {self.weights.shape[0]} input features")
        upstream = checked_gradient(gradient, (batch.shape[0], self.weights.shape[1]))
        self.dweights: Matrix = batch.T @ upstream
        self.dbiases: Matrix = upstream.sum(axis=0)
        return upstream @ self.weights.T
