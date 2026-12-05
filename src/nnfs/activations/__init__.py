"""Vectorized activation functions for batch-first matrices."""

import numpy as np
from numpy.typing import ArrayLike

from nnfs.tensors import Matrix, as_batch, checked_gradient


class Linear:
    """Preserve each input value."""

    def forward(self, inputs: ArrayLike) -> Matrix:
        return as_batch(inputs)

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        upstream = checked_gradient(gradient, batch.shape)
        return upstream


class ReLU:
    """Rectify negative inputs to zero."""

    def forward(self, inputs: ArrayLike) -> Matrix:
        return np.maximum(as_batch(inputs), 0.0)

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        upstream = checked_gradient(gradient, batch.shape)
        return upstream * (batch > 0)


class LeakyReLU:
    """Retain a configurable slope for negative inputs."""

    def __init__(self, slope: float = 0.01) -> None:
        if not np.isfinite(slope) or slope < 0:
            raise ValueError("Negative slope must be finite and nonnegative")
        self.slope = slope

    def forward(self, inputs: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        return np.where(batch >= 0, batch, self.slope * batch)

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        upstream = checked_gradient(gradient, batch.shape)
        return upstream * np.where(batch >= 0, 1.0, self.slope)


class Sigmoid:
    """Use exp(-abs(x)) so the exponential cannot overflow."""

    def forward(self, inputs: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        magnitude = np.exp(-np.abs(batch))
        return np.where(batch >= 0, 1.0, magnitude) / (1.0 + magnitude)

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        upstream = checked_gradient(gradient, batch.shape)
        value = self.forward(batch)
        return upstream * value * (1.0 - value)


class Tanh:
    """Map each input to the interval [-1, 1]."""

    def forward(self, inputs: ArrayLike) -> Matrix:
        return np.tanh(as_batch(inputs))

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        upstream = checked_gradient(gradient, batch.shape)
        value = self.forward(batch)
        return upstream * (1.0 - value**2)


class Softmax:
    """Normalize each row independently over its classes."""

    def forward(self, inputs: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        # An extremely negative difference represents a probability rounded to zero.
        with np.errstate(over="ignore"):
            shifted = batch - batch.max(axis=1, keepdims=True)
        scores = np.exp(shifted)
        probabilities: Matrix = scores / scores.sum(axis=1, keepdims=True)
        return probabilities

    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix:
        batch = as_batch(inputs)
        upstream = checked_gradient(gradient, batch.shape)
        value = self.forward(batch)
        projection = (upstream * value).sum(axis=1, keepdims=True)
        result: Matrix = value * (upstream - projection)
        return result
