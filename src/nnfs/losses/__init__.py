"""Scalar batch losses and derivatives with respect to their first argument."""

import numpy as np
from numpy.typing import ArrayLike

from nnfs.activations import Sigmoid
from nnfs.tensors import Matrix, as_batch

_EPSILON = 1e-15


def _paired(predictions: ArrayLike, targets: ArrayLike) -> tuple[Matrix, Matrix]:
    values = as_batch(predictions)
    labels = np.asarray(targets)
    if labels.ndim == 1 and values.shape[1] == 1:
        labels = labels[:, None]
    expected = as_batch(labels)
    if expected.shape != values.shape:
        raise ValueError("Targets and predictions must have matching shapes")
    return values, expected


def _unit_interval(values: Matrix) -> None:
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Probabilities must lie in [0, 1]")


class MeanSquaredError:
    """Average squared residual over examples and output features."""

    def forward(self, predictions: ArrayLike, targets: ArrayLike) -> float:
        values, expected = _paired(predictions, targets)
        return float(np.mean((values - expected) ** 2))

    def backward(self, predictions: ArrayLike, targets: ArrayLike) -> Matrix:
        values, expected = _paired(predictions, targets)
        return 2 * (values - expected) / values.size


class MeanAbsoluteError:
    """Average absolute residual with zero subgradient at a perfect match."""

    def forward(self, predictions: ArrayLike, targets: ArrayLike) -> float:
        values, expected = _paired(predictions, targets)
        return float(np.mean(np.abs(values - expected)))

    def backward(self, predictions: ArrayLike, targets: ArrayLike) -> Matrix:
        values, expected = _paired(predictions, targets)
        return np.sign(values - expected) / values.size


class BinaryCrossEntropy:
    """Mean Bernoulli cross-entropy over all outputs. Targets may be soft."""

    def __init__(self, *, from_logits: bool = False) -> None:
        self.from_logits = from_logits

    def _inputs(
        self, predictions: ArrayLike, targets: ArrayLike
    ) -> tuple[Matrix, Matrix]:
        values, expected = _paired(predictions, targets)
        _unit_interval(expected)
        if not self.from_logits:
            _unit_interval(values)
        return values, expected

    def forward(self, predictions: ArrayLike, targets: ArrayLike) -> float:
        x, y = self._inputs(predictions, targets)
        if self.from_logits:
            terms = np.maximum(x, 0) * (1 - y) + np.maximum(-x, 0) * y
            return float(np.mean(terms + np.log1p(np.exp(-np.abs(x)))))
        return float(
            -np.mean(
                y * np.log(np.maximum(x, _EPSILON))
                + (1 - y) * np.log(np.maximum(1 - x, _EPSILON))
            )
        )

    def backward(self, predictions: ArrayLike, targets: ArrayLike) -> Matrix:
        x, y = self._inputs(predictions, targets)
        if self.from_logits:
            return (Sigmoid().forward(x) - y) / x.size
        positive = (x > _EPSILON) * y / np.maximum(x, _EPSILON)
        negative = (1 - x > _EPSILON) * (1 - y) / np.maximum(1 - x, _EPSILON)
        return (negative - positive) / x.size


class CategoricalCrossEntropy:
    """Mean per-example loss for class indices or row-wise target distributions."""

    def __init__(self, *, from_logits: bool = False) -> None:
        self.from_logits = from_logits

    def _inputs(
        self, predictions: ArrayLike, targets: ArrayLike
    ) -> tuple[Matrix, Matrix]:
        x = as_batch(predictions)
        if not self.from_logits:
            _unit_interval(x)
            if not np.allclose(x.sum(axis=1), 1.0, rtol=0, atol=1e-7):
                raise ValueError("Class probabilities must sum to one")
        labels = np.asarray(targets)
        if labels.ndim == 1:
            if labels.dtype.kind not in "iu" or labels.shape != (len(x),):
                raise ValueError("Expected one integer class index per example")
            if np.any(labels < 0) or np.any(labels >= x.shape[1]):
                raise ValueError("Class index outside prediction range")
            y = np.zeros_like(x)
            y[np.arange(len(x)), labels] = 1
        else:
            _, y = _paired(x, labels)
            _unit_interval(y)
            if not np.allclose(y.sum(axis=1), 1.0, rtol=0, atol=1e-7):
                raise ValueError("Target probabilities must sum to one")
        return x, y

    def _log_probs(self, logits: Matrix) -> Matrix:
        shifted = logits - logits.max(axis=1, keepdims=True)
        result: Matrix = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return result

    def forward(self, predictions: ArrayLike, targets: ArrayLike) -> float:
        x, y = self._inputs(predictions, targets)
        logs = (
            self._log_probs(x) if self.from_logits else np.log(np.maximum(x, _EPSILON))
        )
        return float(-np.mean((y * logs).sum(axis=1)))

    def backward(self, predictions: ArrayLike, targets: ArrayLike) -> Matrix:
        x, y = self._inputs(predictions, targets)
        if self.from_logits:
            result: Matrix = (
                np.exp(self._log_probs(x)) * y.sum(axis=1, keepdims=True) - y
            )
            return result / len(x)
        return -(x > _EPSILON).astype(np.float64) * y / np.maximum(x, _EPSILON) / len(x)
