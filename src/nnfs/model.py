"""Sequential composition of forward transformations."""

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from nnfs.layers import Dense
from nnfs.losses import (
    BinaryCrossEntropy,
    CategoricalCrossEntropy,
    MeanAbsoluteError,
    MeanSquaredError,
)
from nnfs.optimizers import SGD, positive
from nnfs.tensors import Matrix, as_batch

Loss = (
    BinaryCrossEntropy | CategoricalCrossEntropy | MeanAbsoluteError | MeanSquaredError
)


class Layer(Protocol):
    def forward(self, inputs: ArrayLike) -> Matrix: ...


@runtime_checkable
class DifferentiableLayer(Layer, Protocol):
    def backward(self, inputs: ArrayLike, gradient: ArrayLike) -> Matrix: ...


class Sequential:
    """Apply an ordered sequence of layers to a batch."""

    def __init__(self, layers: Sequence[Layer]) -> None:
        if not layers:
            raise ValueError("Sequential requires at least one layer")
        self.layers = tuple(layers)
        self._configuration: tuple[SGD, Loss] | None = None
        self._tape: list[tuple[DifferentiableLayer, Matrix]] | None = None

    def predict(self, inputs: ArrayLike) -> Matrix:
        output = self.layers[0].forward(inputs)
        for layer in self.layers[1:]:
            output = layer.forward(output)
        return output

    def forward(self, inputs: ArrayLike) -> Matrix:
        """Record layer inputs for one backward pass."""
        self._tape = None
        tape: list[tuple[DifferentiableLayer, Matrix]] = []
        seen_dense: set[int] = set()
        output = as_batch(inputs)
        for layer in self.layers:
            if not isinstance(layer, DifferentiableLayer):
                raise TypeError("Training requires a backward method on every layer")
            if isinstance(layer, Dense):
                if id(layer) in seen_dense:
                    raise ValueError(
                        "Shared Dense parameters are unsupported in training"
                    )
                seen_dense.add(id(layer))
            tape.append((layer, output.copy()))
            output = layer.forward(output)
        self._tape = tape
        return output

    def backward(self, gradient: ArrayLike) -> Matrix:
        """Consume the training tape and propagate a scalar objective's gradient."""
        if self._tape is None:
            raise RuntimeError("Call forward before each backward pass")
        tape, self._tape = self._tape, None
        upstream = as_batch(gradient)
        for layer, inputs in reversed(tape):
            upstream = layer.backward(inputs, upstream)
        return upstream

    def compile(self, optimizer: SGD, loss: Loss) -> None:
        """Attach a dedicated optimizer and an objective to this model."""
        if not any(isinstance(layer, Dense) for layer in self.layers):
            raise ValueError("Training requires a Dense layer")
        self._configuration = optimizer, loss

    def _training_config(self) -> tuple[SGD, Loss]:
        if self._configuration is None:
            raise RuntimeError("Call compile before fit or evaluate")
        return self._configuration

    def evaluate(self, inputs: ArrayLike, targets: ArrayLike) -> dict[str, float]:
        """Score a fixed snapshot. Binary accuracy counts individual decisions."""
        _, loss = self._training_config()
        predictions = self.predict(inputs)
        metrics = {"loss": loss.forward(predictions, targets)}
        labels = np.asarray(targets)
        if isinstance(loss, CategoricalCrossEntropy):
            classes = labels if labels.ndim == 1 else labels.argmax(axis=1)
            metrics["accuracy"] = float(np.mean(predictions.argmax(axis=1) == classes))
        elif isinstance(loss, BinaryCrossEntropy):
            threshold = 0.0 if loss.from_logits else 0.5
            expected = labels.reshape(predictions.shape) >= 0.5
            metrics["accuracy"] = float(np.mean((predictions >= threshold) == expected))
        return metrics

    def fit(
        self,
        inputs: ArrayLike,
        targets: ArrayLike,
        *,
        epochs: int = 1,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int | None = None,
        validation_data: tuple[ArrayLike, ArrayLike] | None = None,
        lr_schedule: Callable[[int, float], float] | None = None,
        callbacks: Sequence[Callable[[int, dict[str, float]], None]] = (),
    ) -> dict[str, list[float]]:
        """Train for complete epochs, recording post-update metrics per epoch."""
        optimizer, loss = self._training_config()
        for size in (epochs, batch_size):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError("Epochs and batch size must be positive integers")
        x, y = as_batch(inputs), np.asarray(targets)
        # Validate all labels before the first parameter change.
        self.evaluate(x, y)
        if validation_data is not None:
            self.evaluate(*validation_data)
        rng = np.random.default_rng(seed)
        trainable = [layer for layer in self.layers if isinstance(layer, Dense)]
        history: dict[str, list[float]] = {}
        for epoch in range(epochs):
            if lr_schedule is not None:
                optimizer.learning_rate = positive(
                    lr_schedule(epoch, optimizer.learning_rate)
                )
            order = rng.permutation(len(x)) if shuffle else np.arange(len(x))
            for start in range(0, len(x), batch_size):
                indices = order[start : start + batch_size]
                outputs = self.forward(x[indices])
                self.backward(loss.backward(outputs, y[indices]))
                optimizer.step(trainable)
            metrics = self.evaluate(x, y)
            metrics["learning_rate"] = optimizer.learning_rate
            if validation_data is not None:
                for key, value in self.evaluate(*validation_data).items():
                    metrics["val_" + key] = value
            for key, value in metrics.items():
                history.setdefault(key, []).append(value)
            for callback in callbacks:
                callback(epoch, metrics.copy())
        return history
