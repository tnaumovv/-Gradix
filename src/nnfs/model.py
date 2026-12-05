"""Sequential composition of forward transformations."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from numpy.typing import ArrayLike

from nnfs.layers import Dense
from nnfs.tensors import Matrix, as_batch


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
