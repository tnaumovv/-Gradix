"""Sequential composition of forward transformations."""

from collections.abc import Sequence
from typing import Protocol

from numpy.typing import ArrayLike

from nnfs.tensors import Matrix


class Layer(Protocol):
    def forward(self, inputs: ArrayLike) -> Matrix: ...


class Sequential:
    """Apply an ordered sequence of layers to a batch."""

    def __init__(self, layers: Sequence[Layer]) -> None:
        if not layers:
            raise ValueError("Sequential requires at least one layer")
        self.layers = tuple(layers)

    def predict(self, inputs: ArrayLike) -> Matrix:
        output = self.layers[0].forward(inputs)
        for layer in self.layers[1:]:
            output = layer.forward(output)
        return output
