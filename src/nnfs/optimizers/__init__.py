"""Mini-batch updates with independent state per Dense parameter."""

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np

from nnfs.layers import Dense
from nnfs.tensors import Matrix

State: TypeAlias = tuple[Matrix, ...]


def positive(value: float) -> float:
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive value")
    return value


def _decay(value: float) -> float:
    if not 0 <= value < 1:
        raise ValueError("Decay must be in [0, 1)")
    return value


class SGD:
    """Commit a complete batch only after validating every proposed update."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        self.learning_rate = positive(learning_rate)
        self._state: dict[tuple[Dense, str], State] = {}
        self.steps = 0

    def _direction(self, g: Matrix, state: State) -> tuple[Matrix, State]:
        return g, ()

    def step(self, layers: Sequence[Dense]) -> None:
        rate = positive(self.learning_rate)
        updates = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for layer in layers:
                for name, param, grad in (
                    ("weights", layer.weights, layer.dweights),
                    ("biases", layer.biases, layer.dbiases),
                ):
                    if grad.shape != param.shape or not np.isfinite(grad).all():
                        raise ValueError("Invalid parameter gradient")
                    key = (layer, name)
                    direction, state = self._direction(grad, self._state.get(key, ()))
                    updates.append((key, param, param - rate * direction, state))
        for key, param, value, state in updates:
            param[:] = value
            self._state[key] = state
        self.steps += 1


class Momentum(SGD):
    """Accumulate exponentially decayed gradients before scaling by the rate."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9) -> None:
        super().__init__(learning_rate)
        self.momentum = _decay(momentum)

    def _direction(self, g: Matrix, state: State) -> tuple[Matrix, State]:
        velocity = self.momentum * state[0] + g if state else g.copy()
        return velocity, (velocity,)


class AdaGrad(SGD):
    """Normalize by the cumulative sum of squared gradients."""

    def __init__(self, learning_rate: float = 0.01, epsilon: float = 1e-8) -> None:
        super().__init__(learning_rate)
        self.epsilon = positive(epsilon)

    def _direction(self, g: Matrix, state: State) -> tuple[Matrix, State]:
        squares = g * g
        if state:
            squares += state[0]
        return g / (np.sqrt(squares) + self.epsilon), (squares,)


class RMSProp(AdaGrad):
    """Track a moving average of squared gradients."""

    def __init__(
        self, learning_rate: float = 0.001, rho: float = 0.9, epsilon: float = 1e-8
    ) -> None:
        super().__init__(learning_rate, epsilon)
        self.rho = _decay(rho)

    def _direction(self, g: Matrix, state: State) -> tuple[Matrix, State]:
        squares = (1 - self.rho) * g * g
        if state:
            squares += self.rho * state[0]
        return g / (np.sqrt(squares) + self.epsilon), (squares,)


class Adam(AdaGrad):
    """Correct both moving averages for their zero initial conditions."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate, epsilon)
        self.beta1 = _decay(beta1)
        self.beta2 = _decay(beta2)

    def _direction(self, g: Matrix, state: State) -> tuple[Matrix, State]:
        mean = (1 - self.beta1) * g
        squares = (1 - self.beta2) * g * g
        if state:
            mean += self.beta1 * state[0]
            squares += self.beta2 * state[1]
        t = self.steps + 1
        corrected = mean / (1 - self.beta1**t)
        variance = squares / (1 - self.beta2**t)
        return corrected / (np.sqrt(variance) + self.epsilon), (mean, squares)
