import numpy as np
import pytest

from nnfs.layers import Dense
from nnfs.optimizers import SGD, AdaGrad, Adam, Momentum, RMSProp


@pytest.mark.parametrize(
    "optimizer,first,total",
    [
        (SGD(0.1), 2, 1),
        (Momentum(0.1, momentum=0.5), 2, 2),
        (AdaGrad(0.1), 1, 1 - 1 / np.sqrt(5)),
        (RMSProp(0.1, rho=0.5), np.sqrt(2), np.sqrt(2) - 1 / np.sqrt(1.5)),
        (Adam(0.1, beta1=0.5, beta2=0.5), 1, 1),
    ],
)
def test_two_updates(optimizer, first, total):
    layers = [Dense(1, 1), Dense(1, 1)]
    for layer in layers:
        layer.weights.fill(0)
    for grad, expected in [(2.0, first), (-1.0, total)]:
        for layer, sign in zip(layers, [1, -1], strict=True):
            layer.backward([[-1]], [[sign * grad]])
        optimizer.step(layers)
        for layer, sign in zip(layers, [1, -1], strict=True):
            np.testing.assert_allclose(layer.weights, sign * 0.1 * expected)
            np.testing.assert_allclose(layer.biases, -sign * 0.1 * expected)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SGD(0),
        lambda: Adam(beta1=1),
        lambda: RMSProp(rho=-1),
        lambda: AdaGrad(epsilon=np.nan),
    ],
)
def test_invalid_settings(factory):
    with pytest.raises(ValueError):
        factory()
