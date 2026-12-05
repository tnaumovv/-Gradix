import numpy as np
import pytest
from gradient_checks import numerical_gradient

from nnfs.activations import LeakyReLU, Linear, ReLU, Sigmoid, Softmax, Tanh
from nnfs.layers import Dense


@pytest.mark.parametrize(
    "layer", [Linear(), ReLU(), LeakyReLU(0.2), Sigmoid(), Tanh(), Softmax()]
)
def test_activation_vector_jacobian_product(layer):
    inputs = np.array([[-1.2, 0.3, 2.1], [0.7, -2.0, -0.4]])
    upstream = np.array([[0.2, -1.3, 0.4], [-0.5, 2.0, 0.9]])
    expected = numerical_gradient(lambda x: (layer.forward(x) * upstream).sum(), inputs)
    np.testing.assert_allclose(layer.backward(inputs, upstream), expected, atol=1e-9)
    with pytest.raises(ValueError):
        layer.backward(inputs, [[1, 2, 3]])


def test_dense_vector_jacobian_product():
    layer = Dense(2, 3, seed=41)
    inputs = np.array([[1.2, -0.4], [-2.1, 1.7]])
    upstream = np.array([[0.3, 1, -2], [1.7, -0.1, 0.4]])
    dx = layer.backward(inputs, upstream)

    def objective(x, w, b):
        return ((x @ w + b) * upstream).sum()

    for analytical, fn, point in [
        (dx, lambda x: objective(x, layer.weights, layer.biases), inputs),
        (layer.dweights, lambda w: objective(inputs, w, layer.biases), layer.weights),
        (layer.dbiases, lambda b: objective(inputs, layer.weights, b), layer.biases),
    ]:
        np.testing.assert_allclose(analytical, numerical_gradient(fn, point), atol=1e-9)
    with pytest.raises(ValueError):
        layer.backward(inputs, [[1, 2, 3]])
    with pytest.raises(ValueError):
        layer.backward([[0]], [[1, 2, 3]])
