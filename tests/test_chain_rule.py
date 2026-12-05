import numpy as np
import pytest
from gradient_checks import numerical_gradient

from nnfs import Sequential
from nnfs.activations import Softmax, Tanh
from nnfs.layers import Dense
from nnfs.losses import CategoricalCrossEntropy


def test_entire_network_against_finite_differences():
    first = Dense(2, 3, seed=7)
    last = Dense(3, 2, seed=19)
    first.weights *= 30
    last.weights *= 40
    model = Sequential([first, Tanh(), last, Softmax()])
    x = np.array([[0.1, -0.4], [0.8, 0.2], [0.5, 1.2]])
    y = [0, 1, 0]
    loss = CategoricalCrossEntropy()

    def objective(batch):
        return loss.forward(model.predict(batch), y)

    output = model.forward(x)
    # An intervening prediction cannot replace the training activations.
    model.predict(-x)
    dx = model.backward(loss.backward(output, y))
    np.testing.assert_allclose(dx, numerical_gradient(objective, x), atol=1e-9)
    for layer in (first, last):
        for parameter, analytical in [
            (layer.weights, layer.dweights),
            (layer.biases, layer.dbiases),
        ]:
            original = parameter.copy()

            def with_parameter(value, parameter=parameter):
                parameter[:] = value
                return objective(x)

            try:
                numerical = numerical_gradient(with_parameter, original)
            finally:
                parameter[:] = original
            np.testing.assert_allclose(analytical, numerical, atol=1e-9, rtol=1e-7)


def test_forward_cache_lifecycle():
    model = Sequential([Dense(2, 1)])
    with pytest.raises(RuntimeError):
        model.backward([[1]])
    x = np.array([[2.0, 3.0]])
    model.forward(x)
    x[:] = 0
    model.backward([[1]])
    np.testing.assert_equal(model.layers[0].dweights, [[2], [3]])
    with pytest.raises(RuntimeError):
        model.backward([[1]])
    model.forward(x)
    with pytest.raises(ValueError):
        model.forward([[1]])
    with pytest.raises(RuntimeError):
        model.backward([[1]])


def test_training_rejects_shared_dense_and_inference_only_layers():
    shared = Dense(2, 2)
    with pytest.raises(ValueError, match="Shared"):
        Sequential([shared, shared]).forward([[1, 2]])

    class Identity:
        def forward(self, x):
            return x

    model = Sequential([Identity()])
    np.testing.assert_equal(model.predict([[2]]), [[2]])
    with pytest.raises(TypeError, match="backward"):
        model.forward([[2]])
