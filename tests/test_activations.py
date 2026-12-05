import numpy as np
import pytest

from nnfs.activations import LeakyReLU, Linear, ReLU, Sigmoid, Softmax, Tanh


@pytest.mark.parametrize(
    "activation, expected",
    [(ReLU(), [0, 0, 2]), (LeakyReLU(), [-0.02, 0, 2]),
     (Linear(), [-2, 0, 2]), (Tanh(), [-0.96402758, 0, 0.96402758]),
     (Sigmoid(), [0.11920292, 0.5, 0.88079708])],
)
def test_elementwise_values(activation, expected):
    np.testing.assert_allclose(activation.forward([[-2, 0, 2]]), [expected])


def test_saturating_logits():
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_array_equal(Sigmoid().forward([[-1000, 1000]]), [[0, 1]])
        result = Softmax().forward([[1000, 1000], [-1000, -999]])
    np.testing.assert_allclose(result, [[0.5, 0.5], [0.26894142, 0.73105858]])


def test_custom_slope():
    np.testing.assert_allclose(LeakyReLU(0.2).forward([[-5, 3]]), [[-1, 3]])


@pytest.mark.parametrize("slope", [-0.1, np.nan, np.inf])
def test_invalid_slope(slope):
    with pytest.raises(ValueError):
        LeakyReLU(slope)


def test_softmax_preserves_probabilities_under_row_offsets():
    logits = np.array([[-3, 0, 2], [1, -4, 0]])
    shifted = logits + np.array([[1000], [-1000]])
    probabilities = Softmax().forward(logits)
    np.testing.assert_allclose(Softmax().forward(shifted), probabilities)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
