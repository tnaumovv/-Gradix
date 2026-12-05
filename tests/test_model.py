import numpy as np
import pytest

from nnfs import Sequential
from nnfs.activations import ReLU
from nnfs.layers import Dense


def test_layer_order_and_batch_independence():
    first = Dense(2, 2)
    first.weights[:] = [[1, -1], [0, 2]]
    second = Dense(2, 1)
    second.weights[:] = [[1], [-2]]
    model = Sequential([first, ReLU(), second])
    np.testing.assert_equal(model.predict([[2, 0], [0, 1]]), [[2], [-4]])
    np.testing.assert_equal(model.predict([[0, 1]]), [[-4]])


def test_model_requires_layers():
    with pytest.raises(ValueError):
        Sequential([])
