import numpy as np
import pytest

from nnfs.layers import Dense


def test_dense_hand_calculation():
    layer = Dense(2, 3, seed=3)
    layer.weights[:] = [[2, 0, -1], [1, 3, 4]]
    layer.biases[:] = [1, -1, 0]
    np.testing.assert_array_equal(
        layer.forward([[2, -1], [0, 1]]), [[4, -4, -6], [2, 2, 4]]
    )


def test_repeatable_initial_parameters():
    first = Dense(3, 2, seed=9)
    np.testing.assert_array_equal(first.weights, Dense(3, 2, seed=9).weights)
    assert not np.array_equal(first.weights, Dense(3, 2, seed=10).weights)
    assert first.weights.shape == (3, 2)
    np.testing.assert_array_equal(first.biases, np.zeros(2))


@pytest.mark.parametrize("size", [True, 0, -1, 1.5])
def test_invalid_dimensions(size):
    with pytest.raises(ValueError):
        Dense(2, size)


@pytest.mark.parametrize("batch", [[1, 2], [[1]], [[np.nan, 0]], [[]], [[1j, 2]]])
def test_invalid_batches(batch):
    with pytest.raises(ValueError):
        Dense(2, 1).forward(batch)


def test_dense_does_not_change_input_or_parameters():
    batch = np.array([[-2.0, 1.0], [3.0, -4.0]])
    original = batch.copy()
    layer = Dense(2, 1, seed=42)
    weights = layer.weights.copy()
    layer.forward(batch)
    np.testing.assert_array_equal(batch, original)
    np.testing.assert_array_equal(layer.weights, weights)
    np.testing.assert_array_equal(layer.biases, [0.0])
