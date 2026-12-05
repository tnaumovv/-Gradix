import numpy as np
import pytest
from gradient_checks import numerical_gradient

from nnfs.losses import (
    BinaryCrossEntropy,
    CategoricalCrossEntropy,
    MeanAbsoluteError,
    MeanSquaredError,
)


@pytest.mark.parametrize(
    "loss",
    [
        MeanSquaredError(),
        MeanAbsoluteError(),
        BinaryCrossEntropy(),
        BinaryCrossEntropy(from_logits=True),
    ],
)
def test_element_loss_gradient(loss):
    x = np.array([[0.24, 0.51], [0.7, 0.09]])
    y = np.array([[0, 1], [1, 0]])
    numerical = numerical_gradient(lambda p: loss.forward(p, y), x)
    np.testing.assert_allclose(loss.backward(x, y), numerical, atol=1e-8)
    with pytest.raises(ValueError):
        loss.forward(x, [0, 1])


def test_known_loss_values_and_mae_kink():
    assert MeanSquaredError().forward([[2, 4]], [[0, 1]]) == 6.5
    assert MeanAbsoluteError().forward([[2, 4]], [[0, 1]]) == 2.5
    np.testing.assert_equal(MeanAbsoluteError().backward([[1]], [[1]]), [[0]])
    assert BinaryCrossEntropy().forward([[0.75], [0.25]], [1, 0]) == pytest.approx(
        -np.log(0.75)
    )


@pytest.mark.parametrize(
    "y", [[2, 0], [[0, 0, 1], [1, 0, 0]], [[0, 0.2, 0.8], [0.6, 0.1, 0.3]]]
)
def test_categorical_gradients(y):
    x = np.array([[0.2, 0.3, 0.5], [0.7, 0.1, 0.2]])
    logits = np.log(x)
    fused = CategoricalCrossEntropy(from_logits=True)
    probs = CategoricalCrossEntropy()
    assert fused.forward(logits, y) == pytest.approx(probs.forward(x, y))
    numerical = numerical_gradient(lambda z: fused.forward(z, y), logits)
    np.testing.assert_allclose(fused.backward(logits, y), numerical, atol=1e-9)
    # Perturb within each simplex so every input remains a probability distribution.
    direction = np.array([[1, -1, 0], [0, 1, -1]])
    delta = 1e-5 * direction
    directional = (probs.forward(x + delta, y) - probs.forward(x - delta, y)) / 2e-5
    assert (probs.backward(x, y) * direction).sum() == pytest.approx(directional)


def test_confidently_wrong_predictions():
    cce = CategoricalCrossEntropy(from_logits=True)
    assert cce.forward([[1000, -1000]], [1]) == 2000
    np.testing.assert_equal(cce.backward([[1000, -1000]], [1]), [[1, -1]])
    bce = BinaryCrossEntropy(from_logits=True)
    assert bce.forward([[-1000], [1000]], [1, 0]) == 1000
    np.testing.assert_equal(bce.backward([[-1000], [1000]], [1, 0]), [[-0.5], [0.5]])
    assert np.isfinite(BinaryCrossEntropy().forward([[0], [1]], [1, 0]))
    assert np.isfinite(CategoricalCrossEntropy().forward([[1, 0]], [1]))


@pytest.mark.parametrize(
    "loss,x,y",
    [
        (BinaryCrossEntropy(), [[1.2]], [0]),
        (BinaryCrossEntropy(), [[0.2]], [2]),
        (CategoricalCrossEntropy(), [[0.5, 0.2]], [0]),
        (CategoricalCrossEntropy(), [[1, 0]], [2]),
        (CategoricalCrossEntropy(), [[1, 0]], [-1]),
        (CategoricalCrossEntropy(), [[1, 0]], [0.5]),
        (CategoricalCrossEntropy(), [[1, 0]], [[0.2, 0.1]]),
    ],
)
def test_invalid_targets_or_predictions(loss, x, y):
    for method in (loss.forward, loss.backward):
        with pytest.raises(ValueError):
            method(x, y)
