import numpy as np
import pytest

from nnfs import Sequential
from nnfs.activations import Softmax
from nnfs.layers import Dense
from nnfs.losses import BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError
from nnfs.optimizers import SGD, Adam


def test_remainder_and_schedule():
    layer = Dense(1, 1)
    model = Sequential([layer])
    optimizer = SGD(0.1)
    model.compile(optimizer, MeanSquaredError())
    history = model.fit(
        [[0], [0], [0]], [1, 1, 2], epochs=1, batch_size=2, shuffle=False
    )
    assert layer.biases[0] == pytest.approx(0.2 + 0.2 * (2 - 0.2))
    assert optimizer.steps == 2
    assert history["loss"] == [model.evaluate([[0], [0], [0]], [1, 1, 2])["loss"]]


def test_reproducible_shuffle_and_validation_isolation():
    def run(validation, seed):
        model = Sequential([Dense(1, 2, seed=5), Softmax()])
        model.compile(Adam(0.02), CategoricalCrossEntropy())
        history = model.fit(
            [[1], [2], [3], [4], [5]],
            [0, 1, 0, 1, 1],
            epochs=3,
            batch_size=2,
            seed=seed,
            validation_data=validation,
            lr_schedule=lambda epoch, lr: lr * 0.5,
        )
        return model.predict([[1]]), history

    a, history = run(([[0]], [1]), 8)
    b, _ = run(None, 8)
    np.testing.assert_equal(a, b)
    assert not np.array_equal(a, run(None, 21)[0])
    assert history["learning_rate"] == [0.01, 0.005, 0.0025]
    assert len(history["val_accuracy"]) == len(history["val_loss"]) == 3


def test_before_update_validation():
    model = Sequential([Dense(1, 1)])
    with pytest.raises(RuntimeError):
        model.fit([[1]], [1])
    optimizer = SGD()
    model.compile(optimizer, BinaryCrossEntropy(from_logits=True))
    for kwargs in (
        {"batch_size": 0},
        {"epochs": True},
        {"validation_data": ([[1]], [2])},
    ):
        with pytest.raises(ValueError):
            model.fit([[1]], [1], **kwargs)
    with pytest.raises(ValueError):
        model.fit([[1], [2]], [0, 2], batch_size=1, shuffle=False)
    assert optimizer.steps == 0


def test_xor_convergence_and_epoch_callback():
    from nnfs.activations import Tanh

    first, last = Dense(2, 8, seed=7), Dense(8, 1, seed=8)
    first.weights *= 50
    last.weights *= 50
    model = Sequential([first, Tanh(), last])
    model.compile(Adam(0.03), BinaryCrossEntropy(from_logits=True))
    x = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 1, 0]
    events = []
    history = model.fit(
        x,
        y,
        epochs=300,
        batch_size=2,
        seed=7,
        callbacks=[lambda epoch, metrics: events.append((epoch, metrics))],
    )
    assert len(events) == 300
    assert events[-1][0] == 299
    assert events[-1][1]["loss"] == history["loss"][-1] < 0.02
    np.testing.assert_equal((model.predict(x).ravel() >= 0).astype(int), y)
