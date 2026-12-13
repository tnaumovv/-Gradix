"""Compare linear and nonlinear classifiers on the complete XOR truth table."""

import json
from pathlib import Path

import numpy as np

from nnfs import Sequential
from nnfs.activations import Sigmoid, Tanh
from nnfs.layers import Dense
from nnfs.losses import BinaryCrossEntropy
from nnfs.optimizers import Adam

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([0, 1, 1, 0])
SEEDS = (7, 19, 42)
EPOCHS = 300
RATE = 0.03
BATCH = 2


def run(seed: int, hidden: bool, std: float) -> dict[str, object]:
    model = (
        Sequential([Dense(2, 8, seed=seed), Tanh(), Dense(8, 1, seed=seed + 1)])
        if hidden
        else Sequential([Dense(2, 1, seed=seed)])
    )
    for layer in model.layers:
        if isinstance(layer, Dense):
            layer.weights *= std / 0.01
    model.compile(Adam(RATE), BinaryCrossEntropy(from_logits=True))
    initial = model.evaluate(X, Y)
    history = model.fit(X, Y, epochs=EPOCHS, batch_size=BATCH, seed=seed)
    probabilities = Sigmoid().forward(model.predict(X)).ravel()
    return {
        "seed": seed,
        "initial_std": std,
        "model": "tanh" if hidden else "linear",
        "initial_loss": initial["loss"],
        "loss": history["loss"][-1],
        "accuracy": history["accuracy"][-1],
        "probabilities": probabilities.tolist(),
        "first_perfect_epoch": next(
            (i for i, a in enumerate(history["accuracy"], 1) if a == 1), None
        ),
    }


if __name__ == "__main__":
    runs = [
        run(seed, hidden, std)
        for std in (0.01, 0.5)
        for hidden in (False, True)
        for seed in SEEDS
    ]
    result = {"epochs": EPOCHS, "batch_size": BATCH, "adam_rate": RATE, "runs": runs}
    path = Path(__file__).resolve().parents[1] / "results" / "xor.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in runs:
        print(row)
