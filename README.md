# Gradix · Neural Network From Scratch

Gradix is a CPU-based educational deep learning framework for studying how numerical operations become a neural network. The current milestone supports inference, manual backpropagation and mini-batch training in NumPy. You can inspect every weight and reproduce a prediction by hand.

## Run locally

Python 3.11 or newer is required. From the repository root on macOS or Linux:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
~~~

~~~python
from nnfs import Sequential
from nnfs.activations import ReLU, Softmax
from nnfs.layers import Dense

model = Sequential([Dense(2, 4, seed=7), ReLU(), Dense(4, 3, seed=8), Softmax()])
probabilities = model.predict([[1.0, -0.5], [0.0, 2.0]])
print(probabilities)  # Two rows, each containing three probabilities
~~~

Each Dense layer samples weights from a zero-mean normal distribution with standard deviation 0.01 and starts with zero biases. Pass an explicit seed to reproduce its weights. The public operations accept finite, two-dimensional real numeric batches and use float64 internally. Predictions from initial weights have no learned class meaning.

## Compute gradients

~~~python
from nnfs.losses import CategoricalCrossEntropy

classifier = Dense(2, 3, seed=7)
network = Sequential([classifier])
loss = CategoricalCrossEntropy(from_logits=True)
targets = [2, 0]
logits = network.forward([[1.0, -0.5], [0.0, 2.0]])
value = loss.forward(logits, targets)
dx = network.backward(loss.backward(logits, targets))
print(value, dx.shape, classifier.dweights.shape, classifier.dbiases.shape)
~~~

Each training forward pass records the layer inputs for one backward pass. Inference via `predict` leaves this record intact. Gradients describe the most recent backward pass. Keep parameters fixed during the pair of calls. Training currently requires distinct Dense instances at each position.

## Train and evaluate

~~~python
from nnfs import Sequential
from nnfs.activations import Tanh
from nnfs.layers import Dense
from nnfs.losses import BinaryCrossEntropy
from nnfs.optimizers import Adam

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
first, last = Dense(2, 8, seed=7), Dense(8, 1, seed=8)
first.weights *= 50  # Set the initial standard deviation to 0.5 for XOR.
last.weights *= 50
model = Sequential([first, Tanh(), last])
model.compile(optimizer=Adam(learning_rate=0.03), loss=BinaryCrossEntropy(from_logits=True))
history = model.fit(x, y, epochs=300, batch_size=2, seed=7)
print(model.evaluate(x, y))
print((model.predict(x) >= 0).astype(int).ravel())
~~~

Use a dedicated optimizer per model. Repeated fits retain optimizer state. Each fit starts its own seeded shuffle sequence. The optional schedule receives the zero-based epoch and current learning rate before training that epoch. Callbacks receive the epoch index and a copy of the final metrics. Pass validation_data=(x_val, y_val) to record validation scores. Scoring uses a full forward pass on each dataset at epoch end, so memory use during evaluation scales with dataset size.

### XOR experiment

Run `python experiments/xor.py` to regenerate [all 12 runs](results/xor.json). Both models used Adam at 0.03, mini-batches of two, 300 epochs and seeds 7, 19 and 42. The table reports the mean and population standard deviation across seeds. These are training scores on the four truth-table rows. The larger scale was tried after the first runs stalled.

| Model | Initial weight SD | Accuracy | Binary cross-entropy |
| --- | ---: | ---: | ---: |
| Linear | 0.01 | 41.67% ± 11.79 pp | 0.693155 ± 0.000006 |
| Tanh, 8 units | 0.01 | 41.67% ± 11.79 pp | 0.693151 ± 0.000004 |
| Linear | 0.5 | 50% ± 0 pp | 0.693157 ± 0.000006 |
| Tanh, 8 units | 0.5 | 100% ± 0 pp | 0.006716 ± 0.000947 |

## Verify locally

~~~sh
pytest --cov=nnfs --cov-report=term-missing
ruff check .
mypy src
~~~

## Project guide

- [Optimization and the XOR derivation](docs/mathematics/optimization.md)

- [Backpropagation, loss reductions and numerical checks](docs/mathematics/backpropagation.md)
- [Forward-pass mathematics and worked example](docs/mathematics/forward.md)
- [System architecture, risks and acceptance criteria for all nine phases](docs/architecture/roadmap.md)

Phase 4 covers initialization, regularization and persistence. Benchmark measurements, the API and the interactive playground belong to later milestones.

Original code is distributed under the [MIT License](LICENSE). NumPy is a separately installed dependency with its own license.
