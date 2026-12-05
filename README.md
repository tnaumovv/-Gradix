# Gradix · Neural Network From Scratch

Gradix is a CPU-based educational deep learning framework for studying how numerical operations become a neural network. The current milestone implements forward inference and manual backpropagation in NumPy. You can inspect every weight and reproduce a prediction by hand.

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

## Verify locally

~~~sh
pytest --cov=nnfs --cov-report=term-missing
ruff check .
mypy src
~~~

## Project guide

- [Backpropagation, loss reductions and numerical checks](docs/mathematics/backpropagation.md)
- [Forward-pass mathematics and worked example](docs/mathematics/forward.md)
- [System architecture, risks and acceptance criteria for all nine phases](docs/architecture/roadmap.md)

Phase 3 will apply gradients with optimizers and mini-batch training. Benchmark measurements, the API and the interactive playground belong to later milestones.

Original code is distributed under the [MIT License](LICENSE). NumPy is a separately installed dependency with its own license.
