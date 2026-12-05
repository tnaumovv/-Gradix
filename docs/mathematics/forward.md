# From one neuron to a batch

A neuron with two inputs computes a weighted sum and adds a bias. For the first neuron below, the weights are 2 and 1. The input (2, −1) gives a weighted sum of 3. A bias of 1 moves its output to 4. Applying a threshold to the result gives a binary perceptron. A Dense layer returns the values before the activation.

$$
Z = XW + b, \qquad Z_{ij}=b_j+\sum_{k=1}^{d}X_{ik}W_{kj}.
$$

1. Each row of the input holds one example. Each column of the weight matrix describes one output neuron.
2. Multiply each feature by the matching weight, then sum over the feature index. This contracts the two axes of length d.
3. Add the same bias vector to every example. For B examples and h neurons the output shape is (B, h). The layer stores dh+h parameters and takes O(Bdh) arithmetic operations.

~~~python
import numpy as np

X = np.array([[2, -1], [0, 1]])
W = np.array([[2, 0, -1], [1, 3, 4]])
b = np.array([1, -1, 0])
Z = X @ W + b          # [[4, -4, -6], [2, 2, 4]]
A = np.maximum(Z, 0)   # [[4,  0,  0], [2, 2, 4]]
~~~

A single sample still needs a batch axis. A transposed square matrix can silently reverse the roles of input and output features. The tests use a rectangular weight matrix and independent hand-calculated outputs.

## Why insert an activation?

Two affine layers compose to another affine map because expanding the expression gives
$(XW_1+b_1)W_2+b_2=X(W_1W_2)+(b_1W_2+b_2)$.
ReLU changes the active subset of neurons when an input crosses zero, so the network can implement different affine maps in different regions.

| Function | Definition | Output on −2 |
| --- | --- | --- |
| Linear | $x$ | −2 |
| ReLU | $\max(0,x)$ | 0 |
| Leaky ReLU | $x$ for positive inputs, otherwise $\alpha x$ | −0.02 at α = 0.01 |
| Sigmoid | $1/(1+e^{-x})$ | ≈ 0.1192 |
| Tanh | $(e^x-e^{-x})/(e^x+e^{-x})$ | ≈ −0.9640 |

Sigmoid can overflow if evaluated directly for a large negative input. Multiplying numerator and denominator by $e^x$ gives $e^x/(1+e^x)$ on that branch. Both branches in the implementation compute their exponential using a nonpositive argument.

Softmax couples all classes in one example. For logits (1000, 1001), subtract 1001, exponentiate to get (0.3679, 1), then divide by 1.3679 to get (0.2689, 0.7311). Subtracting the same number from every logit multiplies numerator and denominator by the same factor, preserving the ratio. Normalizing over the batch axis would let unrelated examples influence one another. All six activations take O(Bh) time.
