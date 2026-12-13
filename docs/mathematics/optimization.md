# From gradients to updates

For a parameter vector $w$ and mini-batch gradient $g$, the first-order change in loss from an update $u$ is approximately $g^T u$. Choosing $u=-\eta g$ makes the approximation $-\eta\|g\|^2$, which is negative for a positive rate and nonzero gradient. Large steps can invalidate this local approximation. Each batch already contributes a mean gradient, including the final short batch.

All implemented optimizers subtract the learning rate times a direction. Products, powers and divisions below operate elementwise. State starts at zero separately for each weight and bias array.

| Rule | State and direction | Rationale |
| --- | --- | --- |
| SGD | $d=g$ | Follow the current gradient. |
| Momentum | $v_t=\mu v_{t-1}+g_t$, $d=v_t$ | Persistent signs accumulate while alternating signs cancel. |
| AdaGrad | $s_t=s_{t-1}+g_t^2$, $d=g_t/(\sqrt{s_t}+\epsilon)$ | Frequently large gradients shrink future steps along that coordinate. |
| RMSProp | $s_t=\rho s_{t-1}+(1-\rho)g_t^2$, $d=g_t/(\sqrt{s_t}+\epsilon)$ | Forget old squared gradients to prevent the denominator from growing indefinitely. |
| Adam | $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$ | Divide a smoothed gradient by its smoothed root mean square after bias correction. |

For a constant gradient, expanding the first Adam recurrence gives a geometric sum with total weight $1-\beta_1^t$. Divide by that weight to recover the constant. Apply the same reasoning to the second moment. The resulting direction is

$$
d_t=\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
$$

Count one step per mini-batch across all parameters. With gradients 2 and −1 and both decay factors set to 0.5, the first corrected moments are 2 and 4. The first direction is approximately 1. On step two the first moment is $0.5(1)+0.5(-1)=0$, so the update vanishes. For the same two gradients, SGD directions are 2 and −1, Momentum directions are 2 and 0, AdaGrad directions are approximately 1 and −0.447, and RMSProp directions are approximately 1.414 and −0.816. See the [two-step checks](../../tests/test_optimizers.py).

Updates cost linear time in the number of parameters. Adam retains two arrays per parameter tensor. The implementation stages changes before writing them to avoid partial updates when a gradient fails validation.

## Why XOR needs a hidden layer

A linear classifier predicting zero at (0,0) requires $b<0$. Predicting one at both (1,0) and (0,1) requires $w_1,w_2\ge -b$. Then $w_1+w_2+b\ge -b>0$, contradicting the zero label at (1,1). Hidden nonlinear units allow different responses in different parts of the plane. Near zero, tanh behaves almost linearly. The measured sensitivity to the initial scale motivates testing initialization strategies in later experiments.
