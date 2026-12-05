# Differentiating a batch

A backward pass answers a sensitivity question. If one parameter increases slightly and everything else stays fixed, how fast does the scalar loss change? Keep parameters fixed between the forward and backward passes.

## Dense and the chain rule

Let $Z=XW+b$ with shapes $(B,d)$, $(d,h)$ and $(h,)$ for the inputs, weights and bias. The incoming matrix $G$ contains one partial derivative $\partial L/\partial Z_{ij}$ per output. Changing $W_{kj}$ changes $Z_{ij}$ at rate $X_{ik}$ for every example $i$. Multiply by each downstream sensitivity and sum those contributions. A bias changes each example's corresponding output at rate one. An input feature influences every output unit through its corresponding weight.

$$
\nabla_W L=X^T G,\qquad \nabla_b L=\sum_i G_{i,:},\qquad \nabla_X L=G W^T.
$$

Dense stores the first two results in `dweights` and `dbiases` and returns the third. Each matrix multiplication costs $O(Bdh)$. The loss already accounts for the batch reduction.

For one neuron with $x=2$, $w=3$, $b=1$ and target $5$, the prediction is $7$ and squared error is $4$. The local loss derivative is $2(7-5)=4$. Consequently $dL/dw=2\times4=8$, $dL/db=4$ and $dL/dx=3\times4=12$. A small decrease in the weight should lower the loss.

## Activation derivatives

For an elementwise function, $dL/dx=G f'(x)$. Linear passes the gradient through. ReLU passes it at positive inputs and chooses zero at zero. Leaky ReLU scales it by the configured slope for negative inputs and uses one at zero. Differentiating the sigmoid quotient gives $s(1-s)$ for output $s$. The tanh derivative is $1-t^2$ for output $t$.

For softmax, differentiating the shared denominator yields $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$. Contracting with the incoming row $g$ gives $p_j(g_j-\sum_i g_i p_i)$. This takes linear time per row and avoids constructing a square Jacobian. At $p=(0.5,0.5)$ and $g=(1,0)$ the result is $(0.25,-0.25)$. Increasing either logit changes both probabilities.

## Loss reductions

Let $N$ be the total number of predicted scalars and $B$ the number of rows. The first argument to each loss is the prediction. For single-output regression and binary classification a target vector of length B is also accepted.

| Objective | Scalar loss | Derivative with respect to predictions |
| --- | --- | --- |
| MSE | $\sum (p-y)^2/N$ | $2(p-y)/N$ by the power rule |
| MAE | $\sum \lvert p-y\rvert/N$ | $\mathrm{sign}(p-y)/N$ using zero at equality |
| Binary CE | $-\sum[y\log p+(1-y)\log(1-p)]/N$ | $[(1-y)/(1-p)-y/p]/N$ in the interior |
| Categorical CE | $-\sum_{ij}y_{ij}\log p_{ij}/B$ | $-y_{ij}/(Bp_{ij})$ in the interior |

Probability-mode cross-entropy floors each logarithm argument at $10^{-15}$ and gives that term zero derivative at or below the floor. Use logits for a strong gradient on a confidently wrong prediction. Binary logits mode combines sigmoid with cross-entropy. Multiplying the interior derivative by $p(1-p)$ gives $(p-y)/N$. Categorical logits mode computes log-softmax by shifting before exponentiation. Applying the softmax derivative to categorical loss gives $(p-y)/B$ for normalized targets. For classification pass either raw logits with `from_logits=True` or probabilities with the default loss. Categorical targets can be integer indices, one-hot rows or distributions.

## Numerical verification

For each coordinate $k$, evaluate the same scalar objective at $v+h e_k$ and $v-h e_k$, then divide the difference by $2h$. The leading truncation error is quadratic in $h$ at smooth points. Extremely small steps lose precision through subtraction. The tests use float64 and $h=10^{-5}$ away from kinks. To verify categorical probability derivatives on the simplex, perturb in directions whose components sum to zero.

The end-to-end check perturbs every input, weight and bias of a seeded Dense → Tanh → Dense → Softmax classifier. It compares the resulting change in categorical cross-entropy with the independently computed backward pass. Run it with `pytest -q tests/test_chain_rule.py`. This check costs two forward passes per coordinate, so it is intended for small diagnostic networks.
