# Architecture and milestone acceptance

Keep dependencies pointing inward. The NumPy package owns tensors, layers and sequential execution. Experiments consume the public API. A FastAPI service will own bounded training jobs, model files and event streams. The React client will consume predictions and events from that service. Keep dataset acquisition and scikit-learn outside the core.

| Phase | Implementation and acceptance evidence |
| --- | --- |
| 1 · Foundation | Install a Python 3.11+ package, reproduce seeded Dense weights, check a hand-calculated batch and compose stable activations. |
| 2 · Backpropagation | Implement MSE, MAE, binary and categorical cross-entropy. Compare input, weight and bias derivatives to central differences, including coupled softmax outputs. |
| 3 · Training | Verify one- and multi-step updates for five optimizers, implement shuffled mini-batches, evaluation, schedules and history. A hidden-layer model must classify all four XOR inputs. |
| 4 · Regularization and persistence | Check He and Xavier variance, L1/L2 gradients, dropout expectation and identity at inference. Validate early stopping, callback order and JSON/NPZ prediction round trips. |
| 5 · Research | Run XOR, spiral, moons, MNIST, regression, optimizer, initializer and overfitting experiments. Preserve split indices, seeds, environment, hyperparameters and per-run metrics. Generate charts and aggregate mean and standard deviation from those records. |
| 6 · API | Test validation, job limits, cancellation, persistence, prediction, evaluation and streamed progress while the API remains responsive. |
| 7 · Playground | Exercise network editing and controls, inspect real weights and activations, loss, gradients, decision boundaries and confusion matrices. Compare optimizers on matching splits and predict canvas digits with the trained MNIST artifact. Check both themes and mobile layout. |
| 8 · Quality | CI installs the wheel, runs Ruff, mypy, tests and coverage, and builds the frontend. Verify a CPU-only Compose deployment. Target at least 90% measured core coverage. |
| 9 · Documentation | Reproduce the quick start, trace every reported metric to a recorded run, verify screenshots and citations. Review math derivations, research report, contribution guide and third-party licenses. |

## Engineering risks

- Unintended broadcasting can give credible but incorrect gradients. Enforce batch-first shapes and test non-square matrices. Specify the loss reduction once.
- Exponentials can overflow. Exercise extreme logits and work in log space for fused classification losses.
- Data leakage can inflate test scores. Split before fitting preprocessing, select configurations on validation data and reserve the test set for final reporting.
- Shared random state can invalidate optimizer comparisons. Use explicit generators and identical initial parameters, splits and batch schedules.
- Session growth and event streams can exhaust server memory. Bound models, jobs and retained history. Test pause, cancellation and disconnects.
- MNIST drawings and training images can differ in scale and polarity. Share the preprocessing path and verify it with reference images.
