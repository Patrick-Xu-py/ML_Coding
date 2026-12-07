# T6 · Trace one optimizer step
<!-- lib: torch | minutes: 12 | level: 1 -->

PyTorch records how a scalar loss depends on trainable parameters. Calling `backward()` adds derivatives to each parameter's `.grad`. The optimizer reads those gradients when you call `step()`.

```python
import torch

w = torch.nn.Parameter(torch.tensor(2.))
loss = (3 * w - 1).square()
loss.backward()
assert loss.item() == 25.
assert w.grad.item() == 30.
```

**Predict.** With plain SGD and a learning rate of 0.01, the next value of w would be `2 - 0.01 * 30 = 1.7`. Calling `backward()` alone leaves w at 2.

**Try it.** Implement `regression_step(model, x, target, optimizer)`. Clear previous gradients, predict with the model, and compute the mean squared error over all output entries. Prediction and target have the same shape. Backpropagate, update the parameters once, and return the loss from this forward pass as a Python float.

**Use it in practice.** Problem [09](/#09) generalizes the step to any loss function. Problem [13](/#13) repeats it to train a language model.
