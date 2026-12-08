Keep channel index 1 fixed. For (N, C, L), write down all coordinates sharing that channel and count them. The batch statistics have shape (C,).

---

For m observations, multiplying the population variance by m / (m − 1) gives the sample variance. Use the former in the training output and the latter for the running update. Check m before doing either update.

---

Branch on `self.training`. Update registered buffers in place under `torch.no_grad()`; use those buffers directly in evaluation. Reshape each channel vector to (1, C) or (1, C, 1) before broadcasting.
