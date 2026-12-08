import math
import numpy as np


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, no_decay=()):
        raise NotImplementedError

    def step(self, grads):
        raise NotImplementedError



def lr_at(step, max_lr, warmup_steps, total_steps, min_lr=0.0):
    raise NotImplementedError
