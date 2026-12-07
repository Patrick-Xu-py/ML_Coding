import torch


def regression_step(model, x, target, optimizer):
    """Take one optimizer step on the mean squared error and return the loss."""
    optimizer.zero_grad()
    prediction = model(x)
    loss = (prediction - target).square().mean()
    loss.backward()
    optimizer.step()
    return loss.item()
