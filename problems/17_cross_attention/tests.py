import math

import torch


def fixture(sol):
    torch.manual_seed(17)
    model = sol.MultiHeadCrossAttention(d_model=12, memory_dim=7, n_heads=3).double()
    query = torch.randn(2, 4, 12, dtype=torch.float64)
    memory = torch.randn(2, 5, 7, dtype=torch.float64)
    return model, query, memory


def oracle(model, query, memory, valid=None):
    """Attend to physically selected source rows, one example and head at a time."""
    q, k, v = model.q_proj(query), model.k_proj(memory), model.v_proj(memory)
    batch, steps, _ = query.shape
    source = memory.size(1)
    probs = query.new_zeros(batch, model.n_heads, steps, source)
    output = torch.zeros_like(query)
    for b in range(batch):
        indices = torch.arange(source) if valid is None else valid[b].nonzero().flatten()
        if indices.numel() == 0:
            continue
        heads = []
        for h in range(model.n_heads):
            channels = slice(h * model.d_head, (h + 1) * model.d_head)
            logits = q[b, :, channels] @ k[b, indices, channels].T
            weights = (logits / math.sqrt(model.d_head)).softmax(-1)
            probs[b, h][:, indices] = weights
            heads.append(weights @ v[b, indices, channels])
        output[b] = model.out_proj(torch.cat(heads, dim=-1))
    return output, probs


def check_pair(actual, expected):
    output, weights = actual
    torch.testing.assert_close(output, expected[0])
    torch.testing.assert_close(weights, expected[1])


def test_core_hand_example(sol):
    model = sol.MultiHeadCrossAttention(2, 2, 1)
    with torch.no_grad():
        for layer in (model.q_proj, model.k_proj, model.v_proj, model.out_proj):
            layer.weight.copy_(torch.eye(2))
            layer.bias.zero_()
    memory = torch.tensor([[[2., 0.], [50., 50.], [0., 4.]]])
    result = model(torch.zeros(1, 1, 2), memory, torch.tensor([[True, False, True]]))
    check_pair(result, (torch.tensor([[[1., 2.]]]), torch.tensor([[[[.5, 0., .5]]]])))


def test_core_rectangular_multihead(sol):
    model, query, memory = fixture(sol)
    check_pair(model(query, memory), oracle(model, query, memory))


def test_core_distinct_padding_per_example(sol):
    model, query, memory = fixture(sol)
    valid = torch.tensor([[True, False, True, False, True], [False, True, False, True, False]])
    check_pair(model(query, memory, valid), oracle(model, query, memory, valid))


def test_core_empty_source_and_backward(sol):
    model, query, memory = fixture(sol)
    with torch.no_grad():
        model.out_proj.bias.fill_(0.75)
    query.requires_grad_()
    memory.requires_grad_()
    valid = torch.tensor([[False] * 5, [True, True, False, False, True]])
    output, weights = model(query, memory, valid)
    check_pair((output, weights), oracle(model, query, memory, valid))
    assert torch.count_nonzero(output[0]) == 0 and torch.count_nonzero(weights[0]) == 0
    loss = output.square().sum() + weights.square().sum()
    loss.backward()
    for tensor in (query, memory, *model.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all(), "Check gradients for fully masked rows."
    assert torch.count_nonzero(memory.grad[~valid]) == 0


def test_cache_contains_projected_source_by_head(sol):
    model, _, memory = fixture(sol)
    keys, values = model.project_memory(memory)
    for cached, projected in ((keys, model.k_proj(memory)), (values, model.v_proj(memory))):
        want = projected.reshape(2, 5, 3, 4).transpose(1, 2)
        torch.testing.assert_close(cached, want)


def test_cache_reused_across_decoder_chunks(sol):
    model, query, memory = fixture(sol)
    valid = torch.tensor([[True, False, False, True, False], [False] * 5])
    expected = oracle(model, query, memory, valid)
    cache = model.project_memory(memory)
    before = tuple(t.clone() for t in cache)

    def unexpected_projection(layer, inputs):
        raise AssertionError("The source was already projected. Read K/V from the supplied cache.")

    handles = [layer.register_forward_pre_hook(unexpected_projection) for layer in (model.k_proj, model.v_proj)]
    try:
        first = model.attend_projected(query[:, :1], cache, valid)
        rest = model.attend_projected(query[:, 1:], cache, valid)
    finally:
        for handle in handles:
            handle.remove()
    check_pair((torch.cat((first[0], rest[0]), dim=1), torch.cat((first[1], rest[1]), dim=2)), expected)
    for tensor, original in zip(cache, before):
        torch.testing.assert_close(tensor, original)
