import math

import torch
import torch.nn as nn
from _t import close, finite, shape


def _ref_attention(q, k, v, mask=None):
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    a = torch.softmax(s, dim=-1)
    return a @ v, a


def _oracle(m, x, mask=None):
    """nn.MultiheadAttention loaded with the weights of the solution module."""
    mha = nn.MultiheadAttention(m.d_model, m.n_heads, batch_first=True)
    with torch.no_grad():
        mha.in_proj_weight.copy_(torch.cat([m.q_proj.weight, m.k_proj.weight, m.v_proj.weight]))
        mha.in_proj_bias.copy_(torch.cat([m.q_proj.bias, m.k_proj.bias, m.v_proj.bias]))
        mha.out_proj.weight.copy_(m.out_proj.weight)
        mha.out_proj.bias.copy_(m.out_proj.bias)
    attn_mask = None
    if mask is not None:
        attn_mask = ~mask                                # torch convention: True = NOT allowed
        if attn_mask.dim() == 3:
            attn_mask = attn_mask.repeat_interleave(m.n_heads, dim=0)
    return mha(x, x, x, attn_mask=attn_mask, need_weights=False)[0]


def test_attention_values(sol):
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    res = sol.scaled_dot_product_attention(q, k, v)
    assert isinstance(res, tuple) and len(res) == 2, "return a tuple (output, attn)"
    out, attn = res
    want_out, want_attn = _ref_attention(q, k, v)
    shape(out, (2, 5, 8), "output")
    shape(attn, (2, 5, 5), "attn")
    close(attn.sum(dim=-1), torch.ones(2, 5), "attention rows sum to 1")
    close(attn, want_attn, "attn (scaled by sqrt(d)?)")
    close(out, want_out, "output")


def test_attention_cross_shapes(sol):
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 2, 4, 16), torch.randn(3, 2, 7, 16), torch.randn(3, 2, 7, 5)
    out, attn = sol.scaled_dot_product_attention(q, k, v)
    shape(out, (3, 2, 4, 5), "output for Tq=4, Tk=7, dv=5 with two leading dims")
    shape(attn, (3, 2, 4, 7), "attn")
    close(out, _ref_attention(q, k, v)[0], "output")


def test_attention_mask(sol):
    torch.manual_seed(2)
    q, k, v = torch.randn(2, 4, 8), torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    out, attn = sol.scaled_dot_product_attention(q, k, v, mask=mask)
    finite(out, "output with causal mask")
    assert torch.all(attn[:, ~mask] == 0), "attention on masked positions must be exactly 0 (fill with -inf before softmax)"
    close(attn.sum(dim=-1), torch.ones(2, 4), "rows still sum to 1 under a mask")
    close(out, _ref_attention(q, k, v, mask)[0], "output with causal mask")
    close(out[:, 0], v[:, 0], "position 0 can only see itself, so its output is v[0]")


def test_mhsa_matches_reference(sol):
    torch.manual_seed(3)
    for n_heads in (1, 4):
        m = sol.MultiHeadSelfAttention(16, n_heads)
        x = torch.randn(2, 6, 16)
        out = m(x)
        shape(out, (2, 6, 16), "output (n_heads=%d)" % n_heads)
        close(out, _oracle(m, x), "output vs. nn.MultiheadAttention with your weights (n_heads=%d)" % n_heads, rtol=1e-4, atol=1e-5)


def test_mhsa_causal_mask(sol):
    torch.manual_seed(4)
    m = sol.MultiHeadSelfAttention(16, 4)
    x = torch.randn(2, 6, 16)
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    out = m(x, mask=mask)
    close(out, _oracle(m, x, mask), "output with a (T, T) causal mask", rtol=1e-4, atol=1e-5)
    x2 = x.clone()
    x2[:, 4:] = torch.randn(2, 2, 16)                   # change the future
    out2 = m(x2, mask=mask)
    close(out2[:, :4], out[:, :4], "causality: changing tokens 4-5 must not change outputs 0-3", atol=1e-6)


def test_mhsa_batch_mask(sol):
    torch.manual_seed(5)
    m = sol.MultiHeadSelfAttention(16, 4)
    x = torch.randn(2, 5, 16)
    valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)   # example 0 has 2 pad tokens
    mask = valid[:, None, :].expand(2, 5, 5).clone()   # (B, T, T): nobody attends to padding
    out = m(x, mask=mask)
    close(out, _oracle(m, x, mask), "output with a (B, T, T) padding mask (must broadcast over heads)", rtol=1e-4, atol=1e-5)
    x2 = x.clone()
    x2[0, 3:] = 99.0
    out2 = m(x2, mask=mask)
    close(out2[0, :3], out[0, :3], "padding content must not influence the real tokens", atol=1e-5)


def test_mhsa_gradients_flow(sol):
    torch.manual_seed(6)
    m = sol.MultiHeadSelfAttention(8, 2)
    m(torch.randn(2, 3, 8)).sum().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, "no gradient reached %s" % name
