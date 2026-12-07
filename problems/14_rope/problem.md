# 14 · Rotary position embeddings (RoPE)
<!-- lib: torch | minutes: 20 | level: 2 -->

Implement `apply_rope(x, positions, base=10000.0)`. A self-attention layer calls this function separately on Q and K and uses V directly. Use the **adjacent-pair** convention for the rotation.

- `x` is a floating-point tensor of shape `(B, H, T, D)`. The head dimension `D` is a positive even number.
- `positions` is an integer tensor on the same device as `x`. Shape `(T,)` gives every example the same positions. Shape `(B, T)` gives each example its own positions. Positions may start above zero and may contain gaps.
- At position `p`, rotate channels `2*i` and `2*i+1` together counterclockwise by `p * base**(-2*i/D)` radians, for `i = 0, ..., D/2 - 1`.
- Return a tensor with the same shape, dtype, and device as `x`. Gradients must flow back to `x`.

**Example.** For `D=4` and `base=100`, the two channel pairs at position 5 rotate by 5 radians and 0.5 radians respectively. At position 0, both rotation angles are zero.

**Follow-up.** Why does the dot product between a rotated query and a rotated key stay the same when you add the same offset to both positions?
