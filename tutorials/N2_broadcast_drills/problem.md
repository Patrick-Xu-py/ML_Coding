# N2 · Broadcasting drills: predict, implement, defend
<!-- lib: numpy | minutes: 30 | level: 1 | skill: Broadcasting -->

N1 showed the rule. This lesson makes you use it until it is automatic, and then checks that your code works for the reason you think it does.

**The rule.** Write the two shapes one above the other with their **last** entries lined up. Walk from right to left. On each axis the two lengths must be equal, or one of them must be 1, and the 1 is stretched to match. An axis that is missing on the left counts as 1. Anything else raises `ValueError`. The result takes the larger length on every axis.

```text
(2, 3, 4)     (2, 3, 4)     (6, 1, 5)
   (3, 4)        (2, 3)     (1, 7, 5)
ok            raises        ok: (6, 7, 5)
```

In the middle case 4 meets 3, so NumPy raises. Lining the shapes up on the left would have hidden that. A one-dimensional array therefore always meets the **last** axis of the other operand. To make it meet a different axis, insert a 1 yourself with `None`.

## Part 1 · Predict

Fill in `PREDICT` in the editor **without running NumPy**. Each entry adds two arrays with the shapes in the comment. Write the result shape as a tuple, or `"error"` if NumPy raises. Do all twelve on paper first, then run the tests once.

## Part 2 · Implement

No loops, and no `np.tile`, `np.repeat` or `np.broadcast_to`. Each function is one or two lines.

| Function | Returns |
|---|---|
| `center_rows(X)` | `(N, D)` to `(N, D)`: every row minus its own mean |
| `outer_sum(a, b)` | `(N,)` and `(M,)` to `(N, M)`: `out[i, j] = a[i] + b[j]` |
| `add_time_bias(tokens, time_bias)` | `(B, T, D)` and `(T,)` to `(B, T, D)`: `out[b, t, d] = tokens[b, t, d] + time_bias[t]` |
| `length_mask(lengths, T)` | `(B,)` ints to `(B, T)` bool: `out[b, t]` is True when `t < lengths[b]` |
| `pair_mask(valid)` | `(B, T)` bool to `(B, T, T)` bool: `out[b, i, j]` is True when positions `i` and `j` of sequence `b` are both valid |

Above each line, write a comment with the two shapes aligned. The tests use square inputs on purpose (N equal to D, B equal to T). That is where a wrong axis runs without an error and returns the wrong numbers.

## Part 3 · Defend

Passing Part 2 does not prove you know why it passes. Fill in `FOLLOWUP`, again without running NumPy. Most answers are a shape tuple or `"error"`. A few are small nested lists of numbers and one is an integer; the comment next to each entry says which. These are the questions an interviewer asks right after you write the line.

A failing entry tells you it is wrong, not what the answer is. The log records which entries were wrong on each run, so say `review N2` in the Claude chat afterwards and Claude goes over the ones you missed.

**Say it out loud.** Answer these in the Ask Claude tab, a sentence or two each. They are checked when you ask for a review.

1. `X / np.linalg.norm(X, axis=1)` raises for a `(5, 3)` matrix and runs for a `(3, 3)` one. What does the `(3, 3)` call compute, and what test input would catch it?
2. Broadcasting does not copy the smaller array. So where does the memory go in `A[:, None, :] - B[None, :, :]`?
3. Your loss is a plausible number but the model does not learn. `pred` has shape `(N, 1)` and `y` has shape `(N,)`. What happened?

Practice next with pairwise comparisons in lesson N3 and the drills in [problem 00](/#00).
