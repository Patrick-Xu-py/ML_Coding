Write the two shapes on paper with their last entries lined up, then pad the shorter one with 1s on the left. A one-dimensional array always meets the last axis. For `p12`, write four columns: `(8, 1, 6, 1)` over `(1, 7, 1, 5)`.

---

Part 2, as aligned shapes. `center_rows`: `(N, D)` and `(N, 1)`, so keep the reduced axis. `outer_sum`: `(N, 1)` and `(1, M)`. `add_time_bias`: the bias must become `(T, 1)` to sit under `(B, T, D)`. `length_mask`: compare `np.arange(T)`, shaped `(1, T)`, with lengths shaped `(B, 1)`. `pair_mask`: `(B, T, 1)` and `(B, 1, T)`.

---

Part 3. In `f04` and `f08` a length-2 vector sits under a 2 x 2 block, so it lines up with the last axis whether or not that is what you meant. In `f14`, `(2, 1, 3)` sits over `(2, 3)`, which is padded to `(1, 2, 3)`. In `f17` the broadcast result has shape `(2, 3)`, and an in-place operation cannot grow `x`.
