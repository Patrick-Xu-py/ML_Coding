Start with a single pair. Rotating (1, 0) through an angle θ should give (cos θ, sin θ). Use this to check the sign of the rotation.

---

Take the even-indexed and odd-indexed channels along the last axis. Each slice has D/2 entries. The denominator in the frequency exponent is the full head dimension D.

---

Reshape shared positions to (1, T). For per-example positions, build angles of shape (B, 1, T, D/2). The singleton head axis broadcasts each angle across heads. Interleave the two rotated components to restore the original channel order.
