Label each projected tensor before multiplying. Q has T rows per head. K and V each have S. Use the last dimension of the projected head to determine the scale.

---

Give the padding mask shape (B, 1, 1, S). For an empty source row, make the logits finite before taking softmax, then zero the invalid probabilities. Also check the final linear layer on an all-zero context vector.

---

The cache belongs to the caller. Split the forward pass at the point where K and V are ready. Return that pair from project_memory and use it as input to attend_projected. Only the query projection depends on the decoder chunk.
