Write down which KV head each of six query heads uses when there are two KV heads. Splitting the six-head axis into (2, 3) gives you a KV-head index and an index within its group.

---

Reshape q to (B, Hkv, G, T, D), where G is the number of query heads per KV head. Insert a singleton group axis in k and v so they broadcast across G.

---

The last two score axes are query position and key position. Mask future keys before softmax and normalize over key positions. After aggregating the values, merge the two head axes.
