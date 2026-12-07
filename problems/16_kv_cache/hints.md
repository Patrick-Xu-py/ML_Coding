Sketch the two mask rows for P=3 and T=2. Each row has five columns, one for each cached or newly added key.

---

Concatenate along the time axis. Query indices start at zero within the new chunk, while key indices start at zero within the full sequence. Put both on the same timeline before comparing them.

---

The score tensor has shape (B, H, T, P+T). Return the attention outputs for those T queries along with the concatenated keys and values. Compare one full-sequence call with several shorter calls, especially at chunk boundaries.
