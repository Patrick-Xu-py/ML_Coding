Pad only the last two axes. Each output location contributes one patch per input channel.

---

sliding_window_view can expose Kh-by-Kw patches. Apply stride on the output-location axes, then sum over input channels and kernel coordinates.

---

Center coordinates at size // 2. Normalizing the kernel preserves brightness in the interior of a constant image.
