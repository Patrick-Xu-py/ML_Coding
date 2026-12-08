Split each spatial axis in two: `img.reshape(H // p, p, W // p, p)`. Name the four axes before you go on.

---

Swap the two middle axes with `.transpose(0, 2, 1, 3)` so the two patch axes come first and the two pixel axes come last. Then merge each pair with `.reshape(-1, p * p)`.
