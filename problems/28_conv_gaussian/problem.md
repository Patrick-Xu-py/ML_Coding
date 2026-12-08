# 28 · Conv2d and Gaussian image filtering
<!-- lib: numpy | minutes: 25 | level: 3 -->

Implement `conv2d(x, weight, bias, stride=1, padding=0)` in NumPy. Inputs are floating point, with x shaped (N, Cin, H, W), weight shaped (Cout, Cin, Kh, Kw), and bias shaped (Cout,). Compute cross-correlation in the deep-learning convention, preserving the kernel orientation. Use symmetric zero padding and a positive integer stride in both dimensions. Kernels fit the padded input. Output height is 1 + floor((H + 2*padding - Kh)/stride), with the analogous formula for width.

Implement `gaussian_kernel(size, sigma)` for odd positive size and positive sigma. Sample a centered isotropic Gaussian on a square grid and normalize the sum to one. Implement `gaussian_blur(image, size, sigma)` on a 2-D image with zero padding so the result has the same shape.

**Hand check.** For an image row [1, 3, 2] and a one-row kernel [-1, 1], stride 1 and zero bias give [2, -1]. A bright pixel at the center of an otherwise black image reveals the blur kernel directly.

**Follow-up.** Explain how to express the patch contraction as matrix multiplication. Why can Gaussian blur also be computed by two one-dimensional filters?
