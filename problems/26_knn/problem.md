# 26 · K-nearest-neighbor classification
<!-- lib: numpy | minutes: 15 | level: 2 -->

Implement `knn_predict(X, y, queries, k)`. Each row of X is a labeled training point. Each query gets one integer prediction. Inputs are finite floating-point arrays of shapes (N, D) and (Q, D), and y is a length-N integer array. Assume 1 ≤ k ≤ N.

Select the k closest training points by Euclidean distance. Resolve equal distances at the cutoff in favor of the lower training row index. Predict the most frequent label among the selected neighbors. Resolve a tied vote in favor of the smaller label. Labels may be negative or nonconsecutive. Return shape (Q,), including when Q is zero.

For training coordinates [0, 2, 4] with labels [9, 3, 9], a query at 1 with k=1 chooses the first row and returns 9. With k=2 it sees labels 9 and 3 and returns 3. Compute distances in a batch and select neighbors without fully sorting all N distances for each query.

**Follow-up.** How would you preserve exact predictions when the full query-by-training distance matrix will not fit in memory?
