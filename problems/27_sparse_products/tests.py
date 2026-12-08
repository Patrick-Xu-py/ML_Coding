def test_sparse_overlap(sol):
    a, b = sol.SparseVector([0, 3, 0, -2]), sol.SparseVector([4, 0, 1, 5])
    assert a.dot(b) == b.dot(a) == -10
    assert a.dot(sol.SparseVector([1, 0, 1, 0])) == 0
    assert sol.SparseVector([]).dot(sol.SparseVector([])) == 0


def test_rectangular_product(sol):
    a = [[2, 0, -1], [0, 0, 0], [1, 0, 1]]
    b = [[3, 0, 2, 1], [0, 8, 0, 0], [3, 4, 0, -1]]
    assert sol.sparse_matmul(a, b) == [[3, -4, 4, 3], [0, 0, 0, 0], [6, 4, 2, 0]]


def test_accumulate_and_cancel(sol):
    assert sol.sparse_matmul([[1, -1], [2, 3]], [[1.5], [1.5]]) == [[0.0], [7.5]]
