class SparseVector:
    def __init__(self, dense):
        self.entries = {i: x for i, x in enumerate(dense) if x != 0}

    def dot(self, other):
        small, large = self.entries, other.entries
        if len(small) > len(large):
            small, large = large, small
        return sum(value * large.get(i, 0) for i, value in small.items())


def sparse_matmul(A, B):
    rows = [[(j, value) for j, value in enumerate(row) if value] for row in B]
    out = [[0] * len(B[0]) for _ in A]
    for i, row in enumerate(A):
        for shared, value in enumerate(row):
            if value:
                for j, other in rows[shared]:
                    out[i][j] += value * other
    return out
