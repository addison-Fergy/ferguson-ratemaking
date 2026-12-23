"""Small dense linear algebra, so the core package needs no other library."""
from __future__ import annotations

from typing import Sequence

Matrix = list[list[float]]


def solve(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """x in a x = b, by Gauss-Jordan elimination with row and column scaling."""
    n = len(a)
    scale = [abs(a[i][i]) ** 0.5 or 1.0 for i in range(n)]
    m = [[a[i][j] / scale[i] / scale[j] for j in range(n)] + [v / scale[i] for v in b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        if abs(m[p][i]) < 1e-12:
            raise ValueError("the terms are not independent, so they cannot be told apart in this data")
        m[i], m[p] = m[p], m[i]
        top = m[i][i]
        m[i] = [v / top for v in m[i]]
        for r in range(n):
            if r != i and m[r][i]:
                k = m[r][i]
                m[r] = [x - k * y for x, y in zip(m[r], m[i])]
    return [[v / scale[i] for v in m[i][n:]] for i in range(n)]


def inverse(a: Sequence[Sequence[float]]) -> Matrix:
    n = len(a)
    return solve(a, [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])


def quadratic(v: Sequence[float], a: Sequence[Sequence[float]]) -> float:
    """v' a v"""
    return sum(v[i] * a[i][j] * v[j] for i in range(len(v)) for j in range(len(v)))
