"""Small exhaustive oracle for the R11A pairing laws."""

from itertools import permutations, product

import numpy as np


def enumerate_laws(x, rho=0.5):
    """Enumerate the three specified pairing laws and their second moments.

    Args:
        x: Float-convertible array with shape ``(3, 3, 2)`` (T=3, K=3, p=2).
        rho: Mixture weight in ``[0, 1]`` for transferred rows.

    Returns:
        A dict mapping ``true``, ``independent``, and ``distinct`` to float64
        arrays of shapes ``(1, 3, 2, 2)``, ``(216, 3, 2, 2)``, and
        ``(6, 3, 2, 2)``, respectively.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (3, 3, 2):
        raise ValueError("x must have shape (3, 3, 2)")
    rho = float(rho)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")

    T, K = 3, 3

    def second_moment(y):
        h = np.empty((T, 2), dtype=np.float64)
        for t in range(T):
            h[t] = (y[t, 0] + y[t, 1] + y[t, 2]) / K

        M = np.zeros((K, 2, 2), dtype=np.float64)
        raw_weight = (1.0 - rho) / T
        transfer_weight = rho / (T * T)
        for t in range(T):
            for c in range(K):
                raw = y[t, c]
                M[c] += raw_weight * np.outer(raw, raw)
                for u in range(T):
                    transferred = raw - h[t] + h[u]
                    M[c] += transfer_weight * np.outer(transferred, transferred)
        return M

    true = np.stack((second_moment(x),), axis=0)

    class_permutations = tuple(permutations(range(T)))
    independent_results = []
    for class_orders in product(class_permutations, repeat=K):
        y = np.empty_like(x)
        for c in range(K):
            for t in range(T):
                y[t, c] = x[class_orders[c][t], c]
        independent_results.append(second_moment(y))
    independent = np.stack(independent_results, axis=0)

    distinct_results = []
    for shifts in permutations(range(T)):
        y = np.empty_like(x)
        for c in range(K):
            for t in range(T):
                y[t, c] = x[(t + shifts[c]) % T, c]
        distinct_results.append(second_moment(y))
    distinct = np.stack(distinct_results, axis=0)

    return {
        "true": true,
        "independent": independent,
        "distinct": distinct,
    }
