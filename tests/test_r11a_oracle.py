"""Small, exhaustive NumPy reference for the R11A augmentation arms."""

import numpy as np


def _phi(z: np.ndarray, scale: np.float64, q: int) -> np.ndarray:
    """Build [1, z/sqrt(d), svec(z[:q] z[:q]^T / scale^2)]."""
    d = z.shape[0]
    result = np.empty(1 + d + q * (q + 1) // 2, dtype=np.float64)
    result[0] = np.float64(1.0)
    root_d = np.sqrt(np.float64(d))
    for j in range(d):
        result[1 + j] = z[j] / root_d

    scaled = z[:q] / scale
    index = 1 + d
    root_two = np.sqrt(np.float64(2.0))
    for i in range(q):
        for j in range(i, q):
            value = scaled[i] * scaled[j]
            if i != j:
                value *= root_two
            result[index] = value
            index += 1
    return result


def enumeration(x, scale, q, arm):
    """Return exhaustive augmented (G, D) for an R11A arm.

    The K class rows at each t form one group. For each (t, c), every u is
    enumerated as a donor group, including u == t. The feature and label
    moments are averaged over all resulting rows.
    """
    if not isinstance(x, np.ndarray) or not np.issubdtype(x.dtype, np.floating):
        raise TypeError("x must be a floating-point ndarray")
    if x.ndim != 3:
        raise ValueError("x must have shape (T, K, d)")

    T, K, d = x.shape
    if T < 1 or K < 1 or d < 1:
        raise ValueError("T, K, and d must be positive")
    if T * T * K > 10000:
        raise ValueError("T*T*K must not exceed 10000")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")

    scale64 = np.float64(scale)
    if not np.isfinite(scale64) or not scale64 > np.float64(0.0):
        raise ValueError("scale must be positive")
    if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)):
        raise TypeError("q must be an integer")
    q = int(q)
    if q < 0 or q > d:
        raise ValueError("q must be between 0 and d")

    arms = ("LS", "Qpost", "Qswap", "Qfake")
    if arm not in arms:
        raise ValueError("arm must be LS, Qpost, Qswap, or Qfake")
    if arm == "LS" and q != 0:
        raise ValueError("LS requires q=0")

    rows = np.asarray(x, dtype=np.float64)
    if arm == "Qfake":
        reordered = np.empty((T, K, d), dtype=np.float64)
        for t in range(T):
            for c in range(K):
                source_t = (t + c) % T
                for j in range(d):
                    reordered[t, c, j] = rows[source_t, c, j]
        rows = reordered

    if arm in ("LS", "Qpost"):
        p = 1 + d + q * (q + 1) // 2
        features = np.empty((T, K, p), dtype=np.float64)
        for t in range(T):
            for c in range(K):
                features[t, c] = _phi(rows[t, c], scale64, q)

        group_means = np.zeros((T, p), dtype=np.float64)
        for t in range(T):
            for c in range(K):
                for j in range(p):
                    group_means[t, j] += features[t, c, j]
            for j in range(p):
                group_means[t, j] /= np.float64(K)
    else:
        p = 1 + d + q * (q + 1) // 2
        group_means = np.zeros((T, d), dtype=np.float64)
        for t in range(T):
            for c in range(K):
                for j in range(d):
                    group_means[t, j] += rows[t, c, j]
            for j in range(d):
                group_means[t, j] /= np.float64(K)

    G = np.zeros((p, p), dtype=np.float64)
    D = np.zeros((p, K), dtype=np.float64)
    for t in range(T):
        for c in range(K):
            y = np.full(K, -np.float64(1.0) / np.float64(K), dtype=np.float64)
            y[c] += np.float64(1.0)
            for u in range(T):
                if arm in ("LS", "Qpost"):
                    mapped = features[t, c] - group_means[t] + group_means[u]
                else:
                    z = rows[t, c] - group_means[t] + group_means[u]
                    mapped = _phi(z, scale64, q)
                G += np.outer(mapped, mapped)
                D += np.outer(mapped, y)

    count = np.float64(T * T * K)
    G /= count
    D /= count
    return G, D
