"""NTL-R11A, FP64 moment algebra. No I/O, data loaders, jobs, or model fitting.

Inputs are in-memory tensors in canonical class order, with complete prompts
already sorted within source. Nothing in this module opens a dataset.
"""
import numpy as np


def numeric(x, ndim):
    x = np.asarray(x)
    if x.ndim != ndim or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError("Expected a finite, real, numeric tensor")
    return x.astype(np.float64, copy=False)


def lift(z, scale, q=24):
    """Fixed single-row map, vectorized over the leading row axis."""
    z = numeric(z, 2)
    n, d = z.shape
    if not d or not 0 <= q <= d or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid scale or dimensions")
    i, j = np.triu_indices(q)
    v = z[:, :q] / scale
    quad = v[:, i] * v[:, j] * np.where(i == j, 1., np.sqrt(2.))
    return np.column_stack((np.ones(n), z / np.sqrt(d), quad))


def labels(y, k):
    return np.eye(k)[y] - 1. / k


def cross_gram(r, b):
    """E[CC.T] given the two centered, projected, scaled inputs."""
    R, H = r.T @ r / len(r), b.T @ b / len(b)
    i, j = np.triu_indices(R.shape[0])
    a = np.where(i == j, 1., np.sqrt(2.))
    def at(M, s, t):
        return M[s[:, None], t[None, :]]
    block = (at(R,i,i)*at(H,j,j) + at(R,i,j)*at(H,j,i)
             + at(R,j,i)*at(H,i,j) + at(R,j,j)*at(H,i,i))
    return block * a[:, None] * a[None, :]


def augmented(x, scale, q, arm):
    """Unit-mass product of residual endpoints and independent means."""
    x = numeric(x, 3)
    t, k, d = x.shape
    if not t or k < 2 or arm not in ("LS", "Qpost", "Qfake", "Qswap"):
        raise ValueError("Expected complete blocks and a transport arm")
    if (arm == "LS") != (q == 0):
        raise ValueError("Only LS transports linear coordinates")
    y = labels(np.tile(np.arange(k), t), k)
    if arm in ("LS", "Qpost"):
        # Form mapped residuals independently of both original and Qswap G.
        f = lift(x.reshape(-1, d), scale, q).reshape(t, k, -1)
        h = f.mean(1)
        a = (f - h[:, None]).reshape(t*k, -1)
        return a.T @ a / (t*k) + h.T @ h / t, a.T @ y / (t*k)
    if arm == "Qfake":
        cols = np.arange(k)
        x = x[(np.arange(t)[:, None] + cols) % t, cols]
    h = x.mean(1)
    m = h.mean(0, keepdims=True)
    r = (x - h[:, None]).reshape(-1, d)
    b = h - m
    f0 = lift(m, scale, q)
    A = lift(m + r, scale, q) - f0
    B = lift(h, scale, q) - f0
    mu = f0 + A.mean(0) + B.mean(0)
    A -= A.mean(0)
    B -= B.mean(0)
    G = mu.T @ mu + A.T @ A / (t*k) + B.T @ B / t
    G[1+d:, 1+d:] += cross_gram(r[:, :q]/scale, b[:, :q]/scale)
    return G, A.T @ y / (t*k)


def masses(t_official, t_p1, p2_labels, k):
    """D2 weights for complete tensor rows and individual P2 rows."""
    y = np.asarray(p2_labels)
    if (min(t_official, t_p1) < 1 or k < 2 or y.ndim != 1 or
            y.dtype.kind not in "iu" or (y < 0).any() or (y >= k).any()):
        raise ValueError("Invalid source sizes or P2 class indices")
    external = 1. / (3*k*(t_p1 + np.bincount(y.astype(int), minlength=k)))
    return (np.full((t_official, k), 2./(3*k*t_official)),
            np.broadcast_to(external, (t_p1, k)), external[y])


def blocks(official, p1, p2, p2_labels, q=24):
    """Return named (G,D) pairs and a frozen RMS. No Cartesian products."""
    a, b, c = numeric(official, 3), numeric(p1, 3), numeric(p2, 2)
    t, k, d = a.shape
    if (b.shape[1:] != (k, d) or c.shape != (len(p2_labels), d) or
            not 1 <= q <= d):
        raise ValueError("Mismatched dimensions")
    wa, wb, wc = masses(t, len(b), p2_labels, k)
    norm2 = sum(np.sum(x[:, :, :q]**2) for x in (a,b)) / ((t+len(b))*k)
    scale = float(np.sqrt(norm2))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Degenerate complete-source scale")
    result = {}
    for dim, original, arms in [(0, "L0", ["LS"]), (q, "Q0", ["Qpost","Qfake","Qswap"])]:
        fc = lift(c, scale, dim)
        # P2 never contributes a center, a donor or a scale observation.
        Gc = fc.T @ (wc[:, None]*fc)
        Dc = fc.T @ (wc[:, None]*labels(np.asarray(p2_labels), k))
        for name in [original] + arms:
            G, D = Gc.copy(), Dc.copy()
            for x, w in ((a,wa), (b,wb)):
                moved = 0. if name == original else .5*float(w.min())
                kept = (w.reshape(-1) - moved)[:, None]
                f = lift(x.reshape(-1, d), scale, dim)
                y = labels(np.tile(np.arange(k), len(x)), k)
                G += f.T @ (kept*f)
                D += f.T @ (kept*y)
                if moved:
                    g, rhs = augmented(x, scale, dim, name)
                    G += moved * w.size * g
                    D += moved * w.size * rhs
            result[name] = ((G+G.T)*.5, D)
    result["Qkeep"] = (result["Qswap"][0].copy(), result["Q0"][1].copy())
    return result, scale
