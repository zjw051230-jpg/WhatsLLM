"""R11A supplementary algebra. No data loading, regression or model inference."""
import numpy as np


def _second(x, y):
    return np.einsum("t...i,t...j->...ij", x, y) / len(x)


def _sym(a):
    return (a + np.swapaxes(a, -1, -2)) * 0.5


def _complete(x, rho):
    x = np.asarray(x, dtype=np.float64)
    if (x.ndim != 3 or min(x.shape[:2]) < 2 or x.shape[-1] < 1
            or not np.isfinite(x).all() or not 0 <= rho <= 1):
        raise ValueError("Need finite complete [T,K,q] and a common fraction in [0,1]")
    return x


def pairing_laws(x, rho=0.5):
    """Uncentered second moments per class under three pairing laws.

    The expectation for distinct shifts requires T>=K. Independent class
    permutations are uniform without replacement within each class.
    """
    x = _complete(x, rho)
    t, k, _ = x.shape
    orig = _second(x, x)
    centered = x - x.mean(0)
    v = _second(centered, centered)
    h = centered.mean(1, keepdims=True)
    b = _sym(_second(centered, h))
    true = orig - 2*rho*(b - b.mean(0))
    independent = orig - (2*rho/k)*(v - v.mean(0))
    out = dict(raw=orig, true=true, independent=independent)
    if t >= k:
        out['distinct'] = independent + (independent-true)/(t-1)
    return out


def pair_contrast(x, c, d, rho=0.5):
    """Exact projected pair terms, omitting all other sources and label weights."""
    x = _complete(x, rho)
    t, k, _ = x.shape
    if not (0 <= c < k and 0 <= d < k and c != d):
        raise ValueError("Expected two different valid class indices")
    z = x - x.mean(0)
    idx = [j for j in range(k) if j != c and j != d]
    v = _second(z, z)
    m = _second(x, x)
    raw = m[c]-m[d]
    self_term = -(2*rho/k)*(v[c]-v[d])
    peer_sum = z[:,idx].sum(1)
    peers = -(2*rho/k)*_sym(_second(z[:,c]-z[:,d],peer_sum))
    # E ||sym(X_i^T X_j/T)||_F^2 for independently permuted columns.
    u, w = v[c]+v[d], v[idx].sum(0)
    energy = (2*rho/k)**2 * (np.trace(u)*np.trace(w)+np.sum(u*w))/(2*(t-1))
    return dict(raw=raw, self_term=self_term, peers=peers, true=raw+self_term+peers,
                independent=raw+self_term, independent_pair_msd=float(energy))


def risk_estimate(a, b, r, rho=0.5):
    """Unbiased estimate of change in squared error for one FIXED scalar direction.

    Last axis indexes independent, identically distributed prompt groups.
    a=x_c-x_d, b=x_c+x_d, r=2*mean_j x_j. Leading axes index examples.
    No labels or fitted coordinates are estimated. This is not a BA estimate.
    """
    a,b,r = (np.asarray(arr, dtype=np.float64) for arr in (a,b,r))
    if (a.ndim < 1 or a.shape != b.shape or b.shape != r.shape or a.shape[-1] < 3
            or not all(np.isfinite(arr).all() for arr in (a,b,r)) or not 0 <= rho <= 1):
        raise ValueError("Need matched finite arrays with T>=3 and rho in [0,1]")
    t = a.shape[-1]
    ac = a-a.mean(-1, keepdims=True)
    rc = r-r.mean(-1, keepdims=True)
    cross = ac*rc
    total = cross.sum(-1, keepdims=True)
    # Centered cross sum on all but one prompt divided by (T-1)-1.
    loo = (total - (t/(t-1))*cross)/(t-2)
    correction = total[...,0]/t
    raw = (a*b).mean(-1)
    product = (a*b*loo).mean(-1)
    delta = (rho*correction)**2 - 2*rho*(raw*correction-(t-1)*product/t)
    return dict(raw=raw, moved=raw-rho*correction, risk_delta=delta)


def gaussian_case(t, eta, k=18, rho=0.5):
    """Analytic raw second-moment risk in the common-factor example."""
    if t < 3 or k < 2 or not np.isfinite(eta) or not 0 <= rho <= 1:
        raise ValueError("Invalid population or sample size")
    q = 4 + 4/k
    nu = t-1
    theta = 2*eta
    u = 2 + eta*eta
    c = u*q + theta**2
    base = (6*u+theta**2)/t
    variance_saving = nu/t**2 * (2*rho-rho**2)*c
    bias = -rho*(nu/t)*theta
    moved = base-variance_saving+bias**2
    den = 4*nu-3*(q+4)
    cutoff = (6*q/den)**0.5 if den > 0 else None
    return dict(T=t, eta=eta, raw_mse=base, mixed_mse=moved, bias=bias,
                variance_saved=variance_saving, mse_ratio=moved/base,
                break_even_abs_eta_at_half=cutoff)


def choice_ceiling(base, rescues, losses):
    """Oracle bound only for selecting one of two existing top-1 decisions."""
    return dict(secondary=base+rescues-losses, ceiling=base+rescues,
                max_losses_for_420=min(losses,base+rescues-420) if base+rescues>=420 else None,
                can_reach_423=bool(base+rescues>=423))
