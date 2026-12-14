"""Certificates for exact linear algebra on rounded arrays. No trained weights."""
import numpy as np


def _centered(pair, ridge):
    G, D = pair
    if not (np.isfinite(G).all() and np.isfinite(D).all() and G[0,0] > 0):
        raise ValueError("Invalid moments")
    G = (G + G.T)/2
    mass = G[0,0]
    m, y = G[1:,0]/mass, D[0]/mass
    C = G[1:,1:] - mass*np.outer(m,m)
    B = D[1:] - mass*np.outer(m,y)
    # If this block is PSD, then C+ridge*I >= ridge/2*I and
    # ||(C+ridge*I)^(-1) B||_2 <= sqrt(2*c/ridge).
    c = 1./D.shape[1] + 1.e-8
    H = np.block([[C + .5*ridge*np.eye(len(m)), B],
                  [B.T, c*np.eye(D.shape[1])]])
    L = np.linalg.cholesky(H)
    residual = np.linalg.norm(L@L.T - H, "fro")
    # Use an explicit cushion rather than treating factorization as exact.
    eps = 1.e-10
    if residual >= eps:
        raise ArithmeticError("PSD residual is too large for the cushion")
    return C, B, m, y, np.sqrt((c+eps)/(.5*ridge-eps)), float(residual)


def sensitivity(first, second, probes, ridge=.001):
    """Bound solution and probe discrepancies without solving either system.

    Bounds use operator norms dominated by Frobenius norms and a numerical
    PSD check. They are not measurements or formal interval arithmetic.
    """
    if ridge <= 2.e-10:
        raise ValueError("Ridge is too small for the certificate")
    C1,B1,m1,y1,_,e1 = _centered(first, ridge)
    C2,B2,m2,y2,u,e2 = _centered(second, ridge)
    slopes = (np.linalg.norm(B1-B2) + np.linalg.norm(C1-C2)*u)/(.5*ridge-1.e-10)
    shift = np.linalg.norm(y1-y2) + np.linalg.norm(m1-m2)*u
    intercept = shift + np.linalg.norm(m1)*slopes
    radius = np.linalg.norm(probes[:,1:]-m1, axis=1).max()
    if not (np.all(probes[:,0] == 1) and np.isfinite(radius)):
        raise ValueError("Expected lifted probes with a unit intercept")
    return dict(max_abs_G=float(np.max(np.abs(first[0]-second[0]))),
                max_abs_D=float(np.max(np.abs(first[1]-second[1]))),
                coefficient_diff_upper=float(max(slopes,intercept)),
                probe_score_diff_upper=float(shift+radius*slopes),
                psd_factor_residual=float(max(e1,e2)))
