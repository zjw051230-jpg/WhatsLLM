"""Prompt-deconfounding operators & matched-prompt fixed-effect objectives for NTL-R07.

All estimators fit strictly on outer-fold training data and expose a pure
single-passage inference interface (zero test-time prompt_id or batch stats).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


@dataclass
class PromptNuisanceWhitener:
    """Linear shrinkage nuisance-whitening operator: z(x) = (x - mean) @ transform_matrix.

    Fitted strictly on training fold balanced prompt groups so prompt/topic directions
    (high Sigma_prompt) are downweighted while author-discriminative within-prompt
    directions (Sigma_within) are preserved.
    """

    mean: np.ndarray
    transform_matrix: np.ndarray
    lambda_prompt: float
    lambda_ridge: float
    l2_normalize: bool
    n_balanced_prompts: int
    n_within_groups: int
    prompt_var_trace: float
    within_var_trace: float

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mean) @ self.transform_matrix
        if self.l2_normalize:
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            Z = Z / np.maximum(norms, 1e-8)
        return Z


def fit_prompt_nuisance_whitener(
    X_train: np.ndarray,
    prompt_keys: Sequence[str],
    y_idx: np.ndarray,
    source_groups: Sequence[str],
    *,
    num_classes: int = 18,
    lambda_prompt: float = 6.0,
    lambda_ridge: float = 0.05,
    official_weight: float = 2.0,
    l2_normalize: bool = True,
) -> PromptNuisanceWhitener:
    """Fit W_shrink = (Sigma_within + lambda_prompt * Sigma_prompt + lambda_ridge * I)^(-1/2).

    Crucially, Sigma_prompt is estimated ONLY from complete balanced num_classes-model
    training prompts (Official + P1) so incomplete P2 groups (missing OpenAI) NEVER
    confound topic covariance with class absence! P2 groups contribute ONLY to
    within-prompt centered residuals (x_pg - prompt_mean_p).
    """
    X = np.asarray(X_train, dtype=np.float64)
    n, d = X.shape
    pkeys = np.asarray(prompt_keys, dtype=object)
    src = np.asarray(source_groups, dtype=object)

    # Group indices by prompt_key
    groups: dict[str, list[int]] = {}
    for i, pk in enumerate(pkeys):
        groups.setdefault(str(pk), []).append(i)

    bal_means: list[np.ndarray] = []
    bal_weights: list[float] = []
    within_resids: list[np.ndarray] = []
    within_weights: list[float] = []

    for pk, idxs in groups.items():
        if len(idxs) < 2:
            continue
        Xg = X[idxs]
        yg = y_idx[idxs]
        g_mean = Xg.mean(axis=0)
        is_off = str(src[idxs[0]]) == "official"
        w_grp = official_weight if is_off else 1.0

        # Within-prompt centered residuals (topic a_p cancels identically!)
        res = Xg - g_mean
        within_resids.append(res)
        within_weights.append(np.full(len(idxs), w_grp / len(idxs), dtype=np.float64))

        # Only complete balanced prompt groups enter Sigma_prompt!
        if len(idxs) == num_classes and len(set(yg.tolist())) == num_classes:
            bal_means.append(g_mean)
            bal_weights.append(w_grp)

    if len(bal_means) < 2:
        raise ValueError(f"Need >= 2 balanced prompt groups for nuisance whitener, got {len(bal_means)}")

    M_bal = np.vstack(bal_means)  # (P_bal, d)
    w_bal = np.asarray(bal_weights, dtype=np.float64)
    w_bal = w_bal / w_bal.sum()
    grand_mean = (w_bal[:, None] * M_bal).sum(axis=0)
    M_centered = M_bal - grand_mean
    sigma_prompt = (M_centered * w_bal[:, None]).T @ M_centered

    R_all = np.vstack(within_resids)
    w_res = np.concatenate(within_weights)
    w_res = w_res / w_res.sum()
    sigma_within = (R_all * w_res[:, None]).T @ R_all

    # Scale-invariant ridge scaled by average within-group diagonal variance
    tr_within = float(np.trace(sigma_within))
    tr_prompt = float(np.trace(sigma_prompt))
    scale = max(tr_within / max(d, 1), 1e-8)

    M_cov = sigma_within + lambda_prompt * sigma_prompt + (lambda_ridge * scale) * np.eye(d, dtype=np.float64)
    M_cov = 0.5 * (M_cov + M_cov.T)
    eigvals, eigvecs = np.linalg.eigh(M_cov)
    floor = max(1e-6 * scale, 1e-10)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, floor))
    W_shrink = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

    return PromptNuisanceWhitener(
        mean=grand_mean,
        transform_matrix=W_shrink,
        lambda_prompt=float(lambda_prompt),
        lambda_ridge=float(lambda_ridge),
        l2_normalize=bool(l2_normalize),
        n_balanced_prompts=len(bal_means),
        n_within_groups=len(within_resids),
        prompt_var_trace=tr_prompt,
        within_var_trace=tr_within,
    )


def build_matched_prompt_pairs(
    y_idx: np.ndarray,
    prompt_keys: Sequence[str],
    source_groups: Sequence[str],
    *,
    official_to_external_ratio: float = 2.0,
    shuffle_pairs: bool = False,
    seed: int = 20261207,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build balanced within-prompt cross-author pairs (i_a, i_b, y_a, y_b, pair_weight).

    Applies exact inverse-pair-count balancing so every unordered class pair {a, b}
    contributes equal total mass (solving P2's zero-OpenAI asymmetry!) and maintains
    the 2:1 official:external weight ratio inside each unordered pair.

    When shuffle_pairs=True (matched falsification control), preserves the exact set
    of (y_a, y_b, weight) pairs while pairing row i_a with a row i_b of class y_b from
    a DIFFERENT prompt!
    """
    n = len(y_idx)
    pkeys = np.asarray(prompt_keys, dtype=object)
    src = np.asarray(source_groups, dtype=object)

    groups: dict[str, list[int]] = {}
    for i, pk in enumerate(pkeys):
        groups.setdefault(str(pk), []).append(i)

    raw_pairs: list[tuple[int, int, int, int, bool]] = []
    pair_off_counts: dict[tuple[int, int], int] = {}
    pair_ext_counts: dict[tuple[int, int], int] = {}

    for pk, idxs in groups.items():
        if len(idxs) < 2:
            continue
        is_off = str(src[idxs[0]]) == "official"
        # Sort by class index for deterministic canonical ordering
        sorted_idxs = sorted(idxs, key=lambda idx: (int(y_idx[idx]), idx))
        m = len(sorted_idxs)
        for p1_i in range(m):
            ia = sorted_idxs[p1_i]
            ya = int(y_idx[ia])
            for p2_i in range(p1_i + 1, m):
                ib = sorted_idxs[p2_i]
                yb = int(y_idx[ib])
                if ya == yb:
                    continue
                key = (ya, yb) if ya < yb else (yb, ya)
                raw_pairs.append((ia, ib, ya, yb, is_off))
                if is_off:
                    pair_off_counts[key] = pair_off_counts.get(key, 0) + 1
                else:
                    pair_ext_counts[key] = pair_ext_counts.get(key, 0) + 1

    if not raw_pairs:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, empty_i, empty_i, np.empty(0, dtype=np.float64)

    n_unique_pairs = len(set(pair_off_counts.keys()) | set(pair_ext_counts.keys()))
    ia_arr = np.empty(len(raw_pairs), dtype=np.int64)
    ib_arr = np.empty(len(raw_pairs), dtype=np.int64)
    ya_arr = np.empty(len(raw_pairs), dtype=np.int64)
    yb_arr = np.empty(len(raw_pairs), dtype=np.int64)
    w_arr = np.empty(len(raw_pairs), dtype=np.float64)

    off_share = official_to_external_ratio / (official_to_external_ratio + 1.0)
    ext_share = 1.0 / (official_to_external_ratio + 1.0)

    for idx_p, (ia, ib, ya, yb, is_off) in enumerate(raw_pairs):
        key = (ya, yb) if ya < yb else (yb, ya)
        n_off = pair_off_counts.get(key, 0)
        n_ext = pair_ext_counts.get(key, 0)
        if n_off > 0 and n_ext > 0:
            w = (off_share / n_off) if is_off else (ext_share / n_ext)
        elif n_off > 0:
            w = 1.0 / n_off
        else:
            w = 1.0 / n_ext
        ia_arr[idx_p] = ia
        ib_arr[idx_p] = ib
        ya_arr[idx_p] = ya
        yb_arr[idx_p] = yb
        w_arr[idx_p] = w / n_unique_pairs

    # Normalize total pair weight to 1.0
    w_arr /= max(float(w_arr.sum()), 1e-12)

    if shuffle_pairs:
        rng = np.random.default_rng(seed)
        # Pool of indices by (class, is_off) for mismatched-prompt resampling
        pools: dict[tuple[int, bool], np.ndarray] = {}
        for c in range(int(y_idx.max()) + 1):
            for is_o in (True, False):
                mask = (y_idx == c) & ((src == "official") == is_o)
                arr = np.flatnonzero(mask)
                if len(arr) > 0:
                    pools[(c, is_o)] = arr
        for idx_p in range(len(raw_pairs)):
            is_o = str(src[ia_arr[idx_p]]) == "official"
            pool = pools.get((int(yb_arr[idx_p]), is_o))
            if pool is None or len(pool) < 2:
                pool = np.flatnonzero(y_idx == yb_arr[idx_p])
            pk_a = str(pkeys[ia_arr[idx_p]])
            cand = pool[pkeys[pool] != pk_a]
            if len(cand) > 0:
                ib_arr[idx_p] = int(rng.choice(cand))

    return ia_arr, ib_arr, ya_arr, yb_arr, w_arr


def pairwise_fe_loss_and_grad(
    params: np.ndarray,
    X: np.ndarray,
    y_idx: np.ndarray,
    sample_weights: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    pair_weights: np.ndarray,
    *,
    num_classes: int,
    beta_pair: float,
    l2_reg: float,
) -> tuple[float, np.ndarray]:
    """Exact convex loss and analytic gradient for (1-beta)*CE + beta*MatchedPairwiseFE + 0.5*l2*||W||^2."""
    n, d = X.shape
    W = params[: num_classes * d].reshape(num_classes, d)
    b = params[num_classes * d :]

    # 1. Single-passage weighted Cross-Entropy
    sw = sample_weights / max(float(sample_weights.sum()), 1e-12)
    logits = X @ W.T + b[None, :]  # (n, C)
    lse = logsumexp(logits, axis=1)
    log_probs = logits - lse[:, None]
    probs = np.exp(log_probs)

    ce_loss = -float(np.sum(sw * log_probs[np.arange(n), y_idx]))
    diff_probs = probs.copy()
    diff_probs[np.arange(n), y_idx] -= 1.0
    diff_probs *= sw[:, None]

    grad_W_ce = diff_probs.T @ X  # (C, d)
    grad_b_ce = diff_probs.sum(axis=0)  # (C,)

    # 2. Matched-Prompt Pairwise Fixed-Effect Loss (exact double difference cancels a_p and b!)
    pair_loss = 0.0
    grad_W_pair = np.zeros_like(W)
    if beta_pair > 0.0 and len(ia) > 0:
        # m_k = (s_a(x_a) - s_b(x_a)) - (s_a(x_b) - s_b(x_b))
        # Using logits already computed: (logits[ia, ya] - logits[ia, yb]) - (logits[ib, ya] - logits[ib, yb])
        # Note: b_ya - b_yb cancels identically!
        m = (logits[ia, ya] - logits[ia, yb]) - (logits[ib, ya] - logits[ib, yb])
        # softplus(-m) = log(1 + exp(-m)) stably
        sp = np.logaddexp(0.0, -m)
        pair_loss = float(np.sum(pair_weights * sp))

        # Analytic gradient: d/dm softplus(-m) = -sigmoid(-m)
        # coeff_k = pair_weights_k * sigmoid(-m_k)
        # grad_W[ya] += -coeff_k * (X[ia] - X[ib])
        # grad_W[yb] += +coeff_k * (X[ia] - X[ib])
        # Vectorized via sparse class-indicator accumulation (zero huge (P, d) allocation!):
        coeff = pair_weights * expit(-m)
        # Accumulate per-sample class weights A[i, c] such that grad_W_pair = A.T @ X!
        # Wait: -coeff*(X[ia]-X[ib]) into row ya => A[ia, ya] -= coeff, A[ib, ya] += coeff
        #       +coeff*(X[ia]-X[ib]) into row yb => A[ia, yb] += coeff, A[ib, yb] -= coeff
        A = np.zeros((n, num_classes), dtype=np.float64)
        np.add.at(A, (ia, ya), -coeff)
        np.add.at(A, (ib, ya), +coeff)
        np.add.at(A, (ia, yb), +coeff)
        np.add.at(A, (ib, yb), -coeff)
        grad_W_pair = A.T @ X

    # 3. Combine with L2 regularization on W (not intercept b)
    total_loss = (1.0 - beta_pair) * ce_loss + beta_pair * pair_loss + 0.5 * l2_reg * float(np.sum(W * W))
    grad_W = (1.0 - beta_pair) * grad_W_ce + beta_pair * grad_W_pair + l2_reg * W
    grad_b = (1.0 - beta_pair) * grad_b_ce
    return total_loss, np.concatenate([grad_W.ravel(), grad_b])


@dataclass
class LinearPairwiseFEModel:
    """Single-passage linear classifier trained with CE + Matched-Prompt Fixed-Effect pairwise loss."""

    W: np.ndarray
    b: np.ndarray
    temperature: float
    num_classes: int
    beta_pair: float
    l2_reg: float
    n_pairs: int
    converged: bool
    n_iter: int

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) @ self.W.T + self.b[None, :]) / self.temperature

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


def fit_matched_pairwise_fe_linear(
    X_train: np.ndarray,
    y_idx: np.ndarray,
    prompt_keys: Sequence[str],
    source_groups: Sequence[str],
    sample_weights: np.ndarray,
    *,
    num_classes: int = 18,
    beta_pair: float = 0.5,
    l2_reg: float = 1e-3,
    max_iter: int = 350,
    shuffle_pairs: bool = False,
    seed: int = 20261207,
) -> LinearPairwiseFEModel:
    """Fit exact convex CE + Matched-Prompt Pairwise FE linear model via L-BFGS-B."""
    X = np.asarray(X_train, dtype=np.float64)
    n, d = X.shape
    if beta_pair > 0.0:
        ia, ib, ya, yb, pw = build_matched_prompt_pairs(
            y_idx, prompt_keys, source_groups, shuffle_pairs=shuffle_pairs, seed=seed,
        )
    else:
        empty_i = np.empty(0, dtype=np.int64)
        ia = ib = ya = yb = empty_i
        pw = np.empty(0, dtype=np.float64)

    init = np.zeros(num_classes * d + num_classes, dtype=np.float64)

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        return pairwise_fe_loss_and_grad(
            params,
            X,
            y_idx,
            sample_weights,
            ia,
            ib,
            ya,
            yb,
            pw,
            num_classes=num_classes,
            beta_pair=beta_pair,
            l2_reg=l2_reg,
        )

    res = minimize(
        _obj,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-6},
    )
    W = res.x[: num_classes * d].reshape(num_classes, d)
    b = res.x[num_classes * d :]
    return LinearPairwiseFEModel(
        W=W,
        b=b,
        temperature=1.0,
        num_classes=num_classes,
        beta_pair=float(beta_pair),
        l2_reg=float(l2_reg),
        n_pairs=int(len(ia)),
        converged=bool(res.success),
        n_iter=int(res.nit),
    )


def fit_inner_prompt_temperature(
    logits_oof: np.ndarray,
    y_idx: np.ndarray,
    *,
    min_temp: float = 0.25,
    max_temp: float = 5.0,
) -> float:
    """Fit scalar temperature T minimizing NLL strictly on inner-CV logits."""
    def _nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = logits_oof / t
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[np.arange(len(y_idx)), y_idx]))

    res = minimize(
        _nll,
        np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(np.log(min_temp), np.log(max_temp))],
    )
    return float(np.exp(res.x[0]))
