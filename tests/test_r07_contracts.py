"""Unit tests verifying NTL-R07 mathematical contracts, anti-leakage, and single-passage invariance."""

from __future__ import annotations

import pathlib
import unittest

import numpy as np
from scipy.optimize import check_grad

from whatsllm.experiments.r07.common import (
    BOOTSTRAP_SEED,
    LABELS,
    build_outer_fold_splits,
    compute_d2_class_weights,
    extract_stylometry_matrix,
    format_stress_normalize,
    paired_prompt_cluster_bootstrap,
    transform_decontented_style_view,
    transform_random_mask_control,
    verify_r06_split_and_load_datasets,
)
from whatsllm.experiments.r07.prompt_deconfound import (
    build_matched_prompt_pairs,
    fit_matched_pairwise_fe_linear,
    fit_prompt_nuisance_whitener,
    pairwise_fe_loss_and_grad,
)
from whatsllm.experiments.r07.track_a1_matched_prompt import SinglePassageA1FeaturePipeline
from whatsllm.experiments.r07.track_a1b_sparse_pccfe import (
    build_prompt_group_structure,
    pccfe_sparse_loss_and_grad,
)
from scipy import sparse


class R07MathAndLeakageTests(unittest.TestCase):
    def test_pairwise_fe_analytic_gradient_matches_finite_diff(self) -> None:
        rng = np.random.default_rng(42)
        n_prompts, n_cls, d = 5, 4, 6
        X = rng.normal(size=(n_prompts * n_cls, d))
        y = np.tile(np.arange(n_cls), n_prompts)
        pkeys = [f"p{p}" for p in range(n_prompts) for _ in range(n_cls)]
        srcs = ["official" if p < 2 else "p1" for p in range(n_prompts) for _ in range(n_cls)]
        sw = np.ones(len(y), dtype=np.float64)
        ia, ib, ya, yb, pw = build_matched_prompt_pairs(y, pkeys, srcs)

        params = rng.normal(scale=0.2, size=n_cls * d + n_cls)

        def f(p: np.ndarray) -> float:
            return pairwise_fe_loss_and_grad(
                p, X, y, sw, ia, ib, ya, yb, pw, num_classes=n_cls, beta_pair=0.6, l2_reg=1e-2
            )[0]

        def g(p: np.ndarray) -> np.ndarray:
            return pairwise_fe_loss_and_grad(
                p, X, y, sw, ia, ib, ya, yb, pw, num_classes=n_cls, beta_pair=0.6, l2_reg=1e-2
            )[1]

        err = check_grad(f, g, params)
        self.assertLess(err, 1e-6, f"Gradient check error too large: {err}")

    def test_pairwise_fe_exact_prompt_nuisance_invariance(self) -> None:
        """Adding arbitrary prompt shift a_p to every passage of prompt p must cancel IDENTICALLY when beta=1."""
        rng = np.random.default_rng(7)
        n_prompts, n_cls, d = 6, 4, 5
        X = rng.normal(size=(n_prompts * n_cls, d))
        y = np.tile(np.arange(n_cls), n_prompts)
        pkeys = [f"p{p}" for p in range(n_prompts) for _ in range(n_cls)]
        srcs = ["official"] * len(y)
        sw = np.ones(len(y), dtype=np.float64)

        # Add huge arbitrary prompt shift a_p to each prompt group
        X_shifted = X.copy()
        for p in range(n_prompts):
            a_p = rng.normal(scale=50.0, size=d)
            X_shifted[p * n_cls : (p + 1) * n_cls] += a_p[None, :]

        ia, ib, ya, yb, pw = build_matched_prompt_pairs(y, pkeys, srcs, shuffle_pairs=False)
        params = rng.normal(scale=0.3, size=n_cls * d + n_cls)
        l_orig, g_orig = pairwise_fe_loss_and_grad(
            params, X, y, sw, ia, ib, ya, yb, pw, num_classes=n_cls, beta_pair=1.0, l2_reg=0.0
        )
        l_shift, g_shift = pairwise_fe_loss_and_grad(
            params, X_shifted, y, sw, ia, ib, ya, yb, pw, num_classes=n_cls, beta_pair=1.0, l2_reg=0.0
        )
        self.assertAlmostEqual(l_orig, l_shift, places=10)
        self.assertLess(float(np.max(np.abs(g_orig - g_shift))), 1e-10)

        # Conversely, shuffled pairs MUST NOT cancel a_p!
        ia_s, ib_s, ya_s, yb_s, pw_s = build_matched_prompt_pairs(y, pkeys, srcs, shuffle_pairs=True, seed=99)
        l_s_orig, _ = pairwise_fe_loss_and_grad(
            params, X, y, sw, ia_s, ib_s, ya_s, yb_s, pw_s, num_classes=n_cls, beta_pair=1.0, l2_reg=0.0
        )
        l_s_shift, _ = pairwise_fe_loss_and_grad(
            params, X_shifted, y, sw, ia_s, ib_s, ya_s, yb_s, pw_s, num_classes=n_cls, beta_pair=1.0, l2_reg=0.0
        )
        self.assertGreater(abs(l_s_orig - l_s_shift), 1.0)

    def test_p2_missing_class_pair_balancing_and_2to1_ratio(self) -> None:
        """Even when P2 omits class 0, every unordered pair {a, b} must receive identical total weight."""
        y_list, pk_list, src_list = [], [], []
        # 2 official complete prompts (4 classes)
        for p in range(2):
            for c in range(4):
                y_list.append(c); pk_list.append(f"off_{p}"); src_list.append("official")
        # 2 P1 complete prompts (4 classes)
        for p in range(2):
            for c in range(4):
                y_list.append(c); pk_list.append(f"p1_{p}"); src_list.append("p1")
        # 10 P2 incomplete prompts missing class 0 (only classes 1, 2, 3!)
        for p in range(10):
            for c in (1, 2, 3):
                y_list.append(c); pk_list.append(f"p2_{p}"); src_list.append("p2")

        y = np.asarray(y_list, dtype=np.int64)
        ia, ib, ya, yb, pw = build_matched_prompt_pairs(y, pk_list, src_list, official_to_external_ratio=2.0)

        pair_totals: dict[tuple[int, int], float] = {}
        pair_off_totals: dict[tuple[int, int], float] = {}
        for k in range(len(pw)):
            key = (int(ya[k]), int(yb[k])) if ya[k] < yb[k] else (int(yb[k]), int(ya[k]))
            pair_totals[key] = pair_totals.get(key, 0.0) + float(pw[k])
            if src_list[ia[k]] == "official":
                pair_off_totals[key] = pair_off_totals.get(key, 0.0) + float(pw[k])

        self.assertEqual(len(pair_totals), 6)  # C(4, 2) = 6 unordered pairs
        expected = 1.0 / 6.0
        for key, tot in pair_totals.items():
            self.assertAlmostEqual(tot, expected, places=10, msg=f"Pair {key} unbalanced: {tot}")
            # Official share inside every pair must be exact 2/3!
            self.assertAlmostEqual(pair_off_totals[key] / tot, 2.0 / 3.0, places=10)

    def test_nuisance_whitener_suppresses_prompt_direction_and_excludes_p2_from_sigma_prompt(self) -> None:
        rng = np.random.default_rng(123)
        # Dimension 0 = huge prompt nuisance; Dimension 1 = true author signal
        n_cls = 4
        rows, y_list, pk_list, src_list = [], [], [], []
        for p in range(30):
            a_p = rng.normal(scale=10.0)
            for c in range(n_cls):
                rows.append([a_p + rng.normal(scale=0.1), float(c) + rng.normal(scale=0.2)])
                y_list.append(c); pk_list.append(f"bal_{p}"); src_list.append("p1")
        # Add biased P2 incomplete prompts missing class 0 with huge shift on dim 1
        for p in range(20):
            for c in (1, 2, 3):
                rows.append([rng.normal(scale=10.0), 50.0 + float(c) + rng.normal(scale=0.2)])
                y_list.append(c); pk_list.append(f"p2_{p}"); src_list.append("p2")

        X = np.asarray(rows, dtype=np.float64)
        y = np.asarray(y_list, dtype=np.int64)
        w = fit_prompt_nuisance_whitener(X, pk_list, y, src_list, num_classes=n_cls, lambda_prompt=8.0, lambda_ridge=0.05, l2_normalize=False)
        self.assertEqual(w.n_balanced_prompts, 30)  # P2 excluded from Sigma_prompt!
        # Check scaling of unit vector along dim 0 (prompt) vs dim 1 (author)
        scale_prompt = float(np.linalg.norm(w.transform_matrix[0]))
        scale_author = float(np.linalg.norm(w.transform_matrix[1]))
        self.assertLess(scale_prompt, 0.1 * scale_author)

    def test_single_passage_and_shuffled_batch_invariance(self) -> None:
        texts = [
            "The quick brown fox—remarkably nimble—jumps over the lazy dog; however, it pauses.",
            'In contrast, "straight quotes" and contractions don\'t alter syntax: 2026 is here!',
            "“Curly quotes,” semicolons; and precise lexical choices define subtle fingerprints.",
            "Another passage without dashes, just plain clauses, commas, and ordinary phrasing.",
            "Finally, an example with ALLCAPS, 1234 digits, and varied sentence lengths. Short one.",
            "One more text for min_df coverage: however, although, while, since, and therefore.",
        ]
        # Stylometry & views invariance
        m_batch, _ = extract_stylometry_matrix(texts)
        m_single = np.vstack([extract_stylometry_matrix([t])[0] for t in texts])
        self.assertLess(float(np.max(np.abs(m_batch - m_single))), 1e-12)

        for t in texts:
            self.assertEqual(transform_decontented_style_view(t), transform_decontented_style_view(t))
            self.assertEqual(
                transform_random_mask_control(t, mask_rate=0.5, seed=BOOTSTRAP_SEED),
                transform_random_mask_control(t, mask_rate=0.5, seed=BOOTSTRAP_SEED),
            )
            self.assertNotIn("—", format_stress_normalize(t))

        # Pipeline + whitener + linear model single vs shuffled batch invariance
        pipe = SinglePassageA1FeaturePipeline(svd_dim=4, seed=11)
        X = pipe.fit_transform(texts)
        perm = [3, 0, 5, 1, 4, 2]
        X_perm = pipe.transform([texts[i] for i in perm])
        X_sing = np.vstack([pipe.transform([t]) for t in texts])
        self.assertLess(float(np.max(np.abs(X - X_sing))), 1e-10)
        self.assertLess(float(np.max(np.abs(X[perm] - X_perm))), 1e-10)

        y = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
        clf = fit_matched_pairwise_fe_linear(
            X, y, ["p0", "p0", "p1", "p1", "p2", "p2"], ["official"] * 6, np.ones(6), num_classes=2, beta_pair=0.5
        )
        p_all = clf.predict_proba(X)
        p_sing = np.vstack([clf.predict_proba(pipe.transform([t])) for t in texts])
        self.assertLess(float(np.max(np.abs(p_all - p_sing))), 1e-10)

    def test_real_r06_split_outer_fold_zero_leakage_and_bootstrap_determinism(self) -> None:
        root = pathlib.Path(".")
        if not (root / "data/curated/NTL-R06/r06_dev50_projection.parquet").exists():
            self.skipTest("Curated Dev parquet not present")
        data = verify_r06_split_and_load_datasets(root)
        dev, p1, p2 = data["dev"], data["p1"], data["p2"]
        seen_val_ids: set[str] = set()
        for fold in range(5):
            tr, va = build_outer_fold_splits(dev, p1, p2, fold)
            self.assertEqual(len(va), 180)
            self.assertEqual(len(tr), 720 + 2466 + 767)
            self.assertTrue(set(tr["prompt_id"]).isdisjoint(set(va["prompt_id"])))
            seen_val_ids.update(va["id"].astype(str))
            sw = compute_d2_class_weights(tr["model"].tolist(), tr["source_group"].tolist())
            self.assertAlmostEqual(float(sw.mean()), 1.0, places=8)
        self.assertEqual(len(seen_val_ids), 900)

        # Bootstrap determinism check
        rng = np.random.default_rng(1)
        p1_mat = rng.dirichlet(np.ones(len(LABELS)), size=900)
        p2_mat = rng.dirichlet(np.ones(len(LABELS)), size=900)
        b1 = paired_prompt_cluster_bootstrap(dev, p1_mat, p2_mat, n_draws=200, seed=BOOTSTRAP_SEED)
        b2 = paired_prompt_cluster_bootstrap(dev, p1_mat, p2_mat, n_draws=200, seed=BOOTSTRAP_SEED)
        self.assertEqual(b1, b2)

    def test_sparse_pccfe_gradient_prompt_invariance_and_p2_zero_bias(self) -> None:
        rng = np.random.default_rng(17)
        n_cls, d = 4, 8
        # 3 complete prompts + 2 P2 prompts missing class 0!
        X_rows, y_list, pk_list = [], [], []
        for p in range(3):
            for c in range(n_cls):
                X_rows.append(rng.normal(size=d)); y_list.append(c); pk_list.append(f"p1_{p}")
        for p in range(2):
            for c in (1, 2, 3):
                X_rows.append(rng.normal(size=d)); y_list.append(c); pk_list.append(f"p2_{p}")

        X = sparse.csr_matrix(np.asarray(X_rows, dtype=np.float64))
        y = np.asarray(y_list, dtype=np.int64)
        sw = np.ones(len(y), dtype=np.float64)
        groups = build_prompt_group_structure(y, pk_list, num_classes=n_cls)
        params = rng.normal(scale=0.2, size=n_cls * d + n_cls)

        err = check_grad(
            lambda p: pccfe_sparse_loss_and_grad(p, X, y, sw, groups, num_classes=n_cls, beta_pccfe=0.7, l2_reg=1e-2)[0],
            lambda p: pccfe_sparse_loss_and_grad(p, X, y, sw, groups, num_classes=n_cls, beta_pccfe=0.7, l2_reg=1e-2)[1],
            params,
        )
        self.assertLess(err, 1e-6, f"PC-CFE gradient check failed: {err}")

        # Exact prompt shift invariance when beta_pccfe=1.0
        X_shift_dense = X.toarray()
        for pk in set(pk_list):
            a_p = rng.normal(scale=30.0, size=d)
            for i, k in enumerate(pk_list):
                if k == pk:
                    X_shift_dense[i] += a_p
        X_shift = sparse.csr_matrix(X_shift_dense)
        l0, g0 = pccfe_sparse_loss_and_grad(params, X, y, sw, groups, num_classes=n_cls, beta_pccfe=1.0, l2_reg=0.0)
        l1, g1 = pccfe_sparse_loss_and_grad(params, X_shift, y, sw, groups, num_classes=n_cls, beta_pccfe=1.0, l2_reg=0.0)
        self.assertAlmostEqual(l0, l1, places=10)
        self.assertLess(float(np.max(np.abs(g0 - g1))), 1e-10)

        # P2-only group missing class 0 must impart EXACT ZERO gradient to class 0 weights & bias!
        p2_only_groups = [g for g in groups if 0 not in g[1]]
        _, g_p2 = pccfe_sparse_loss_and_grad(params, X, y, sw, p2_only_groups, num_classes=n_cls, beta_pccfe=1.0, l2_reg=0.0)
        grad_W0 = g_p2[:d]
        grad_b0 = g_p2[n_cls * d]
        self.assertEqual(float(np.max(np.abs(grad_W0))), 0.0)
        self.assertEqual(float(abs(grad_b0)), 0.0)


if __name__ == "__main__":
    unittest.main()
