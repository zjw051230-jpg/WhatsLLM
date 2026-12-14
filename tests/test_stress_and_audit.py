import contextlib
import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import whatsllm.lockbox as lockbox_mod
from whatsllm.audit_public_data import (
    SourceUnit,
    audit_public_data,
    _prompt_file_audit,
    _propagate_linked_taints,
    _unit_base_record,
)
from whatsllm.csv_utils import read_strict_csv
from whatsllm.lockbox import OFFICIAL_OVERLAP_COSINE_THRESHOLD, isolated_official_overlap_gate
from whatsllm.schema import CANONICAL_LABELS, DataContractError, LockboxAccessError
from whatsllm.split import PROJECT_ROOT, write_split_artifacts
from whatsllm.stress import (
    generate_composite_shift_fixture,
    generate_incomplete_group_scenarios,
    generate_length_and_composite_shift_scenarios,
    generate_prior_shift_scenarios,
    run_negative_failure_injection_suite,
    validate_inference_input,
)


def make_meta(n_prompts=36):
    rows = []
    for prompt_index in range(n_prompts):
        for label_index, label in enumerate(CANONICAL_LABELS):
            rows.append({
                "id": f"id-{prompt_index:03d}-{label_index:02d}",
                "prompt_id": f"prompt-{prompt_index:03d}",
                "model": label,
                "text": (
                    f"Synthetic class {label_index} prompt {prompt_index}. "
                    + "word " * (5 + (prompt_index * 7 + label_index) % 30)
                ),
            })
    return pd.DataFrame(rows)


def make_official_train(punctuation=False):
    prompt_ids = [f"prompt-{index:03d}" for index in range(150)]
    order = sorted(
        prompt_ids,
        key=lambda prompt: hashlib.sha256(
            f"NTL-R03-PROSPECTIVE-LOCKBOX-V1::{prompt}".encode("utf-8")
        ).hexdigest(),
    )
    short_prompt = order[30]
    rows = []
    for prompt_index, prompt_id in enumerate(prompt_ids):
        for label_index, label in enumerate(CANONICAL_LABELS):
            if prompt_id == short_prompt and label_index == 0:
                continue
            rows.append({
                "id": f"official-{prompt_index:03d}-{label_index:02d}",
                "prompt_id": prompt_id,
                "text": "!!! ??? ..." if punctuation else f"Official response {prompt_index} class {label_index}.",
                "model": label,
            })
    return pd.DataFrame(rows, columns=["id", "prompt_id", "text", "model"])


def make_gate_bundle(root, *, punctuation=False):
    train_path = root / "train.csv"
    artifact_dir = root / "artifacts"
    make_official_train(punctuation).to_csv(train_path, index=False, lineterminator="\n")
    manifest = write_split_artifacts(train_path, artifact_dir=artifact_dir)
    return train_path, artifact_dir / "split_assignments.csv", manifest


@contextlib.contextmanager
def trusted_synthetic_anchor(manifest: dict):
    with (
        patch.object(lockbox_mod, "TRUSTED_OFFICIAL_TRAIN_SHA256", manifest["input_sha256"]),
        patch.object(lockbox_mod, "TRUSTED_CANONICAL_SPLIT_SHA256", manifest["canonical_split_sha256"]),
        patch.object(lockbox_mod, "TRUSTED_MANIFEST_CANONICAL_SHA256", manifest["manifest_canonical_sha256"]),
    ):
        yield


class StressFixtureTests(unittest.TestCase):
    def test_prior_shift_varies_family_and_siblings_deterministically(self):
        first = generate_prior_shift_scenarios(make_meta())
        second = generate_prior_shift_scenarios(make_meta())
        self.assertEqual(first, second)
        self.assertEqual([case["alpha"] for case in first["scenarios"]], [0.5, 1.0, 2.0])
        for scenario in first["scenarios"]:
            self.assertAlmostEqual(sum(scenario["family_mix"].values()), 1.0)
            self.assertEqual(set(scenario["within_family_sibling_mix"]), set(scenario["family_mix"]))

    def test_incomplete_groups_are_unique_prompt_local_and_hidden_from_inference(self):
        inference, audit = generate_incomplete_group_scenarios(make_meta(), cluster_sizes=(1, 2, 4, 8), seed=13)
        self.assertNotIn("prompt_id", inference.columns)
        self.assertEqual(audit["audit_group_id"].nunique(), audit.groupby("audit_group_id").ngroups)
        self.assertTrue((audit.groupby("audit_group_id")["prompt_id"].nunique() == 1).all())
        uniform_singletons = audit.loc[
            (audit["scenario_id"] == "uniform_n1") & (audit["group_size"] == 1)
        ]
        self.assertEqual(len(uniform_singletons), 16)
        self.assertEqual(uniform_singletons["audit_group_id"].nunique(), 16)
        merged = inference[["inference_row_id", "text"]].merge(
            audit[["inference_row_id", "audit_group_id", "scenario_id"]], on="inference_row_id", validate="one_to_one"
        )
        # Verify zero repeated texts within any sampled group (including sibling_heavy!)
        for group_id, group_df in merged.groupby("audit_group_id"):
            self.assertEqual(group_df["text"].nunique(), len(group_df), f"duplicate text in {group_id}")
        self.assertTrue(inference.loc[inference["row_local_fallback_required"], "row_local_fallback_required"].all())
        with self.assertRaises(DataContractError):
            validate_inference_input(pd.DataFrame({"text": ["x"], " prompt_id ": ["p"]}))
        with self.assertRaises(DataContractError):
            validate_inference_input(pd.DataFrame({"text": ["x"], "model": ["label"]}))
        for forbidden in ("true_prompt_id", "audit_group_id", "group_id", "candidate_group_id", "label", "y_true", "target", "partition", "dev_fold"):
            with self.subTest(forbidden=forbidden), self.assertRaises(DataContractError):
                validate_inference_input(pd.DataFrame({"text": ["x"], forbidden: ["value"]}))

    def test_composite_shift_is_sequential_on_one_emitted_subset(self):
        dev = make_meta()
        inference, audit = generate_composite_shift_fixture(dev, seed=20261207)
        self.assertEqual(len(inference), len(audit))
        self.assertEqual(audit["audit_group_id"].nunique(), 16)
        self.assertEqual(sorted(audit.groupby("audit_group_id").size().unique().tolist()), [1, 2, 4, 8])
        self.assertTrue((audit.groupby("audit_group_id")["prompt_id"].nunique() == 1).all())
        joined = inference[["inference_row_id", "text"]].merge(
            audit[["inference_row_id", "audit_group_id", "model", "word_count", "prior_target_probability", "group_size"]],
            on="inference_row_id", validate="one_to_one",
        )
        self.assertEqual(len(joined), len(inference))
        for group_id, group_df in joined.groupby("audit_group_id"):
            self.assertEqual(group_df["text"].nunique(), len(group_df), f"duplicate text in {group_id}")
        self.assertGreater(joined["prior_target_probability"].nunique(), 1)
        self.assertGreater(joined["word_count"].mean(), dev["text"].map(lambda text: len(text.split())).mean())
        self.assertTrue((joined["group_size"] < 18).all())
        summary = generate_length_and_composite_shift_scenarios(dev)
        composite = summary["composite_prior_length_incomplete_group"]
        self.assertEqual(composite["sequential_stages"], [
            "family_and_sibling_prior_weighted_draw", "long_biased_selection", "incomplete_prompt_group_subsampling"
        ])
        self.assertTrue(composite["all_three_shifts_applied_to_same_rows"])

    def test_negative_failure_injection_suite_passes(self):
        suite = run_negative_failure_injection_suite()
        self.assertEqual(suite["n_checks"], suite["n_passed"])
        self.assertIn("lockbox_id_in_oof", {check["name"] for check in suite["checks"]})


class PublicAuditGateTests(unittest.TestCase):
    def test_gate_is_fixed_threshold_private_and_propagates_group_hits(self):
        self.assertEqual(OFFICIAL_OVERLAP_COSINE_THRESHOLD, 0.30)
        self.assertNotIn("cosine_threshold", inspect.signature(isolated_official_overlap_gate).parameters)
        self.assertNotIn("max_features", inspect.signature(isolated_official_overlap_gate).parameters)
        with tempfile.TemporaryDirectory(prefix="ntl-r03-gate-") as temporary:
            root = Path(temporary)
            train_path, split_path, manifest = make_gate_bundle(root)
            official_text = "Official response 0 class 0."
            with trusted_synthetic_anchor(manifest):
                result = isolated_official_overlap_gate(
                    [official_text, "Unrelated astronomy vocabulary and content."],
                    ["candidate-group", "candidate-group"],
                    train_path,
                    split_path,
                )
            self.assertEqual(set(result), {
                "row_exact_or_norm_hit", "row_near_dup_hit", "row_quarantined", "n_rows",
                "n_exact_or_norm_hits", "n_near_dup_hits", "n_rows_quarantined", "n_groups_quarantined",
            })
            self.assertEqual(result["n_exact_or_norm_hits"], 1)
            self.assertTrue(result["row_quarantined"].all())
            self.assertEqual(result["n_rows_quarantined"], 2)
            self.assertNotIn("partition", result)
            self.assertNotIn("model", result)
            self.assertNotIn("similarity", result)

    def test_gate_rejects_duplicate_split_ids_and_bad_candidate_groups(self):
        with tempfile.TemporaryDirectory(prefix="ntl-r03-gate-bad-") as temporary:
            root = Path(temporary)
            train_path, split_path, manifest = make_gate_bundle(root)
            split = read_strict_csv(split_path, ("id", "prompt_id", "partition", "dev_fold"))
            pd.concat([split, split.iloc[[0]]]).to_csv(split_path, index=False, lineterminator="\n")
            with trusted_synthetic_anchor(manifest):
                with self.assertRaises(LockboxAccessError):
                    isolated_official_overlap_gate(["candidate"], ["g"], train_path, split_path)

        with tempfile.TemporaryDirectory(prefix="ntl-r03-gate-group-") as temporary:
            root = Path(temporary)
            train_path, split_path, manifest = make_gate_bundle(root)
            with trusted_synthetic_anchor(manifest):
                for group in ("", "  ", float("nan")):
                    with self.subTest(group=group), self.assertRaises(DataContractError):
                        isolated_official_overlap_gate(["candidate"], [group], train_path, split_path)

    def test_punctuation_only_official_texts_do_not_crash_vectorizer(self):
        with tempfile.TemporaryDirectory(prefix="ntl-r03-punctuation-") as temporary:
            root = Path(temporary)
            train_path, split_path, manifest = make_gate_bundle(root, punctuation=True)
            with trusted_synthetic_anchor(manifest):
                result = isolated_official_overlap_gate(["!!! ???"], ["candidate-1"], train_path, split_path)
            self.assertEqual(result["n_rows"], 1)
            self.assertEqual(result["n_near_dup_hits"], 0)

    def test_component_propagates_official_and_benchmark_taints(self):
        nodes = [
            "official-source::o1", "unresolved-source::o2", "proxy::b1", "copy::b2",
            "prompt-hit::p1", "prompt-copy::p2",
            "same-src::s1", "same-src::s2", "same-bench::sb1", "same-bench::sb2",
        ]
        sources = [
            "official-source", "unresolved-source", "proxy", "copy",
            "prompt-hit", "prompt-copy",
            "same-src", "same-src", "same-bench", "same-bench",
        ]
        normalized = [
            "official text", "different linked answer", "benchmark text", "benchmark text",
            "distinct answer", "other answer",
            "same source official dup", "same source official dup",
            "same source bench dup", "same source bench dup",
        ]
        result = _propagate_linked_taints(
            nodes,
            sources,
            normalized,
            np.asarray([True, False, False, False, True, False, True, False, False, False]),
            np.asarray([False, False, True, False, False, False, False, False, True, False]),
            np.asarray([False, False, False, False, True, False, False, False, False, False]),
            {
                nodes[0]: {"shared official prompt"},
                nodes[1]: {"shared official prompt"},
                nodes[4]: {"shared reconstructed prompt"},
                nodes[5]: {"shared reconstructed prompt"},
            },
        )
        self.assertTrue(result["propagated_official"][1])
        self.assertTrue(result["propagated_official"][7])
        self.assertTrue(result["propagated_benchmark"][3])
        self.assertTrue(result["propagated_benchmark"][9])
        self.assertTrue(result["reconstructed_taint"][4:6].all())
        self.assertTrue(result["final_quarantined"].all())
        self.assertEqual(
            int(np.sum(result["official_component_quarantine"] & ~result["final_quarantined"])), 0
        )
        self.assertEqual(
            int(np.sum(result["benchmark_component_taint"] & ~result["final_quarantined"])), 0
        )

    def test_prompt_companion_audit_records_counts_and_no_prompt_text(self):
        summary, _, reconstructed = _prompt_file_audit()
        self.assertEqual(len(summary["files"]), 6)
        self.assertEqual(summary["reconstructed_train_prompt_count"], 150)
        serialized = json.dumps(summary, ensure_ascii=False)
        self.assertNotIn("inferred_prompt", serialized)
        self.assertNotIn("prompt text content", serialized)
        self.assertTrue(reconstructed)

    def test_empty_source_audit_writes_empty_tables_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="ntl-r03-empty-audit-") as temporary:
            root = Path(temporary)
            train_path, split_path, manifest = make_gate_bundle(root)
            with trusted_synthetic_anchor(manifest), patch("whatsllm.audit_public_data._load_source_units", return_value=([], {})):
                result = audit_public_data(
                    train_path,
                    split_path,
                    artifact_dir=root / "out",
                    quarantine_index_path=root / "local" / "quarantine.json",
                )
            self.assertEqual(result["source_unit_count"], 0)
            self.assertEqual(result["admitted_source_units"], 0)
            self.assertTrue((root / "out" / "public_data_sources.csv").is_file())
            self.assertTrue((root / "out" / "cross_source_overlap_matrix.csv").is_file())

    def test_source_metrics_flag_duplicate_text_and_unknown_labels(self):
        frame = pd.DataFrame({
            "id": ["a", "b"],
            "prompt_id": ["p1", "p2"],
            "text": ["Same text.", "Same   text."],
            "model": [CANONICAL_LABELS[0], "outside-label"],
        })
        unit = SourceUnit(
            key="fixture", path=PROJECT_ROOT / "tests/public-source-fixture.csv",
            source_name="fixture", subsource="all_rows", frame=frame, file_sha256="0" * 64,
        )
        record, _, _, recognized, _, _ = _unit_base_record(unit)
        self.assertEqual(record["n_exact_duplicate_rows"], 0)
        self.assertEqual(record["n_normalized_duplicate_rows"], 1)
        self.assertEqual(record["n_unmapped_label_rows"], 1)
        self.assertFalse(record["all_18_labels_covered"])
        self.assertEqual(recognized, [CANONICAL_LABELS[0]])
        self.assertNotIn("outside-label", record["unmapped_label_values"])
        self.assertIn("sha256:", record["unmapped_label_values"])

    def test_incomplete_groups_reject_or_avoid_duplicate_rows_on_small_prompts(self):
        from whatsllm.stress import generate_incomplete_group_scenarios
        rows = []
        # 16 prompts with all 18 distinct canonical labels + 1 tiny prompt with only 2 rows
        for p_idx in range(16):
            for c_idx in range(18):
                rows.append({
                    "id": f"p{p_idx}-r{c_idx}",
                    "prompt_id": f"prompt-{p_idx}",
                    "model": CANONICAL_LABELS[c_idx],
                    "text": f"Distinct synthetic response {p_idx}-{c_idx}.",
                })
        for c_idx in range(2):
            rows.append({
                "id": f"tiny-r{c_idx}",
                "prompt_id": "prompt-tiny",
                "model": CANONICAL_LABELS[c_idx],
                "text": f"Tiny prompt response {c_idx}.",
            })
        infer_df, audit = generate_incomplete_group_scenarios(pd.DataFrame(rows))
        merged = audit.merge(infer_df[["inference_row_id", "text"]], on="inference_row_id", how="left")
        for _, grp in merged.groupby("audit_group_id"):
            self.assertEqual(len(grp), grp["text"].nunique())

        # Duplicate source IDs must fail closed before sampling
        dup_rows = list(rows) + [dict(rows[0])]
        with self.assertRaisesRegex(DataContractError, "duplicate IDs"):
            generate_incomplete_group_scenarios(pd.DataFrame(dup_rows))


if __name__ == "__main__":
    unittest.main()
