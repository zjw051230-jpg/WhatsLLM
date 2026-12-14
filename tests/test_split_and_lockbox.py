import concurrent.futures
import contextlib
import hashlib
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import whatsllm.lockbox as lockbox_mod
from whatsllm.csv_utils import read_strict_csv
from whatsllm.lockbox import (
    load_dev_only,
    load_prospective_lockbox,
    reject_legacy_cache_path,
)
from whatsllm.schema import (
    CANONICAL_LABELS,
    DataContractError,
    LockboxAccessError,
    validate_official_train_df,
)
from whatsllm.split import (
    _canonical_assignments,
    _canonical_json_hash,
    generate_split,
    sha256_file,
    verify_split_reproducibility,
    write_split_artifacts,
)


def make_official_train() -> pd.DataFrame:
    prompt_ids = [f"prompt-{index:03d}" for index in range(150)]
    ordered_prompts = sorted(
        prompt_ids,
        key=lambda prompt_id: (
            hashlib.sha256(
                f"NTL-R03-PROSPECTIVE-LOCKBOX-V1::{prompt_id}".encode("utf-8")
            ).hexdigest(),
            prompt_id,
        ),
    )
    missing_prompt = ordered_prompts[30]
    rows = []
    for prompt_index, prompt_id in enumerate(prompt_ids):
        for label_index, label in enumerate(CANONICAL_LABELS):
            if prompt_id == missing_prompt and label_index == 0:
                continue
            rows.append(
                {
                    "id": f"id-{prompt_index:03d}-{label_index:02d}",
                    "prompt_id": prompt_id,
                    "text": f"Synthetic response number {prompt_index} by class {label_index}.",
                    "model": label,
                }
            )
    return pd.DataFrame(rows, columns=["id", "prompt_id", "text", "model"])


def make_authenticated_bundle(root: Path):
    train = make_official_train()
    train_path = root / "train.csv"
    artifact_dir = root / "artifacts"
    train.to_csv(train_path, index=False, lineterminator="\n")
    manifest = write_split_artifacts(train_path, artifact_dir=artifact_dir)
    return train, train_path, artifact_dir / "split_assignments.csv", artifact_dir / "split_manifest.json", manifest


@contextlib.contextmanager
def trusted_synthetic_anchor(manifest: dict):
    with (
        patch.object(lockbox_mod, "TRUSTED_OFFICIAL_TRAIN_SHA256", manifest["input_sha256"]),
        patch.object(lockbox_mod, "TRUSTED_CANONICAL_SPLIT_SHA256", manifest["canonical_split_sha256"]),
        patch.object(lockbox_mod, "TRUSTED_MANIFEST_CANONICAL_SHA256", manifest["manifest_canonical_sha256"]),
    ):
        yield


def reseal_manifest_for_split(split_path: Path, manifest_path: Path, assignments: pd.DataFrame) -> None:
    assignments.to_csv(split_path, index=False, lineterminator="\n")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("manifest_canonical_sha256", None)
    manifest["canonical_split_sha256"] = _canonical_json_hash(_canonical_assignments(assignments))
    manifest["manifest_canonical_sha256"] = _canonical_json_hash(manifest)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")


class SchemaAndSplitTests(unittest.TestCase):
    def test_official_contract_rejects_unknown_null_duplicate_and_shape(self):
        train = make_official_train()
        self.assertIs(validate_official_train_df(train), train)
        unknown = train.copy()
        unknown.loc[0, "model"] = "unknown-label"
        with self.assertRaises(DataContractError):
            validate_official_train_df(unknown)
        duplicate = train.copy()
        duplicate.loc[1, "id"] = duplicate.loc[0, "id"]
        with self.assertRaises(DataContractError):
            validate_official_train_df(duplicate)
        null_text = train.copy()
        null_text.loc[0, "text"] = "   "
        with self.assertRaises(DataContractError):
            validate_official_train_df(null_text)
        wrong_columns = train.rename(columns={"text": "body"})
        with self.assertRaises(DataContractError):
            validate_official_train_df(wrong_columns)
        with self.assertRaises(DataContractError):
            validate_official_train_df(train.iloc[:-1].copy())

    def test_split_is_canonical_label_free_and_reproducible_after_shuffle(self):
        train = make_official_train()
        with tempfile.TemporaryDirectory(prefix="ntl-r03-split-") as temporary:
            root = Path(temporary)
            train_path = root / "train.csv"
            train.to_csv(train_path, index=False, lineterminator="\n")
            assignments, manifest = generate_split(
                train,
                input_path=train_path,
                input_sha256=sha256_file(train_path),
            )
            self.assertEqual(list(assignments.columns), ["id", "prompt_id", "partition", "dev_fold"])
            self.assertEqual(len(assignments), 2699)
            self.assertEqual(assignments["prompt_id"].nunique(), 150)
            self.assertEqual(manifest["dev_prompts"], 120)
            self.assertEqual(manifest["lockbox_prompts"], 30)
            self.assertEqual(manifest["dev_fold_prompt_counts"], {str(i): 24 for i in range(5)})
            self.assertTrue(manifest["lockbox_all_18_classes_covered"])
            self.assertNotIn("lockbox_per_class_counts", manifest)
            self.assertNotIn("lockbox_labels", manifest)
            artifact_dir = root / "artifacts"
            written = write_split_artifacts(train_path, artifact_dir=artifact_dir)
            split_disk = read_strict_csv(artifact_dir / "split_assignments.csv", ("id", "prompt_id", "partition", "dev_fold"))
            self.assertEqual(list(split_disk.columns), ["id", "prompt_id", "partition", "dev_fold"])
            self.assertEqual(written["canonical_split_sha256"], manifest["canonical_split_sha256"])
            self.assertEqual(written["manifest_canonical_sha256"], manifest["manifest_canonical_sha256"])
            verified = verify_split_reproducibility(train_path)
            self.assertTrue(verified["reproducible"])
            self.assertTrue(verified["second_input_order_shuffled"])

    def test_strict_csv_rejects_surplus_fifth_field(self):
        with tempfile.TemporaryDirectory(prefix="ntl-r03-csv-") as temporary:
            path = Path(temporary) / "malformed.csv"
            path.write_text("id,prompt_id,partition,dev_fold\na,p,dev,0,extra\n", encoding="utf-8")
            with self.assertRaises(DataContractError):
                read_strict_csv(path, ("id", "prompt_id", "partition", "dev_fold"))

    def test_dev_loader_authenticates_and_never_returns_lockbox_rows(self):
        with tempfile.TemporaryDirectory(prefix="ntl-r03-lockbox-") as temporary:
            root = Path(temporary)
            train, train_path, split_path, manifest_path, manifest = make_authenticated_bundle(root)
            # Without patching the trusted repo digest, a resealed synthetic input MUST fail closed.
            with self.assertRaises(LockboxAccessError):
                load_dev_only(
                    train_path,
                    split_path,
                    split_manifest_path=manifest_path,
                    access_log_path=root / "access.jsonl",
                )
            with trusted_synthetic_anchor(manifest):
                dev = load_dev_only(
                    train_path,
                    split_path,
                    split_manifest_path=manifest_path,
                    access_log_path=root / "access.jsonl",
                )
            assignments = read_strict_csv(split_path, ("id", "prompt_id", "partition", "dev_fold"))
            lockbox_ids = set(assignments.loc[assignments["partition"] == "prospective_lockbox", "id"])
            self.assertEqual(len(dev), 2159)
            self.assertFalse(set(dev["id"]).intersection(lockbox_ids))
            self.assertEqual(list(dev.columns), ["id", "prompt_id", "text", "model"])
            self.assertEqual(set(dev["id"]), set(assignments.loc[assignments["partition"] == "dev", "id"]))
            self.assertEqual(set(dev["text"]), set(train.loc[train["id"].isin(dev["id"]), "text"]))

    def test_resigned_whole_prompt_swap_fails_dev_loader(self):
        with tempfile.TemporaryDirectory(prefix="ntl-r03-route-") as temporary:
            root = Path(temporary)
            train, train_path, split_path, manifest_path, manifest = make_authenticated_bundle(root)
            assignments = read_strict_csv(split_path, ("id", "prompt_id", "partition", "dev_fold"))
            assignments["dev_fold"] = assignments["dev_fold"].astype(int)
            lock_prompt = assignments.loc[assignments["partition"] == "prospective_lockbox", "prompt_id"].iloc[0]
            row_counts = train.groupby("prompt_id").size()
            dev_prompt = next(
                prompt
                for prompt in assignments.loc[
                    (assignments["partition"] == "dev") & (assignments["dev_fold"] == 0), "prompt_id"
                ].drop_duplicates()
                if row_counts[prompt] == 18
            )
            assignments.loc[assignments["prompt_id"] == lock_prompt, ["partition", "dev_fold"]] = ["dev", 0]
            assignments.loc[assignments["prompt_id"] == dev_prompt, ["partition", "dev_fold"]] = ["prospective_lockbox", -1]
            assignments = assignments.sort_values("id", kind="mergesort").reset_index(drop=True)
            reseal_manifest_for_split(split_path, manifest_path, assignments)
            with trusted_synthetic_anchor(manifest):
                with self.assertRaises(LockboxAccessError):
                    load_dev_only(train_path, split_path, split_manifest_path=manifest_path, access_log_path=root / "access.jsonl")

    def test_r06_preregistration_is_structured_and_single_atomic_opening(self):
        self.assertNotIn("_state_dir", inspect.signature(load_prospective_lockbox).parameters)
        self.assertNotIn("access_log_path", inspect.signature(load_prospective_lockbox).parameters)
        with tempfile.TemporaryDirectory(prefix="ntl-r03-open-") as temporary:
            root = Path(temporary)
            _, train_path, split_path, manifest_path, manifest = make_authenticated_bundle(root)
            state_dir = root / "local-state"
            malformed = root / "malformed.json"
            malformed.write_text("{broken", encoding="utf-8")
            nan_prereg = root / "nan_prereg.json"
            nan_prereg.write_text(
                '{"candidate_id":"a","comparator_id":"b","gross_regression_rule":"r",'
                f'"expected_split_manifest_sha256":"{manifest["manifest_canonical_sha256"]}",'
                '"authorized_stage":"R06","threshold":NaN}\n',
                encoding="utf-8",
            )
            with trusted_synthetic_anchor(manifest), patch.object(lockbox_mod, "DEFAULT_STATE_DIR", state_dir):
                with self.assertRaises(LockboxAccessError):
                    load_prospective_lockbox(
                        train_path, split_path, unlock_token="R06_PREREGISTERED_SINGLE_OPENING",
                        preregistration_path=malformed, phase="R06",
                    )
                with self.assertRaises(LockboxAccessError):
                    load_prospective_lockbox(
                        train_path, split_path, unlock_token="R06_PREREGISTERED_SINGLE_OPENING",
                        preregistration_path=nan_prereg, phase="R06",
                    )
                self.assertFalse((state_dir / "lockbox_single_opening.lock").exists())

            prereg = root / "prereg.json"
            prereg.write_text(json.dumps({
                "candidate_id": "candidate-a",
                "comparator_id": "candidate-b",
                "gross_regression_rule": "predeclared 0.02 BA threshold",
                "expected_split_manifest_sha256": manifest["manifest_canonical_sha256"],
                "authorized_stage": "R06",
            }), encoding="utf-8")
            prior_state = root / "prior-opening-state"
            prior_state.mkdir()
            (prior_state / "lockbox_access_log.jsonl").write_text(
                json.dumps({"event": "prospective_lockbox_attempt", "lockbox_opened": True}) + "\n",
                encoding="utf-8",
            )
            with trusted_synthetic_anchor(manifest), patch.object(lockbox_mod, "DEFAULT_STATE_DIR", prior_state):
                with self.assertRaises(LockboxAccessError):
                    load_prospective_lockbox(
                        train_path, split_path, unlock_token="R06_PREREGISTERED_SINGLE_OPENING",
                        preregistration_path=prereg, phase="R06",
                    )
                self.assertFalse((prior_state / "lockbox_single_opening.lock").exists())

            with self.assertRaises(TypeError):
                load_prospective_lockbox(
                    train_path, split_path, unlock_token="R06_PREREGISTERED_SINGLE_OPENING",
                    preregistration_path=prereg, phase="R06", _state_dir=root / "alternate",
                )

            def attempt():
                try:
                    return load_prospective_lockbox(
                        train_path, split_path, unlock_token="R06_PREREGISTERED_SINGLE_OPENING",
                        preregistration_path=prereg, phase="R06",
                    )
                except LockboxAccessError:
                    return None

            with trusted_synthetic_anchor(manifest), patch.object(lockbox_mod, "DEFAULT_STATE_DIR", state_dir):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    outcomes = list(pool.map(lambda _: attempt(), range(2)))
            self.assertEqual(sum(result is not None for result in outcomes), 1)
            self.assertTrue((state_dir / "lockbox_single_opening.lock").is_file())
            events = [json.loads(line) for line in (state_dir / "lockbox_access_log.jsonl").read_text().splitlines()]
            self.assertEqual(len(events), 4)
            self.assertEqual(sum(bool(event["allowed"]) for event in events), 1)

    def test_legacy_paths_fail_closed_after_dot_segment_resolution(self):
        for path in (
            "cache/pb115_global.pkl",
            "reproduction/runs/NTL-R01/N02/local/ntl666.npz",
            "weights/prefit/full_train.bin",
            "dahal/lora/checkpoint.bin",
            "reproduction/data/official/../pb115/cache.pkl",
        ):
            with self.subTest(path=path):
                with self.assertRaises(LockboxAccessError):
                    reject_legacy_cache_path(path)
        reject_legacy_cache_path("reproduction/data/official/train.csv")


if __name__ == "__main__":
    unittest.main()
