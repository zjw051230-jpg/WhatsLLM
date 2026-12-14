"""R06A E1 cross-architecture encoder exploration on ephemeral Modal L40S.

The host-side module is intentionally offline-safe: importing it never loads a
model or starts a Modal function. ``--dry-run-manifest`` checks the exact data
upload whitelist and frozen Dev-50 split contract without training or network
access.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

try:
    import modal
except ModuleNotFoundError:  # Offline test and analysis environments.
    modal = None  # type: ignore[assignment]


class DataContractError(ValueError):
    """Raised when an E1 data, artifact, or compute contract fails."""


PROJECT_ROOT = Path(__file__).resolve().parents[4]
APP_NAME = "whatsllm-r06a-explore-e1-l40s"
VOLUME_NAME = "whatsllm-r06-cache"
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
GLOBAL_SEED = 20261207
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261207
L40S_USD_PER_HOUR = 1.99
BILLING_RESERVE_MULTIPLIER = 1.15

APPROVED_DATA_UPLOADS: tuple[str, ...] = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet",
)
CODE_UPLOAD_DIRECTORY = "src/whatsllm"
FORBIDDEN_FILENAME_MARKERS = (
    "train.csv",
    "holdout",
    "lockbox",
    "remote_gpu",
    ".modal.toml",
    ".env",
    "secret",
    "prompt_bank",
)
IGNORED_CODE_SUFFIXES = {".pyc", ".pt", ".parquet", ".csv", ".npz"}
CODE_UPLOAD_IGNORE = [
    "**/__pycache__/**",
    "**/*.pyc",
    "**/*.pt",
    "**/*.parquet",
    "**/*.csv",
    "**/*.npz",
    "**/*prompt_bank*",
    "**/*holdout*",
    "**/*lockbox*",
    "**/*secret*",
    "**/*.env",
    "**/.env",
    "**/*.modal.toml",
    "**/*remote_gpu*",
]

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "modernbert_large": {
        "repo_id": "answerdotai/ModernBERT-large",
        "parameter_count_millions": 395,
        "volume_path": "/vol/models/modernbert-large",
        "max_length": 512,
        "microbatch": 16,
        "grad_accum": 2,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.10,
        "max_grad_norm": 1.0,
        "epochs": 4,
        "use_fast_tokenizer": True,
        "attention_implementation": "sdpa",
        "experiments": (
            {
                "experiment_id": "E1a_modernbert_large_d2_512",
                "weighting": "D2",
            },
            {
                "experiment_id": "E1b_modernbert_large_h4_conf_512",
                "weighting": "H4",
            },
        ),
    },
    "deberta_v3_large": {
        "repo_id": "microsoft/deberta-v3-large",
        "parameter_count_millions": 435,
        "volume_path": "/vol/models/deberta-v3-large",
        "max_length": 512,
        "microbatch": 8,
        "grad_accum": 4,
        "learning_rate": 1.5e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.10,
        "max_grad_norm": 1.0,
        "epochs": 5,
        "use_fast_tokenizer": False,
        # DeBERTa-v3's eager path is supported by Transformers 4.51.3 and
        # avoids relying on SDPA support in its custom attention module.
        "attention_implementation": "eager",
        "experiments": (
            {
                "experiment_id": "E1c_deberta_v3_large_d2_512",
                "weighting": "D2",
            },
        ),
    },
}

RELEASE_CONFIG = {
    "single_use_containers": True,
    "min_containers": 0,
    "scaledown_window": 2,
    "max_containers": 1,
}
CACHE_FUNCTION_OPTIONS = {
    "cpu": 2.0,
    "memory": 8192,
    "timeout": 900,
    **RELEASE_CONFIG,
}
GPU_FUNCTION_OPTIONS = {
    "gpu": "L40S",
    "cpu": 4.0,
    "memory": 24576,
    "timeout": 2400,
    **RELEASE_CONFIG,
}
MODAL_FUNCTION_OPTIONS = {
    "cache_e1_encoders": dict(CACHE_FUNCTION_OPTIONS),
    "run_e1_modernbert_large_l40s": dict(GPU_FUNCTION_OPTIONS),
    "run_e1_deberta_large_l40s": dict(GPU_FUNCTION_OPTIONS),
}


def _scope_metadata(split_sha: str = EXPECTED_SPLIT_SHA256) -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
    }


def _canonical_labels() -> tuple[str, ...]:
    from whatsllm.schema import CANONICAL_LABELS

    return tuple(CANONICAL_LABELS)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _forbidden_filename(value: str | Path) -> bool:
    normalized = str(value).replace("\\", "/").casefold()
    return any(marker in normalized for marker in FORBIDDEN_FILENAME_MARKERS)


def _validate_dev50_upload() -> dict[str, Any]:
    """Read only the approved Dev-50 index columns and label-free split file."""
    root = PROJECT_ROOT.resolve()
    projection_path = root / APPROVED_DATA_UPLOADS[0]
    split_path = root / APPROVED_DATA_UPLOADS[4]
    split_sha = _sha256_file(split_path)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("R06 split assignment SHA-256 differs from the frozen digest")
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(projection_path, columns=["id", "prompt_id"])
        metadata = pq.read_metadata(projection_path).metadata or {}
        rows = int(table.num_rows)
        prompts = len(set(str(value) for value in table["prompt_id"].to_pylist()))
        split_binding = metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict")
    except ModuleNotFoundError as missing:
        if missing.name != "pyarrow":
            raise
        venv_python = root / "reproduction/.venvs/ntl-r01-n09-mps/bin/python"
        if not venv_python.is_file():
            raise DataContractError("PyArrow is missing and the offline verification venv is unavailable") from missing
        checker = (
            "import json,sys; import pyarrow.parquet as pq; "
            "p=sys.argv[1]; t=pq.read_table(p,columns=['id','prompt_id']); "
            "m=pq.read_metadata(p).metadata or {}; "
            "print(json.dumps({'rows':t.num_rows,'prompts':len(set(map(str,t['prompt_id'].to_pylist()))),"
            "'split_sha':m.get(b'r06_split_sha256',b'').decode('ascii')}))"
        )
        result = subprocess.run(
            [str(venv_python), "-c", checker, str(projection_path)],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            raise DataContractError("offline PyArrow verifier could not read the Dev-50 projection")
        try:
            parsed = json.loads(result.stdout.strip().splitlines()[-1])
            rows, prompts, split_binding = int(parsed["rows"]), int(parsed["prompts"]), str(parsed["split_sha"])
        except (IndexError, KeyError, ValueError, json.JSONDecodeError) as exc:
            raise DataContractError("offline PyArrow verifier returned malformed output") from exc
    except Exception as exc:
        raise DataContractError(f"Dev-50 projection read failed: {type(exc).__name__}") from exc
    if rows != 900 or prompts != 50:
        raise DataContractError("Dev-50 projection must contain exactly 900 rows and 50 prompts")
    if split_binding != EXPECTED_SPLIT_SHA256:
        raise DataContractError("Dev-50 projection r06_split_sha256 differs from the frozen digest")
    return {
        "path": APPROVED_DATA_UPLOADS[0],
        "rows": rows,
        "prompts": prompts,
        "split_file_sha256": split_sha,
        "r06_split_sha256": split_binding,
    }


def validate_e1_upload_whitelist(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Accept only the six approved files and filtered ``src/whatsllm`` code."""
    if isinstance(paths, (str, os.PathLike)):
        raise DataContractError("upload paths must be passed as a sequence")
    root = PROJECT_ROOT.resolve()
    allowed_files = {Path(value) for value in APPROVED_DATA_UPLOADS}
    uploaded_data: set[Path] = set()
    uploaded_code_directory = False
    normalized: list[Path] = []
    seen_inputs: set[Path] = set()

    for supplied in paths:
        if _forbidden_filename(supplied):
            raise DataContractError(f"forbidden filename in Modal upload list: {supplied}")
        candidate = Path(supplied)
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=False)
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise DataContractError(f"Modal upload path escapes the project root: {supplied}") from exc
        if relative in seen_inputs:
            raise DataContractError(f"duplicate Modal upload path: {relative.as_posix()}")
        seen_inputs.add(relative)

        if relative in allowed_files:
            if not candidate.is_file():
                raise DataContractError(f"approved Modal input is missing: {relative.as_posix()}")
            uploaded_data.add(relative)
            normalized.append(candidate)
            continue

        if relative == Path(CODE_UPLOAD_DIRECTORY):
            if not candidate.is_dir():
                raise DataContractError("approved src/whatsllm code directory is unavailable")
            uploaded_code_directory = True
            for child in sorted(candidate.rglob("*")):
                if child.is_dir():
                    continue
                resolved_child = child.resolve(strict=False)
                try:
                    child_relative = resolved_child.relative_to(root)
                except ValueError as exc:
                    raise DataContractError("source symlink escapes the project root") from exc
                if child_relative.parts[:2] != ("src", "whatsllm"):
                    raise DataContractError("source upload contains a path outside src/whatsllm")
                if "__pycache__" in child_relative.parts or child.suffix.casefold() in IGNORED_CODE_SUFFIXES:
                    continue
                # The exact Modal image ignore rules remove forbidden source
                # helpers (for example the unrelated prompt-bank module).
                if _forbidden_filename(child_relative):
                    continue
                normalized.append(resolved_child)
            continue

        if relative.parts[:2] == ("src", "whatsllm"):
            if not candidate.is_file():
                raise DataContractError(f"source upload is not a regular file: {relative.as_posix()}")
            if "__pycache__" in relative.parts or candidate.suffix.casefold() in IGNORED_CODE_SUFFIXES:
                continue
            if _forbidden_filename(relative):
                raise DataContractError(f"forbidden filename in source upload: {relative.as_posix()}")
            normalized.append(candidate)
            continue

        raise DataContractError(f"unapproved Modal upload path: {relative.as_posix()}")

    missing = sorted(path.as_posix() for path in allowed_files - uploaded_data)
    if missing or not uploaded_code_directory:
        raise DataContractError(
            f"Modal upload list must contain all six approved files and src/whatsllm; missing={missing}"
        )
    if any(_forbidden_filename(path.relative_to(root)) for path in normalized):
        raise DataContractError("filtered Modal upload contains a forbidden filename")
    _validate_dev50_upload()
    return sorted(set(normalized))


def _build_upload_path_list() -> list[Path]:
    return [PROJECT_ROOT / item for item in APPROVED_DATA_UPLOADS] + [PROJECT_ROOT / CODE_UPLOAD_DIRECTORY]


def dry_run_manifest() -> dict[str, Any]:
    """Return the offline-only compute plan without Modal or model access."""
    projection = _validate_dev50_upload()
    return {
        "format": "r06a_explore_e1_encoders_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "modal_api_version": EXPECTED_MODAL_VERSION,
        **_scope_metadata(),
        "approved_data_uploads": list(APPROVED_DATA_UPLOADS),
        "code_upload_directory": CODE_UPLOAD_DIRECTORY,
        "code_upload_ignored": list(CODE_UPLOAD_IGNORE),
        "projection_preflight": projection,
        "models": {
            key: {
                "repo_id": config["repo_id"],
                "parameter_count_millions": config["parameter_count_millions"],
                "volume_path": config["volume_path"],
                "experiments": [dict(item) for item in config["experiments"]],
                "max_length": config["max_length"],
                "microbatch": config["microbatch"],
                "grad_accum": config["grad_accum"],
                "effective_batch_size": config["microbatch"] * config["grad_accum"],
                "learning_rate": config["learning_rate"],
                "epochs": config["epochs"],
            }
            for key, config in MODEL_CONFIGS.items()
        },
        "functions": MODAL_FUNCTION_OPTIONS,
        "h4": {
            "incomplete_relative_weight": 0.5,
            "official_to_external_mass_ratio": 2.0,
            "uniform_class_total_mass": True,
        },
        "cold_start_contract": {
            "all_folds": "CPU-float32 checkpoint integrity and BF16 reload-vs-OOF max_abs_diff < 2e-3 with zero label mismatch",
            "fold_0_fp32": "batch1-vs-batch4 < 1e-4 and zero mismatch; batch4-vs-reloaded-batch4 < 1e-5 and zero mismatch",
            "bf16_batch1_vs_batch4": "logged transparently and not gated",
        },
        "paired_prompt_cluster_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "no_local_modal_run": True,
        "no_local_model_load_or_training": True,
    }


def compute_d2_class_mass_weights(
    labels: Sequence[str],
    is_external: Sequence[bool],
    *,
    official_to_external_mass_ratio: float = 2.0,
):
    """Equalize total class mass and assign uniform D2 mass within each source."""
    label_values = list(labels)
    return _compute_source_class_mass_weights(
        label_values,
        is_external,
        is_incomplete_pool=[False] * len(label_values),
        incomplete_relative_weight=1.0,
        official_to_external_mass_ratio=official_to_external_mass_ratio,
        use_confidence_weights=False,
    )


def compute_h4_confidence_class_mass_weights(
    labels: Sequence[str],
    is_external: Sequence[bool],
    is_incomplete_pool: Sequence[bool],
    incomplete_relative_weight: float = 0.5,
    official_to_external_mass_ratio: float = 2.0,
):
    """Compute uniform-class H4 weights with P2 at half P1 per-row mass.

    In any mixed external class, P1 rows first receive raw multiplier 1 and P2
    rows receive ``incomplete_relative_weight``. Those row multipliers are then
    normalized to make total external mass exactly one third of the class mass
    at the requested 2:1 official-to-external ratio.
    """
    return _compute_source_class_mass_weights(
        labels,
        is_external,
        is_incomplete_pool,
        incomplete_relative_weight=incomplete_relative_weight,
        official_to_external_mass_ratio=official_to_external_mass_ratio,
        use_confidence_weights=True,
    )


def _compute_source_class_mass_weights(
    labels: Sequence[str],
    is_external: Sequence[bool],
    is_incomplete_pool: Sequence[bool],
    *,
    incomplete_relative_weight: float,
    official_to_external_mass_ratio: float,
    use_confidence_weights: bool,
):
    import numpy as np

    label_values = list(labels)
    external_values = list(is_external)
    incomplete_values = list(is_incomplete_pool)
    if not label_values or len(external_values) != len(label_values) or len(incomplete_values) != len(label_values):
        raise DataContractError("labels, external flags, and P2 flags must be non-empty aligned vectors")
    if any(not isinstance(value, (bool, np.bool_)) for value in external_values + incomplete_values):
        raise DataContractError("external and incomplete-pool flags must be boolean")
    ratio = float(official_to_external_mass_ratio)
    p2_weight = float(incomplete_relative_weight)
    if not math.isfinite(ratio) or ratio <= 0:
        raise DataContractError("official_to_external_mass_ratio must be positive and finite")
    if not math.isfinite(p2_weight) or p2_weight <= 0:
        raise DataContractError("incomplete_relative_weight must be positive and finite")

    canonical = _canonical_labels()
    labels_array = np.asarray([str(value) for value in label_values], dtype=object)
    external = np.asarray(external_values, dtype=bool)
    incomplete = np.asarray(incomplete_values, dtype=bool) & external
    unknown = set(labels_array.tolist()).difference(canonical)
    if unknown:
        raise DataContractError(f"labels contain unknown canonical classes: {sorted(unknown)}")
    missing = set(canonical).difference(labels_array.tolist())
    if missing:
        raise DataContractError(f"training data lack canonical classes: {sorted(missing)}")

    class_mass = len(labels_array) / float(len(canonical))
    weights = np.zeros(len(labels_array), dtype=np.float64)
    for label in canonical:
        class_mask = labels_array == label
        official_mask = class_mask & ~external
        external_mask = class_mask & external
        n_official = int(official_mask.sum())
        n_external = int(external_mask.sum())
        if n_official == 0:
            raise DataContractError(f"class {label} has no official rows for the 2:1 mass contract")
        if n_external:
            official_mass = class_mass * ratio / (ratio + 1.0)
            external_mass = class_mass / (ratio + 1.0)
        else:
            official_mass, external_mass = class_mass, 0.0
        weights[official_mask] = official_mass / n_official
        if n_external:
            if use_confidence_weights:
                multipliers = np.where(incomplete[external_mask], p2_weight, 1.0).astype(np.float64)
            else:
                multipliers = np.ones(n_external, dtype=np.float64)
            weights[external_mask] = external_mass * multipliers / multipliers.sum(dtype=np.float64)

    mean = float(weights.mean(dtype=np.float64))
    if not np.isfinite(weights).all() or np.any(weights <= 0) or not math.isfinite(mean) or mean <= 0:
        raise DataContractError("sample weights must be finite and positive")
    weights /= mean
    if not math.isclose(float(weights.mean(dtype=np.float64)), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise DataContractError("sample weights failed mean-one normalization")
    return weights


def evaluate_cold_start_fold_contract(fold: int, evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the approved BF16 reload and fold-0 FP32 invariance gates."""

    def finite_below(name: str, threshold: float) -> bool:
        value = evidence.get(name)
        return isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) < threshold

    integrity = evidence.get("checkpoint_integrity_passed") is True
    reload_pass = (
        finite_below("reload_vs_oof_bf16_max_abs_diff", 2e-3)
        and evidence.get("reload_vs_oof_bf16_label_mismatch_rate") == 0.0
    )
    fp32_pass = True
    if int(fold) == 0:
        fp32_pass = (
            finite_below("batch1_vs_batch4_fp32_max_abs_diff", 1e-4)
            and evidence.get("batch1_vs_batch4_fp32_label_mismatch_rate") == 0.0
            and finite_below("fp32_batch4_vs_reloaded_batch4_max_abs_diff", 1e-5)
            and evidence.get("fp32_batch4_vs_reloaded_batch4_label_mismatch_rate") == 0.0
        )
    return {
        "fold": int(fold),
        "checkpoint_integrity_passed": integrity,
        "bf16_reload_vs_oof_passed": reload_pass,
        "fp32_batch_invariance_passed": fp32_pass,
        "passed": bool(integrity and reload_pass and fp32_pass),
        # Deliberately report this value but never include it in the gate: CUDA
        # BF16 SDPA may select different kernels for batch sizes 1 and 4.
        "batch1_vs_batch4_bf16_max_abs_diff": evidence.get("batch1_vs_batch4_bf16_max_abs_diff"),
    }


def validate_cold_start_parity_contract(fold_evidence: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Require all five folds, and only fold 0's FP32 batch invariance, to pass."""
    expected_folds = set(range(5))
    if set(int(fold) for fold in fold_evidence) != expected_folds:
        return {"passed": False, "folds_checked": len(fold_evidence), "fold_results": {}}
    checks = {
        int(fold): evaluate_cold_start_fold_contract(int(fold), evidence)
        for fold, evidence in fold_evidence.items()
    }
    return {
        "passed": all(result["passed"] for result in checks.values()),
        "folds_checked": len(checks),
        "fold_results": {str(fold): result for fold, result in sorted(checks.items())},
        "bf16_batch1_vs_batch4_is_gating": False,
    }


def validate_volume_fold_artifact_contract(
    manifest: Mapping[str, Any],
    *,
    experiment_id: str,
    fold: int,
    checkpoint_bytes: bytes,
    predictions_bytes: bytes,
    report_bytes: bytes,
    base_model_revision: str,
    base_model_manifest_sha256: str,
) -> dict[str, Any]:
    """Verify scope, model provenance, and SHA-256 before reusing a Volume fold."""
    scope = _scope_metadata()
    if not isinstance(manifest, Mapping):
        raise DataContractError("Volume fold manifest must be a JSON object")
    for key, value in scope.items():
        if manifest.get(key) != value:
            raise DataContractError(f"Volume artifact scope mismatch for {key}")
    if (
        manifest.get("experiment_id") != experiment_id
        or manifest.get("fold") != int(fold)
        or manifest.get("checkpoint_dtype") != "float32"
        or manifest.get("base_model_revision") != base_model_revision
        or manifest.get("base_model_manifest_sha256") != base_model_manifest_sha256
    ):
        raise DataContractError("Volume artifact fold or base-model provenance mismatch")
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise DataContractError("Volume artifact manifest lacks its file table")
    payloads = {
        "checkpoint.pt": checkpoint_bytes,
        "predictions.npz": predictions_bytes,
        "fold_report.json": report_bytes,
    }
    for name, payload in payloads.items():
        record = files.get(name)
        if not isinstance(record, Mapping):
            raise DataContractError(f"Volume manifest omits {name}")
        if record.get("sha256") != _sha256_bytes(payload) or record.get("size_bytes") != len(payload):
            raise DataContractError(f"Volume artifact SHA-256 or size mismatch: {name}")
    try:
        report = json.loads(report_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError("Volume fold report is not valid UTF-8 JSON") from exc
    if not isinstance(report, dict):
        raise DataContractError("Volume fold report must be a JSON object")
    for key, value in scope.items():
        if report.get(key) != value:
            raise DataContractError(f"Volume fold report scope mismatch for {key}")
    if (
        report.get("experiment_id") != experiment_id
        or report.get("fold") != int(fold)
        or report.get("checkpoint_dtype") != "float32"
        or report.get("base_model_revision") != base_model_revision
        or report.get("base_model_manifest_sha256") != base_model_manifest_sha256
        or report.get("checkpoint_sha256") != _sha256_bytes(checkpoint_bytes)
        or report.get("predictions_sha256") != _sha256_bytes(predictions_bytes)
        or not isinstance(report.get("wall_seconds"), (int, float))
        or not math.isfinite(float(report["wall_seconds"]))
        or float(report["wall_seconds"]) < 0
    ):
        raise DataContractError("Volume fold report provenance or checkpoint digest mismatch")
    return report


def _serialize_oof_parquet(frame: Any) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update({key.encode("ascii"): value.encode("ascii") for key, value in _scope_metadata().items()})
    output = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), output, compression="zstd", version="2.6")
    return output.getvalue().to_pybytes()


def _serialize_predictions_npz(ids: Sequence[str], logits: Any, probabilities: Any) -> bytes:
    import numpy as np

    id_array = np.asarray([str(value) for value in ids], dtype=str)
    logits_array = np.asarray(logits, dtype=np.float64)
    probabilities_array = np.asarray(probabilities, dtype=np.float64)
    if logits_array.ndim != 2 or logits_array.shape != probabilities_array.shape or len(id_array) != len(logits_array):
        raise DataContractError("prediction IDs, logits, and probability matrices are not aligned")
    output = io.BytesIO()
    np.savez_compressed(
        output,
        ids=id_array,
        logits=logits_array,
        probabilities=probabilities_array,
        training_scope=np.asarray([TRAINING_SCOPE], dtype=str),
        competition_submission_scope_status=np.asarray([SUBMISSION_SCOPE], dtype=str),
        r06_split_sha256=np.asarray([EXPECTED_SPLIT_SHA256], dtype=str),
    )
    return output.getvalue()


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-manifest", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run_manifest:
        parser.error("direct Python execution supports only --dry-run-manifest; use Modal CLI for cloud execution")
    validated = validate_e1_upload_whitelist(_build_upload_path_list())
    manifest = dry_run_manifest()
    manifest["validated_upload_file_count"] = len(validated)
    manifest["validated_upload_bytes"] = int(sum(path.stat().st_size for path in validated))
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return 0


def _runtime_project_root() -> Path:
    fixed = Path("/root")
    if (fixed / APPROVED_DATA_UPLOADS[0]).is_file():
        return fixed
    if (PROJECT_ROOT / APPROVED_DATA_UPLOADS[0]).is_file():
        return PROJECT_ROOT
    raise FileNotFoundError("Modal container lacks the approved R06A data inputs under /root")


def _load_remote_inputs():
    """Load only the whitelisted Dev-50, admitted P1/P2, frozen split, and B03 files."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS

    root = _runtime_project_root()
    projection_path = root / APPROVED_DATA_UPLOADS[0]
    split_path = root / APPROVED_DATA_UPLOADS[4]
    split_sha = _sha256_file(split_path)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("uploaded label-free split assignment SHA-256 mismatch")
    dev_table = pq.read_table(projection_path)
    dev_metadata = dev_table.schema.metadata or {}
    if (
        dev_table.num_rows != 900
        or dev_metadata.get(b"r06_split_sha256") != EXPECTED_SPLIT_SHA256.encode("ascii")
        or dev_metadata.get(b"n_dev_prompts") != b"50"
        or dev_metadata.get(b"holdout_100_excluded") != b"true"
    ):
        raise DataContractError("uploaded Dev-50 projection row, prompt, or sealed-scope metadata failed")
    expected_dev_columns = {"id", "prompt_id", "text", "model", "r06_dev_fold"}
    if set(dev_table.column_names) != expected_dev_columns:
        raise DataContractError("Dev-50 projection has unexpected columns")
    dev = dev_table.to_pandas()
    for column in ("id", "prompt_id", "text", "model"):
        dev[column] = dev[column].astype(str)
    dev["r06_dev_fold"] = dev["r06_dev_fold"].astype(int)
    if (
        dev["id"].duplicated().any()
        or dev["text"].str.len().eq(0).any()
        or dev["prompt_id"].nunique() != 50
        or set(dev["r06_dev_fold"]) != set(range(5))
        or set(dev["model"]) != set(CANONICAL_LABELS)
        or dev.groupby("r06_dev_fold").size().reindex(range(5)).tolist() != [180] * 5
        or dev.groupby("r06_dev_fold")["prompt_id"].nunique().reindex(range(5)).tolist() != [10] * 5
    ):
        raise DataContractError("Dev-50 labels, rows, IDs, prompts, or folds violate the frozen contract")
    class_counts = dev["model"].value_counts().reindex(CANONICAL_LABELS, fill_value=0)
    if class_counts.tolist() != [50] * len(CANONICAL_LABELS):
        raise DataContractError("Dev-50 must contain 50 examples per canonical class")

    manifest_path = root / APPROVED_DATA_UPLOADS[3]
    admission = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        admission.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or admission.get("no_training_authorized") is not False
        or admission.get("no_submission_authorized") is not True
        or admission.get("competition_submission_scope_status") != SUBMISSION_SCOPE
    ):
        raise DataContractError("P1/P2 manifest does not authorize local-research training")
    expected_artifacts = {
        "P1": (APPROVED_DATA_UPLOADS[1], 2466),
        "P2": (APPROVED_DATA_UPLOADS[2], 767),
    }
    artifacts = admission.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 2:
        raise DataContractError("admission manifest must contain exactly P1 and P2 artifacts")
    external_frames = []
    seen_sources: set[str] = set()
    external_columns = ["id", "model", "text", "rejection_reason", "r03_linked_component_match"]
    for artifact in artifacts:
        if not isinstance(artifact, dict) or artifact.get("name") not in expected_artifacts:
            raise DataContractError("admission manifest has an unknown P1/P2 artifact")
        source = str(artifact["name"])
        expected_path, expected_rows = expected_artifacts[source]
        if artifact.get("path") != expected_path or artifact.get("admitted_rows") != expected_rows:
            raise DataContractError(f"admitted {source} path or row count differs from the exact upload contract")
        path = root / expected_path
        actual_sha = _sha256_file(path)
        if actual_sha != artifact.get("sha256"):
            raise DataContractError(f"admitted {source} artifact SHA-256 differs from its manifest")
        table = pq.read_table(path, columns=external_columns)
        if table.num_rows != expected_rows:
            raise DataContractError(f"admitted {source} table row count is invalid")
        frame = table.to_pandas()
        frame["id"] = frame["id"].astype(str)
        frame["text"] = frame["text"].astype(str)
        frame["model"] = frame["model"].astype(str)
        linked = frame["r03_linked_component_match"].fillna(False).astype(bool)
        frame = frame.loc[~linked].copy()
        frame["source"] = source
        frame["is_external"] = True
        frame["is_incomplete_pool"] = source == "P2"
        external_frames.append(frame[["id", "text", "model", "source", "is_external", "is_incomplete_pool"]])
        seen_sources.add(source)
    if seen_sources != {"P1", "P2"}:
        raise DataContractError("admitted P1/P2 input must contain both sources")
    external = pd.concat(external_frames, ignore_index=True)
    # The two source files are admitted as an exact 3,233-row external pool.
    if len(external) != 3233 or external["id"].duplicated().any():
        raise DataContractError("admitted P1+P2 pool must have 3,233 unique rows after linked-row exclusion")
    if set(external["model"]).difference(CANONICAL_LABELS) or set(external["id"]) & set(dev["id"]):
        raise DataContractError("P1/P2 labels or IDs overlap the Dev-50 split")

    b03_path = root / APPROVED_DATA_UPLOADS[5]
    b03_table = pq.read_table(b03_path)
    b03_metadata = b03_table.schema.metadata or {}
    for key, expected in _scope_metadata().items():
        if b03_metadata.get(key.encode("ascii")) != expected.encode("ascii"):
            raise DataContractError("B03_D2 OOF scope or R06 split metadata is invalid")
    probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
    if not set(["id", "pred_model", *probability_columns]).issubset(b03_table.column_names):
        raise DataContractError("B03_D2 OOF lacks IDs, predictions, or canonical probabilities")
    b03 = b03_table.select(["id", "pred_model", *probability_columns]).to_pandas()
    b03["id"] = b03["id"].astype(str)
    if len(b03) != 900 or b03["id"].duplicated().any() or set(b03["id"]) != set(dev["id"]):
        raise DataContractError("B03_D2 OOF does not align exactly to Dev-50 IDs")
    b03 = b03.set_index("id").loc[dev["id"]]
    b03_probabilities = b03[probability_columns].to_numpy(dtype=np.float64)
    if (
        b03_probabilities.shape != (900, len(CANONICAL_LABELS))
        or not np.isfinite(b03_probabilities).all()
        or np.any(b03_probabilities < 0)
        or not np.allclose(b03_probabilities.sum(axis=1), 1.0, atol=1e-6)
    ):
        raise DataContractError("B03_D2 probabilities must be finite normalized 18-class vectors")
    return root, dev.reset_index(drop=True), external.reset_index(drop=True), b03_probabilities, split_sha


def _model_manifest_digest(files: Sequence[Mapping[str, Any]]) -> str:
    canonical = json.dumps(list(files), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes(canonical)


def _model_file_entries(model_dir: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            entries.append(
                {
                    "path": path.relative_to(model_dir).as_posix(),
                    "size_bytes": int(path.stat().st_size),
                    "sha256": _sha256_file(path),
                }
            )
    return entries


def _verified_cached_models(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not manifest_path.is_file():
        raise DataContractError("cached encoder download manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataContractError("cached encoder download manifest is malformed") from exc
    for key, expected in _scope_metadata().items():
        if manifest.get(key) != expected:
            raise DataContractError(f"cached model manifest scope mismatch for {key}")
    models = manifest.get("models")
    if not isinstance(models, dict):
        raise DataContractError("cached encoder manifest lacks its model entries")
    verified: dict[str, Any] = {}
    for key, config in MODEL_CONFIGS.items():
        entry = models.get(key)
        if not isinstance(entry, dict) or entry.get("repo_id") != config["repo_id"]:
            raise DataContractError(f"cached model entry mismatch: {key}")
        revision = str(entry.get("resolved_commit_sha", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise DataContractError(f"cached model {key} lacks a resolved commit SHA")
        model_dir = Path(config["volume_path"])
        recorded = entry.get("files")
        if not isinstance(recorded, list) or not recorded:
            raise DataContractError(f"cached model {key} lacks its full file SHA-256 inventory")
        actual = _model_file_entries(model_dir)
        actual_map = {item["path"]: item for item in actual}
        expected_map = {item.get("path"): item for item in recorded if isinstance(item, dict)}
        if not expected_map or set(actual_map) != set(expected_map):
            raise DataContractError(f"cached model {key} file inventory differs from download_manifest.json")
        for relative, record in expected_map.items():
            if (
                actual_map[relative].get("sha256") != record.get("sha256")
                or actual_map[relative].get("size_bytes") != record.get("size_bytes")
            ):
                raise DataContractError(f"cached model {key} SHA-256 mismatch: {relative}")
        if not any(Path(item["path"]).suffix.casefold() in {".safetensors", ".bin"} for item in actual):
            raise DataContractError(f"cached model {key} has no recognized weight files")
        digest = _model_manifest_digest(recorded)
        if entry.get("files_manifest_sha256") != digest:
            raise DataContractError(f"cached model {key} file-manifest digest mismatch")
        verified[key] = {**entry, "files_manifest_sha256": digest}
    return manifest, verified


def _cache_e1_encoders_remote() -> dict[str, Any]:
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download

    start = time.perf_counter()
    volume_root = Path("/vol/models")
    volume_root.mkdir(parents=True, exist_ok=True)
    manifest_path = volume_root / "download_manifest.json"
    old_manifest: dict[str, Any] | None = None
    verified_old: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            old_manifest, verified_old = _verified_cached_models(manifest_path)
        except Exception:
            old_manifest, verified_old = None, {}
    if set(verified_old) == set(MODEL_CONFIGS):
        return {
            "status": "VERIFIED_CACHE_REUSED",
            "models": {
                key: {
                    "repo_id": value["repo_id"],
                    "resolved_commit_sha": value["resolved_commit_sha"],
                    "files_manifest_sha256": value["files_manifest_sha256"],
                }
                for key, value in verified_old.items()
            },
            "wall_seconds": float(time.perf_counter() - start),
            **_scope_metadata(),
        }

    os.environ["HF_HOME"] = "/vol/huggingface"
    os.environ["HUGGINGFACE_HUB_CACHE"] = "/vol/huggingface/hub"
    api = HfApi()
    models: dict[str, Any] = {}
    if old_manifest is not None:
        old_models = old_manifest.get("models", {})
        for key, value in verified_old.items():
            models[key] = dict(value)
    else:
        old_models = {}
    for key, config in MODEL_CONFIGS.items():
        if key in verified_old:
            continue
        repo_id = config["repo_id"]
        resolved_commit = str(api.model_info(repo_id, revision="main").sha)
        if not re.fullmatch(r"[0-9a-f]{40}", resolved_commit):
            raise DataContractError(f"Hugging Face did not resolve a full commit SHA for {repo_id}")
        model_dir = Path(config["volume_path"])
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=repo_id, revision=resolved_commit, local_dir=str(model_dir))
        files = _model_file_entries(model_dir)
        if not files or not any(Path(item["path"]).suffix.casefold() in {".safetensors", ".bin"} for item in files):
            raise DataContractError(f"model download produced no recognized weights: {repo_id}")
        models[key] = {
            "repo_id": repo_id,
            "resolved_commit_sha": resolved_commit,
            "local_path": str(model_dir),
            "files": files,
            "files_manifest_sha256": _model_manifest_digest(files),
        }
    manifest = {
        "format": "r06a_e1_encoder_download_manifest_v1",
        **_scope_metadata(),
        "models": models,
        "file_integrity": "SHA-256 and byte size recorded for every file under each model directory",
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _verified_cached_models(manifest_path)
    # The decorated CPU function commits the shared Volume immediately after
    # this helper returns, including the manifest and both encoder snapshots.
    return {
        "status": "DOWNLOADED_AND_VERIFIED",
        "models": {
            key: {
                "repo_id": value["repo_id"],
                "resolved_commit_sha": value["resolved_commit_sha"],
                "files_manifest_sha256": value["files_manifest_sha256"],
            }
            for key, value in models.items()
        },
        "wall_seconds": float(time.perf_counter() - start),
        "huggingface_hub_version": huggingface_hub.__version__,
        **_scope_metadata(),
    }


def _softmax64(logits: Any):
    import numpy as np

    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def _cpu_float32_state_dict(model, torch_module):
    state = {
        name: value.detach().to(
            device="cpu",
            dtype=(torch_module.float32 if value.is_floating_point() else value.dtype),
        )
        for name, value in model.state_dict().items()
    }
    if any(value.device.type != "cpu" for value in state.values()):
        raise DataContractError("checkpoint state_dict tensors must be on CPU")
    if any(value.is_floating_point() and value.dtype != torch_module.float32 for value in state.values()):
        raise DataContractError("checkpoint floating state_dict tensors must be CPU float32")
    return state


def _assert_cpu_float32_state(state: Any, torch_module) -> None:
    if not isinstance(state, Mapping) or not state:
        raise DataContractError("checkpoint state_dict is empty or malformed")
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch_module.Tensor):
            raise DataContractError("checkpoint state_dict must contain named tensors only")
        if value.device.type != "cpu":
            raise DataContractError("checkpoint state_dict tensors must be CPU-resident")
        if value.is_floating_point() and value.dtype != torch_module.float32:
            raise DataContractError("checkpoint master weights must be float32")


def _run_architecture_remote(architecture: str, *, reuse_volume_folds: bool = True) -> dict[str, Any]:
    """Train or verify all folds for one architecture on a Modal L40S."""
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from whatsllm.schema import CANONICAL_LABELS

    if architecture not in MODEL_CONFIGS:
        raise ValueError(f"unknown E1 encoder architecture: {architecture}")
    config = MODEL_CONFIGS[architecture]
    start_time = time.perf_counter()
    root, dev, external, b03_probabilities, split_sha = _load_remote_inputs()
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("remote R06 split SHA differs from the frozen contract")
    MODEL_VOLUME.reload()
    cache_manifest_path = Path("/vol/models/download_manifest.json")
    cache_manifest, cached_models = _verified_cached_models(cache_manifest_path)
    model_entry = cached_models[architecture]
    base_model_revision = str(model_entry["resolved_commit_sha"])
    base_model_manifest_sha256 = str(model_entry["files_manifest_sha256"])
    base_model_dir = Path(config["volume_path"])
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    if "L40S" not in device_name.upper():
        raise DataContractError(f"Modal GPU is not Nvidia L40S: {device_name}")
    torch.cuda.set_device(0)

    def seed_everything(seed: int) -> None:
        import random

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def build_tokenizer():
        try:
            return AutoTokenizer.from_pretrained(
                str(base_model_dir),
                local_files_only=True,
                use_fast=bool(config["use_fast_tokenizer"]),
            )
        except Exception as exc:
            if architecture == "deberta_v3_large":
                try:
                    from transformers import DebertaV2Tokenizer

                    return DebertaV2Tokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
                except Exception as fallback_exc:
                    raise DataContractError(
                        "DeBERTa-v3 tokenizer load failed with use_fast=False and the SentencePiece fallback"
                    ) from fallback_exc
            raise DataContractError(f"tokenizer load failed for {config['repo_id']}") from exc

    tokenizer = build_tokenizer()

    def new_model(seed: int):
        seed_everything(seed)
        kwargs: dict[str, Any] = {
            "num_labels": len(CANONICAL_LABELS),
            "local_files_only": True,
            "ignore_mismatched_sizes": True,
            "attn_implementation": config["attention_implementation"],
        }
        model = AutoModelForSequenceClassification.from_pretrained(str(base_model_dir), **kwargs)
        model.config.id2label = {index: label for index, label in enumerate(CANONICAL_LABELS)}
        model.config.label2id = {label: index for index, label in enumerate(CANONICAL_LABELS)}
        model.to(device=device, dtype=torch.float32)
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise DataContractError("encoder and classifier master parameters must remain FP32")
        return model

    def bf16_context():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)

    def predict_logits(model, id_text, batch_size: int, *, precision: str = "bf16"):
        if set(id_text.columns) != {"id", "text"}:
            raise DataContractError("inference input columns must be exactly id and text")
        if batch_size <= 0 or precision not in {"bf16", "fp32"}:
            raise ValueError("invalid prediction batch size or precision")
        model.eval()
        texts = id_text["text"].astype(str).tolist()
        outputs = []
        with torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                encoded = tokenizer(
                    texts[offset : offset + batch_size],
                    truncation=True,
                    padding="max_length",
                    max_length=int(config["max_length"]),
                    return_tensors="pt",
                )
                batch = {
                    key: value.to(device)
                    for key, value in encoded.items()
                    if key in {"input_ids", "attention_mask", "token_type_ids"}
                }
                if precision == "bf16":
                    with bf16_context():
                        logits = model(**batch).logits.float()
                else:
                    # FP32 uses the math SDPA backend for deterministic batch
                    # invariance on ModernBERT. DeBERTa remains on eager attention.
                    with sdpa_kernel(SDPBackend.MATH), torch.autocast("cuda", enabled=False):
                        logits = model(**batch).logits.float()
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("encoder prediction produced non-finite logits")
                outputs.append(logits.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(outputs, axis=0)

    external = external.copy()
    external["is_external"] = external["is_external"].astype(bool)
    external["is_incomplete_pool"] = external["is_incomplete_pool"].astype(bool)
    scope = _scope_metadata(split_sha)
    run_root = Path("/vol/runs/NTL-R06A")
    output_files: dict[str, bytes] = {}
    experiment_results: dict[str, Any] = {}
    cold_start_by_experiment: dict[str, Any] = {}

    def make_npz(ids, logits, probabilities) -> bytes:
        return _serialize_predictions_npz(ids, logits, probabilities)

    def read_prediction_archive(payload: bytes, expected_ids: Sequence[str]):
        try:
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                ids = archive["ids"]
                logits = archive["logits"].astype(np.float64)
                probabilities = archive["probabilities"].astype(np.float64)
                for key, expected in scope.items():
                    if archive[key].dtype.kind not in {"U", "S"} or archive[key].tolist() != [expected]:
                        raise DataContractError(f"prediction archive scope mismatch for {key}")
        except (KeyError, ValueError, OSError) as exc:
            raise DataContractError("prediction archive is malformed or uses an unsafe object array") from exc
        if ids.dtype.kind not in {"U", "S"}:
            raise DataContractError("prediction archive IDs must be non-object strings")
        if ids.tolist() != [str(value) for value in expected_ids]:
            raise DataContractError("prediction archive IDs or order do not match the validation fold")
        if (
            logits.shape != (len(ids), len(CANONICAL_LABELS))
            or probabilities.shape != logits.shape
            or not np.isfinite(logits).all()
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
        ):
            raise DataContractError("prediction archive logits/probabilities have invalid shape or values")
        return logits, probabilities

    def checkpoint_bytes_from_model(model, experiment_id: str, fold: int, seed: int) -> bytes:
        payload = {
            "format_version": "r06a_e1_encoder_checkpoint_v1",
            "state_dict": _cpu_float32_state_dict(model, torch),
            "label_order": list(CANONICAL_LABELS),
            "experiment_id": experiment_id,
            "fold": int(fold),
            "seed": int(seed),
            "checkpoint_dtype": "float32",
            "model_key": architecture,
            "model_repo_id": config["repo_id"],
            "base_model_revision": base_model_revision,
            "base_model_manifest_sha256": base_model_manifest_sha256,
            **scope,
        }
        output = io.BytesIO()
        torch.save(payload, output)
        return output.getvalue()

    def cold_start_fold(
        checkpoint_bytes: bytes,
        predictions_bytes: bytes,
        validation,
        experiment_id: str,
        fold: int,
        seed: int,
    ) -> dict[str, Any]:
        checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise DataContractError("weights_only checkpoint is not a dictionary")
        for key, value in scope.items():
            if checkpoint.get(key) != value:
                raise DataContractError(f"checkpoint scope mismatch for {key}")
        expected_checkpoint = {
            "format_version": "r06a_e1_encoder_checkpoint_v1",
            "experiment_id": experiment_id,
            "fold": int(fold),
            "seed": int(seed),
            "checkpoint_dtype": "float32",
            "model_key": architecture,
            "model_repo_id": config["repo_id"],
            "base_model_revision": base_model_revision,
            "base_model_manifest_sha256": base_model_manifest_sha256,
            "label_order": list(CANONICAL_LABELS),
        }
        if any(checkpoint.get(key) != value for key, value in expected_checkpoint.items()):
            raise DataContractError("checkpoint model or fold provenance mismatch")
        checkpoint_state = checkpoint.get("state_dict")
        _assert_cpu_float32_state(checkpoint_state, torch)
        validation_ids = validation["id"].astype(str).tolist()
        oof_logits, oof_probabilities = read_prediction_archive(predictions_bytes, validation_ids)

        cold_model = new_model(seed)
        cold_model.load_state_dict(checkpoint_state, strict=True)
        cold_model.to(device=device, dtype=torch.float32)
        bf16_reloaded_logits = predict_logits(cold_model, validation[["id", "text"]], 4, precision="bf16")
        bf16_reloaded_probabilities = _softmax64(bf16_reloaded_logits)
        reload_difference = float(np.max(np.abs(bf16_reloaded_probabilities - oof_probabilities)))
        reload_mismatch = float(
            np.mean(bf16_reloaded_probabilities.argmax(axis=1) != oof_probabilities.argmax(axis=1))
        )
        evidence: dict[str, Any] = {
            "checkpoint_integrity_passed": True,
            "reload_vs_oof_bf16_max_abs_diff": reload_difference,
            "reload_vs_oof_bf16_label_mismatch_rate": reload_mismatch,
            "batch1_vs_batch4_bf16_max_abs_diff": None,
            "batch1_vs_batch4_bf16_label_mismatch_rate": None,
            "batch1_vs_batch4_fp32_max_abs_diff": None,
            "batch1_vs_batch4_fp32_label_mismatch_rate": None,
            "fp32_batch4_vs_reloaded_batch4_max_abs_diff": None,
            "fp32_batch4_vs_reloaded_batch4_label_mismatch_rate": None,
        }
        if fold == 0:
            bf16_one = _softmax64(predict_logits(cold_model, validation[["id", "text"]], 1, precision="bf16"))
            evidence["batch1_vs_batch4_bf16_max_abs_diff"] = float(
                np.max(np.abs(bf16_one - bf16_reloaded_probabilities))
            )
            evidence["batch1_vs_batch4_bf16_label_mismatch_rate"] = float(
                np.mean(bf16_one.argmax(axis=1) != bf16_reloaded_probabilities.argmax(axis=1))
            )
            fp32_one = _softmax64(predict_logits(cold_model, validation[["id", "text"]], 1, precision="fp32"))
            fp32_four = _softmax64(predict_logits(cold_model, validation[["id", "text"]], 4, precision="fp32"))
            evidence["batch1_vs_batch4_fp32_max_abs_diff"] = float(np.max(np.abs(fp32_one - fp32_four)))
            evidence["batch1_vs_batch4_fp32_label_mismatch_rate"] = float(
                np.mean(fp32_one.argmax(axis=1) != fp32_four.argmax(axis=1))
            )
            second_model = new_model(seed)
            second_model.load_state_dict(checkpoint_state, strict=True)
            second_model.to(device=device, dtype=torch.float32)
            fp32_four_reloaded = _softmax64(
                predict_logits(second_model, validation[["id", "text"]], 4, precision="fp32")
            )
            evidence["fp32_batch4_vs_reloaded_batch4_max_abs_diff"] = float(
                np.max(np.abs(fp32_four - fp32_four_reloaded))
            )
            evidence["fp32_batch4_vs_reloaded_batch4_label_mismatch_rate"] = float(
                np.mean(fp32_four.argmax(axis=1) != fp32_four_reloaded.argmax(axis=1))
            )
            del second_model, fp32_one, fp32_four, fp32_four_reloaded, bf16_one
        del cold_model, checkpoint, checkpoint_state, oof_logits
        torch.cuda.empty_cache()
        gate = evaluate_cold_start_fold_contract(fold, evidence)
        return {**evidence, **gate}

    for experiment in config["experiments"]:
        experiment_id = str(experiment["experiment_id"])
        arm_started = time.perf_counter()
        fold_predictions: dict[int, dict[str, Any]] = {}
        fold_cold_evidence: dict[int, dict[str, Any]] = {}
        fold_reports: dict[int, dict[str, Any]] = {}
        oof_logits_by_id: dict[str, Any] = {}
        oof_probabilities_by_id: dict[str, Any] = {}

        for fold in range(5):
            MODEL_VOLUME.reload()
            validation = dev.loc[dev["r06_dev_fold"] == fold].reset_index(drop=True)
            official_train = dev.loc[dev["r06_dev_fold"] != fold].copy()
            official_train["source"] = "OFFICIAL"
            official_train["is_external"] = False
            official_train["is_incomplete_pool"] = False
            train = pd.concat([official_train, external], ignore_index=True)
            if len(official_train) != 720 or len(validation) != 180 or len(train) != 3953:
                raise DataContractError(
                    "outer fold must contain 720 official, 3,233 external, and 180 validation rows"
                )
            seed = GLOBAL_SEED + int(fold)
            fold_started = time.perf_counter()
            fold_dir = run_root / experiment_id / f"fold_{fold}"
            checkpoint_path = fold_dir / "checkpoint.pt"
            predictions_path = fold_dir / "predictions.npz"
            report_path = fold_dir / "fold_report.json"
            manifest_path = fold_dir / "artifact_manifest.json"
            reusable = None
            if reuse_volume_folds and all(
                path.is_file() for path in (checkpoint_path, predictions_path, report_path, manifest_path)
            ):
                try:
                    checkpoint_payload = checkpoint_path.read_bytes()
                    predictions_payload = predictions_path.read_bytes()
                    report_payload = report_path.read_bytes()
                    manifest_payload = manifest_path.read_bytes()
                    manifest = json.loads(manifest_payload.decode("utf-8"))
                    report = validate_volume_fold_artifact_contract(
                        manifest,
                        experiment_id=experiment_id,
                        fold=fold,
                        checkpoint_bytes=checkpoint_payload,
                        predictions_bytes=predictions_payload,
                        report_bytes=report_payload,
                        base_model_revision=base_model_revision,
                        base_model_manifest_sha256=base_model_manifest_sha256,
                    )
                    logits, probabilities = read_prediction_archive(
                        predictions_payload, validation["id"].astype(str).tolist()
                    )
                    reusable = {
                        "checkpoint": checkpoint_payload,
                        "predictions": predictions_payload,
                        "report": report,
                        "manifest": json.loads(manifest_payload.decode("utf-8")),
                        "logits": logits,
                        "probabilities": probabilities,
                    }
                except Exception as exc:
                    print(
                        f"[VOLUME-REUSE] {experiment_id}/fold_{fold}: rejected unverified fold ({type(exc).__name__})",
                        flush=True,
                    )
            if reusable is not None:
                checkpoint_payload = reusable["checkpoint"]
                predictions_payload = reusable["predictions"]
                logits = reusable["logits"]
                probabilities = reusable["probabilities"]
                report = reusable["report"]
                manifest = reusable["manifest"]
                print(f"[VOLUME-REUSE] {experiment_id}/fold_{fold}: SHA-256 and scope verified", flush=True)
            else:
                model = new_model(seed)
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=float(config["learning_rate"]),
                    weight_decay=float(config["weight_decay"]),
                )
                if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
                    raise DataContractError("FP32 master weights changed before optimizer setup")
                labels_array = train["model"].astype(str).to_numpy(dtype=object)
                external_array = train["is_external"].to_numpy(dtype=bool)
                p2_array = train["is_incomplete_pool"].to_numpy(dtype=bool)
                if experiment["weighting"] == "H4":
                    sample_weights = compute_h4_confidence_class_mass_weights(
                        labels_array,
                        external_array,
                        p2_array,
                        incomplete_relative_weight=0.5,
                        official_to_external_mass_ratio=2.0,
                    )
                else:
                    sample_weights = compute_d2_class_mass_weights(
                        labels_array,
                        external_array,
                        official_to_external_mass_ratio=2.0,
                    )
                if not math.isclose(float(sample_weights.mean()), 1.0, rel_tol=0.0, abs_tol=1e-12):
                    raise DataContractError("training sample weights do not have mean one")
                class_mass_report: dict[str, Any] = {}
                target_class_mass = len(sample_weights) / float(len(CANONICAL_LABELS))
                for label in CANONICAL_LABELS:
                    class_mask = labels_array == label
                    official_mask = class_mask & ~external_array
                    external_mask = class_mask & external_array
                    official_mass = float(sample_weights[official_mask].sum(dtype=np.float64))
                    external_mass = float(sample_weights[external_mask].sum(dtype=np.float64))
                    if not math.isclose(official_mass + external_mass, target_class_mass, rel_tol=0.0, abs_tol=1e-10):
                        raise DataContractError(f"sample weights do not preserve total mass for {label}")
                    if external_mass and not math.isclose(official_mass / external_mass, 2.0, rel_tol=0.0, abs_tol=1e-12):
                        raise DataContractError(f"sample weights do not preserve the 2:1 source ratio for {label}")
                    p1_mask = external_mask & ~p2_array
                    p2_mask = external_mask & p2_array
                    p1_rows = int(p1_mask.sum())
                    p2_rows = int(p2_mask.sum())
                    p2_to_p1_sample_weight_ratio = None
                    if experiment["weighting"] == "H4" and p1_rows and p2_rows:
                        p1_sample_weights = sample_weights[p1_mask]
                        p2_sample_weights = sample_weights[p2_mask]
                        if not np.allclose(p1_sample_weights, p1_sample_weights[0], rtol=0.0, atol=1e-12):
                            raise DataContractError(f"H4 P1 sample weights are not uniform within {label}")
                        if not np.allclose(p2_sample_weights / p1_sample_weights[0], 0.5, rtol=0.0, atol=1e-12):
                            raise DataContractError(f"H4 P2/P1 sample-weight ratio is not 0.5 within {label}")
                        p2_to_p1_sample_weight_ratio = 0.5
                    class_mass_report[label] = {
                        "official_rows": int(official_mask.sum()),
                        "external_rows": int(external_mask.sum()),
                        "p1_rows": p1_rows,
                        "p2_rows": p2_rows,
                        "official_mass": official_mass,
                        "external_mass": external_mass,
                        "class_total_mass": official_mass + external_mass,
                        "p2_to_p1_sample_weight_ratio": p2_to_p1_sample_weight_ratio,
                    }
                target_indices = np.asarray([CANONICAL_LABELS.index(label) for label in labels_array], dtype=np.int64)
                train_text = train["text"].astype(str).tolist()
                microbatch = int(config["microbatch"])
                grad_accum = int(config["grad_accum"])
                microbatches_per_epoch = int(math.ceil(len(train) / microbatch))
                steps_per_epoch = int(math.ceil(microbatches_per_epoch / grad_accum))
                total_steps = steps_per_epoch * int(config["epochs"])
                warmup_steps = int(math.ceil(total_steps * float(config["warmup_ratio"])))
                weight_tensor = torch.as_tensor(sample_weights, dtype=torch.float32, device="cpu")
                history: list[dict[str, Any]] = []
                global_step = 0

                for epoch in range(int(config["epochs"])):
                    epoch_seed = seed + epoch
                    seed_everything(epoch_seed)
                    generator = torch.Generator(device="cpu")
                    generator.manual_seed(epoch_seed)
                    permutation = torch.randperm(len(train), generator=generator).tolist()
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    epoch_losses: list[float] = []
                    optimizer_steps_this_epoch = 0
                    for batch_index, batch_start in enumerate(range(0, len(permutation), microbatch)):
                        indices = permutation[batch_start : batch_start + microbatch]
                        encoded = tokenizer(
                            [train_text[index] for index in indices],
                            truncation=True,
                            padding=True,
                            max_length=int(config["max_length"]),
                            return_tensors="pt",
                        )
                        batch = {
                            key: value.to(device)
                            for key, value in encoded.items()
                            if key in {"input_ids", "attention_mask", "token_type_ids"}
                        }
                        targets = torch.as_tensor(target_indices[indices], dtype=torch.long, device=device)
                        row_weights = weight_tensor[indices].to(device=device, dtype=torch.float32)
                        try:
                            with bf16_context():
                                raw_logits = model(**batch).logits
                            # Keep the DeBERTa-v3 loss and all master parameters
                            # in FP32 even when forward activations use BF16.
                            per_sample_loss = F.cross_entropy(raw_logits.float(), targets, reduction="none")
                        except (RuntimeError, TypeError) as exc:
                            if architecture == "deberta_v3_large":
                                raise DataContractError(
                                    "DeBERTa BF16 autocast failed after logits.float(); FP32 master weights were verified"
                                ) from exc
                            raise
                        weighted_sum = (per_sample_loss * row_weights).sum()
                        if not torch.isfinite(weighted_sum):
                            raise FloatingPointError("encoder generated a non-finite weighted CE loss")
                        group_start_index = (batch_index // grad_accum) * grad_accum
                        group_start_row = group_start_index * microbatch
                        group_end_row = min(len(permutation), (group_start_index + grad_accum) * microbatch)
                        group_rows = group_end_row - group_start_row
                        (weighted_sum / float(group_rows)).backward()
                        epoch_losses.append(float(weighted_sum.detach().cpu()) / float(len(indices)))
                        final_batch = batch_index + 1 == microbatches_per_epoch
                        if (batch_index + 1) % grad_accum == 0 or final_batch:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["max_grad_norm"]))
                            if warmup_steps and global_step < warmup_steps:
                                lr_scale = float(global_step + 1) / float(warmup_steps)
                            else:
                                lr_scale = max(
                                    0.0,
                                    float(total_steps - global_step)
                                    / float(max(1, total_steps - warmup_steps)),
                                )
                            for group in optimizer.param_groups:
                                group["lr"] = float(config["learning_rate"]) * lr_scale
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                            global_step += 1
                            optimizer_steps_this_epoch += 1
                    if optimizer_steps_this_epoch != steps_per_epoch:
                        raise DataContractError("optimizer steps differ from the declared gradient-accumulation schedule")
                    history.append(
                        {
                            "epoch": epoch + 1,
                            "mean_microbatch_weighted_ce": float(np.mean(epoch_losses)),
                            "optimizer_steps": optimizer_steps_this_epoch,
                            "learning_rate_after_epoch": float(optimizer.param_groups[0]["lr"]),
                        }
                    )

                validation_ids = validation["id"].astype(str).tolist()
                logits = predict_logits(model, validation[["id", "text"]], 4, precision="bf16")
                probabilities = _softmax64(logits)
                if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
                    raise DataContractError("fold validation probabilities are invalid")
                predictions_payload = make_npz(validation_ids, logits, probabilities)
                checkpoint_payload = checkpoint_bytes_from_model(model, experiment_id, fold, seed)
                fold_dir.mkdir(parents=True, exist_ok=True)
                checkpoint_path.write_bytes(checkpoint_payload)
                predictions_path.write_bytes(predictions_payload)
                del optimizer, model
                torch.cuda.empty_cache()

                cold_evidence = cold_start_fold(
                    checkpoint_payload,
                    predictions_payload,
                    validation,
                    experiment_id,
                    fold,
                    seed,
                )
                report = {
                    **scope,
                    "format_version": "r06a_e1_encoder_fold_report_v1",
                    "experiment_id": experiment_id,
                    "fold": int(fold),
                    "architecture": architecture,
                    "model_repo_id": config["repo_id"],
                    "base_model_revision": base_model_revision,
                    "base_model_manifest_sha256": base_model_manifest_sha256,
                    "fit_scope": "outer_train_only",
                    "inference_input_columns": ["id", "text"],
                    "checkpoint_dtype": "float32",
                    "precision": "bfloat16_autocast_float32_master_and_checkpoint",
                    "bf16_loss_guard": "FP32 master parameters and logits.float() before cross_entropy",
                    "seed": seed,
                    "official_train_rows": int((~external_array).sum()),
                    "external_train_rows": int(external_array.sum()),
                    "p1_train_rows": int((external_array & ~p2_array).sum()),
                    "p2_train_rows": int((external_array & p2_array).sum()),
                    "validation_rows": int(len(validation)),
                    "validation_prompts": int(validation["prompt_id"].nunique()),
                    "weighting": experiment["weighting"],
                    "training_class_mass": class_mass_report,
                    "optimizer": {
                        "name": "AdamW",
                        "learning_rate": float(config["learning_rate"]),
                        "weight_decay": float(config["weight_decay"]),
                        "warmup_ratio": float(config["warmup_ratio"]),
                        "warmup_steps": warmup_steps,
                        "max_grad_norm": float(config["max_grad_norm"]),
                        "microbatch": microbatch,
                        "grad_accum": grad_accum,
                        "effective_batch_size": microbatch * grad_accum,
                        "optimizer_steps_per_epoch": steps_per_epoch,
                        "total_optimizer_steps": total_steps,
                        "schedule": "linear_warmup_then_linear_decay",
                    },
                    "max_length": int(config["max_length"]),
                    "epochs_completed": int(config["epochs"]),
                    "checkpoint_selection": "fixed_final_epoch_no_outer_peeking",
                    "learning_curve": history,
                    "cold_start_parity": cold_evidence,
                    "wall_seconds": float(time.perf_counter() - fold_started),
                    "checkpoint_sha256": _sha256_bytes(checkpoint_payload),
                    "predictions_sha256": _sha256_bytes(predictions_payload),
                    "device": "cuda",
                    "device_name": device_name,
                }
                report_payload = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
                report_path.write_bytes(report_payload)
                manifest = {
                    **scope,
                    "format_version": "r06a_e1_encoder_artifact_manifest_v1",
                    "experiment_id": experiment_id,
                    "fold": int(fold),
                    "architecture": architecture,
                    "model_repo_id": config["repo_id"],
                    "base_model_revision": base_model_revision,
                    "base_model_manifest_sha256": base_model_manifest_sha256,
                    "checkpoint_dtype": "float32",
                    "device": "cuda",
                    "device_name": device_name,
                    "files": {
                        "checkpoint.pt": {"sha256": _sha256_bytes(checkpoint_payload), "size_bytes": len(checkpoint_payload)},
                        "predictions.npz": {"sha256": _sha256_bytes(predictions_payload), "size_bytes": len(predictions_payload)},
                        "fold_report.json": {"sha256": _sha256_bytes(report_payload), "size_bytes": len(report_payload)},
                    },
                }
                manifest_payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
                manifest_path.write_bytes(manifest_payload)
                report = validate_volume_fold_artifact_contract(
                    manifest,
                    experiment_id=experiment_id,
                    fold=fold,
                    checkpoint_bytes=checkpoint_payload,
                    predictions_bytes=predictions_payload,
                    report_bytes=report_payload,
                    base_model_revision=base_model_revision,
                    base_model_manifest_sha256=base_model_manifest_sha256,
                )
                cold_evidence = dict(cold_evidence)
            if reusable is not None:
                cold_evidence = cold_start_fold(
                    checkpoint_payload,
                    predictions_payload,
                    validation,
                    experiment_id,
                    fold,
                    seed,
                )
                if not isinstance(report.get("cold_start_parity"), dict):
                    raise DataContractError("reused fold report lacks recorded cold-start parity evidence")
                if report["cold_start_parity"].get("passed") is not True:
                    raise DataContractError("reused fold was originally recorded with failed cold-start parity")
            if not cold_evidence.get("passed"):
                raise DataContractError(f"cold-start contract failed for {experiment_id}/fold_{fold}")
            fold_cold_evidence[fold] = cold_evidence
            fold_predictions[fold] = {"logits": logits, "probabilities": probabilities}
            fold_reports[fold] = report
            for row_id, row_logits, row_probabilities in zip(
                validation["id"].astype(str).tolist(), logits, probabilities, strict=True
            ):
                oof_logits_by_id[row_id] = row_logits
                oof_probabilities_by_id[row_id] = row_probabilities
            # Commit after each complete fold so a later timeout can resume only
            # SHA-256-verified checkpoints and predictions.
            MODEL_VOLUME.commit()
            print(
                f"[E1-FOLD] {experiment_id}/fold_{fold}: "
                f"reuse={'yes' if reusable is not None else 'no'} "
                f"reload_bf16={cold_evidence['reload_vs_oof_bf16_max_abs_diff']:.6g} "
                f"batch1_vs_batch4_bf16={cold_evidence.get('batch1_vs_batch4_bf16_max_abs_diff')} "
                f"passed={cold_evidence['passed']}",
                flush=True,
            )
            if fold == 0:
                print(
                    f"[E1-COLD-FP32] {experiment_id}/fold_0: "
                    f"batch1_vs_batch4={cold_evidence['batch1_vs_batch4_fp32_max_abs_diff']:.6g} "
                    f"batch_mismatch={cold_evidence['batch1_vs_batch4_fp32_label_mismatch_rate']:.6g} "
                    f"batch4_vs_reloaded_batch4={cold_evidence['fp32_batch4_vs_reloaded_batch4_max_abs_diff']:.6g} "
                    f"reload_mismatch={cold_evidence['fp32_batch4_vs_reloaded_batch4_label_mismatch_rate']:.6g}",
                    flush=True,
                )

        cold_summary = validate_cold_start_parity_contract(fold_cold_evidence)
        if not cold_summary["passed"]:
            raise DataContractError(f"five-fold cold-start parity failed for {experiment_id}")
        expected_ids = dev["id"].astype(str).tolist()
        if set(oof_probabilities_by_id) != set(expected_ids) or len(oof_probabilities_by_id) != len(expected_ids):
            raise DataContractError(f"{experiment_id} OOF coverage differs from all 900 Dev-50 IDs")
        ordered_logits = np.stack([oof_logits_by_id[identifier] for identifier in expected_ids])
        ordered_probabilities = np.stack([oof_probabilities_by_id[identifier] for identifier in expected_ids])
        oof = dev[["id", "prompt_id", "model", "r06_dev_fold"]].copy()
        oof["fold"] = oof["r06_dev_fold"].astype(int)
        for index, label in enumerate(CANONICAL_LABELS):
            oof[f"logit_{label}"] = ordered_logits[:, index]
            oof[f"prob_{label}"] = ordered_probabilities[:, index]
        oof["pred_model"] = [CANONICAL_LABELS[index] for index in ordered_probabilities.argmax(axis=1)]
        oof_payload = _serialize_oof_parquet(oof)
        oof_path = run_root / experiment_id / "oof.parquet"
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        oof_path.write_bytes(oof_payload)
        MODEL_VOLUME.commit()
        oof_relative = f"runs/NTL-R06A/{experiment_id}/oof.parquet"
        output_files[oof_relative] = oof_payload
        for fold in range(5):
            fold_dir = run_root / experiment_id / f"fold_{fold}"
            for name in ("predictions.npz", "fold_report.json", "artifact_manifest.json"):
                relative = f"runs/NTL-R06A/{experiment_id}/fold_{fold}/{name}"
                output_files[relative] = (fold_dir / name).read_bytes()
        experiment_results[experiment_id] = {
            "architecture": architecture,
            "weighting": experiment["weighting"],
            "epochs": int(config["epochs"]),
            "fold_training_wall_seconds": float(sum(float(item["wall_seconds"]) for item in fold_reports.values())),
            "arm_wall_seconds": float(time.perf_counter() - arm_started),
            "oof_sha256": _sha256_bytes(oof_payload),
            "cold_start_parity": cold_summary,
            "reused_verified_volume_fold_count": int(sum("learning_curve" not in item for item in fold_reports.values())),
            "fold_reports": {str(fold): report for fold, report in fold_reports.items()},
        }
        cold_start_by_experiment[experiment_id] = cold_summary
        del ordered_logits, ordered_probabilities
        torch.cuda.empty_cache()

    gpu_wall_seconds = float(time.perf_counter() - start_time)
    result = {
        "format": "r06a_e1_encoder_gpu_result_v1",
        **scope,
        "architecture": architecture,
        "model_repo_id": config["repo_id"],
        "base_model_revision": base_model_revision,
        "base_model_manifest_sha256": base_model_manifest_sha256,
        "device": device_name,
        "gpu_invocation_wall_seconds": gpu_wall_seconds,
        "experiments": experiment_results,
        "cold_start_parity": cold_start_by_experiment,
        "files": output_files,
    }
    return result


def _write_compact_pullback(files: Mapping[str, bytes]) -> list[str]:
    allowed_experiments = {
        item["experiment_id"]
        for config in MODEL_CONFIGS.values()
        for item in config["experiments"]
    }
    required_paths = {
        f"runs/NTL-R06A/{experiment_id}/oof.parquet"
        for experiment_id in allowed_experiments
    }
    required_paths.update(
        f"runs/NTL-R06A/{experiment_id}/fold_{fold}/{name}"
        for experiment_id in allowed_experiments
        for fold in range(5)
        for name in ("predictions.npz", "fold_report.json", "artifact_manifest.json")
    )
    if set(files) != required_paths:
        missing = sorted(required_paths - set(files))
        extra = sorted(set(files) - required_paths)
        raise DataContractError(f"Modal compact pullback set differs from contract; missing={missing}, extra={extra}")
    written: list[str] = []
    for relative, payload in files.items():
        if not isinstance(payload, bytes):
            raise DataContractError(f"Modal compact artifact is not bytes: {relative}")
        path = Path(relative)
        if (
            path.is_absolute()
            or ".." in path.parts
            or len(path.parts) < 4
            or path.parts[:2] != ("runs", "NTL-R06A")
            or path.parts[2] not in allowed_experiments
            or path.name not in {"oof.parquet", "predictions.npz", "fold_report.json", "artifact_manifest.json"}
        ):
            raise DataContractError(f"Modal returned a path outside the E1 compact pullback contract: {relative}")
        if path.name != "oof.parquet" and (len(path.parts) != 5 or path.parts[3] not in {f"fold_{i}" for i in range(5)}):
            raise DataContractError(f"Modal returned an unexpected E1 fold artifact path: {relative}")
        target = PROJECT_ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        written.append(path.as_posix())
    return sorted(written)


def _analyze_compact_outputs(files: Mapping[str, bytes], gpu_results: Sequence[Mapping[str, Any]], cache_result: Mapping[str, Any]):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.metrics import evaluate_predictions, paired_prompt_cluster_bootstrap
    from whatsllm.schema import CANONICAL_LABELS

    experiment_ids = [
        "E1a_modernbert_large_d2_512",
        "E1b_modernbert_large_h4_conf_512",
        "E1c_deberta_v3_large_d2_512",
    ]
    truth_payload = files[f"runs/NTL-R06A/{experiment_ids[0]}/oof.parquet"]
    truth_table = pq.read_table(io.BytesIO(truth_payload))
    truth_metadata = truth_table.schema.metadata or {}
    for key, value in _scope_metadata().items():
        if truth_metadata.get(key.encode("ascii")) != value.encode("ascii"):
            raise DataContractError("pulled-back E1a OOF scope metadata is invalid")
    truth = truth_table.to_pandas()[["id", "prompt_id", "model"]]
    truth["id"] = truth["id"].astype(str)
    truth["prompt_id"] = truth["prompt_id"].astype(str)
    truth["model"] = truth["model"].astype(str)
    ids = truth["id"].tolist()
    if len(ids) != 900 or len(set(ids)) != 900:
        raise DataContractError("pulled-back E1 OOF truth rows do not cover 900 unique Dev-50 IDs")

    arm_probabilities: dict[str, Any] = {}
    for experiment_id in experiment_ids:
        oof_table = pq.read_table(io.BytesIO(files[f"runs/NTL-R06A/{experiment_id}/oof.parquet"]))
        oof_metadata = oof_table.schema.metadata or {}
        for key, value in _scope_metadata().items():
            if oof_metadata.get(key.encode("ascii")) != value.encode("ascii"):
                raise DataContractError(f"pulled-back OOF scope metadata is invalid for {experiment_id}")
        oof = oof_table.to_pandas()
        if (
            len(oof) != 900
            or oof["id"].astype(str).tolist() != ids
            or oof["model"].astype(str).tolist() != truth["model"].tolist()
        ):
            raise DataContractError(f"pulled-back OOF rows do not align for {experiment_id}")
        probabilities = np.zeros((900, len(CANONICAL_LABELS)), dtype=np.float64)
        covered: set[str] = set()
        for fold in range(5):
            relative = f"runs/NTL-R06A/{experiment_id}/fold_{fold}/predictions.npz"
            report_relative = f"runs/NTL-R06A/{experiment_id}/fold_{fold}/fold_report.json"
            manifest_relative = f"runs/NTL-R06A/{experiment_id}/fold_{fold}/artifact_manifest.json"
            try:
                report = json.loads(files[report_relative].decode("utf-8"))
                artifact_manifest = json.loads(files[manifest_relative].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DataContractError(f"pulled-back fold report/manifest is malformed for {experiment_id}/fold_{fold}") from exc
            if not isinstance(report, dict) or not isinstance(artifact_manifest, dict):
                raise DataContractError(f"pulled-back fold report/manifest must be JSON objects for {experiment_id}/fold_{fold}")
            for key, value in _scope_metadata().items():
                if report.get(key) != value or artifact_manifest.get(key) != value:
                    raise DataContractError(f"pulled-back fold scope metadata is invalid for {experiment_id}/fold_{fold}")
            if (
                report.get("experiment_id") != experiment_id
                or report.get("fold") != fold
                or report.get("checkpoint_dtype") != "float32"
                or artifact_manifest.get("experiment_id") != experiment_id
                or artifact_manifest.get("fold") != fold
                or artifact_manifest.get("checkpoint_dtype") != "float32"
            ):
                raise DataContractError(f"pulled-back fold provenance is invalid for {experiment_id}/fold_{fold}")
            manifest_files = artifact_manifest.get("files")
            if not isinstance(manifest_files, dict):
                raise DataContractError(f"pulled-back fold manifest lacks a file table for {experiment_id}/fold_{fold}")
            for filename, payload in (
                ("predictions.npz", files[relative]),
                ("fold_report.json", files[report_relative]),
            ):
                recorded = manifest_files.get(filename, {})
                if not isinstance(recorded, dict):
                    raise DataContractError(f"pulled-back fold manifest entry is malformed for {experiment_id}/fold_{fold}/{filename}")
                if recorded.get("sha256") != _sha256_bytes(payload) or recorded.get("size_bytes") != len(payload):
                    raise DataContractError(f"pulled-back fold SHA-256 mismatch for {experiment_id}/fold_{fold}/{filename}")
            with np.load(io.BytesIO(files[relative]), allow_pickle=False) as archive:
                fold_ids = archive["ids"]
                fold_probabilities = archive["probabilities"].astype(np.float64)
                for key, value in _scope_metadata().items():
                    if archive[key].tolist() != [value]:
                        raise DataContractError(f"fold prediction scope mismatch for {experiment_id}/fold_{fold}")
            if fold_ids.dtype.kind not in {"U", "S"} or fold_probabilities.shape != (len(fold_ids), 18):
                raise DataContractError(f"fold predictions are unsafe or malformed for {experiment_id}/fold_{fold}")
            selected = oof["r06_dev_fold"].astype(int).to_numpy() == fold
            expected_fold_ids = oof.loc[selected, "id"].astype(str).tolist()
            if fold_ids.tolist() != expected_fold_ids or covered.intersection(fold_ids.tolist()):
                raise DataContractError(f"fold prediction IDs do not align for {experiment_id}/fold_{fold}")
            positions = {identifier: index for index, identifier in enumerate(ids)}
            for row_id, probability in zip(fold_ids.tolist(), fold_probabilities, strict=True):
                probabilities[positions[row_id]] = probability
            covered.update(fold_ids.tolist())
        if covered != set(ids) or not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise DataContractError(f"combined fold predictions are incomplete for {experiment_id}")
        arm_probabilities[experiment_id] = probabilities

    b03_path = PROJECT_ROOT / APPROVED_DATA_UPLOADS[5]
    b03_table = pq.read_table(b03_path)
    b03_metadata = b03_table.schema.metadata or {}
    for key, value in _scope_metadata().items():
        if b03_metadata.get(key.encode("ascii")) != value.encode("ascii"):
            raise DataContractError("local B03_D2 comparator scope metadata is invalid")
    b03 = b03_table.select(["id", *[f"prob_{label}" for label in CANONICAL_LABELS]]).to_pandas()
    b03["id"] = b03["id"].astype(str)
    b03 = b03.set_index("id").loc[ids]
    b03_probabilities = b03[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    if b03_probabilities.shape != (900, 18) or not np.isfinite(b03_probabilities).all():
        raise DataContractError("local B03_D2 probabilities are malformed")

    blend_a_b03 = 0.5 * arm_probabilities[experiment_ids[0]] + 0.5 * b03_probabilities
    blend_c_b03 = 0.5 * arm_probabilities[experiment_ids[2]] + 0.5 * b03_probabilities
    prediction_probabilities = {
        **arm_probabilities,
        "blend_0p5_E1a_0p5_B03_D2": blend_a_b03,
        "blend_0p5_E1c_0p5_B03_D2": blend_c_b03,
    }
    prediction_probabilities["B03_D2"] = b03_probabilities
    prediction_frames: dict[str, Any] = {}
    metric_rows = []
    metrics_by_prediction: dict[str, Any] = {}
    for prediction_id, probabilities in prediction_probabilities.items():
        labels = [CANONICAL_LABELS[index] for index in probabilities.argmax(axis=1)]
        predicted = pd.DataFrame({"id": ids, "model": labels})
        probability_frame = pd.DataFrame(
            probabilities,
            columns=list(CANONICAL_LABELS),
        )
        probability_frame.insert(0, "id", ids)
        metrics = evaluate_predictions(truth, predicted, probability_frame)
        brier = float(np.mean(np.sum((probabilities - np.eye(len(CANONICAL_LABELS))[np.asarray([CANONICAL_LABELS.index(item) for item in truth["model"]])]) ** 2, axis=1)))
        metrics["multi_class_brier_score"] = brier
        metrics_by_prediction[prediction_id] = metrics
        prediction_frames[prediction_id] = predicted
        metric_rows.append(
            {
                **_scope_metadata(),
                "prediction_id": prediction_id,
                "balanced_accuracy_18": metrics["balanced_accuracy_18"],
                "macro_f1": metrics["macro_f1"],
                "multi_class_log_loss": metrics.get("multi_class_log_loss"),
                "multi_class_brier_score": brier,
                "n_rows": metrics["n_rows"],
            }
        )

    comparisons = (
        ("E1a_vs_B03_D2", "B03_D2", experiment_ids[0]),
        ("E1b_vs_E1a", experiment_ids[0], experiment_ids[1]),
        ("E1c_vs_E1a", experiment_ids[0], experiment_ids[2]),
        ("blend_E1a_B03_vs_B03_D2", "B03_D2", "blend_0p5_E1a_0p5_B03_D2"),
        ("blend_E1c_B03_vs_B03_D2", "B03_D2", "blend_0p5_E1c_0p5_B03_D2"),
    )
    bootstrap_rows = []
    bootstrap_results = {}
    for comparison, control_id, treatment_id in comparisons:
        result = paired_prompt_cluster_bootstrap(
            truth,
            prediction_frames[control_id],
            prediction_frames[treatment_id],
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        bootstrap_results[comparison] = {
            "control": control_id,
            "treatment": treatment_id,
            "delta_definition": "treatment_minus_control",
            **result,
        }
        delta = result["delta_b_minus_a"]
        bootstrap_rows.append(
            {
                **_scope_metadata(),
                "comparison": comparison,
                "control": control_id,
                "treatment": treatment_id,
                "delta_definition": "treatment_minus_control",
                "n_prompt_clusters": result["n_prompt_clusters"],
                "n_resamples": result["n_resamples"],
                "n_scoreable_draws": result["n_scoreable_draws"],
                "delta_mean": delta["mean"],
                "delta_ci95_low": delta["ci95_low"],
                "delta_ci95_high": delta["ci95_high"],
            }
        )

    gpu_summaries = []
    for result in gpu_results:
        gpu_summaries.append(
            {
                "architecture": result["architecture"],
                "model_repo_id": result["model_repo_id"],
                "base_model_revision": result["base_model_revision"],
                "base_model_manifest_sha256": result["base_model_manifest_sha256"],
                "device": result["device"],
                "gpu_invocation_wall_seconds": result["gpu_invocation_wall_seconds"],
                "estimated_l40s_cost_usd": (
                    float(result["gpu_invocation_wall_seconds"]) / 3600.0 * L40S_USD_PER_HOUR
                ),
                "experiments": result["experiments"],
            }
        )
    summary = {
        "format": "r06a_explore_e1_encoders_summary_v1",
        **_scope_metadata(),
        "app": APP_NAME,
        "gpu": "Nvidia L40S",
        "gpu_usd_per_hour": L40S_USD_PER_HOUR,
        "models": gpu_summaries,
        "encoder_cache": dict(cache_result),
        "prediction_metrics": metrics_by_prediction,
        "paired_prompt_cluster_bootstrap": bootstrap_results,
        "paired_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "paired_bootstrap_seed": BOOTSTRAP_SEED,
        "h4_design": {
            "motivation": "R06A Section 3.5 stress test showed w=0.5 down-weighting halves label-noise degradation",
            "incomplete_relative_weight": 0.5,
            "official_to_external_mass_ratio": 2.0,
            "normalization": "uniform class total mass and mean sample weight 1.0",
        },
        "comparisons": [item[0] for item in comparisons],
    }
    metrics_csv = pd.DataFrame(metric_rows).to_csv(index=False, lineterminator="\n")
    bootstrap_csv = pd.DataFrame(bootstrap_rows).to_csv(index=False, lineterminator="\n")
    return summary, metrics_csv, bootstrap_csv


def _write_cost_ledger(
    *,
    started_at_utc: str,
    completed_at_utc: str,
    cache_result: Mapping[str, Any],
    gpu_results: Sequence[Mapping[str, Any]],
) -> None:
    """Record Modal runtime/cost estimates required by the project safety brief."""
    ledger_path = PROJECT_ROOT / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.is_file():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataContractError("existing Modal cost ledger is malformed; refusing to replace it") from exc
    else:
        ledger = {"format": "modal_cost_ledger_v1", "runs": []}
    if not isinstance(ledger, dict):
        raise DataContractError("existing Modal cost ledger must be a JSON object")
    if "runs" not in ledger:
        ledger["runs"] = []
    if not isinstance(ledger["runs"], list):
        raise DataContractError("existing Modal cost ledger runs field must be a list")
    gpu_seconds = float(sum(float(item["gpu_invocation_wall_seconds"]) for item in gpu_results))
    ledger["runs"].append(
        {
            "experiment": "R06A_E1_cross_architecture_encoders_H4",
            "started_at_utc": started_at_utc,
            "completed_at_utc": completed_at_utc,
            "gpu_type": "Nvidia L40S",
            "gpu_wall_seconds": gpu_seconds,
            "gpu_usd_per_hour": L40S_USD_PER_HOUR,
            "estimated_gpu_cost_usd": gpu_seconds / 3600.0 * L40S_USD_PER_HOUR,
            "estimated_cost_with_15_percent_reserve_usd": (
                gpu_seconds / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER
            ),
            "cpu_cache_wall_seconds": float(cache_result.get("wall_seconds", 0.0)),
            "cpu_cache_status": cache_result.get("status"),
            **_scope_metadata(),
        }
    )
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _run_modal_job() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("Modal is not installed; use --dry-run-manifest for offline validation")
    validate_e1_upload_whitelist(_build_upload_path_list())
    started = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    cache_result = cache_e1_encoders.remote()
    modernbert_result = run_e1_modernbert_large_l40s.remote(reuse_volume_folds=True)
    deberta_result = run_e1_deberta_large_l40s.remote(reuse_volume_folds=True)
    gpu_results = [modernbert_result, deberta_result]
    combined_files: dict[str, bytes] = {}
    for result in gpu_results:
        returned = result.get("files")
        if not isinstance(returned, dict):
            raise DataContractError("Modal architecture function did not return compact artifact bytes")
        overlap = set(combined_files) & set(returned)
        if overlap:
            raise DataContractError(f"Modal architecture outputs collide: {sorted(overlap)}")
        combined_files.update(returned)
    summary, metrics_csv, bootstrap_csv = _analyze_compact_outputs(combined_files, gpu_results, cache_result)
    pulled_back = _write_compact_pullback(combined_files)
    artifacts_root = PROJECT_ROOT / "research/NTL-R06A/artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    output_payloads = {
        "explore_e1_encoders_summary.json": json.dumps(
            summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        ).encode("utf-8") + b"\n",
        "explore_e1_encoders_metrics.csv": metrics_csv.encode("utf-8"),
        "explore_e1_encoders_paired_bootstrap.csv": bootstrap_csv.encode("utf-8"),
    }
    for name, payload in output_payloads.items():
        (artifacts_root / name).write_bytes(payload)
    completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time()))
    _write_cost_ledger(
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        cache_result=cache_result,
        gpu_results=gpu_results,
    )
    return {
        "status": "COMPLETED",
        **_scope_metadata(),
        "pulled_back_files": pulled_back,
        "summary_artifacts": sorted(output_payloads),
        "gpu_invocation_wall_seconds": float(sum(item["gpu_invocation_wall_seconds"] for item in gpu_results)),
        "estimated_l40s_cost_usd": float(sum(item["gpu_invocation_wall_seconds"] for item in gpu_results)) / 3600.0 * L40S_USD_PER_HOUR,
    }


if modal is not None:
    app = modal.App(APP_NAME)
    MODEL_VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    IMAGE = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch==2.6.0",
            "transformers==4.51.3",
            "accelerate==1.6.0",
            "huggingface_hub==0.30.2",
            "numpy==2.2.2",
            "pandas==2.2.3",
            "pyarrow==19.0.1",
            "scikit-learn==1.6.1",
            "scipy==1.15.1",
            "sentencepiece>=0.2.0",
            "protobuf>=4.25",
        )
        .env({"PYTHONPATH": "/root/src"})
        .add_local_dir(
            str(PROJECT_ROOT / CODE_UPLOAD_DIRECTORY),
            remote_path="/root/src/whatsllm",
            copy=False,
            ignore=CODE_UPLOAD_IGNORE,
        )
    )
    for _relative in APPROVED_DATA_UPLOADS:
        IMAGE = IMAGE.add_local_file(
            str(PROJECT_ROOT / _relative),
            remote_path=f"/root/{_relative}",
            copy=False,
        )

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CACHE_FUNCTION_OPTIONS)
    def cache_e1_encoders() -> dict[str, Any]:
        result = _cache_e1_encoders_remote()
        MODEL_VOLUME.commit()
        return result

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e1_modernbert_large_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_architecture_remote("modernbert_large", reuse_volume_folds=reuse_volume_folds)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e1_deberta_large_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_architecture_remote("deberta_v3_large", reuse_volume_folds=reuse_volume_folds)

    @app.local_entrypoint()
    def modal_r06a_explore_e1_encoders() -> dict[str, Any]:
        return _run_modal_job()
else:
    app = None
    MODEL_VOLUME = None
    IMAGE = None
    cache_e1_encoders = None
    run_e1_modernbert_large_l40s = None
    run_e1_deberta_large_l40s = None


def main(argv: Sequence[str] | None = None) -> int:
    return _local_cli(argv)


if __name__ == "__main__" and "--dry-run-manifest" in sys.argv:
    raise SystemExit(main())
