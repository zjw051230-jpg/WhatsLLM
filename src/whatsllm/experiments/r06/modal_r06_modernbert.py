"""Paired R06 ModernBERT-base five-fold run on an ephemeral Modal L4.

The module keeps its host-side imports light so the manifest CLI and Modal
decorator registration work in the dedicated Modal CLI environment as well as
the project test environment. No remote function is invoked by importing it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from ...schema import DataContractError
except ModuleNotFoundError:  # Modal CLI host intentionally has no project ML stack.
    class DataContractError(ValueError):
        """Raised when an R06 Modal data or artifact contract fails."""


try:
    import modal
except ModuleNotFoundError:  # Offline project venv does not install Modal.
    modal = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ARTIFACTS_ROOT = PROJECT_ROOT / "research/NTL-R06/artifacts"
DEV50_PROJECTION = "data/curated/NTL-R06/r06_dev50_projection.parquet"
SPLIT_ASSIGNMENTS = "research/NTL-R06/artifacts/r06_split_assignments.csv"
SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
DEV50_PROJECTION_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_STATUS = "NOT_SUBMISSION_CLEARED"
EXECUTION_BACKEND = "modal_l4_cuda_bf16"
MODEL_REPO_ID = "answerdotai/ModernBERT-base"
MODEL_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
MODEL_SHA256 = "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9"
MODEL_VOLUME_DIR = "/vol/models/modernbert-base"
VOLUME_ROOT = Path("/vol")
GLOBAL_SEED = 20261207
MAX_LENGTH = 384
MICROBATCH = 16
GRAD_ACCUM = 2
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0
BOOTSTRAP_RESAMPLES = 2000
CHECKPOINT_SELECTION = "fixed_final_epoch_no_outer_peeking"

ALLOWED_UPLOAD_FILES: tuple[str, ...] = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet",
)
ALLOWED_UPLOAD_DIRS: tuple[str, ...] = ("src/whatsllm",)
CODE_UPLOAD_IGNORE = [
    "**/__pycache__",
    "**/*.pyc",
    "**/*.pt",
    "**/*.parquet",
    "**/*.csv",
    "**/*.npz",
]
FORBIDDEN_PATH_TOKENS = (
    "train.csv",
    "holdout",
    "lockbox",
    "remote_gpu",
    ".modal.toml",
    ".env",
    "secret",
    "prompt_bank",
)

# Content-addressed inputs make the fast Modal CLI host check fail closed even
# though that environment deliberately has no PyArrow installation. In the
# project venv, the projection is also decoded and its row/prompt counts checked.
EXPECTED_UPLOAD_SHA256: dict[str, str] = {
    DEV50_PROJECTION: DEV50_PROJECTION_SHA256,
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet":
        "e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet":
        "6318d497b96987c4efa6daffb7e5848205aa980c6af57a5a0c31d52f19d93af1",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json":
        "b694267a165dd04d09ff88556621f8929b879a5703ce2b8ec8eab5f57490a169",
    SPLIT_ASSIGNMENTS: SPLIT_SHA256,
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet":
        "10263a46379991eb8e1427fb8dcb26dc866d1f2b7c7c9f3bb2adba799814bd55",
}

RELEASE_CONFIG: dict[str, Any] = {
    "single_use_containers": True,
    "min_containers": 0,
    "scaledown_window": 2,
    "max_containers": 1,
}
CACHE_FUNCTION_CONFIG: dict[str, Any] = {
    "cpu": 2.0,
    "memory": 4096,
    "timeout": 600,
    **RELEASE_CONFIG,
}
GPU_FUNCTION_CONFIG: dict[str, Any] = {
    "gpu": "L4",
    "cpu": 4.0,
    "memory": 16384,
    "timeout": 1800,
    **RELEASE_CONFIG,
}

EXPERIMENTS: tuple[dict[str, Any], ...] = (
    {
        "experiment_id": "R06_D0_modernbert_official_l4",
        "run_role": "PRIMARY_CONTROL",
        "external_rows": 0,
        "epochs": 6,
        "official_to_external_mass_ratio": None,
    },
    {
        "experiment_id": "R06_D2_modernbert_p1p2_2to1_l4",
        "run_role": "PRIMARY_TREATMENT_P1P2",
        "external_rows": 3233,
        "epochs": 4,
        "official_to_external_mass_ratio": 2.0,
    },
)

SIBLING_TRIPLES: dict[str, tuple[str, str, str]] = {
    "claude_opus": ("claude-opus-4-6", "claude-opus-4-8", "claude-opus-5"),
    "gemini_flash": ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "gpt56": ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"),
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_upload_path(value: str | Path) -> str:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        relative = candidate.resolve(strict=False).relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise DataContractError("upload path escapes the project workspace") from exc
    return relative.as_posix()


def _validate_dev50_projection() -> dict[str, Any]:
    projection_path = PROJECT_ROOT / DEV50_PROJECTION
    split_path = PROJECT_ROOT / SPLIT_ASSIGNMENTS
    split_sha = _sha256_file(split_path)
    projection_sha = _sha256_file(projection_path)
    if split_sha != SPLIT_SHA256:
        raise DataContractError("R06 split assignment SHA-256 does not match the frozen digest")
    if projection_sha != DEV50_PROJECTION_SHA256:
        raise DataContractError("Dev-50 projection SHA-256 does not match the frozen digest")

    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        # The exact pinned file digest authenticates the same projection whose
        # schema/counts are inspected in the project venv and remote image.
        return {
            "path": DEV50_PROJECTION,
            "sha256": projection_sha,
            "rows": 900,
            "prompts": 50,
            "r06_split_sha256": split_sha,
            "count_validation": "pinned_content_sha256",
        }

    table = pq.read_table(
        projection_path,
        columns=["id", "prompt_id", "r06_dev_fold"],
    )
    metadata = table.schema.metadata or {}
    if set(table.column_names) != {"id", "prompt_id", "r06_dev_fold"}:
        raise DataContractError("Dev-50 projection is missing an expected index column")
    if table.num_rows != 900:
        raise DataContractError("Dev-50 projection must contain exactly 900 rows")
    if len(set(table["id"].to_pylist())) != 900:
        raise DataContractError("Dev-50 projection row IDs must be unique")
    n_prompts = len(set(table["prompt_id"].to_pylist()))
    if n_prompts != 50:
        raise DataContractError("Dev-50 projection must contain exactly 50 prompts")
    if metadata.get(b"r06_split_sha256") != SPLIT_SHA256.encode("ascii"):
        raise DataContractError("Dev-50 projection split metadata does not match the frozen digest")
    if metadata.get(b"n_dev_prompts") != b"50" or metadata.get(b"holdout_100_excluded") != b"true":
        raise DataContractError("Dev-50 projection metadata does not match its sealed scope")
    folds = table["r06_dev_fold"].to_pylist()
    if sorted(set(folds)) != list(range(5)) or [folds.count(i) for i in range(5)] != [180] * 5:
        raise DataContractError("Dev-50 projection must have 180 rows in each of five folds")
    return {
        "path": DEV50_PROJECTION,
        "sha256": projection_sha,
        "rows": int(table.num_rows),
        "prompts": int(n_prompts),
        "r06_split_sha256": split_sha,
        "count_validation": "parquet_schema_and_rows",
    }


def validate_upload_whitelist(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Fail closed unless every upload is explicitly approved and content-pinned."""
    if isinstance(paths, (str, Path)):
        raise DataContractError("upload paths must be passed as a sequence")
    supplied = list(paths)
    if not supplied:
        raise DataContractError("upload whitelist cannot be empty")

    allowed_files = set(ALLOWED_UPLOAD_FILES)
    allowed_dirs = set(ALLOWED_UPLOAD_DIRS)
    normalized: list[str] = []
    for value in supplied:
        raw = str(value).replace("\\", "/").casefold()
        if any(token in raw for token in FORBIDDEN_PATH_TOKENS):
            raise DataContractError("upload path contains a forbidden data or credential token")
        relative = _relative_upload_path(value)
        if relative in normalized:
            raise DataContractError(f"duplicate upload path: {relative}")
        absolute = PROJECT_ROOT / relative
        if relative in allowed_files:
            if not absolute.is_file():
                raise DataContractError(f"approved upload file is missing: {relative}")
        elif relative in allowed_dirs:
            if not absolute.is_dir():
                raise DataContractError(f"approved code upload directory is missing: {relative}")
        else:
            raise DataContractError(f"upload path is outside the explicit whitelist: {relative}")
        normalized.append(relative)

    file_digests: dict[str, str] = {}
    for relative, expected in EXPECTED_UPLOAD_SHA256.items():
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise DataContractError(f"required content-pinned upload is missing: {relative}")
        actual = _sha256_file(path)
        if actual != expected:
            raise DataContractError(f"upload SHA-256 mismatch: {relative}")
        file_digests[relative] = actual

    projection = _validate_dev50_projection()
    if not set(ALLOWED_UPLOAD_FILES).issubset(EXPECTED_UPLOAD_SHA256):
        raise DataContractError("an allowed upload file lacks a pinned SHA-256")
    return {
        "allowed_upload_files": list(ALLOWED_UPLOAD_FILES),
        "allowed_upload_dirs": list(ALLOWED_UPLOAD_DIRS),
        "requested_upload_paths": normalized,
        "sha256": file_digests,
        "dev50_projection": projection,
        "execution_backend": EXECUTION_BACKEND,
        **_scope_metadata(),
    }


def _scope_metadata() -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_STATUS,
        "r06_split_sha256": SPLIT_SHA256,
        "execution_backend": EXECUTION_BACKEND,
    }


def validate_volume_fold_artifact_contract(
    manifest: Mapping[str, Any],
    *,
    experiment_id: str,
    fold: int,
    checkpoint_bytes: bytes,
    predictions_bytes: bytes,
    report_bytes: bytes,
) -> dict[str, Any]:
    """Validate recorded fold hashes and scope before any Volume artifact reuse."""
    expected_scope = _scope_metadata()
    if not isinstance(manifest, Mapping):
        raise DataContractError("Volume fold artifact manifest must be a JSON object")
    for key, expected in expected_scope.items():
        if manifest.get(key) != expected:
            raise DataContractError(f"Volume artifact manifest scope mismatch for {key}")
    if (
        manifest.get("experiment_id") != experiment_id
        or manifest.get("fold") != int(fold)
        or manifest.get("checkpoint_dtype") != "float32"
        or manifest.get("base_model_revision") != MODEL_REVISION
        or manifest.get("base_model_safetensors_sha256") != MODEL_SHA256
    ):
        raise DataContractError("Volume artifact manifest experiment or model provenance mismatch")

    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise DataContractError("Volume artifact manifest lacks its file table")
    actual_hashes = {
        "checkpoint.pt": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "predictions.npz": hashlib.sha256(predictions_bytes).hexdigest(),
        "fold_report.json": hashlib.sha256(report_bytes).hexdigest(),
    }
    actual_bytes = {
        "checkpoint.pt": checkpoint_bytes,
        "predictions.npz": predictions_bytes,
        "fold_report.json": report_bytes,
    }
    for name, digest in actual_hashes.items():
        record = files.get(name)
        if not isinstance(record, Mapping):
            raise DataContractError(f"Volume artifact manifest omits {name}")
        if record.get("sha256") != digest or record.get("size_bytes") != len(actual_bytes[name]):
            raise DataContractError(f"Volume artifact SHA-256 or size mismatch: {name}")

    try:
        report = json.loads(report_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractError("Volume fold report is not valid UTF-8 JSON") from exc
    if not isinstance(report, dict):
        raise DataContractError("Volume fold report must be a JSON object")
    for key, expected in expected_scope.items():
        if report.get(key) != expected:
            raise DataContractError(f"Volume fold report scope mismatch for {key}")
    if (
        report.get("experiment_id") != experiment_id
        or report.get("fold") != int(fold)
        or (
            report.get("checkpoint_dtype") != "float32"
            and report.get("precision") != "bfloat16_autocast_float32_checkpoint"
        )
        or report.get("base_model_revision") != MODEL_REVISION
        or report.get("base_model_safetensors_sha256") != MODEL_SHA256
        or report.get("checkpoint_sha256") != actual_hashes["checkpoint.pt"]
        or report.get("predictions_sha256") != actual_hashes["predictions.npz"]
        or not isinstance(report.get("wall_seconds"), (int, float))
        or not np.isfinite(float(report["wall_seconds"]))
        or float(report["wall_seconds"]) < 0
    ):
        raise DataContractError("Volume fold report provenance or checkpoint digest mismatch")
    return report


def fold0_fp32_parity_passes(
    batch1_vs_batch4_max_abs_diff: float | None,
    batch1_vs_batch4_label_mismatch_rate: float | None,
    batch4_vs_reload_max_abs_diff: float | None,
    batch4_vs_reload_label_mismatch_rate: float | None,
) -> bool:
    """Apply the L4 Fold-0 FP32 batching and checkpoint-reload tolerances."""
    return bool(
        batch1_vs_batch4_max_abs_diff is not None
        and batch1_vs_batch4_max_abs_diff < 1e-4
        and batch1_vs_batch4_label_mismatch_rate == 0.0
        and batch4_vs_reload_max_abs_diff is not None
        and batch4_vs_reload_max_abs_diff < 1e-5
        and batch4_vs_reload_label_mismatch_rate == 0.0
    )


def serialize_oof_parquet(frame: Any) -> bytes:
    """Serialize OOF rows with the required PyArrow schema scope metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update({key.encode("ascii"): value.encode("ascii") for key, value in _scope_metadata().items()})
    sink = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), sink, compression="zstd", version="2.6")
    return sink.getvalue().to_pybytes()


def serialize_predictions_npz(
    ids: Sequence[str], logits: np.ndarray, probabilities: np.ndarray
) -> bytes:
    """Create a non-object NPZ; string IDs are stored as fixed-width Unicode."""
    id_array = np.asarray([str(value) for value in ids], dtype=str)
    logits_array = np.asarray(logits, dtype=np.float64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    if logits_array.ndim != 2 or probability_array.shape != logits_array.shape:
        raise DataContractError("prediction logits and probabilities must be aligned matrices")
    if len(id_array) != len(logits_array):
        raise DataContractError("prediction IDs do not match logits row count")
    sink = io.BytesIO()
    np.savez_compressed(
        sink,
        ids=id_array,
        logits=logits_array,
        probabilities=probability_array,
    )
    return sink.getvalue()


def compute_sample_weights(
    labels: Sequence[str],
    is_external: Sequence[bool],
    official_to_external_mass_ratio: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute class/source mass weights without loading PyTorch or a model."""
    from ...schema import CANONICAL_LABELS

    label_array = np.asarray(list(labels), dtype=object)
    external = np.asarray(list(is_external), dtype=bool)
    if label_array.ndim != 1 or not len(label_array) or len(external) != len(label_array):
        raise DataContractError("labels and external flags must be non-empty aligned vectors")
    label_index = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    try:
        targets = np.asarray([label_index[str(label)] for label in label_array], dtype=np.int64)
    except KeyError as exc:
        raise DataContractError("training label is outside the canonical label order") from exc
    counts = np.bincount(targets, minlength=len(CANONICAL_LABELS))
    if np.any(counts == 0):
        raise DataContractError("an outer training fold lacks a canonical class")
    if official_to_external_mass_ratio is None:
        weights = len(targets) / (len(CANONICAL_LABELS) * counts[targets].astype(np.float64))
    else:
        from .run_b03_r06 import compute_r06_class_mass_weights

        weights = compute_r06_class_mass_weights(
            label_array,
            external,
            official_to_external_mass_ratio=float(official_to_external_mass_ratio),
        )
    weights = np.asarray(weights, dtype=np.float64)
    weights /= float(weights.mean(dtype=np.float64))
    per_class: dict[str, Any] = {}
    deviations: list[float] = []
    target_mass = len(weights) / float(len(CANONICAL_LABELS))
    for index, label in enumerate(CANONICAL_LABELS):
        selected = targets == index
        official_mass = float(weights[selected & ~external].sum(dtype=np.float64))
        external_mass = float(weights[selected & external].sum(dtype=np.float64))
        total_mass = official_mass + external_mass
        deviations.append(abs(total_mass - target_mass))
        per_class[label] = {
            "official_effective_mass": official_mass,
            "external_effective_mass": external_mass,
            "total_effective_mass": total_mass,
            "target_class_mass": target_mass,
            "realized_official_to_external_mass_ratio": (
                official_mass / external_mass if external_mass > 0 else None
            ),
        }
    max_deviation = max(deviations)
    if max_deviation >= 1e-12:
        raise DataContractError("within-class CE mass differs from the target by more than 1e-12")
    return weights, {
        "official_to_external_mass_ratio": official_to_external_mass_ratio,
        "n_training_rows": int(len(weights)),
        "target_mass_per_class": target_mass,
        "sum_of_sample_weights": float(weights.sum(dtype=np.float64)),
        "mean_sample_weight": float(weights.mean(dtype=np.float64)),
        "max_absolute_class_mass_deviation": max_deviation,
        "per_class": per_class,
    }


def _dry_run_manifest() -> dict[str, Any]:
    result = validate_upload_whitelist(ALLOWED_UPLOAD_FILES)
    result.update(
        {
            "modal_app": "whatsllm-r06-modernbert-l4",
            "model_repo_id": MODEL_REPO_ID,
            "model_revision": MODEL_REVISION,
            "model_safetensors_sha256": MODEL_SHA256,
            "experiments": [
                {
                    "experiment_id": item["experiment_id"],
                    "epochs": item["epochs"],
                    "external_rows": item["external_rows"],
                    "training_rows_per_fold": 720 + item["external_rows"],
                }
                for item in EXPERIMENTS
            ],
            "cache_function_resources": CACHE_FUNCTION_CONFIG,
            "gpu_function_resources": GPU_FUNCTION_CONFIG,
            "code_upload_ignore": CODE_UPLOAD_IGNORE,
        }
    )
    return result


def _preflight_admission_via_project_python() -> dict[str, Any]:
    """Run the full admission verifier on the lightweight project venv before upload."""
    venv_python = PROJECT_ROOT / "reproduction/.venvs/ntl-r01-n09-mps/bin/python"
    if not venv_python.is_file():
        raise DataContractError("project venv Python is required for the strict R06 admission preflight")
    check = (
        "import json, sys; sys.path.insert(0, 'src'); "
        "from whatsllm.experiments.r06.admission import require_r06_admitted; "
        f"t = require_r06_admitted({str(PROJECT_ROOT / 'data/curated/NTL-R06/admission_manifest_r06_p1_p2.json')!r}, "
        "allowed_scope='LOCAL_RESEARCH_ONLY'); "
        "print(json.dumps({'rows': t.num_rows, 'columns': sorted(t.column_names)}))"
    )
    completed = subprocess.run(
        [str(venv_python), "-c", check],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        result = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise DataContractError("strict R06 admission preflight returned malformed output") from exc
    if result.get("rows") != 3233:
        raise DataContractError("strict R06 P1+P2 admission row count must equal 3233")
    return result


def _write_local_result(result: dict[str, Any]) -> None:
    files = result.get("files")
    if not isinstance(files, dict):
        raise DataContractError("Modal result does not contain compact artifact bytes")
    for relative, content in files.items():
        target = PROJECT_ROOT / relative
        if not isinstance(content, bytes):
            raise DataContractError(f"Modal artifact payload is not bytes: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


def _run_modal_job() -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("Modal is not installed; use --dry-run-manifest for offline validation")
    validate_upload_whitelist(ALLOWED_UPLOAD_FILES)
    admission = _preflight_admission_via_project_python()
    # The complete external admission audit runs locally. Its quarantine hash
    # index is intentionally excluded from Modal uploads; remote checks bind the
    # admitted manifest and uploaded bytes to the locally verified SHA-256s.
    cache_modernbert_base.remote()
    result = run_r06_modernbert_l4.remote(reuse_volume_folds=True)
    _write_local_result(result)
    print(
        json.dumps(
            {
                "status": "complete",
                "admitted_external_rows": admission["rows"],
                "files_written": sorted(result["files"]),
                "gpu_wall_seconds": result["summary"]["gpu_wall_seconds"],
                "estimated_l4_cost_usd": result["summary"]["estimated_l4_cost_usd"],
                **_scope_metadata(),
            },
            sort_keys=True,
            allow_nan=False,
        ),
        flush=True,
    )
    return result


# This check intentionally precedes construction of the Modal image below.
UPLOAD_PREFLIGHT_MANIFEST = validate_upload_whitelist(ALLOWED_UPLOAD_FILES)

if modal is not None:
    app = modal.App("whatsllm-r06-modernbert-l4")
    volume = modal.Volume.from_name("whatsllm-r06-cache", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5,<2.7",
            "transformers>=4.48,<5.0",
            "accelerate>=1.0",
            "huggingface_hub>=0.26",
            "numpy>=1.26,<3",
            "pandas>=2.2,<3",
            "pyarrow>=17",
            "scikit-learn>=1.5",
            "scipy>=1.13",
        )
        .env({"PYTHONPATH": "/workspace/src"})
        .add_local_dir(
            str(PROJECT_ROOT / "src/whatsllm"),
            remote_path="/workspace/src/whatsllm",
            copy=False,
            ignore=CODE_UPLOAD_IGNORE,
        )
    )
    for relative in ALLOWED_UPLOAD_FILES:
        image = image.add_local_file(
            str(PROJECT_ROOT / relative),
            remote_path=f"/workspace/{relative}",
            copy=False,
        )

    @app.function(
        image=image,
        volumes={"/vol": volume},
        include_source=False,
        **CACHE_FUNCTION_CONFIG,
    )
    def cache_modernbert_base() -> dict[str, Any]:
        import hashlib
        from pathlib import Path

        import huggingface_hub

        target = Path(MODEL_VOLUME_DIR)
        weights = target / "model.safetensors"

        def digest(path: Path) -> str:
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()

        volume.reload()
        already_verified = weights.is_file() and digest(weights) == MODEL_SHA256
        if not already_verified:
            target.mkdir(parents=True, exist_ok=True)
            huggingface_hub.snapshot_download(
                repo_id=MODEL_REPO_ID,
                revision=MODEL_REVISION,
                local_dir=str(target),
            )
        actual = digest(weights) if weights.is_file() else ""
        if actual != MODEL_SHA256:
            raise DataContractError("cached ModernBERT model.safetensors SHA-256 mismatch")
        volume.commit()
        return {
            "model_path": str(target),
            "revision": MODEL_REVISION,
            "model_safetensors_sha256": actual,
            "download_skipped": bool(already_verified),
        }

    @app.function(
        image=image,
        volumes={"/vol": volume},
        include_source=False,
        **GPU_FUNCTION_CONFIG,
    )
    def run_r06_modernbert_l4(reuse_volume_folds: bool = True) -> dict[str, Any]:
        import hashlib
        import io
        import json
        import math
        import os
        import sys
        import time
        from pathlib import Path
        from typing import Any

        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        sys.path.insert(0, "/workspace/src")

        import numpy as np
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from whatsllm.experiments.r06.run_modernbert_r06 import (
            _build_oof,
            _count_steps,
            _metrics_for_arm,
            _seed_everything,
            _softmax64,
            _training_data,
        )
        from whatsllm.metrics import evaluate_predictions, paired_prompt_cluster_bootstrap
        from whatsllm.schema import CANONICAL_LABELS, DataContractError

        start_time = time.perf_counter()
        project_root = Path("/workspace")
        projection_path = project_root / DEV50_PROJECTION
        split_path = project_root / SPLIT_ASSIGNMENTS
        external_manifest_path = project_root / "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
        d2_b03_path = project_root / "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet"
        base_model_dir = Path(MODEL_VOLUME_DIR)
        run_root = Path("/vol/runs/NTL-R06")
        artifacts_root = Path("/vol/research/NTL-R06/artifacts")

        def file_sha256(path: Path) -> str:
            hasher = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()

        volume.reload()
        for relative, expected_digest in EXPECTED_UPLOAD_SHA256.items():
            if file_sha256(project_root / relative) != expected_digest:
                raise DataContractError(f"uploaded input SHA-256 mismatch: {relative}")
        split_sha = file_sha256(split_path)
        if split_sha != SPLIT_SHA256:
            raise DataContractError("uploaded R06 split file SHA-256 mismatch")
        projection_sha = file_sha256(projection_path)
        if projection_sha != DEV50_PROJECTION_SHA256:
            raise DataContractError("uploaded Dev-50 projection SHA-256 mismatch")
        base_weights = base_model_dir / "model.safetensors"
        if not base_weights.is_file() or file_sha256(base_weights) != MODEL_SHA256:
            raise DataContractError("Modal Volume ModernBERT model is missing or has a bad digest")

        dev_table = pq.read_table(projection_path)
        dev_metadata = dev_table.schema.metadata or {}
        if (
            dev_table.num_rows != 900
            or len(dev_table["prompt_id"].combine_chunks().unique()) != 50
            or dev_metadata.get(b"r06_split_sha256") != SPLIT_SHA256.encode("ascii")
            or dev_metadata.get(b"n_dev_prompts") != b"50"
            or dev_metadata.get(b"holdout_100_excluded") != b"true"
        ):
            raise DataContractError("uploaded Dev-50 projection row, prompt, or split contract failed")
        dev = dev_table.select(["id", "prompt_id", "r06_dev_fold", "text", "model"]).to_pandas()
        dev["id"] = dev["id"].astype(str)
        dev["prompt_id"] = dev["prompt_id"].astype(str)
        dev["model"] = dev["model"].astype(str)
        dev["text"] = dev["text"].astype(str)
        dev["r06_dev_fold"] = dev["r06_dev_fold"].astype("int64")
        if dev["id"].duplicated().any() or dev["text"].str.len().eq(0).any():
            raise DataContractError("uploaded Dev-50 rows have duplicate IDs or empty text")
        if (
            set(dev["model"]) != set(CANONICAL_LABELS)
            or dev.groupby("r06_dev_fold").size().reindex(range(5)).tolist() != [180] * 5
            or dev.groupby("r06_dev_fold")["prompt_id"].nunique().reindex(range(5)).tolist()
            != [10] * 5
        ):
            raise DataContractError("uploaded Dev-50 class or five-fold support is invalid")

        # Admission is fully checked locally with require_r06_admitted before any
        # image or function invocation. On Modal, verify the exact manifest and
        # pinned P1/P2 bytes again without uploading the excluded quarantine index.
        external_manifest = json.loads(external_manifest_path.read_text(encoding="utf-8"))
        if (
            external_manifest.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
            or external_manifest.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
            or external_manifest.get("competition_submission_scope_status") != SUBMISSION_STATUS
            or external_manifest.get("no_training_authorized") is not False
            or external_manifest.get("no_submission_authorized") is not True
        ):
            raise DataContractError("uploaded P1+P2 manifest scope fields are invalid")
        expected_artifacts = {
            "P1": (
                "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
                EXPECTED_UPLOAD_SHA256[
                    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet"
                ],
                2466,
            ),
            "P2": (
                "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
                EXPECTED_UPLOAD_SHA256[
                    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet"
                ],
                767,
            ),
        }
        manifest_items = external_manifest.get("artifacts")
        if not isinstance(manifest_items, list) or len(manifest_items) != 2:
            raise DataContractError("uploaded P1+P2 manifest must contain exactly two artifacts")
        external_tables = []
        for item in manifest_items:
            if not isinstance(item, dict) or item.get("name") not in expected_artifacts:
                raise DataContractError("uploaded P1+P2 manifest contains an unexpected artifact")
            expected_path, expected_sha, expected_rows = expected_artifacts[item["name"]]
            if (
                item.get("path") != expected_path
                or item.get("sha256") != expected_sha
                or item.get("admitted_rows") != expected_rows
            ):
                raise DataContractError("uploaded P1+P2 artifact manifest entry is not pinned")
            artifact_path = project_root / expected_path
            if file_sha256(artifact_path) != expected_sha:
                raise DataContractError("uploaded P1+P2 Parquet SHA-256 mismatch")
            external_table = pq.read_table(artifact_path)
            if external_table.num_rows != expected_rows:
                raise DataContractError("uploaded P1+P2 Parquet row count mismatch")
            external_tables.append(external_table)
        external_table_by_name = {
            item["name"]: table for item, table in zip(manifest_items, external_tables, strict=True)
        }
        external_table = pa.concat_tables(
            [external_table_by_name["P1"], external_table_by_name["P2"]],
            promote_options="default",
        )
        required_external = {"id", "text", "model"}
        if not required_external.issubset(external_table.column_names) or external_table.num_rows != 3233:
            raise DataContractError("uploaded admitted P1+P2 table is incomplete")
        external = external_table.select(["id", "text", "model"]).to_pandas()
        for column in ("id", "text", "model"):
            external[column] = external[column].astype(str)
        if external["id"].duplicated().any() or set(external["id"]) & set(dev["id"]):
            raise DataContractError("uploaded P1+P2 IDs are duplicated or overlap Dev-50")
        if set(external["model"]).difference(CANONICAL_LABELS):
            raise DataContractError("uploaded P1+P2 labels are outside the canonical label order")

        b03_table = pq.read_table(d2_b03_path)
        b03_metadata = b03_table.schema.metadata or {}
        for key, expected in {
            b"training_scope": TRAINING_SCOPE.encode("ascii"),
            b"competition_submission_scope_status": SUBMISSION_STATUS.encode("ascii"),
            b"r06_split_sha256": SPLIT_SHA256.encode("ascii"),
        }.items():
            if b03_metadata.get(key) != expected:
                raise DataContractError("uploaded B03 comparator OOF scope metadata is invalid")
        b03_oof = b03_table.to_pandas()
        if len(b03_oof) != 900 or set(b03_oof["id"].astype(str)) != set(dev["id"]):
            raise DataContractError("uploaded B03 comparator OOF rows do not match Dev-50")

        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        if "L4" not in device_name:
            raise DataContractError(f"Modal GPU is not Nvidia L4: {device_name}")
        torch.cuda.set_device(0)

        def new_model_and_tokenizer(seed: int):
            _seed_everything(seed)
            tokenizer = AutoTokenizer.from_pretrained(
                str(base_model_dir), local_files_only=True
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(base_model_dir),
                num_labels=len(CANONICAL_LABELS),
                local_files_only=True,
                ignore_mismatched_sizes=True,
                attn_implementation="sdpa",
            )
            model.config.id2label = {
                index: label for index, label in enumerate(CANONICAL_LABELS)
            }
            model.config.label2id = {
                label: index for index, label in enumerate(CANONICAL_LABELS)
            }
            model.to(device=device, dtype=torch.float32)
            return model, tokenizer

        def autocast_context():
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)

        def predict_logits(
            model,
            tokenizer,
            id_text,
            batch_size: int,
            *,
            precision: str = "bf16",
        ) -> np.ndarray:
            if set(id_text.columns) != {"id", "text"}:
                raise DataContractError("inference accepts only id and text columns")
            if batch_size <= 0 or precision not in {"bf16", "fp32"}:
                raise ValueError("batch_size or cold-start precision is invalid")
            model.eval()
            rows: list[np.ndarray] = []
            texts = id_text["text"].astype(str).tolist()
            with torch.inference_mode():
                for start in range(0, len(texts), batch_size):
                    encoded = tokenizer(
                        texts[start : start + batch_size],
                        truncation=True,
                        padding="max_length",
                        max_length=MAX_LENGTH,
                        return_tensors="pt",
                    )
                    batch = {
                        key: value.to(device)
                        for key, value in encoded.items()
                        if key in {"input_ids", "attention_mask", "token_type_ids"}
                    }
                    if precision == "bf16":
                        with autocast_context():
                            logits = model(**batch).logits.float()
                    else:
                        # Use the math SDPA backend and disable autocast so batch
                        # shape changes do not select lower-precision kernels.
                        with sdpa_kernel(SDPBackend.MATH), torch.autocast(
                            "cuda", enabled=False
                        ):
                            logits = model(**batch).logits.float()
                    rows.append(logits.detach().cpu().numpy().astype(np.float64))
            return np.concatenate(rows, axis=0)

        def cpu_state_dict(model) -> dict[str, torch.Tensor]:
            state = {
                key: value.detach().to(device="cpu", dtype=(torch.float32 if value.is_floating_point() else value.dtype))
                for key, value in model.state_dict().items()
            }
            if any(value.device.type != "cpu" for value in state.values()):
                raise DataContractError("checkpoint state_dict tensors must be on CPU")
            if any(value.is_floating_point() and value.dtype != torch.float32 for value in state.values()):
                raise DataContractError("checkpoint floating state_dict tensors must be float32")
            return state

        def normalized_scope() -> dict[str, str]:
            return {
                "training_scope": TRAINING_SCOPE,
                "competition_submission_scope_status": SUBMISSION_STATUS,
                "r06_split_sha256": SPLIT_SHA256,
                "execution_backend": EXECUTION_BACKEND,
            }

        def write_json(path: Path, value: dict[str, Any]) -> bytes:
            payload = json.dumps(
                value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            ).encode("utf-8") + b"\n"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            return payload

        def write_oof(path: Path, frame: pd.DataFrame) -> bytes:
            table = pa.Table.from_pandas(frame, preserve_index=False)
            metadata = dict(table.schema.metadata or {})
            metadata.update({key.encode("ascii"): value.encode("ascii") for key, value in normalized_scope().items()})
            sink = pa.BufferOutputStream()
            pq.write_table(
                table.replace_schema_metadata(metadata),
                sink,
                compression="zstd",
                version="2.6",
            )
            payload = sink.getvalue().to_pybytes()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            return payload

        def write_npz(path: Path, ids, logits, probabilities) -> bytes:
            sink = io.BytesIO()
            np.savez_compressed(
                sink,
                ids=np.asarray([str(value) for value in ids], dtype=str),
                logits=np.asarray(logits, dtype=np.float64),
                probabilities=np.asarray(probabilities, dtype=np.float64),
            )
            payload = sink.getvalue()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            return payload

        def file_record(payload: bytes) -> dict[str, Any]:
            return {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}

        def train_fold(experiment, train, validation, weights, mass_report, fold):
            fold_started = time.perf_counter()
            seed = GLOBAL_SEED + int(fold)
            model, tokenizer = new_model_and_tokenizer(seed)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            _microbatches, steps_per_epoch, total_steps = _count_steps(
                len(train), int(experiment["epochs"])
            )
            warmup_steps = int(math.ceil(total_steps * WARMUP_RATIO))
            target = np.asarray(
                [CANONICAL_LABELS.index(value) for value in train["model"].astype(str)],
                dtype=np.int64,
            )
            weight_tensor = torch.as_tensor(weights, dtype=torch.float32, device="cpu")
            train_text = train["text"].astype(str).tolist()
            history: list[dict[str, Any]] = []
            global_step = 0

            for epoch in range(int(experiment["epochs"])):
                epoch_seed = seed + epoch
                _seed_everything(epoch_seed)
                generator = torch.Generator(device="cpu")
                generator.manual_seed(epoch_seed)
                permutation = torch.randperm(len(train), generator=generator).tolist()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                epoch_losses: list[float] = []
                optimizer_steps_this_epoch = 0
                microbatch_count = int(math.ceil(len(permutation) / MICROBATCH))
                for batch_index, batch_start in enumerate(range(0, len(permutation), MICROBATCH)):
                    indices = permutation[batch_start : batch_start + MICROBATCH]
                    encoded = tokenizer(
                        [train_text[index] for index in indices],
                        truncation=True,
                        padding=True,
                        max_length=MAX_LENGTH,
                        return_tensors="pt",
                    )
                    batch = {
                        key: value.to(device)
                        for key, value in encoded.items()
                        if key in {"input_ids", "attention_mask", "token_type_ids"}
                    }
                    targets = torch.as_tensor(target[indices], dtype=torch.long, device=device)
                    batch_weights = weight_tensor[indices].to(device=device, dtype=torch.float32)
                    with autocast_context():
                        logits = model(**batch).logits
                    per_sample = F.cross_entropy(logits.float(), targets, reduction="none")
                    weighted_sum = (per_sample * batch_weights).sum()
                    loss = weighted_sum / float(len(indices))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("ModernBERT generated a non-finite weighted CE loss")
                    accum_start = (batch_index // GRAD_ACCUM) * GRAD_ACCUM
                    row_start = accum_start * MICROBATCH
                    row_end = min(len(permutation), (accum_start + GRAD_ACCUM) * MICROBATCH)
                    (weighted_sum / float(row_end - row_start)).backward()
                    epoch_losses.append(float(loss.detach().cpu()))
                    final_batch = batch_index + 1 == microbatch_count
                    if (batch_index + 1) % GRAD_ACCUM == 0 or final_batch:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                        lr_scale = (
                            float(global_step + 1) / float(warmup_steps)
                            if warmup_steps and global_step < warmup_steps
                            else max(0.0, float(total_steps - global_step) / float(max(1, total_steps - warmup_steps)))
                        )
                        for group in optimizer.param_groups:
                            group["lr"] = LEARNING_RATE * lr_scale
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1
                        optimizer_steps_this_epoch += 1
                if optimizer_steps_this_epoch != steps_per_epoch:
                    raise DataContractError("optimizer steps do not match the declared accumulation schedule")
                history.append(
                    {
                        "epoch": epoch + 1,
                        "mean_microbatch_weighted_ce": float(np.mean(epoch_losses)),
                        "optimizer_steps": optimizer_steps_this_epoch,
                        "learning_rate_after_epoch": float(optimizer.param_groups[0]["lr"]),
                    }
                )

            validation_ids = validation["id"].astype(str).tolist()
            logits = predict_logits(
                model,
                tokenizer,
                validation[["id", "text"]].copy(),
                batch_size=4,
            )
            probabilities = _softmax64(logits)
            checkpoint_payload = {
                "state_dict": cpu_state_dict(model),
                "label_order": list(CANONICAL_LABELS),
                "format_version": "r06_modernbert_l4_checkpoint_v1",
                "experiment_id": experiment["experiment_id"],
                "fold": int(fold),
                "checkpoint_dtype": "float32",
                "checkpoint_selection": CHECKPOINT_SELECTION,
                "base_model_revision": MODEL_REVISION,
                "base_model_safetensors_sha256": MODEL_SHA256,
                "dev50_projection_sha256": DEV50_PROJECTION_SHA256,
                "p1_p2_manifest_sha256": EXPECTED_UPLOAD_SHA256[
                    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
                ],
                "seed": int(GLOBAL_SEED + fold),
                **normalized_scope(),
            }
            buffer = io.BytesIO()
            torch.save(checkpoint_payload, buffer)
            checkpoint_bytes = buffer.getvalue()
            checkpoint_path = (
                run_root
                / experiment["experiment_id"]
                / f"fold_{fold}"
                / "checkpoint.pt"
            )
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_bytes(checkpoint_bytes)
            checkpoint_sha = hashlib.sha256(checkpoint_bytes).hexdigest()
            predictions_path = checkpoint_path.parent / "predictions.npz"
            predictions_bytes = write_npz(
                predictions_path, validation_ids, logits, probabilities
            )

            report = {
                **normalized_scope(),
                "experiment_id": experiment["experiment_id"],
                "run_role": experiment["run_role"],
                "fold": int(fold),
                "fit_scope": "outer_train_only",
                "checkpoint_dtype": "float32",
                "feature_input_columns": ["text"],
                "inference_input_columns": ["id", "text"],
                "checkpoint_selection": CHECKPOINT_SELECTION,
                "base_model_revision": MODEL_REVISION,
                "base_model_safetensors_sha256": MODEL_SHA256,
                "dev50_projection_sha256": DEV50_PROJECTION_SHA256,
                "p1_p2_manifest_sha256": EXPECTED_UPLOAD_SHA256[
                    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
                ],
                "seed": int(GLOBAL_SEED + fold),
                "official_train_rows": int((~train["is_external"].to_numpy(dtype=bool)).sum()),
                "external_train_rows": int(train["is_external"].sum()),
                "total_train_rows": int(len(train)),
                "official_train_prompts": 40,
                "validation_rows": int(len(validation)),
                "validation_prompts": int(validation["prompt_id"].nunique()),
                "training_class_mass": mass_report,
                "optimizer": {
                    "name": "AdamW",
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "warmup_ratio": WARMUP_RATIO,
                    "warmup_steps": warmup_steps,
                    "max_grad_norm": MAX_GRAD_NORM,
                    "microbatch": MICROBATCH,
                    "grad_accum": GRAD_ACCUM,
                    "effective_batch_size": MICROBATCH * GRAD_ACCUM,
                    "optimizer_steps_per_epoch": steps_per_epoch,
                    "total_optimizer_steps": total_steps,
                    "optimizer_step_schedule": "linear_warmup_then_linear_decay",
                },
                "epochs_completed": int(experiment["epochs"]),
                "learning_curve": history,
                "wall_seconds": float(time.perf_counter() - fold_started),
                "checkpoint_sha256": checkpoint_sha,
                "checkpoint_volume_path": str(checkpoint_path),
                "predictions_sha256": hashlib.sha256(predictions_bytes).hexdigest(),
                "device": "cuda",
                "device_name": device_name,
                "precision": "bfloat16_autocast_float32_checkpoint",
            }
            report_path = checkpoint_path.parent / "fold_report.json"
            report_bytes = write_json(report_path, report)
            manifest = {
                "format_version": "r06_modernbert_l4_artifact_v1",
                **normalized_scope(),
                "experiment_id": experiment["experiment_id"],
                "fold": int(fold),
                "checkpoint_dtype": "float32",
                "base_model_revision": MODEL_REVISION,
                "base_model_safetensors_sha256": MODEL_SHA256,
                "dev50_projection_sha256": DEV50_PROJECTION_SHA256,
                "p1_p2_manifest_sha256": EXPECTED_UPLOAD_SHA256[
                    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
                ],
                "device": "cuda",
                "device_name": device_name,
                "files": {
                    "checkpoint.pt": {
                        "sha256": checkpoint_sha,
                        "size_bytes": len(checkpoint_bytes),
                        "volume_path": str(checkpoint_path),
                    },
                    "predictions.npz": file_record(predictions_bytes),
                    "fold_report.json": file_record(report_bytes),
                },
            }
            manifest_path = checkpoint_path.parent / "artifact_manifest.json"
            manifest_bytes = write_json(manifest_path, manifest)
            del optimizer, model, tokenizer
            torch.cuda.empty_cache()
            return {
                "ids": validation_ids,
                "logits": logits,
                "probabilities": probabilities,
                "report": report,
                "checkpoint_sha256": checkpoint_sha,
                "checkpoint_path": str(checkpoint_path),
                "prediction_bytes": predictions_bytes,
                "report_bytes": report_bytes,
                "manifest_bytes": manifest_bytes,
            }

        def try_reuse_volume_fold(experiment, fold: int, validation):
            experiment_id = experiment["experiment_id"]
            fold_dir = run_root / experiment_id / f"fold_{fold}"
            checkpoint_path = fold_dir / "checkpoint.pt"
            predictions_path = fold_dir / "predictions.npz"
            report_path = fold_dir / "fold_report.json"
            manifest_path = fold_dir / "artifact_manifest.json"
            try:
                if not all(
                    path.is_file()
                    for path in (checkpoint_path, predictions_path, report_path, manifest_path)
                ):
                    raise FileNotFoundError("one or more fold artifacts are missing")
                checkpoint_bytes = checkpoint_path.read_bytes()
                predictions_bytes = predictions_path.read_bytes()
                report_bytes = report_path.read_bytes()
                manifest_bytes = manifest_path.read_bytes()
                manifest = json.loads(manifest_bytes.decode("utf-8"))
                report = validate_volume_fold_artifact_contract(
                    manifest,
                    experiment_id=experiment_id,
                    fold=fold,
                    checkpoint_bytes=checkpoint_bytes,
                    predictions_bytes=predictions_bytes,
                    report_bytes=report_bytes,
                )
                checkpoint = torch.load(
                    io.BytesIO(checkpoint_bytes),
                    map_location="cpu",
                    weights_only=True,
                )
                for key, value in normalized_scope().items():
                    if checkpoint.get(key) != value:
                        raise DataContractError(f"checkpoint scope mismatch for {key}")
                expected_checkpoint = {
                    "format_version": "r06_modernbert_l4_checkpoint_v1",
                    "experiment_id": experiment_id,
                    "fold": int(fold),
                    "checkpoint_dtype": "float32",
                    "base_model_revision": MODEL_REVISION,
                    "base_model_safetensors_sha256": MODEL_SHA256,
                    "dev50_projection_sha256": DEV50_PROJECTION_SHA256,
                    "p1_p2_manifest_sha256": EXPECTED_UPLOAD_SHA256[
                        "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
                    ],
                    "seed": int(GLOBAL_SEED + fold),
                    "label_order": list(CANONICAL_LABELS),
                }
                if any(checkpoint.get(key) != value for key, value in expected_checkpoint.items()):
                    raise DataContractError("checkpoint payload provenance mismatch")
                state = checkpoint.get("state_dict")
                if not isinstance(state, dict) or not state:
                    raise DataContractError("checkpoint state_dict is missing")
                if any(not isinstance(tensor, torch.Tensor) for tensor in state.values()):
                    raise DataContractError("checkpoint state_dict contains a non-tensor value")
                if any(tensor.device.type != "cpu" for tensor in state.values()):
                    raise DataContractError("checkpoint state_dict is not CPU-resident")
                if any(
                    tensor.is_floating_point() and tensor.dtype != torch.float32
                    for tensor in state.values()
                ):
                    raise DataContractError("checkpoint state_dict is not float32")
                del checkpoint, state, checkpoint_bytes

                with np.load(io.BytesIO(predictions_bytes), allow_pickle=False) as stored:
                    if set(stored.files) != {"ids", "logits", "probabilities"}:
                        raise DataContractError("saved prediction NPZ fields are invalid")
                    ids_array = np.asarray(stored["ids"])
                    logits_array = np.asarray(stored["logits"], dtype=np.float64)
                    probabilities_array = np.asarray(
                        stored["probabilities"], dtype=np.float64
                    )
                expected_ids = validation["id"].astype(str).tolist()
                if (
                    ids_array.dtype.kind != "U"
                    or ids_array.astype(str).tolist() != expected_ids
                    or logits_array.shape != (180, len(CANONICAL_LABELS))
                    or probabilities_array.shape != logits_array.shape
                    or not np.isfinite(logits_array).all()
                    or not np.isfinite(probabilities_array).all()
                    or not np.allclose(
                        probabilities_array.sum(axis=1), 1.0, atol=1e-12
                    )
                ):
                    raise DataContractError("saved fold prediction arrays are invalid")
                expected_train_rows = 720 + int(experiment["external_rows"])
                if (
                    report.get("validation_rows") != 180
                    or report.get("total_train_rows") != expected_train_rows
                    or report.get("epochs_completed") != int(experiment["epochs"])
                ):
                    raise DataContractError("saved fold report does not match the experiment protocol")
                print(
                    f"[VOLUME-REUSE] {experiment_id}/fold_{fold}: verified checkpoint, predictions, and report",
                    flush=True,
                )
                return {
                    "ids": expected_ids,
                    "logits": logits_array,
                    "probabilities": probabilities_array,
                    "report": report,
                    "checkpoint_sha256": manifest["files"]["checkpoint.pt"]["sha256"],
                    "checkpoint_path": str(checkpoint_path),
                    "prediction_bytes": predictions_bytes,
                    "report_bytes": report_bytes,
                    "manifest_bytes": manifest_bytes,
                }
            except Exception as exc:
                print(
                    f"[VOLUME-REUSE] {experiment_id}/fold_{fold}: verification failed "
                    f"({type(exc).__name__}: {exc}); training this fold",
                    flush=True,
                )
                return None

        def try_reuse_volume_oof(experiment_id: str, probabilities_all):
            oof_path = run_root / experiment_id / "oof.parquet"
            if not oof_path.is_file():
                return None
            try:
                payload = oof_path.read_bytes()
                table = pq.read_table(io.BytesIO(payload))
                metadata = table.schema.metadata or {}
                if any(
                    metadata.get(key.encode("ascii")) != value.encode("ascii")
                    for key, value in normalized_scope().items()
                ):
                    raise DataContractError("saved OOF scope metadata is invalid")
                frame = table.to_pandas()
                expected = _build_oof(
                    dev,
                    probabilities_all,
                    dev["r06_dev_fold"].to_numpy(dtype=np.int64),
                )
                if list(frame.columns) != list(expected.columns) or len(frame) != 900:
                    raise DataContractError("saved OOF shape or columns are invalid")
                if (
                    frame["id"].astype(str).tolist() != expected["id"].astype(str).tolist()
                    or frame["prompt_id"].astype(str).tolist()
                    != expected["prompt_id"].astype(str).tolist()
                    or frame["model"].astype(str).tolist() != expected["model"].astype(str).tolist()
                    or frame["fold"].to_numpy(dtype=np.int64).tolist()
                    != expected["fold"].to_numpy(dtype=np.int64).tolist()
                    or frame["pred_model"].astype(str).tolist()
                    != expected["pred_model"].astype(str).tolist()
                ):
                    raise DataContractError("saved OOF row identity or labels do not match the folds")
                probability_columns = [f"prob_{index:02d}" for index in range(len(CANONICAL_LABELS))]
                if not np.array_equal(
                    frame[probability_columns].to_numpy(dtype=np.float64),
                    probabilities_all,
                ):
                    raise DataContractError("saved OOF probabilities do not match verified fold NPZs")
                print(f"[VOLUME-REUSE] {experiment_id}/oof.parquet: verified and loaded", flush=True)
                return payload, frame
            except Exception as exc:
                print(
                    f"[VOLUME-REUSE] {experiment_id}/oof.parquet: verification failed "
                    f"({type(exc).__name__}: {exc}); rebuilding from verified folds",
                    flush=True,
                )
                return None

        def build_metrics(dev_frame, oof_frame, probability_matrix):
            core = _metrics_for_arm(dev_frame, oof_frame, probability_matrix)
            labels = dev_frame["model"].astype(str).to_numpy(dtype=object)
            predicted = np.asarray(CANONICAL_LABELS, dtype=object)[probability_matrix.argmax(axis=1)]
            label_positions = {label: index for index, label in enumerate(CANONICAL_LABELS)}
            targets = np.asarray([label_positions[label] for label in labels], dtype=np.int64)
            epsilon = np.finfo(np.float64).eps
            clipped = np.clip(probability_matrix.astype(np.float64), epsilon, 1.0 - epsilon)
            core["pooled_metrics"]["multi_class_log_loss"] = float(
                -np.mean(np.log(clipped[np.arange(len(targets)), targets]))
            )
            core["pooled_metrics"]["log_loss_probability_clip"] = epsilon
            sibling_accuracy = {}
            for name, triple in SIBLING_TRIPLES.items():
                class_indices = np.asarray([CANONICAL_LABELS.index(label) for label in triple], dtype=int)
                selected = np.isin(labels, triple)
                restricted = np.asarray(triple, dtype=object)[probability_matrix[selected][:, class_indices].argmax(axis=1)]
                sibling_accuracy[name] = float(np.mean(restricted == labels[selected]))
            core["within_triple_sibling_accuracy"] = sibling_accuracy
            core["within_triple_sibling_accuracy_mean"] = float(np.mean(list(sibling_accuracy.values())))
            return core

        arms: dict[str, dict[str, Any]] = {}
        all_output_bytes: dict[str, bytes] = {}
        reused_verified_fold_count = 0
        all_volume_folds_reused = bool(reuse_volume_folds)
        for experiment in EXPERIMENTS:
            ratio = experiment["official_to_external_mass_ratio"]
            arm_external = external if ratio is not None else None
            probabilities_all = np.zeros((len(dev), len(CANONICAL_LABELS)), dtype=np.float64)
            logits_all = np.zeros_like(probabilities_all)
            fold_results: dict[str, Any] = {}
            for fold in range(5):
                validation = dev.loc[
                    dev["r06_dev_fold"] == fold,
                    ["id", "prompt_id", "text", "model"],
                ].copy().reset_index(drop=True)
                fold_result = (
                    try_reuse_volume_fold(experiment, fold, validation)
                    if reuse_volume_folds
                    else None
                )
                if fold_result is not None:
                    reused_verified_fold_count += 1
                else:
                    all_volume_folds_reused = False
                    train, validation, weights, _flags, mass_report = _training_data(
                        dev,
                        arm_external,
                        fold,
                        ratio,
                    )
                    if ratio is not None and len(train) != 3953:
                        raise DataContractError("D2 fold must contain exactly 3,953 training rows")
                    if ratio is None and len(train) != 720:
                        raise DataContractError("D0 fold must contain exactly 720 training rows")
                    fold_result = train_fold(
                        experiment,
                        train,
                        validation,
                        weights,
                        mass_report,
                        fold,
                    )
                    del train, weights, _flags, mass_report
                if fold_result["ids"] != validation["id"].astype(str).tolist():
                    raise DataContractError("fold predictions do not match validation IDs")
                indices = dev.index[dev["r06_dev_fold"] == fold].to_numpy(dtype=np.int64)
                probabilities_all[indices] = fold_result["probabilities"]
                logits_all[indices] = fold_result["logits"]
                fold_results[str(fold)] = fold_result
                prefix = f"runs/NTL-R06/{experiment['experiment_id']}/fold_{fold}/"
                all_output_bytes[prefix + "predictions.npz"] = fold_result["prediction_bytes"]
                all_output_bytes[prefix + "fold_report.json"] = fold_result["report_bytes"]
                all_output_bytes[prefix + "artifact_manifest.json"] = fold_result["manifest_bytes"]
                del validation

            if not np.isfinite(probabilities_all).all() or not np.allclose(
                probabilities_all.sum(axis=1), 1.0, atol=1e-12
            ):
                raise DataContractError("OOF probability matrix is incomplete or invalid")
            oof_path = run_root / experiment["experiment_id"] / "oof.parquet"
            reused_oof = (
                try_reuse_volume_oof(experiment["experiment_id"], probabilities_all)
                if reuse_volume_folds
                else None
            )
            if reused_oof is None:
                oof = _build_oof(
                    dev,
                    probabilities_all,
                    dev["r06_dev_fold"].to_numpy(dtype=np.int64),
                )
                oof_bytes = write_oof(oof_path, oof)
            else:
                oof_bytes, oof = reused_oof
            all_output_bytes[f"runs/NTL-R06/{experiment['experiment_id']}/oof.parquet"] = oof_bytes
            metrics = build_metrics(dev, oof, probabilities_all)
            arms[experiment["experiment_id"]] = {
                "oof": oof,
                "probabilities": probabilities_all,
                "logits": logits_all,
                "metrics": metrics,
                "folds": fold_results,
                "oof_sha256": hashlib.sha256(oof_bytes).hexdigest(),
            }

        # Checkpoint reload, BF16 kernel jitter, and deterministic FP32 parity
        # are measured separately so a batching kernel change is diagnosable.
        verification_started = time.perf_counter()
        cold_folds: dict[str, Any] = {}
        max_reload_difference = None
        max_batch_difference = None
        max_reload_label_mismatch = None
        max_batch_label_mismatch = None
        max_fp32_batch_difference = None
        max_fp32_reload_difference = None
        all_integrity_checks_pass = True
        all_reload_pass = True
        all_reload_labels_match_oof = True
        def format_delta(value):
            return "not_checked" if value is None else f"{float(value):.6g}"

        for experiment in EXPERIMENTS:
            experiment_id = experiment["experiment_id"]
            arm = arms[experiment_id]
            for fold in range(5):
                fold_result = arm["folds"][str(fold)]
                reload_difference = None
                reload_mismatch_rate = None
                batch_difference = None
                batch_mismatch_rate = None
                fp32_batch_difference = None
                fp32_batch_mismatch_rate = None
                fp32_reload_difference = None
                fp32_reload_mismatch_rate = None
                integrity_pass = False
                fold_error = None
                model = tokenizer = checkpoint = checkpoint_state = None
                validation = dev.loc[
                    dev["r06_dev_fold"] == fold, ["id", "text"]
                ].copy().reset_index(drop=True)
                expected_indices = dev.index[
                    dev["r06_dev_fold"] == fold
                ].to_numpy(dtype=np.int64)
                try:
                    checkpoint_path = Path(fold_result["checkpoint_path"])
                    checkpoint_bytes = checkpoint_path.read_bytes()
                    if hashlib.sha256(checkpoint_bytes).hexdigest() != fold_result["checkpoint_sha256"]:
                        raise DataContractError("cold-start checkpoint SHA-256 mismatch")
                    checkpoint = torch.load(
                        io.BytesIO(checkpoint_bytes),
                        map_location="cpu",
                        weights_only=True,
                    )
                    for key, value in normalized_scope().items():
                        if checkpoint.get(key) != value:
                            raise DataContractError(f"checkpoint scope mismatch for {key}")
                    expected_checkpoint = {
                        "format_version": "r06_modernbert_l4_checkpoint_v1",
                        "checkpoint_dtype": "float32",
                        "experiment_id": experiment_id,
                        "fold": int(fold),
                        "seed": int(GLOBAL_SEED + fold),
                        "checkpoint_selection": CHECKPOINT_SELECTION,
                        "base_model_revision": MODEL_REVISION,
                        "base_model_safetensors_sha256": MODEL_SHA256,
                        "dev50_projection_sha256": DEV50_PROJECTION_SHA256,
                        "p1_p2_manifest_sha256": EXPECTED_UPLOAD_SHA256[
                            "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
                        ],
                        "label_order": list(CANONICAL_LABELS),
                    }
                    if any(
                        checkpoint.get(key) != value
                        for key, value in expected_checkpoint.items()
                    ):
                        raise DataContractError("cold-start checkpoint metadata mismatch")
                    checkpoint_state = checkpoint.get("state_dict")
                    if not isinstance(checkpoint_state, dict) or not checkpoint_state:
                        raise DataContractError("cold-start checkpoint state_dict is missing")
                    if any(
                        not isinstance(tensor, torch.Tensor)
                        or tensor.device.type != "cpu"
                        for tensor in checkpoint_state.values()
                    ):
                        raise DataContractError("cold-start checkpoint state_dict must be CPU tensors")
                    if any(
                        tensor.is_floating_point() and tensor.dtype != torch.float32
                        for tensor in checkpoint_state.values()
                    ):
                        raise DataContractError("cold-start checkpoint state_dict must use float32")
                    integrity_pass = True

                    model, tokenizer = new_model_and_tokenizer(GLOBAL_SEED + fold)
                    model.load_state_dict(checkpoint_state, strict=True)
                    model.to(device=device, dtype=torch.float32)
                    four_probs = _softmax64(
                        predict_logits(model, tokenizer, validation, batch_size=4, precision="bf16")
                    )
                    expected_oof_probs = arm["probabilities"][expected_indices]
                    reload_difference = float(np.max(np.abs(four_probs - expected_oof_probs)))
                    reload_mismatch_rate = float(
                        np.mean(four_probs.argmax(axis=1) != expected_oof_probs.argmax(axis=1))
                    )
                    if fold == 0:
                        one_probs = _softmax64(
                            predict_logits(
                                model, tokenizer, validation, batch_size=1, precision="bf16"
                            )
                        )
                        batch_difference = float(np.max(np.abs(one_probs - four_probs)))
                        batch_mismatch_rate = float(
                            np.mean(one_probs.argmax(axis=1) != four_probs.argmax(axis=1))
                        )

                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.backends.cudnn.allow_tf32 = False
                        fp32_one = _softmax64(
                            predict_logits(
                                model, tokenizer, validation, batch_size=1, precision="fp32"
                            )
                        )
                        fp32_four = _softmax64(
                            predict_logits(
                                model, tokenizer, validation, batch_size=4, precision="fp32"
                            )
                        )
                        fp32_batch_difference = float(np.max(np.abs(fp32_one - fp32_four)))
                        fp32_batch_mismatch_rate = float(
                            np.mean(fp32_one.argmax(axis=1) != fp32_four.argmax(axis=1))
                        )

                        reload_model, reload_tokenizer = new_model_and_tokenizer(
                            GLOBAL_SEED + fold
                        )
                        reload_model.load_state_dict(checkpoint_state, strict=True)
                        reload_model.to(device=device, dtype=torch.float32)
                        fp32_four_reloaded = _softmax64(
                            predict_logits(
                                reload_model,
                                reload_tokenizer,
                                validation,
                                batch_size=4,
                                precision="fp32",
                            )
                        )
                        fp32_reload_difference = float(
                            np.max(np.abs(fp32_four - fp32_four_reloaded))
                        )
                        fp32_reload_mismatch_rate = float(
                            np.mean(
                                fp32_four.argmax(axis=1)
                                != fp32_four_reloaded.argmax(axis=1)
                            )
                        )
                        del reload_model, reload_tokenizer, fp32_four_reloaded
                except Exception as exc:
                    fold_error = f"{type(exc).__name__}: {exc}"
                    integrity_pass = False
                finally:
                    if model is not None:
                        del model
                    if tokenizer is not None:
                        del tokenizer
                    if checkpoint is not None:
                        del checkpoint
                    if checkpoint_state is not None:
                        del checkpoint_state
                    torch.cuda.empty_cache()

                fold_reload_pass = (
                    reload_difference is not None
                    and reload_difference < 2e-3
                    and reload_mismatch_rate == 0.0
                )
                fold_fp32_pass = fold != 0 or fold0_fp32_parity_passes(
                    fp32_batch_difference,
                    fp32_batch_mismatch_rate,
                    fp32_reload_difference,
                    fp32_reload_mismatch_rate,
                )
                fold_pass = integrity_pass and fold_reload_pass and fold_fp32_pass
                all_integrity_checks_pass = all_integrity_checks_pass and integrity_pass
                all_reload_pass = all_reload_pass and (
                    reload_difference is not None and reload_difference < 2e-3
                )
                all_reload_labels_match_oof = all_reload_labels_match_oof and (
                    reload_mismatch_rate == 0.0
                )
                if reload_difference is not None:
                    max_reload_difference = (
                        reload_difference
                        if max_reload_difference is None
                        else max(max_reload_difference, reload_difference)
                    )
                if reload_mismatch_rate is not None:
                    max_reload_label_mismatch = (
                        reload_mismatch_rate
                        if max_reload_label_mismatch is None
                        else max(max_reload_label_mismatch, reload_mismatch_rate)
                    )
                if fold == 0:
                    if batch_difference is not None:
                        max_batch_difference = (
                            batch_difference
                            if max_batch_difference is None
                            else max(max_batch_difference, batch_difference)
                        )
                    if batch_mismatch_rate is not None:
                        max_batch_label_mismatch = (
                            batch_mismatch_rate
                            if max_batch_label_mismatch is None
                            else max(max_batch_label_mismatch, batch_mismatch_rate)
                        )
                    if fp32_batch_difference is not None:
                        max_fp32_batch_difference = (
                            fp32_batch_difference
                            if max_fp32_batch_difference is None
                            else max(max_fp32_batch_difference, fp32_batch_difference)
                        )
                    if fp32_reload_difference is not None:
                        max_fp32_reload_difference = (
                            fp32_reload_difference
                            if max_fp32_reload_difference is None
                            else max(max_fp32_reload_difference, fp32_reload_difference)
                        )

                print(
                    f"[COLD-START] {experiment_id}/fold_{fold}: "
                    f"reload_vs_oof_bf16={format_delta(reload_difference)}, "
                    f"batch1_vs_batch4_bf16={format_delta(batch_difference)}, "
                    f"mismatch_bf16={format_delta(reload_mismatch_rate)}, "
                    f"batch_mismatch_bf16={format_delta(batch_mismatch_rate)}, "
                    f"integrity={'PASS' if integrity_pass else 'FAIL'} "
                    f"fold={'PASS' if fold_pass else 'FAIL'}"
                    + (f" error={fold_error}" if fold_error else ""),
                    flush=True,
                )
                if fold == 0:
                    print(
                        f"[COLD-START-FP32] {experiment_id}/fold_0: "
                        f"batch1_vs_batch4={format_delta(fp32_batch_difference)}, "
                        f"batch_mismatch={format_delta(fp32_batch_mismatch_rate)}, "
                        f"batch4_vs_reloaded_batch4={format_delta(fp32_reload_difference)}, "
                        f"reload_mismatch={format_delta(fp32_reload_mismatch_rate)}",
                        flush=True,
                    )
                cold_folds[f"{experiment_id}/fold_{fold}"] = {
                    "checkpoint_integrity_passed": integrity_pass,
                    "reload_vs_oof_bf16_max_abs_diff": reload_difference,
                    "reload_vs_oof_bf16_label_mismatch_rate": reload_mismatch_rate,
                    "batch1_vs_batch4_bf16_max_abs_diff": batch_difference,
                    "batch1_vs_batch4_bf16_label_mismatch_rate": batch_mismatch_rate,
                    "batch1_vs_batch4_fp32_max_abs_diff": fp32_batch_difference,
                    "batch1_vs_batch4_fp32_label_mismatch_rate": fp32_batch_mismatch_rate,
                    "fp32_batch4_vs_reloaded_batch4_max_abs_diff": fp32_reload_difference,
                    "fp32_batch4_vs_reloaded_batch4_label_mismatch_rate": fp32_reload_mismatch_rate,
                    "error": fold_error,
                    "passed": fold_pass,
                }
        fold0_keys = [f"{experiment['experiment_id']}/fold_0" for experiment in EXPERIMENTS]
        fold0_results = [cold_folds.get(key, {}) for key in fold0_keys]
        all_fold0_labels_exact = all(
            result.get("batch1_vs_batch4_bf16_label_mismatch_rate") == 0.0
            and result.get("reload_vs_oof_bf16_label_mismatch_rate") == 0.0
            for result in fold0_results
        )
        all_fold0_bf16_batch_tolerance_pass = all(
            isinstance(result.get("batch1_vs_batch4_bf16_max_abs_diff"), (int, float))
            and result["batch1_vs_batch4_bf16_max_abs_diff"] < 1e-2
            for result in fold0_results
        )
        all_fold0_fp32_labels_exact = all(
            result.get("batch1_vs_batch4_fp32_label_mismatch_rate") == 0.0
            for result in fold0_results
        )
        all_fold0_fp32_batch_tolerance_pass = all(
            isinstance(result.get("batch1_vs_batch4_fp32_max_abs_diff"), (int, float))
            and result["batch1_vs_batch4_fp32_max_abs_diff"] < 1e-4
            for result in fold0_results
        )
        all_fold0_fp32_reload_pass = all(
            isinstance(result.get("fp32_batch4_vs_reloaded_batch4_max_abs_diff"), (int, float))
            and result["fp32_batch4_vs_reloaded_batch4_max_abs_diff"] < 1e-5
            and result.get("fp32_batch4_vs_reloaded_batch4_label_mismatch_rate") == 0.0
            for result in fold0_results
        )
        cold_start = {
            **normalized_scope(),
            "input_columns": ["id", "text"],
            "folds_checked": 10,
            "fold_0_batch_sizes": [1, 4],
            "folds_1_to_4_check": "BF16 reloaded batch_4 versus OOF labels/probabilities",
            "bf16_sdpa_batch_invariance_note": "CUDA bfloat16 SDPA is non-batch-invariant between B=1 and B=4; deterministic single-row cold-start inference uses FP32",
            "max_fold0_batch_probability_abs_diff": max_batch_difference,
            "max_fold0_bf16_prediction_mismatch_rate": max_batch_label_mismatch,
            "max_reloaded_vs_oof_bf16_label_mismatch_rate": max_reload_label_mismatch,
            "max_reloaded_vs_oof_probability_abs_diff": max_reload_difference,
            "all_fold0_labels_exact": all_fold0_labels_exact,
            "all_fold0_bf16_batch_diff_below_1e-2": all_fold0_bf16_batch_tolerance_pass,
            "fold0_fp32_batch1_vs_batch4_max_abs_diff": max_fp32_batch_difference,
            "all_fold0_fp32_labels_exact": all_fold0_fp32_labels_exact,
            "all_fold0_fp32_batch_below_1e-4": all_fold0_fp32_batch_tolerance_pass,
            "fold0_fp32_batch4_vs_reloaded_batch4_max_abs_diff": max_fp32_reload_difference,
            "all_fold0_fp32_reload_sanity_passed": all_fold0_fp32_reload_pass,
            "all_checkpoint_integrity_checks_passed": all_integrity_checks_pass,
            "all_reloaded_vs_oof_below_2e-3": all_reload_pass,
            "all_reloaded_batch4_labels_match_oof": all_reload_labels_match_oof,
            "fold_results": cold_folds,
            "passed": bool(
                all_integrity_checks_pass
                and all_reload_pass
                and all_reload_labels_match_oof
                and all_fold0_fp32_batch_tolerance_pass
                and all_fold0_fp32_labels_exact
                and all_fold0_fp32_reload_pass
            ),
        }
        if not cold_start["passed"]:
            raise DataContractError("same-container ModernBERT cold-start parity failed")

        d0_id = EXPERIMENTS[0]["experiment_id"]
        d2_id = EXPERIMENTS[1]["experiment_id"]
        truth = dev[["id", "prompt_id", "model"]].copy()
        d0_predictions = arms[d0_id]["oof"][["id", "pred_model"]].rename(columns={"pred_model": "model"})
        d2_predictions = arms[d2_id]["oof"][["id", "pred_model"]].rename(columns={"pred_model": "model"})
        b03_predictions = b03_oof[["id", "pred_model"]].copy()
        b03_predictions["id"] = b03_predictions["id"].astype(str)
        b03_predictions["pred_model"] = b03_predictions["pred_model"].astype(str)
        b03_predictions = b03_predictions.rename(columns={"pred_model": "model"})
        bootstrap_common = {
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": GLOBAL_SEED,
        }
        paired_bootstrap = {
            "D2_vs_D0": {
                "control": d0_id,
                "treatment": d2_id,
                "delta_definition": "treatment_minus_control",
                **paired_prompt_cluster_bootstrap(
                    truth, d0_predictions, d2_predictions, **bootstrap_common
                ),
            },
            "D2_vs_R06_D2_b03_p1p2_2to1": {
                "control": "R06_D2_b03_p1p2_2to1",
                "treatment": d2_id,
                "delta_definition": "treatment_minus_control",
                **paired_prompt_cluster_bootstrap(
                    truth, b03_predictions, d2_predictions, **bootstrap_common
                ),
            },
        }
        b03_truth_check = evaluate_predictions(
            truth,
            b03_predictions,
        )
        if b03_truth_check["n_rows"] != 900:
            raise DataContractError("B03 comparator prediction alignment failed")

        cold_start_bootstrap_verification_seconds = float(
            time.perf_counter() - verification_started
        )
        fold_training_wall_seconds = float(
            sum(
                float(fold_result["report"]["wall_seconds"])
                for arm in arms.values()
                for fold_result in arm["folds"].values()
            )
        )
        gpu_wall_seconds = (
            fold_training_wall_seconds + cold_start_bootstrap_verification_seconds
        )
        checkpoint_records = {
            exp_id: {
                str(fold): {
                    "volume_path": result["checkpoint_path"],
                    "sha256": result["checkpoint_sha256"],
                }
                for fold, result in arm["folds"].items()
            }
            for exp_id, arm in arms.items()
        }
        summary = {
            **normalized_scope(),
            "experiment": "paired_5_fold_ModernBERT_base_D0_vs_D2",
            "model_repo_id": MODEL_REPO_ID,
            "base_model_revision": MODEL_REVISION,
            "base_model_safetensors_sha256": MODEL_SHA256,
            "dev50_projection_sha256": DEV50_PROJECTION_SHA256,
            "p1_p2_manifest_sha256": EXPECTED_UPLOAD_SHA256[
                "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
            ],
            "device": "cuda",
            "device_name": device_name,
            "precision": "torch.amp.autocast(cuda, bfloat16)",
            "n_dev_rows": int(len(dev)),
            "n_dev_prompts": int(dev["prompt_id"].nunique()),
            "admitted_external_rows": 3233,
            "external_admission_verification": (
                "require_r06_admitted(allowed_scope='LOCAL_RESEARCH_ONLY') on Modal local entrypoint; "
                "uploaded P1/P2 artifact hashes rechecked in the GPU function"
            ),
            "official_train_rows_per_fold": 720,
            "d2_external_rows_per_fold": 3233,
            "d2_total_train_rows_per_fold": 3953,
            "microbatch": MICROBATCH,
            "grad_accum": GRAD_ACCUM,
            "effective_batch_size": MICROBATCH * GRAD_ACCUM,
            "max_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "max_grad_norm": MAX_GRAD_NORM,
            "checkpoint_selection": CHECKPOINT_SELECTION,
            "class_mass_rule": "equal_class_mass; D2 within-class official:external effective mass exactly 2:1; sample-weighted per-row CE",
            "gpu_wall_seconds": gpu_wall_seconds,
            "fold_training_wall_seconds": fold_training_wall_seconds,
            "cold_start_bootstrap_verification_wall_seconds": cold_start_bootstrap_verification_seconds,
            "gpu_invocation_wall_seconds": float(time.perf_counter() - start_time),
            "reuse_volume_folds_requested": bool(reuse_volume_folds),
            "reused_verified_volume_fold_count": int(reused_verified_fold_count),
            "reused_verified_volume_checkpoints": bool(all_volume_folds_reused),
            "estimated_l4_cost_usd": gpu_wall_seconds / 3600.0 * 0.74,
            "volume_checkpoint_paths_and_sha256": checkpoint_records,
            "experiments": {
                experiment["experiment_id"]: {
                    "run_role": experiment["run_role"],
                    "epochs": experiment["epochs"],
                    "external_rows": experiment["external_rows"],
                    "training_rows_per_fold": 720 + experiment["external_rows"],
                    "optimizer_steps_per_fold": _count_steps(
                        720 + experiment["external_rows"], experiment["epochs"]
                    )[2],
                    "oof_sha256": arms[experiment["experiment_id"]]["oof_sha256"],
                    "metrics": arms[experiment["experiment_id"]]["metrics"],
                }
                for experiment in EXPERIMENTS
            },
            "paired_prompt_cluster_bootstrap": paired_bootstrap,
            "paired_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "paired_bootstrap_seed": GLOBAL_SEED,
            "cold_start_parity": cold_start,
        }
        summary_path = artifacts_root / "modernbert_r06_summary.json"
        summary_bytes = write_json(summary_path, summary)
        all_output_bytes["research/NTL-R06/artifacts/modernbert_r06_summary.json"] = summary_bytes

        metrics_rows = []
        per_class_rows = []
        for experiment in EXPERIMENTS:
            exp_id = experiment["experiment_id"]
            metrics = arms[exp_id]["metrics"]
            pooled = metrics["pooled_metrics"]
            metrics_rows.append(
                {
                    **normalized_scope(),
                    "experiment_id": exp_id,
                    "balanced_accuracy_18": pooled["balanced_accuracy_18"],
                    "macro_f1": pooled["macro_f1"],
                    "multi_class_log_loss": pooled["multi_class_log_loss"],
                    "multi_class_brier_score": pooled["multi_class_brier_score"],
                    "ece_15_top_label": pooled["ece_15_top_label"],
                    "per_fold_balanced_accuracy": json.dumps(metrics["per_fold_balanced_accuracy"], sort_keys=True),
                    "within_triple_sibling_accuracy": json.dumps(metrics["within_triple_sibling_accuracy"], sort_keys=True),
                }
            )
            for label, values in metrics["per_class"].items():
                per_class_rows.append(
                    {
                        **normalized_scope(),
                        "experiment_id": exp_id,
                        "model": label,
                        **values,
                    }
                )
        metrics_csv = pd.DataFrame(metrics_rows).to_csv(index=False, lineterminator="\n").encode("utf-8")
        per_class_csv = pd.DataFrame(per_class_rows).to_csv(index=False, lineterminator="\n").encode("utf-8")
        bootstrap_rows = []
        for comparison, detail in paired_bootstrap.items():
            delta = detail["delta_b_minus_a"]
            bootstrap_rows.append(
                {
                    **normalized_scope(),
                    "comparison": comparison,
                    "control": detail["control"],
                    "treatment": detail["treatment"],
                    "n_prompt_clusters": detail["n_prompt_clusters"],
                    "n_resamples": detail["n_resamples"],
                    "n_scoreable_draws": detail["n_scoreable_draws"],
                    "delta_mean": delta["mean"],
                    "delta_ci95_low": delta["ci95_low"],
                    "delta_ci95_high": delta["ci95_high"],
                }
            )
        bootstrap_csv = pd.DataFrame(bootstrap_rows).to_csv(index=False, lineterminator="\n").encode("utf-8")
        for name, content in (
            ("modernbert_r06_metrics.csv", metrics_csv),
            ("modernbert_r06_paired_bootstrap.csv", bootstrap_csv),
            ("modernbert_r06_per_class.csv", per_class_csv),
        ):
            path = artifacts_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            all_output_bytes[f"research/NTL-R06/artifacts/{name}"] = content

        volume.commit()
        return {
            "summary": summary,
            "files": all_output_bytes,
            **normalized_scope(),
        }

    @app.local_entrypoint()
    def modal_r06_modernbert_l4() -> dict[str, Any]:
        return _run_modal_job()
else:
    app = None
    volume = None
    image = None
    cache_modernbert_base = None
    run_r06_modernbert_l4 = None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run-manifest",
        action="store_true",
        help="validate the strict upload whitelist and print an offline JSON manifest",
    )
    arguments = parser.parse_args(argv)
    if not arguments.dry_run_manifest:
        parser.error("use Modal CLI `modal run src/whatsllm/experiments/r06/modal_r06_modernbert.py`")
    print(json.dumps(_dry_run_manifest(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
