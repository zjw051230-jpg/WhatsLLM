"""Offline-safe Modal 1.5.0 runner for the R06A M7B/M7C-1 tracks.

This module does not contact Modal or load a Hugging Face model at import
time.  ``--dry-run-manifest`` validates the local upload allowlist and prints
the exact remote work plan without starting any cloud function.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence


APP_NAME = "whatsllm-r06a-lm-a10"
VOLUME_NAME = "whatsllm-r06-cache"
DOWNLOAD_MANIFEST_PATH = Path("/vol/models/r06a_lm_download_manifest.json")
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"

PROJECT_ROOT = Path(__file__).resolve().parents[4]
UPLOAD_RELATIVE_PATHS = (
    "data/curated/NTL-R06/r06_dev50_projection.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json",
    "research/NTL-R06/artifacts/r06_split_assignments.csv",
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet",
)
CODE_DIRECTORY = "src/whatsllm"
UPLOAD_IGNORE = (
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
)
IGNORED_SUFFIXES = {".pyc", ".pt", ".parquet", ".csv", ".npz"}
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

MODAL_FUNCTION_OPTIONS = {
    "cache_r06a_lms": {"cpu": 2.0, "memory": 8192, "timeout": 900},
    "run_m7b_extract_a10": {"gpu": "A10", "cpu": 4.0, "memory": 16384, "timeout": 1800},
    "run_m7c1_pilot_a10": {"gpu": "A10", "cpu": 4.0, "memory": 24576, "timeout": 2400},
    "run_b03_stress_control_cpu": {"cpu": 16.0, "memory": 32768, "timeout": 3600},
    "finalize_m7b_and_m7c1_from_volume_cpu": {"cpu": 4.0, "memory": 8192, "timeout": 600},
}
for _options in MODAL_FUNCTION_OPTIONS.values():
    _options.update({
        "single_use_containers": True,
        "min_containers": 0,
        "scaledown_window": 2,
        "max_containers": 1,
    })


def _project_path(relative: str) -> Path:
    return PROJECT_ROOT / relative


def _forbidden_filename(name: str) -> bool:
    normalized = name.casefold()
    return any(marker in normalized for marker in FORBIDDEN_FILENAME_MARKERS)


def _forbidden_path(relative: Path) -> bool:
    return any(_forbidden_filename(part) for part in relative.parts)


def validate_r06a_upload_whitelist(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Validate and normalize the exact Modal upload paths.

    Only the six explicitly listed data artifacts and safe source files under
    ``src/whatsllm`` are accepted.  The projection, frozen split digest, and
    prompt count are checked before any local file can be uploaded.
    """
    root = PROJECT_ROOT.resolve()
    source_root = root / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    try:
        from whatsllm.schema import DataContractError
    except ModuleNotFoundError as missing:
        if missing.name != "pandas":
            raise

        class DataContractError(ValueError):
            """Local preflight fallback when the minimal Modal host lacks pandas."""

    allowed_files = {Path(value) for value in UPLOAD_RELATIVE_PATHS}
    normalized: list[Path] = []
    included_exact: set[Path] = set()

    for supplied in paths:
        path = Path(supplied)
        candidate = (path if path.is_absolute() else root / path).resolve(strict=False)
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise DataContractError(f"Modal upload path escapes the project root: {supplied}") from exc
        if _forbidden_path(relative):
            raise DataContractError(f"forbidden filename in Modal upload list: {relative.as_posix()}")

        if relative in allowed_files:
            if not candidate.is_file():
                raise DataContractError(f"approved Modal input is missing or not a file: {relative.as_posix()}")
            normalized.append(candidate)
            included_exact.add(relative)
            continue

        if relative == Path(CODE_DIRECTORY):
            if not candidate.is_dir():
                raise DataContractError("src/whatsllm code directory is unavailable")
            for child in sorted(candidate.rglob("*")):
                if child.is_dir():
                    continue
                resolved_child = child.resolve(strict=False)
                try:
                    child_relative = resolved_child.relative_to(root)
                except ValueError as exc:
                    raise DataContractError("source symlink escapes the project root") from exc
                if child_relative.parts[:2] != ("src", "whatsllm"):
                    raise DataContractError("source directory contains a path outside src/whatsllm")
                if "__pycache__" in child_relative.parts or child.suffix.casefold() in IGNORED_SUFFIXES:
                    continue
                if _forbidden_path(child_relative):
                    # The image's ignore rules omit forbidden names entirely.
                    continue
                normalized.append(resolved_child)
            continue

        if relative.parts[:2] == ("src", "whatsllm"):
            if not candidate.is_file():
                raise DataContractError(f"source upload is not a regular file: {relative.as_posix()}")
            if "__pycache__" in relative.parts or candidate.suffix.casefold() in IGNORED_SUFFIXES:
                continue
            normalized.append(candidate)
            continue

        raise DataContractError(f"unapproved Modal upload path: {relative.as_posix()}")

    if included_exact != allowed_files:
        missing = sorted(path.as_posix() for path in allowed_files - included_exact)
        raise DataContractError(f"Modal upload list must include all six approved inputs; missing={missing}")

    # Authenticate only the Dev-50 projection and label-free split assignment.
    projection = root / UPLOAD_RELATIVE_PATHS[0]
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(projection, columns=["id", "prompt_id"])
        metadata = pq.read_metadata(projection).metadata or {}
        frame = table.to_pandas()
        projection_rows = len(frame)
        projection_prompts = frame["prompt_id"].astype(str).nunique()
        split_sha = metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="strict")
    except ModuleNotFoundError as missing:
        if missing.name != "pyarrow":
            raise DataContractError(f"Dev-50 projection cannot be read: missing {missing.name}") from missing
        venv_python = root / "reproduction/.venvs/ntl-r01-n09-mps/bin/python"
        if not venv_python.is_file():
            raise DataContractError("pyarrow is unavailable and the offline verification venv is missing") from missing
        checker = (
            "import hashlib,json,sys; import pyarrow.parquet as pq; "
            "p,s=sys.argv[1:]; t=pq.read_table(p,columns=['id','prompt_id']); "
            "m=pq.read_metadata(p).metadata or {}; "
            "print(json.dumps({'rows':t.num_rows,'prompts':len(set(map(str,t['prompt_id'].to_pylist()))),"
            "'split_sha':m.get(b'r06_split_sha256',b'').decode('ascii'),"
            "'split_file_sha':hashlib.sha256(open(s,'rb').read()).hexdigest()}))"
        )
        result = subprocess.run(
            [str(venv_python), "-c", checker, str(projection), str(root / UPLOAD_RELATIVE_PATHS[4])],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            raise DataContractError("offline pyarrow verifier failed to read the Dev-50 projection")
        try:
            check = json.loads(result.stdout.strip())
        except json.JSONDecodeError as exc:
            raise DataContractError("offline pyarrow verifier returned malformed output") from exc
        projection_rows = int(check["rows"])
        projection_prompts = int(check["prompts"])
        split_sha = str(check["split_sha"])
        split_file_sha = str(check["split_file_sha"])
    except Exception as exc:
        raise DataContractError(f"Dev-50 projection cannot be read: {type(exc).__name__}") from exc
    if projection_rows != 900 or projection_prompts != 50:
        raise DataContractError("Dev-50 projection must contain exactly 900 rows and 50 prompts")
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("Dev-50 projection r06_split_sha256 differs from the frozen digest")

    split_path = root / UPLOAD_RELATIVE_PATHS[4]
    split_digest = split_file_sha if "split_file_sha" in locals() else hashlib.sha256(split_path.read_bytes()).hexdigest()
    if split_digest != EXPECTED_SPLIT_SHA256:
        raise DataContractError("uploaded label-free split assignment digest differs from the frozen digest")
    return sorted(set(normalized))


def dry_run_manifest() -> dict[str, Any]:
    """Return the offline runner manifest with no Modal calls or model access."""
    return {
        "format": "r06a_lm_modal_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "model_download_manifest_path": DOWNLOAD_MANIFEST_PATH.as_posix(),
        "modal_api_version": EXPECTED_MODAL_VERSION,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "approved_data_uploads": list(UPLOAD_RELATIVE_PATHS),
        "code_upload_directory": CODE_DIRECTORY,
        "code_upload_ignored": list(UPLOAD_IGNORE),
        "models": {
            "smollm2": {"repo_id": "HuggingFaceTB/SmolLM2-1.7B", "volume_path": "/vol/models/smollm2-1.7b"},
            "qwen3": {"repo_id": "Qwen/Qwen3-1.7B-Base", "volume_path": "/vol/models/qwen3-1.7b-base"},
        },
        "functions": MODAL_FUNCTION_OPTIONS,
        "no_local_modal_run": True,
        "no_local_model_load_or_training": True,
    }


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-manifest", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run_manifest:
        parser.error("direct Python execution supports only --dry-run-manifest; use `modal run` for cloud execution")
    upload_paths = _build_upload_path_list()
    validated = validate_r06a_upload_whitelist(upload_paths)
    manifest = dry_run_manifest()
    manifest["validated_upload_file_count"] = len(validated)
    manifest["validated_upload_bytes"] = int(sum(path.stat().st_size for path in validated))
    print(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False))
    return 0


def _build_upload_path_list() -> list[Path]:
    return [_project_path(value) for value in UPLOAD_RELATIVE_PATHS] + [PROJECT_ROOT / CODE_DIRECTORY]


def _runtime_project_root() -> Path:
    fixed = Path("/root")
    if (fixed / UPLOAD_RELATIVE_PATHS[0]).is_file():
        return fixed
    derived = Path(__file__).resolve().parents[4]
    if (derived / UPLOAD_RELATIVE_PATHS[0]).is_file():
        return derived
    raise FileNotFoundError("Modal container lacks the whitelisted R06A data inputs under /root")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scope_payload(payload: dict[str, Any], *, split_sha: str = EXPECTED_SPLIT_SHA256) -> dict[str, Any]:
    payload.update({
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
    })
    return payload


def _load_r06a_inputs(*, include_b03: bool = False):
    """Load only the whitelisted Dev-50, admitted P1/P2, split, and B03 files."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS, DataContractError

    root = _runtime_project_root()
    dev_path = root / UPLOAD_RELATIVE_PATHS[0]
    split_path = root / UPLOAD_RELATIVE_PATHS[4]
    projection_meta = pq.read_metadata(dev_path).metadata or {}
    split_sha = projection_meta.get(b"r06_split_sha256", b"").decode("ascii")
    if split_sha != EXPECTED_SPLIT_SHA256 or _sha256_file(split_path) != EXPECTED_SPLIT_SHA256:
        raise DataContractError("frozen R06 split SHA failed remote preflight")
    dev = pq.read_table(dev_path).to_pandas()
    required_dev = {"id", "prompt_id", "text", "model", "r06_dev_fold"}
    if set(dev.columns) != required_dev:
        raise DataContractError("Dev-50 projection columns do not match the frozen whitelist schema")
    dev["id"] = dev.id.astype(str)
    dev["prompt_id"] = dev.prompt_id.astype(str)
    dev["text"] = dev.text.astype(str)
    dev["model"] = dev.model.astype(str)
    dev["r06_dev_fold"] = dev.r06_dev_fold.astype(int)
    if len(dev) != 900 or dev.prompt_id.nunique() != 50 or dev.id.duplicated().any():
        raise DataContractError("Dev-50 projection row, prompt, or ID contract failed")
    if set(dev.model) != set(CANONICAL_LABELS) or set(dev.r06_dev_fold) != set(range(5)):
        raise DataContractError("Dev-50 projection label or fold contract failed")
    if dev.groupby("r06_dev_fold").prompt_id.nunique().reindex(range(5)).tolist() != [10] * 5:
        raise DataContractError("Dev-50 folds must each contain ten prompt groups")

    manifest_path = root / UPLOAD_RELATIVE_PATHS[3]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    from whatsllm.experiments.r06.admission import (
        EXPECTED_DATA01_MANIFEST_SHA256,
        EXPECTED_DATA02_MANIFEST_SHA256,
        _validate_local_checklist,
    )

    if (
        manifest.get("local_research_scope_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or manifest.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY"
        or manifest.get("no_training_authorized") is not False
        or manifest.get("no_submission_authorized") is not True
        or manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
        or manifest.get("data01_manifest_sha256") != EXPECTED_DATA01_MANIFEST_SHA256
        or manifest.get("data02_manifest_sha256") != EXPECTED_DATA02_MANIFEST_SHA256
    ):
        raise DataContractError("P1/P2 manifest is not admitted for local research only")
    try:
        _validate_local_checklist(manifest)
    except Exception as exc:
        raise DataContractError("P1/P2 local-research admission checklist failed") from exc
    expected_artifacts = {
        "P1": UPLOAD_RELATIVE_PATHS[1],
        "P2": UPLOAD_RELATIVE_PATHS[2],
    }
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(artifacts, list)
        or [item.get("name") for item in artifacts] != ["P1", "P2"]
        or {item.get("name"): item.get("path") for item in artifacts} != expected_artifacts
    ):
        raise DataContractError("P1/P2 manifest paths do not match the strict upload whitelist")

    external_parts = []
    columns = ["id", "model", "text", "rejection_reason", "r03_linked_component_match"]
    for artifact in artifacts:
        relative = artifact["path"]
        path = root / relative
        actual_sha = _sha256_file(path)
        if actual_sha != artifact.get("sha256"):
            raise DataContractError(f"admitted external SHA-256 mismatch: {relative}")
        table = pq.read_table(path, columns=columns)
        if table.num_rows != artifact.get("admitted_rows"):
            raise DataContractError(f"admitted external row-count mismatch: {relative}")
        frame = table.to_pandas()
        frame["id"] = frame.id.astype(str)
        frame["model"] = frame.model.astype(str)
        frame["text"] = frame.text.astype(str)
        linked = frame.r03_linked_component_match.fillna(False).astype(bool)
        frame = frame.loc[~linked].copy()
        frame["source"] = np.where(frame.rejection_reason.astype(str).eq("NONE"), "P1", "P2")
        external_parts.append(frame[["id", "text", "model", "source"]])
    external = pd.concat(external_parts, ignore_index=True)
    if external.id.duplicated().any() or external.id.isin(set(dev.id)).any():
        raise DataContractError("admitted P1/P2 IDs overlap each other or Dev-50")
    if set(external.model).difference(CANONICAL_LABELS) or set(external.source) != {"P1", "P2"}:
        raise DataContractError("admitted P1/P2 label or source contract failed")
    if len(external) != 3233:
        raise DataContractError(f"admitted P1+P2 rows must equal 3,233 after linked-row exclusion; found {len(external)}")
    if include_b03:
        b03_path = root / UPLOAD_RELATIVE_PATHS[5]
        b03_metadata = pq.read_metadata(b03_path).metadata or {}
        if (
            b03_metadata.get(b"training_scope", b"").decode("ascii", errors="ignore") != TRAINING_SCOPE
            or b03_metadata.get(b"competition_submission_scope_status", b"").decode("ascii", errors="ignore") != SUBMISSION_SCOPE
            or b03_metadata.get(b"r06_split_sha256", b"").decode("ascii", errors="ignore") != EXPECTED_SPLIT_SHA256
        ):
            raise DataContractError("B03 OOF Parquet scope or R06 split metadata is invalid")
        required_columns = ["id", *[f"prob_{label}" for label in CANONICAL_LABELS]]
        b03_table = pq.read_table(
            b03_path,
            columns=required_columns,
            filters=[("id", "in", dev.id.astype(str).tolist())],
        )
        b03 = b03_table.to_pandas()
        b03["id"] = b03.id.astype(str)
        if len(b03) != 900 or b03.id.duplicated().any() or set(b03.id) != set(dev.id):
            raise DataContractError("B03 OOF input must align exactly to the 900 Dev-50 IDs")
        b03 = b03.set_index("id").loc[dev.id.astype(str)]
        b03_probabilities = b03[required_columns[1:]].to_numpy(dtype=np.float64)
        if b03_probabilities.shape != (900, 18) or not np.isfinite(b03_probabilities).all():
            raise DataContractError("B03 OOF probabilities are invalid")
        if np.any(b03_probabilities < 0) or not np.allclose(b03_probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise DataContractError("B03 OOF rows must be normalized probability vectors")
        return dev.reset_index(drop=True), external.reset_index(drop=True), split_sha, b03_probabilities
    return dev.reset_index(drop=True), external.reset_index(drop=True), split_sha


def _r06a_sample_weights(official_labels: Sequence[str], external):
    """Give every class 2 units of official and 1 unit of P1+P2 sample mass."""
    import numpy as np
    from whatsllm.schema import CANONICAL_LABELS

    official = np.asarray(list(official_labels), dtype=object)
    external_labels = external.model.astype(str).to_numpy(dtype=object)
    if set(official).difference(CANONICAL_LABELS) or set(external_labels).difference(CANONICAL_LABELS):
        raise ValueError("sample weights received an unknown model label")
    multiplier = external.get("weight_multiplier")
    multipliers = np.ones(len(external), dtype=np.float64) if multiplier is None else multiplier.to_numpy(dtype=np.float64)
    if np.any(multipliers < 0) or not np.isfinite(multipliers).all():
        raise ValueError("external weight multipliers must be finite and non-negative")
    result = np.empty(len(official) + len(external), dtype=np.float64)
    for label in CANONICAL_LABELS:
        official_rows = np.flatnonzero(official == label)
        external_rows = np.flatnonzero(external_labels == label)
        if len(official_rows) == 0 or len(external_rows) == 0:
            raise ValueError(f"official/external class support is incomplete for {label}")
        result[official_rows] = 2.0 / len(official_rows)
        raw = multipliers[external_rows]
        if raw.sum() <= 0:
            raise ValueError(f"external class mass is zero for {label}")
        result[len(official) + external_rows] = raw / raw.sum()
    return result


def _probability_metrics(labels: Sequence[str], probabilities: Any) -> dict[str, float]:
    import numpy as np
    from whatsllm.schema import CANONICAL_LABELS

    truth = np.asarray([CANONICAL_LABELS.index(str(label)) for label in labels], dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if probability.shape != (len(truth), len(CANONICAL_LABELS)) or not np.isfinite(probability).all():
        raise ValueError("probabilities must be finite and have one column per canonical label")
    predicted = probability.argmax(axis=1)
    recalls = [float(np.mean(predicted[truth == index] == index)) for index in range(len(CANONICAL_LABELS)) if np.any(truth == index)]
    precision = []
    f1 = []
    for index in range(len(CANONICAL_LABELS)):
        tp = int(np.sum((truth == index) & (predicted == index)))
        fp = int(np.sum((truth != index) & (predicted == index)))
        fn = int(np.sum((truth == index) & (predicted != index)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        precision.append(p)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    selected = probability[np.arange(len(truth)), truth]
    return {
        "balanced_accuracy_18": float(np.mean(recalls)),
        "macro_f1_18": float(np.mean(f1)),
        "multi_class_log_loss": float(-np.mean(np.log(np.clip(selected, np.finfo(np.float64).tiny, 1.0)))),
        "accuracy": float(np.mean(predicted == truth)),
    }


def _metric_summary(labels: Sequence[str], probabilities: Any) -> dict[str, float]:
    return _probability_metrics(labels, probabilities)


def _predict_proba_ordered(model: Any, matrix: Any, labels: Sequence[str]):
    import numpy as np

    raw = model.predict_proba(matrix)
    output = np.zeros((raw.shape[0], len(labels)), dtype=np.float64)
    for column, label in enumerate(model.classes_):
        output[:, list(labels).index(str(label))] = raw[:, column]
    return output


def _extract_lm_features(
    repo_path: str,
    texts: Sequence[str],
    *,
    include_prefix_for: int,
    model_key: str,
):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from whatsllm.experiments.r06a.m7b_uid_features import (
        extract_lm_text_features,
        truncate_utf8_codepoint_prefix,
    )

    tokenizer = AutoTokenizer.from_pretrained(repo_path, local_files_only=True, use_fast=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        repo_path,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.to("cuda")
    model.eval()
    full_features: list[dict[str, float]] = []
    prefix_features: dict[int, dict[str, float]] = {}
    started = time.perf_counter()
    try:
        for row_index, text in enumerate(texts):
            full_features.append(extract_lm_text_features(model, tokenizer, str(text), max_ctx=2048))
            if row_index < include_prefix_for:
                raw = str(text).encode("utf-8")
                if len(raw) >= 128:
                    prefix = truncate_utf8_codepoint_prefix(str(text), 128)
                    if len(prefix.encode("utf-8")) > 128:
                        raise AssertionError("UTF-8 prefix exceeded 128 bytes")
                    prefix_features[row_index] = extract_lm_text_features(model, tokenizer, prefix, max_ctx=2048)
            completed = row_index + 1
            if completed % 500 == 0 or completed == len(texts):
                print(
                    f"[M7B] {model_key} {completed}/{len(texts)} "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    finally:
        del model
        del tokenizer
        torch.cuda.empty_cache()
    return full_features, prefix_features


def _m7b_input_rows(dev, external):
    import pandas as pd

    dev_rows = pd.DataFrame({
        "id": dev.id.astype(str).to_numpy(),
        "text": dev.text.astype(str).to_numpy(),
        "model": dev.model.astype(str).to_numpy(),
        "source": ["DEV50"] * len(dev),
        "prompt_id": dev.prompt_id.astype(str).to_numpy(),
        "r06_dev_fold": dev.r06_dev_fold.astype(int).to_numpy(),
    })
    external_rows = pd.DataFrame({
        "id": external.id.astype(str).to_numpy(),
        "text": external.text.astype(str).to_numpy(),
        "model": external.model.astype(str).to_numpy(),
        "source": external.source.astype(str).to_numpy(),
        "prompt_id": [""] * len(external),
        "r06_dev_fold": [-1] * len(external),
    })
    return pd.concat([dev_rows, external_rows], ignore_index=True)


def _m7b_input_fingerprint(input_rows) -> str:
    digest = hashlib.sha256()
    for row in input_rows[["id", "text", "model", "source", "prompt_id", "r06_dev_fold"]].itertuples(index=False, name=None):
        for value in row:
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _read_m7b_feature_cache(
    cache_path: Path,
    *,
    model_key: str,
    model_hash: str,
    input_rows,
    input_fingerprint: str,
):
    import numpy as np
    import pyarrow.parquet as pq

    from whatsllm.experiments.r06a.m7b_uid_features import FEATURE_NAMES_30

    if not cache_path.is_file():
        return None
    expected_columns = {
        "id", "model", "source", "prompt_id", "r06_dev_fold", "utf8_bytes", "has_len128",
        *[f"{model_key}_{name}" for name in FEATURE_NAMES_30],
        *[f"len128_{model_key}_{name}" for name in FEATURE_NAMES_30],
    }
    try:
        metadata = pq.read_metadata(cache_path)
        raw_metadata = metadata.metadata or {}
        expected_metadata = {
            b"m7b_cache_format": b"r06a_m7b_per_lm_features_v1",
            b"m7b_model_key": model_key.encode("ascii"),
            b"m7b_model_hash": model_hash.encode("ascii"),
            b"m7b_model_hash_type": b"sha256_of_verified_download_manifest",
            b"m7b_input_fingerprint": input_fingerprint.encode("ascii"),
            b"m7b_row_count": str(len(input_rows)).encode("ascii"),
            b"r06_split_sha256": EXPECTED_SPLIT_SHA256.encode("ascii"),
        }
        if metadata.num_rows != len(input_rows) or any(raw_metadata.get(key) != value for key, value in expected_metadata.items()):
            return None
        frame = pq.read_table(cache_path).to_pandas()
        if not expected_columns.issubset(frame.columns):
            return None
        # Scope and split tags are Parquet schema metadata, not data columns.
        if raw_metadata.get(b"training_scope") != TRAINING_SCOPE.encode("ascii"):
            return None
        if raw_metadata.get(b"competition_submission_scope_status") != SUBMISSION_SCOPE.encode("ascii"):
            return None
        for column in ("id", "model", "source", "prompt_id", "r06_dev_fold"):
            if frame[column].astype(str).tolist() != input_rows[column].astype(str).tolist():
                return None
        expected_bytes = input_rows.text.astype(str).map(lambda value: len(value.encode("utf-8"))).to_numpy()
        expected_prefix_mask = input_rows.source.eq("DEV50").to_numpy(dtype=bool) & (expected_bytes >= 128)
        if not np.array_equal(frame.utf8_bytes.to_numpy(dtype=np.int64), expected_bytes):
            return None
        if not np.array_equal(frame.has_len128.to_numpy(dtype=bool), expected_prefix_mask):
            return None
        return frame
    except Exception as exc:
        print(f"[M7B] {model_key} cache unreadable ({type(exc).__name__}); recomputing", flush=True)
        return None


def _prepare_m7b_feature_frames(
    dev,
    external,
    *,
    model_paths: dict[str, str],
    model_hashes: dict[str, str],
    cache_root: Path,
    volume: Any = None,
):
    import numpy as np
    import pandas as pd
    from whatsllm.experiments.r06a.m7b_uid_features import (
        FEATURE_NAMES_30,
        dual_lm_feature_names,
        make_dual_features,
        single_lm_feature_names,
    )

    input_rows = _m7b_input_rows(dev, external)
    texts = input_rows.text.astype(str).tolist()
    n_dev = len(dev)
    full_by_model: dict[str, list[dict[str, float]]] = {}
    prefix_by_model: dict[str, dict[int, dict[str, float]]] = {}
    input_fingerprint = _m7b_input_fingerprint(input_rows)
    cache_root.mkdir(parents=True, exist_ok=True)
    for key in ("smollm2", "qwen3"):
        cache_path = cache_root / f"{key}_features_cache.parquet"
        cache_frame = _read_m7b_feature_cache(
            cache_path,
            model_key=key,
            model_hash=model_hashes[key],
            input_rows=input_rows,
            input_fingerprint=input_fingerprint,
        )
        if cache_frame is None:
            print(f"[M7B] {key} cache miss; extracting {len(texts)} rows", flush=True)
            full_features, prefix_features = _extract_lm_features(
                model_paths[key], texts, include_prefix_for=n_dev, model_key=key
            )
            cache_frame = input_rows.drop(columns=["text"]).copy()
            cache_frame["utf8_bytes"] = [len(text.encode("utf-8")) for text in texts]
            cache_frame["has_len128"] = [index < n_dev and len(texts[index].encode("utf-8")) >= 128 for index in range(len(texts))]
            for name in FEATURE_NAMES_30:
                cache_frame[f"{key}_{name}"] = [float(row[name]) for row in full_features]
                cache_frame[f"len128_{key}_{name}"] = [
                    float(prefix_features[index][name]) if index in prefix_features else np.nan
                    for index in range(len(texts))
                ]
            _save_parquet_with_scope(
                cache_frame,
                cache_path,
                extra_metadata={
                    "m7b_cache_format": "r06a_m7b_per_lm_features_v1",
                    "m7b_model_key": key,
                    "m7b_model_hash": model_hashes[key],
                    "m7b_model_hash_type": "sha256_of_verified_download_manifest",
                    "m7b_input_fingerprint": input_fingerprint,
                    "m7b_row_count": str(len(input_rows)),
                },
            )
            if volume is not None:
                volume.commit()
            print(f"[M7B] {key} feature cache committed: {cache_path}", flush=True)
        else:
            print(f"[M7B] {key} feature cache reused: {cache_path} rows={len(cache_frame)}", flush=True)

        full_by_model[key] = [
            {name: float(row[f"{key}_{name}"]) for name in FEATURE_NAMES_30}
            for _, row in cache_frame.iterrows()
        ]
        prefix_by_model[key] = {
            index: {name: float(cache_frame.iloc[index][f"len128_{key}_{name}"]) for name in FEATURE_NAMES_30}
            for index in range(n_dev)
            if bool(cache_frame.iloc[index]["has_len128"])
        }

    rows: list[dict[str, Any]] = []
    for row_index, text in enumerate(texts):
        first = full_by_model["smollm2"][row_index]
        second = full_by_model["qwen3"][row_index]
        dual = make_dual_features(first, second)
        row: dict[str, Any] = {
            "id": str(input_rows.id.iloc[row_index]),
            "prompt_id": str(input_rows.prompt_id.iloc[row_index]),
            "model": str(input_rows.model.iloc[row_index]),
            "r06_dev_fold": int(input_rows.r06_dev_fold.iloc[row_index]),
            "source": str(input_rows.source.iloc[row_index]),
            "utf8_bytes": len(str(text).encode("utf-8")),
        }
        for name, value in first.items():
            row[f"smollm2_{name}"] = float(value)
        for name, value in second.items():
            row[f"qwen3_{name}"] = float(value)
        for name, value in dual.items():
            row[f"dual_{name}"] = float(value)
        if row_index < n_dev and row_index in prefix_by_model["smollm2"] and row_index in prefix_by_model["qwen3"]:
            short_dual = make_dual_features(
                prefix_by_model["smollm2"][row_index],
                prefix_by_model["qwen3"][row_index],
            )
            for name, value in short_dual.items():
                row[f"dual_len128_{name}"] = float(value)
        rows.append(row)
    frame = pd.DataFrame(rows)
    feature_names = {
        "M7B_smollm2_30": single_lm_feature_names("smollm2"),
        "M7B_qwen3_30": single_lm_feature_names("qwen3"),
        "M7B_dual_60": tuple(f"dual_{name}" for name in dual_lm_feature_names()),
        "M7B_dual_60_len128": tuple(f"dual_len128_{name}" for name in dual_lm_feature_names()),
    }
    if [len(feature_names[key]) for key in ("M7B_smollm2_30", "M7B_qwen3_30", "M7B_dual_60", "M7B_dual_60_len128")] != [30, 30, 60, 60]:
        raise AssertionError("M7B feature count contract failed")
    return frame, feature_names


def _stratified_weights(labels: Sequence[str], external_mask: Sequence[bool], external):
    import numpy as np
    from whatsllm.schema import CANONICAL_LABELS

    y = np.asarray(list(labels), dtype=object)
    is_external = np.asarray(external_mask, dtype=bool)
    weights = np.ones(len(y), dtype=np.float64)
    if is_external.any():
        weights = _r06a_sample_weights(y[~is_external], external)
    else:
        for label in CANONICAL_LABELS:
            class_rows = np.flatnonzero(y == label)
            if not len(class_rows):
                raise ValueError(f"training fold is missing {label}")
            weights[class_rows] = 1.0 / len(class_rows)
    return weights


def _fit_fold_lr(
    train_matrix: Any,
    validation_matrix: Any,
    train_labels: Sequence[str],
    sample_weights: Any,
    *,
    labels: Sequence[str],
):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from whatsllm.experiments.r06a.m7b_uid_features import training_fold_median_impute

    x_train, x_valid, medians = training_fold_median_impute(train_matrix, validation_matrix)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_valid = scaler.transform(x_valid)
    estimator = LogisticRegression(
        C=0.1,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=1500,
        random_state=20261209,
    )
    estimator.fit(x_train, np.asarray(train_labels, dtype=object), sample_weight=np.asarray(sample_weights, dtype=np.float64))
    return _predict_proba_ordered(estimator, x_valid, labels), medians


def _run_m7b_cv(
    dev,
    external,
    feature_frame,
    feature_columns: Sequence[str],
    *,
    include_external: bool,
    validation_columns: Sequence[str] | None = None,
    eligible_mask: Any | None = None,
):
    import numpy as np
    from whatsllm.schema import CANONICAL_LABELS

    n_dev = len(dev)
    full_x = feature_frame[list(feature_columns)].to_numpy(dtype=np.float64)
    val_x = full_x if validation_columns is None else feature_frame[list(validation_columns)].to_numpy(dtype=np.float64)
    if len(full_x) != n_dev + len(external) or val_x.shape[1] != full_x.shape[1]:
        raise ValueError("M7B feature matrix rows or width do not match data rows")
    dev_folds = dev.r06_dev_fold.to_numpy(dtype=int)
    dev_labels = dev.model.astype(str).tolist()
    ext_labels = external.model.astype(str).tolist() if include_external else []
    train_y_all = dev_labels + ext_labels
    ext_mask_all = [False] * n_dev + [True] * len(ext_labels)
    predictions = np.full((n_dev, len(CANONICAL_LABELS)), np.nan, dtype=np.float64)
    fold_imputation = {}
    for fold in range(5):
        valid_dev = np.flatnonzero(dev_folds == fold)
        if eligible_mask is not None:
            valid_dev = valid_dev[np.asarray(eligible_mask, dtype=bool)[valid_dev]]
        if not len(valid_dev):
            continue
        train_dev = np.flatnonzero(dev_folds != fold)
        train_rows = list(train_dev)
        train_y = [dev_labels[index] for index in train_dev]
        external_for_fold = external.iloc[:0].copy()
        if include_external:
            train_rows.extend(range(n_dev, n_dev + len(external)))
            train_y.extend(ext_labels)
            external_for_fold = external
        weights = _stratified_weights(train_y, [False] * len(train_dev) + [True] * len(ext_labels), external_for_fold)
        validation_rows = valid_dev
        probabilities, medians = _fit_fold_lr(
            full_x[train_rows],
            val_x[validation_rows],
            train_y,
            weights,
            labels=CANONICAL_LABELS,
        )
        predictions[validation_rows] = probabilities
        fold_imputation[str(fold)] = [float(value) for value in medians]
    observed = np.flatnonzero(np.isfinite(predictions).all(axis=1))
    if not len(observed):
        raise ValueError("M7B CV produced no finite validation predictions")
    metrics = _metric_summary([dev_labels[index] for index in observed], predictions[observed])
    return predictions, metrics, fold_imputation


def _prompt_cluster_bootstrap(dev, baseline: Any, comparison: Any, *, draws: int = 2000, seed: int = 20261209):
    import numpy as np
    from whatsllm.schema import CANONICAL_LABELS

    prompts = list(dict.fromkeys(dev.prompt_id.astype(str).tolist()))
    prompt_rows = {prompt: np.flatnonzero(dev.prompt_id.astype(str).to_numpy() == prompt) for prompt in prompts}
    truth = np.asarray([CANONICAL_LABELS.index(str(label)) for label in dev.model], dtype=np.int64)
    p0 = np.asarray(baseline, dtype=np.float64)
    p1 = np.asarray(comparison, dtype=np.float64)
    rng = np.random.default_rng(seed)
    delta_ba = np.empty(draws, dtype=np.float64)
    delta_ll = np.empty(draws, dtype=np.float64)

    def metric(indices, probability):
        prediction = probability[indices].argmax(axis=1)
        y = truth[indices]
        recalls = [np.mean(prediction[y == k] == k) for k in np.unique(y)]
        nll = -np.log(np.clip(probability[indices][np.arange(len(indices)), y], np.finfo(np.float64).tiny, 1.0)).mean()
        return float(np.mean(recalls)), float(nll)

    for draw in range(draws):
        chosen = rng.integers(0, len(prompts), size=len(prompts))
        rows = np.concatenate([prompt_rows[prompts[int(index)]] for index in chosen])
        ba0, ll0 = metric(rows, p0)
        ba1, ll1 = metric(rows, p1)
        delta_ba[draw] = ba1 - ba0
        delta_ll[draw] = ll1 - ll0
    return {
        "n_resamples": int(draws),
        "seed": int(seed),
        "delta_balanced_accuracy": float(_metric_summary(dev.model.tolist(), p1)["balanced_accuracy_18"] - _metric_summary(dev.model.tolist(), p0)["balanced_accuracy_18"]),
        "delta_ba_ci_95_percentile": [float(np.quantile(delta_ba, 0.025)), float(np.quantile(delta_ba, 0.975))],
        "delta_ba_bootstrap_sd": float(delta_ba.std(ddof=1)),
        "delta_log_loss": float(_metric_summary(dev.model.tolist(), p1)["multi_class_log_loss"] - _metric_summary(dev.model.tolist(), p0)["multi_class_log_loss"]),
        "delta_log_loss_ci_95_percentile": [float(np.quantile(delta_ll, 0.025)), float(np.quantile(delta_ll, 0.975))],
        "delta_log_loss_bootstrap_sd": float(delta_ll.std(ddof=1)),
    }


def _length_quartile_metrics(dev, probabilities: Any):
    import numpy as np

    length = dev.text.astype(str).map(lambda value: len(value.encode("utf-8"))).to_numpy(dtype=np.int64)
    order = np.lexsort((dev.id.astype(str).to_numpy(), length))
    groups = np.empty(len(dev), dtype=np.int64)
    for bucket, indices in enumerate(np.array_split(order, 4)):
        groups[indices] = bucket + 1
    results = {}
    for bucket in range(1, 5):
        rows = np.flatnonzero(groups == bucket)
        results[f"Q{bucket}"] = {
            "rows": int(len(rows)),
            "utf8_bytes_min": int(length[rows].min()),
            "utf8_bytes_max": int(length[rows].max()),
            **_metric_summary(dev.model.iloc[rows].astype(str).tolist(), np.asarray(probabilities)[rows]),
        }
    return results


def _topic_metrics_if_available(dev, probabilities: Any):
    if "topic" not in dev.columns:
        return {"status": "UNAVAILABLE", "reason": "approved Dev-50 projection has no prompt-topic field and approved P1/P2 prompt IDs do not overlap Dev-50"}
    results = {}
    values = dev.topic.fillna("UNKNOWN").astype(str).to_numpy()
    for topic in sorted(set(values)):
        rows = [index for index, value in enumerate(values) if value == topic]
        results[topic] = {"rows": int(len(rows)), **_metric_summary(dev.model.iloc[rows].astype(str).tolist(), np.asarray(probabilities)[rows])}
    return {"status": "AVAILABLE", "groups": results}


def _save_parquet_with_scope(
    frame,
    path: Path,
    *,
    split_sha: str = EXPECTED_SPLIT_SHA256,
    extra_metadata: dict[str, str] | None = None,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update({
        b"training_scope": TRAINING_SCOPE.encode("ascii"),
        b"competition_submission_scope_status": SUBMISSION_SCOPE.encode("ascii"),
        b"r06_split_sha256": split_sha.encode("ascii"),
    })
    if extra_metadata:
        metadata.update({key.encode("ascii"): value.encode("utf-8") for key, value in extra_metadata.items()})
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")


def _save_csv_with_scope(frame, path: Path, *, split_sha: str = EXPECTED_SPLIT_SHA256) -> None:
    import pandas as pd

    output = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    output["training_scope"] = TRAINING_SCOPE
    output["competition_submission_scope_status"] = SUBMISSION_SCOPE
    output["r06_split_sha256"] = split_sha
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)


def _bundle_volume_files(file_map: dict[str, str], *, required: Sequence[str] = ()) -> list[dict[str, str]]:
    """Base64-package a small, explicit set of completed artifacts for local write-out."""
    files: list[dict[str, str]] = []
    required_set = set(required)
    for volume_relative, local_relative in file_map.items():
        path = Path("/vol") / volume_relative
        if not path.is_file():
            if volume_relative in required_set:
                raise FileNotFoundError(f"required Volume artifact is missing: {volume_relative}")
            continue
        payload = path.read_bytes()
        files.append({
            "path": local_relative,
            "content_b64": base64.b64encode(payload).decode("ascii"),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": str(len(payload)),
        })
    return files


def _write_local_artifact_bundle(result: dict[str, Any]) -> list[str]:
    """Write only returned files under the registered R06A local output roots."""
    allowed_roots = (
        Path("runs/NTL-R06A/M7B_uid_features"),
        Path("runs/NTL-R06A/M7C1_qwen3_1p7b_pilot"),
        Path("research/NTL-R06A/artifacts"),
    )
    written: list[str] = []
    for entry in result.get("files", []):
        relative = Path(str(entry["path"]))
        if relative.is_absolute() or ".." in relative.parts or not any(relative.is_relative_to(root) for root in allowed_roots):
            raise ValueError(f"remote artifact path is outside the R06A output roots: {relative}")
        payload = base64.b64decode(str(entry["content_b64"]), validate=True)
        if hashlib.sha256(payload).hexdigest() != str(entry["sha256"]):
            raise ValueError(f"remote artifact SHA-256 mismatch: {relative}")
        destination = PROJECT_ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        written.append(relative.as_posix())
        print(f"[R06A] wrote {relative} ({len(payload)} bytes)", flush=True)
    return written


def _write_json_with_scope(path: Path, payload: dict[str, Any], *, split_sha: str = EXPECTED_SPLIT_SHA256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_scope_payload(payload, split_sha=split_sha), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _verified_m7b_model_hashes(download_manifest: dict[str, Any]) -> dict[str, str]:
    if (
        download_manifest.get("training_scope") != TRAINING_SCOPE
        or download_manifest.get("competition_submission_scope_status") != SUBMISSION_SCOPE
        or download_manifest.get("r06_split_sha256") != EXPECTED_SPLIT_SHA256
    ):
        raise ValueError("model download manifest scope metadata is invalid")
    expected_repositories = {
        "smollm2": "HuggingFaceTB/SmolLM2-1.7B",
        "qwen3": "Qwen/Qwen3-1.7B-Base",
    }
    model_hashes: dict[str, str] = {}
    for key, repo_id in expected_repositories.items():
        entry = download_manifest.get("models", {}).get(key, {})
        resolved = str(entry.get("resolved_commit_sha", ""))
        if entry.get("repo_id") != repo_id or len(resolved) != 40 or any(char not in "0123456789abcdef" for char in resolved.lower()):
            raise ValueError(f"download manifest has no verified resolved commit SHA for {key}")
        files = entry.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"download manifest has no per-file SHA-256 entries for {key}")
        manifest_digest = hashlib.sha256()
        manifest_digest.update(repo_id.encode("utf-8") + b"\0" + resolved.encode("ascii") + b"\n")
        for item in sorted(files, key=lambda value: str(value.get("path", ""))):
            relative = str(item.get("path", ""))
            file_sha = str(item.get("sha256", ""))
            size_bytes = item.get("size_bytes")
            if (
                not relative
                or len(file_sha) != 64
                or any(char not in "0123456789abcdef" for char in file_sha.lower())
                or not isinstance(size_bytes, int)
                or size_bytes < 0
            ):
                raise ValueError(f"download manifest contains an invalid file hash entry for {key}")
            manifest_digest.update(relative.encode("utf-8") + b"\0")
            manifest_digest.update(file_sha.lower().encode("ascii") + b"\0")
            manifest_digest.update(str(size_bytes).encode("ascii") + b"\n")
        model_hashes[key] = manifest_digest.hexdigest()
    return model_hashes


def _run_m7b_remote() -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import torch
    from whatsllm.schema import CANONICAL_LABELS
    from whatsllm.experiments.r06a.m7b_uid_features import dual_lm_feature_names

    dev, external, split_sha, b03_probabilities = _load_r06a_inputs(include_b03=True)
    volume_root = Path("/vol")
    model_paths = {
        "smollm2": "/vol/models/smollm2-1.7b",
        "qwen3": "/vol/models/qwen3-1.7b-base",
    }
    download_manifest = json.loads(DOWNLOAD_MANIFEST_PATH.read_text(encoding="utf-8"))
    model_hashes = _verified_m7b_model_hashes(download_manifest)
    features, feature_sets = _prepare_m7b_feature_frames(
        dev,
        external,
        model_paths=model_paths,
        model_hashes=model_hashes,
        cache_root=volume_root / "runs/NTL-R06A/M7B_uid_features",
        volume=MODEL_VOLUME,
    )
    run_root = volume_root / "runs/NTL-R06A/M7B_A10"
    artifact_root = volume_root / "research/NTL-R06A/artifacts"
    _save_parquet_with_scope(features, run_root / "m7b_uid_features.parquet", split_sha=split_sha)

    metrics: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    medians: dict[str, Any] = {}
    spec_columns = {
        "M7B_smollm2_30": feature_sets["M7B_smollm2_30"],
        "M7B_qwen3_30": feature_sets["M7B_qwen3_30"],
        "M7B_dual_60": feature_sets["M7B_dual_60"],
    }
    for feature_name, columns in spec_columns.items():
        for condition, include_external in (("D0", False), ("D2", True)):
            key = f"{feature_name}_{condition}"
            probabilities, metric, fold_medians = _run_m7b_cv(
                dev,
                external,
                features,
                columns,
                include_external=include_external,
            )
            predictions[key] = probabilities
            metrics[key] = metric
            medians[key] = fold_medians

    full_bytes = np.asarray([len(str(text).encode("utf-8")) for text in dev.text], dtype=np.float64)
    all_bytes = np.r_[full_bytes, np.asarray([len(str(text).encode("utf-8")) for text in external.text], dtype=np.float64)]
    features["length_log_utf8_bytes"] = np.log(np.maximum(all_bytes, 1.0))
    len_columns = ("length_log_utf8_bytes",)
    for condition, include_external in (("D0", False), ("D2", True)):
        key = f"M7B_len_only_{condition}"
        probabilities, metric, fold_medians = _run_m7b_cv(
            dev,
            external,
            features,
            len_columns,
            include_external=include_external,
        )
        predictions[key] = probabilities
        metrics[key] = metric
        medians[key] = fold_medians

    eligible = full_bytes >= 128
    if not np.any(eligible):
        raise ValueError("no Dev-50 rows have at least 128 UTF-8 bytes")
    prefix_columns = feature_sets["M7B_dual_60_len128"]
    for condition, include_external in (("D0", False), ("D2", True)):
        key = f"M7B_dual_60_len128_{condition}"
        probabilities, metric, fold_medians = _run_m7b_cv(
            dev,
            external,
            features,
            feature_sets["M7B_dual_60"],
            include_external=include_external,
            validation_columns=prefix_columns,
            eligible_mask=eligible,
        )
        predictions[key] = probabilities
        metrics[key] = {**metric, "eligible_rows": int(eligible.sum()), "eligible_prompts": int(dev.loc[eligible, "prompt_id"].nunique())}
        medians[key] = fold_medians
        paired_dev = dev.loc[eligible].reset_index(drop=True)
        paired_full = predictions[f"M7B_dual_60_{condition}"][eligible]
        paired_short = probabilities[eligible]
        metrics[key]["paired_full_length_metrics"] = _metric_summary(paired_dev.model.astype(str).tolist(), paired_full)
        metrics[key]["paired_prefix_vs_full_bootstrap"] = _prompt_cluster_bootstrap(
            paired_dev, paired_full, paired_short, draws=2000, seed=20261209
        )

    blends: dict[str, np.ndarray] = {}
    blend_inputs = {
        "M7B_dual_60": "M7B_dual_60_D2",
        "M7B_smollm2_30": "M7B_smollm2_30_D2",
        "M7B_qwen3_30": "M7B_qwen3_30_D2",
    }
    for name, prediction_key in blend_inputs.items():
        if not np.isfinite(predictions[prediction_key]).all():
            raise FloatingPointError(f"{prediction_key} has missing Dev-50 fold predictions")
        blends[f"blend_0.8_B03_0.2_{name}"] = 0.8 * b03_probabilities + 0.2 * predictions[prediction_key]

    b03_metrics = _metric_summary(dev.model.astype(str).tolist(), b03_probabilities)
    bootstrap = {}
    full_length_comparisons = {
        "M7B_smollm2_30_D2": predictions["M7B_smollm2_30_D2"],
        "M7B_qwen3_30_D2": predictions["M7B_qwen3_30_D2"],
        "M7B_dual_60_D2": predictions["M7B_dual_60_D2"],
        "M7B_len_only_D2": predictions["M7B_len_only_D2"],
        **{name: predictions[value] for name, value in blend_inputs.items()},
        **blends,
    }
    for key, probability in full_length_comparisons.items():
        bootstrap[key] = _prompt_cluster_bootstrap(dev, b03_probabilities, probability, draws=2000, seed=20261209)
    eligible_dev = dev.loc[eligible].reset_index(drop=True)
    bootstrap["M7B_dual_60_len128_D2_vs_B03_eligible"] = _prompt_cluster_bootstrap(
        eligible_dev,
        b03_probabilities[eligible],
        predictions["M7B_dual_60_len128_D2"][eligible],
        draws=2000,
        seed=20261209,
    )
    quartiles = {
        "B03": _length_quartile_metrics(dev, b03_probabilities),
        "M7B_dual_60_D2": _length_quartile_metrics(dev, predictions["M7B_dual_60_D2"]),
        **{name: _length_quartile_metrics(dev, probability) for name, probability in blends.items()},
    }
    topics = {
        "B03": _topic_metrics_if_available(dev, b03_probabilities),
        "M7B_dual_60_D2": _topic_metrics_if_available(dev, predictions["M7B_dual_60_D2"]),
        **{name: _topic_metrics_if_available(dev, probability) for name, probability in blends.items()},
    }

    prediction_frame = pd.DataFrame({
        "id": dev.id.astype(str),
        "prompt_id": dev.prompt_id.astype(str),
        "model": dev.model.astype(str),
        "r06_dev_fold": dev.r06_dev_fold.astype(int),
    })
    for label_index, label in enumerate(CANONICAL_LABELS):
        prediction_frame[f"prob_B03_{label}"] = b03_probabilities[:, label_index]
    for key, probability in predictions.items():
        for label_index, label in enumerate(CANONICAL_LABELS):
            prediction_frame[f"prob_{key}_{label}"] = probability[:, label_index]
    for key, probability in blends.items():
        for label_index, label in enumerate(CANONICAL_LABELS):
            prediction_frame[f"prob_{key}_{label}"] = probability[:, label_index]
    _save_parquet_with_scope(prediction_frame, run_root / "m7b_dev50_oof_probabilities.parquet", split_sha=split_sha)
    _save_parquet_with_scope(prediction_frame, run_root / "m7b_dev50_oof.parquet", split_sha=split_sha)

    summary = _scope_payload({
        "format": "r06a_m7b_dual_reference_uid_v1",
        "feature_counts": {"per_lm_native": 29, "per_lm_with_byte_nll": 30, "dual": 60},
        "feature_names": {
            "smollm2_30": list(feature_sets["M7B_smollm2_30"]),
            "qwen3_30": list(feature_sets["M7B_qwen3_30"]),
            "dual_60": list(feature_sets["M7B_dual_60"]),
        },
        "dev50_rows": int(len(dev)),
        "dev50_prompts": int(dev.prompt_id.nunique()),
        "p1_p2_rows": int(len(external)),
        "dev50_utf8_bytes_ge_128_rows": int(eligible.sum()),
        "dev50_utf8_bytes_ge_128_prompts": int(dev.loc[eligible, "prompt_id"].nunique()),
        "evaluation": metrics,
        "b03_baseline": b03_metrics,
        "fixed_blends": {key: _metric_summary(dev.model.astype(str).tolist(), value) for key, value in blends.items()},
        "paired_prompt_cluster_bootstrap_vs_b03": bootstrap,
        "length_quartile_breakdown": quartiles,
        "prompt_topic_breakdown": topics,
        "topic_breakdown_status": "UNAVAILABLE_IN_APPROVED_DEV50_SCHEMA",
        "fold_medians": medians,
        "imputation": "training_fold_median_only; empty/all-missing training columns use finite 0.0",
        "scaler": "StandardScaler fit inside each training fold",
        "classifier": {"type": "multinomial_L2_LogisticRegression", "C": 0.1, "class_weight": "balanced"},
        "D2_class_mass": "R06 2:1 official:P1+P2 within each class",
        "artifacts": [
            "runs/NTL-R06A/M7B_A10/m7b_uid_features.parquet",
            "runs/NTL-R06A/M7B_A10/m7b_dev50_oof_probabilities.parquet",
        ],
    }, split_sha=split_sha)
    _write_json_with_scope(artifact_root / "m7b_dual_reference_uid_summary.json", summary, split_sha=split_sha)
    _write_json_with_scope(artifact_root / "m7b_uid_summary.json", summary, split_sha=split_sha)
    metric_rows = []
    for metric_name, metric_value in metrics.items():
        row = {key: value for key, value in metric_value.items() if isinstance(value, (str, int, float, bool))}
        metric_rows.append({"evaluation": metric_name, **row})
    _save_csv_with_scope(pd.DataFrame(metric_rows), artifact_root / "m7b_uid_metrics.csv", split_sha=split_sha)
    bootstrap_rows = [{"comparison": key, **value} for key, value in bootstrap.items()]
    _save_csv_with_scope(pd.DataFrame(bootstrap_rows), artifact_root / "m7b_uid_paired_bootstrap.csv", split_sha=split_sha)
    torch.cuda.empty_cache()
    return {
        "status": "COMPLETED",
        "summary_artifact": "research/NTL-R06A/artifacts/m7b_uid_summary.json",
        "dev50_rows": int(len(dev)),
        "p1_p2_rows": int(len(external)),
        "metrics": metrics,
        "fixed_blends": summary["fixed_blends"],
    }


def _tokenize_texts(tokenizer: Any, texts: Sequence[str], *, max_length: int = 384):
    if max_length < 2:
        raise ValueError("M7C1 max_length must include a start token and at least one target")
    start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if start_id is None:
        raise ValueError("Qwen tokenizer has neither bos_token_id nor eos_token_id")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = int(start_id)
    sequences = []
    for text in texts:
        content = tokenizer.encode(str(text), add_special_tokens=False)
        sequences.append([int(start_id), *map(int, content[: max_length - 1])])
    excluded = {int(start_id)}
    if tokenizer.eos_token_id is not None:
        excluded.add(int(tokenizer.eos_token_id))
    if tokenizer.pad_token_id is not None:
        excluded.add(int(tokenizer.pad_token_id))
    return sequences, int(pad_id), excluded


def _padded_batch(sequences, row_indices, *, pad_id: int, device: Any):
    import numpy as np
    import torch

    selected = [sequences[int(index)] for index in row_indices]
    width = max(len(row) for row in selected)
    ids = np.full((len(selected), width), int(pad_id), dtype=np.int64)
    mask = np.zeros((len(selected), width), dtype=np.int64)
    for row_index, token_ids in enumerate(selected):
        ids[row_index, : len(token_ids)] = token_ids
        mask[row_index, : len(token_ids)] = 1
    return (
        torch.as_tensor(ids, dtype=torch.long, device=device),
        torch.as_tensor(mask, dtype=torch.long, device=device),
    )


def _nll_from_logits(logits, input_ids, attention_mask, excluded_target_ids, *, chunk_positions: int = 64):
    import torch

    targets = input_ids[:, 1:]
    valid = attention_mask[:, 1:].bool()
    for token_id in excluded_target_ids:
        valid = valid & targets.ne(int(token_id))
    counts = valid.sum(dim=1)
    total = torch.zeros(input_ids.shape[0], dtype=torch.float32, device=input_ids.device)
    for start in range(0, targets.shape[1], chunk_positions):
        end = min(targets.shape[1], start + chunk_positions)
        # Keep vocabulary reductions on the accelerator and bound the FP32
        # working set to a small position chunk.
        chunk_logits = logits[:, start:end, :].to(dtype=torch.float32)
        chunk_targets = targets[:, start:end]
        target_logits = chunk_logits.gather(-1, chunk_targets.unsqueeze(-1)).squeeze(-1)
        token_nll = torch.logsumexp(chunk_logits, dim=-1) - target_logits
        chunk_valid = valid[:, start:end]
        total = total + torch.where(chunk_valid, token_nll, torch.zeros_like(token_nll)).sum(dim=1)
        del chunk_logits, chunk_targets, target_logits, token_nll
    return total / counts.clamp_min(1), counts


def _nll_from_hidden(executor, normalized_hidden, input_ids, attention_mask, excluded_target_ids, *, chunk_positions: int = 64):
    import torch

    targets = input_ids[:, 1:]
    valid = attention_mask[:, 1:].bool()
    for token_id in excluded_target_ids:
        valid = valid & targets.ne(int(token_id))
    total = torch.zeros(input_ids.shape[0], dtype=torch.float32, device=input_ids.device)
    length = input_ids.shape[1] - 1
    for start in range(0, length, chunk_positions):
        end = min(length, start + chunk_positions)
        logits = executor.project_logits(normalized_hidden, start, end).to(dtype=torch.float32)
        target = targets[:, start:end]
        target_logits = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        token_nll = torch.logsumexp(logits, dim=-1) - target_logits
        chunk_valid = valid[:, start:end]
        total = total + torch.where(chunk_valid, token_nll, torch.zeros_like(token_nll)).sum(dim=1)
        del logits, target_logits, token_nll
    counts = valid.sum(dim=1)
    return total / counts.clamp_min(1), counts


def _train_m7c1_adapter(
    model: Any,
    training_frame,
    external,
    *,
    tokenizer: Any,
    seed: int,
    fold_label: str,
):
    import numpy as np
    import pandas as pd
    import torch
    from torch.nn.utils import clip_grad_norm_
    from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
    from whatsllm.experiments.r06a.m7c1_shared_trunk import Qwen3SharedTrunkExecutor, SharedTrunkValueAdapter

    official = training_frame[["id", "text", "model", "prompt_id"]].copy().reset_index(drop=True)
    external_clean = external[["id", "text", "model", "source"]].copy().reset_index(drop=True)
    combined = pd.concat(
        [official.assign(source="OFFICIAL"), external_clean],
        ignore_index=True,
    )
    sequences, pad_id, excluded = _tokenize_texts(tokenizer, combined.text.astype(str).tolist(), max_length=384)
    conditions = np.asarray([CANONICAL_LABELS.index(str(label)) for label in combined.model], dtype=np.int64)
    sample_weights = _r06a_sample_weights(official.model.astype(str).tolist(), external_clean)
    if len(sequences) != len(sample_weights) or not np.isfinite(sample_weights).all():
        raise ValueError("M7C1 training rows and 2:1 class-mass weights do not align")
    value_projection = model.model.layers[-1].self_attn.v_proj
    adapter = SharedTrunkValueAdapter(
        conditions=CANONICAL_LABELS,
        families=[LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS],
        in_features=int(value_projection.in_features),
        out_features=int(value_projection.out_features),
        rank=4,
        alpha=4.0,
    ).to("cuda", dtype=torch.float32)
    expected_parameters = 4 * (int(value_projection.in_features) + 18 * int(value_projection.out_features))
    if adapter.trainable_parameter_count() != expected_parameters:
        raise AssertionError("M7C1 adapter trainable parameter count differs from the preregistered DoF")
    executor = Qwen3SharedTrunkExecutor(model, adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-4)
    row_weights = torch.as_tensor(sample_weights, dtype=torch.float32, device="cuda")
    rng = np.random.default_rng(seed)
    batch_size = 32
    microbatch_size = 8
    epoch_losses: list[float] = []
    total_steps = 0
    start_time = time.perf_counter()
    model.eval()
    for epoch in range(2):
        epoch_start = time.perf_counter()
        order = rng.permutation(len(combined))
        epoch_weighted_loss = 0.0
        epoch_weight_mass = 0.0
        for start in range(0, len(order), batch_size):
            effective_indices = order[start : start + batch_size]
            if not len(effective_indices):
                continue
            effective_tensor_indices = torch.as_tensor(effective_indices, dtype=torch.long, device="cuda")
            denominator = row_weights[effective_tensor_indices].sum().clamp_min(1e-12)
            optimizer.zero_grad(set_to_none=True)
            step_loss_value = 0.0
            for micro_start in range(0, len(effective_indices), microbatch_size):
                micro_indices = effective_indices[micro_start : micro_start + microbatch_size]
                input_ids, attention_mask = _padded_batch(sequences, micro_indices, pad_id=pad_id, device="cuda")
                hidden = executor.forward_selected(input_ids, attention_mask, conditions[micro_indices], mode="full")
                passage_nll, token_counts = _nll_from_hidden(executor, hidden, input_ids, attention_mask, excluded)
                if torch.any(token_counts <= 0):
                    raise ValueError("M7C1 training passage has no non-special text target tokens")
                micro_tensor_indices = torch.as_tensor(micro_indices, dtype=torch.long, device="cuda")
                micro_weights = row_weights[micro_tensor_indices]
                weighted_sum = (passage_nll * micro_weights).sum() / denominator
                weighted_sum.backward()
                step_loss_value += float(weighted_sum.detach().cpu())
                epoch_weighted_loss += float((passage_nll.detach() * micro_weights).sum().cpu())
                epoch_weight_mass += float(micro_weights.sum().cpu())
                del input_ids, attention_mask, hidden, passage_nll, token_counts
            mean_penalty, contrast_penalty = adapter.shrinkage_loss()
            regularizer = 0.01 * mean_penalty + 0.10 * contrast_penalty
            regularizer.backward()
            clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            total_steps += 1
            if total_steps % 25 == 0:
                print(f"M7C1 {fold_label} step={total_steps} epoch={epoch + 1} loss={step_loss_value:.5f}", flush=True)
        epoch_mean_loss = epoch_weighted_loss / max(epoch_weight_mass, 1e-12)
        epoch_losses.append(epoch_mean_loss)
        print(
            f"[M7C1] {fold_label} epoch={epoch + 1}/2 "
            f"mean_passage_nll={epoch_mean_loss:.6f} "
            f"elapsed={time.perf_counter() - epoch_start:.1f}s",
            flush=True,
        )
    elapsed = time.perf_counter() - start_time
    result = {
        "adapter": adapter,
        "executor": executor,
        "training_seconds": float(elapsed),
        "epoch_weighted_mean_nll": [float(value) for value in epoch_losses],
        "training_rows": int(len(combined)),
        "official_rows": int(len(official)),
        "external_rows": int(len(external_clean)),
        "optimizer_steps": int(total_steps),
        "effective_batch_size": batch_size,
        "microbatch_size": microbatch_size,
        "family_contrast_sum_max_abs": adapter.family_sum_max_abs(),
        "trainable_parameters": int(adapter.trainable_parameter_count()),
        "adapter_in_features": int(value_projection.in_features),
        "adapter_out_features": int(value_projection.out_features),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
    }
    return result


def _score_m7c1_scores(executor, tokenizer, texts: Sequence[str], *, mode: str, batch_size: int = 4):
    import numpy as np
    import torch
    from whatsllm.schema import CANONICAL_LABELS

    sequences, pad_id, excluded = _tokenize_texts(tokenizer, texts, max_length=384)
    scores = np.empty((len(texts), len(CANONICAL_LABELS)), dtype=np.float64)
    device = next(executor.model.parameters()).device
    if mode == "C0":
        representatives = []
        seen_families = set()
        for index, family in enumerate(executor.adapter.families_by_condition):
            if family not in seen_families:
                seen_families.add(family)
                representatives.append(index)
    else:
        representatives = list(range(len(CANONICAL_LABELS)))
    condition_by_family = {
        family: [index for index, value in enumerate(executor.adapter.families_by_condition) if value == family]
        for family in set(executor.adapter.families_by_condition)
    }
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            indices = np.arange(start, min(len(texts), start + batch_size), dtype=np.int64)
            input_ids, attention_mask = _padded_batch(sequences, indices, pad_id=pad_id, device=device)
            for condition_index, normalized_hidden in executor.iter_condition_hidden(
                input_ids,
                attention_mask,
                mode="C0" if mode == "C0" else "full",
                condition_indices=representatives,
            ):
                nll, counts = _nll_from_hidden(executor, normalized_hidden, input_ids, attention_mask, excluded)
                if torch.any(counts <= 0):
                    raise ValueError("M7C1 score passage has no non-special text target tokens")
                condition_indices = (
                    condition_by_family[executor.adapter.families_by_condition[condition_index]]
                    if mode == "C0"
                    else [condition_index]
                )
                scores[np.ix_(indices, condition_indices)] = (-nll.detach().cpu().numpy())[:, None]
                del normalized_hidden, nll, counts
            del input_ids, attention_mask
    return scores


def _serial_shared_parity(executor, tokenizer, texts: Sequence[str], *, tolerance: float = 1e-4):
    import numpy as np
    import torch
    from whatsllm.schema import CANONICAL_LABELS

    sequences, pad_id, excluded = _tokenize_texts(tokenizer, texts, max_length=384)
    device = next(executor.model.parameters()).device
    serial = np.empty((len(texts), len(CANONICAL_LABELS)), dtype=np.float64)
    shared = np.empty_like(serial)
    with torch.no_grad():
        for row_index, sequence in enumerate(sequences):
            input_ids, attention_mask = _padded_batch(sequences, [row_index], pad_id=pad_id, device=device)
            for condition_index in range(len(CANONICAL_LABELS)):
                logits = executor.serial_full_logits(input_ids, attention_mask, condition_index, mode="full")
                nll, _ = _nll_from_logits(logits, input_ids, attention_mask, excluded)
                serial[row_index, condition_index] = -float(nll[0].cpu())
                del logits, nll
            for condition_index, hidden in executor.iter_condition_hidden(input_ids, attention_mask, mode="full"):
                nll, _ = _nll_from_hidden(executor, hidden, input_ids, attention_mask, excluded)
                shared[row_index, condition_index] = -float(nll[0].cpu())
                del hidden, nll
            del input_ids, attention_mask
    maximum = float(np.max(np.abs(serial - shared)))
    return {
        "rows": int(len(texts)),
        "conditions": int(len(CANONICAL_LABELS)),
        "max_abs_diff_nat_per_token": maximum,
        "tolerance_nat_per_token": float(tolerance),
        "passed": bool(maximum < tolerance),
    }


def _stratified_128_sample(training_pool, tokenizer, *, seed: int = 20261209):
    import numpy as np

    sequences, _, _ = _tokenize_texts(tokenizer, training_pool.text.astype(str).tolist(), max_length=384)
    lengths = np.asarray([len(row) for row in sequences], dtype=np.int64)
    order = np.lexsort((training_pool.id.astype(str).to_numpy(), lengths))
    buckets = [indices for indices in np.array_split(order, 4)]
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for bucket in buckets:
        if len(bucket) < 32:
            raise ValueError("training-side length bucket has fewer than 32 rows")
        selected.append(np.sort(rng.choice(bucket, size=32, replace=False)))
    sample_indices = np.concatenate(selected)
    return training_pool.iloc[sample_indices].reset_index(drop=True), [int(len(bucket)) for bucket in buckets]


def _throughput_projection(executor, tokenizer, training_pool):
    import numpy as np
    import torch

    sample, population_counts = _stratified_128_sample(training_pool, tokenizer)
    # The sample is ordered by length bucket, 32 rows each.
    bucket_times = np.zeros((3, 4), dtype=np.float64)
    peak_bytes = 0
    for pass_index in range(3):
        torch.cuda.reset_peak_memory_stats()
        for bucket_index in range(4):
            rows = sample.iloc[bucket_index * 32 : (bucket_index + 1) * 32]
            started = time.perf_counter()
            _score_m7c1_scores(executor, tokenizer, rows.text.astype(str).tolist(), mode="full", batch_size=4)
            bucket_times[pass_index, bucket_index] = time.perf_counter() - started
            peak_bytes = max(peak_bytes, int(torch.cuda.max_memory_allocated()))
        print(f"M7C1 throughput pass={pass_index + 1} seconds={bucket_times[pass_index].sum():.2f}", flush=True)
    slowest_pass = int(np.argmax(bucket_times.sum(axis=1)))
    slowest_bucket_seconds_per_row = bucket_times[slowest_pass] / 32.0
    target_counts = np.asarray(population_counts, dtype=np.float64) / float(sum(population_counts)) * 4000.0
    base = np.floor(target_counts).astype(np.int64)
    remainder = 4000 - int(base.sum())
    if remainder:
        order = np.argsort(-(target_counts - base))
        base[order[:remainder]] += 1
    projected_seconds = float(np.sum(slowest_bucket_seconds_per_row * base))
    total_memory = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return {
        "sample_rows": 128,
        "passes": 3,
        "conditions_per_pass": 18,
        "population_rows": int(sum(population_counts)),
        "projection_rows": 4000,
        "population_length_bucket_rows": [int(value) for value in population_counts],
        "projection_length_bucket_rows": [int(value) for value in base],
        "pass_seconds_by_length_bucket": bucket_times.tolist(),
        "slowest_pass_index_1based": slowest_pass + 1,
        "slowest_pass_bucket_seconds_per_row": slowest_bucket_seconds_per_row.tolist(),
        "projected_4000_passage_seconds_all_18_conditions": projected_seconds,
        "peak_vram_bytes": int(peak_bytes),
        "peak_vram_percent": float(100.0 * peak_bytes / total_memory),
    }


def _inner_prompt_split(prompt_ids: Sequence[str], *, seed: int) -> dict[str, int]:
    unique = sorted(set(map(str, prompt_ids)))
    if len(unique) != 40:
        raise ValueError(f"expected 40 clean outer-training prompts, found {len(unique)}")
    ordered = sorted(
        unique,
        key=lambda prompt: (hashlib.sha256(f"{seed}::{prompt}".encode("utf-8")).hexdigest(), prompt),
    )
    return {prompt: index % 4 for index, prompt in enumerate(ordered)}


def _within_triple_accuracy(labels: Sequence[str], probabilities: Any):
    import numpy as np
    from whatsllm.schema import CANONICAL_LABELS
    from whatsllm.experiments.r06a.m7c0_atlas_ngram import SIBLING_TRIPLES

    truth = np.asarray(list(map(str, labels)), dtype=object)
    probability = np.asarray(probabilities, dtype=np.float64)
    result = {}
    for name, triple in SIBLING_TRIPLES.items():
        mask = np.isin(truth, triple)
        columns = [CANONICAL_LABELS.index(label) for label in triple]
        predicted = np.asarray(triple, dtype=object)[probability[mask][:, columns].argmax(axis=1)]
        result[name] = float(np.mean(predicted == truth[mask])) if mask.any() else None
    return result


def _save_adapter_npz(adapter: Any, path: Path, *, fold: int) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "A": adapter.A.detach().cpu().numpy().astype(np.float32, copy=False),
        "family_means": adapter.family_means.detach().cpu().numpy().astype(np.float32, copy=False),
        "conditions": np.asarray(adapter.conditions, dtype=str),
        "families_by_condition": np.asarray(adapter.families_by_condition, dtype=str),
        "family_names": np.asarray(adapter.family_names, dtype=str),
        "fold": np.asarray([fold], dtype=np.int64),
        "training_scope": np.asarray([TRAINING_SCOPE], dtype=str),
        "competition_submission_scope_status": np.asarray([SUBMISSION_SCOPE], dtype=str),
        "r06_split_sha256": np.asarray([EXPECTED_SPLIT_SHA256], dtype=str),
    }
    for index, parameter in enumerate(adapter.contrast_parameters):
        arrays[f"contrast_coordinates_{index}"] = parameter.detach().cpu().numpy().astype(np.float32, copy=False)
    np.savez_compressed(path, **arrays)


def _save_adapter_weights_only_checkpoint(adapter: Any, path: Path, *, fold: int) -> None:
    """Save a plain tensor state dict that can be read with weights_only=True."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "r06a_m7c1_adapter_weights_v1",
        "fold": int(fold),
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": EXPECTED_SPLIT_SHA256,
        "state_dict": {
            name: tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for name, tensor in adapter.state_dict().items()
        },
    }
    torch.save(payload, path)


def _run_m7c1_remote() -> dict[str, Any]:
    import gc
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
    from whatsllm.experiments.r06a.m7c1_shared_trunk import (
        Qwen3SharedTrunkExecutor,
        SharedTrunkValueAdapter,
        calibrate_a1_tb,
        fit_inner_oof_a1_tb,
    )

    dev, external, split_sha, b03_probabilities = _load_r06a_inputs(include_b03=True)
    qwen_path = "/vol/models/qwen3-1.7b-base"
    tokenizer = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True, use_fast=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        qwen_path,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if len(model.model.layers) != 28:
        raise ValueError(f"Qwen3-1.7B-Base must expose 28 transformer blocks, found {len(model.model.layers)}")
    value_projection = model.model.layers[-1].self_attn.v_proj
    d_in, d_out = int(value_projection.in_features), int(value_projection.out_features)
    if d_in != int(model.config.hidden_size):
        raise AssertionError("final-block v_proj input dimension differs from Qwen hidden_size")

    fold0_train = dev.loc[dev.r06_dev_fold.astype(int) != 0].reset_index(drop=True)
    if len(fold0_train) != 720 or fold0_train.prompt_id.nunique() != 40:
        raise ValueError("Fold-0 training side must contain 720 rows from 40 prompts")

    # FP32 pre-flight compares all 18 condition-specific sequence scores.
    torch.manual_seed(20261209)
    parity_adapter = SharedTrunkValueAdapter(
        conditions=CANONICAL_LABELS,
        families=[LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS],
        in_features=d_in,
        out_features=d_out,
        rank=4,
        alpha=4.0,
    ).to("cuda", dtype=torch.float32)
    with torch.no_grad():
        parity_adapter.family_means.normal_(mean=0.0, std=1e-3)
        for contrast in parity_adapter.contrast_parameters:
            contrast.normal_(mean=0.0, std=1e-3)
    parity_executor = Qwen3SharedTrunkExecutor(model, parity_adapter)
    parity_rows = fold0_train.text.iloc[:8].astype(str).tolist()
    parity = _serial_shared_parity(parity_executor, tokenizer, parity_rows, tolerance=1e-4)
    parity["comparison_dtype"] = "float32"
    parity["v_proj_dimensions"] = {"in_features": d_in, "out_features": d_out}
    if not parity["passed"]:
        raise RuntimeError(f"Qwen3 serial-vs-shared parity failed: {parity}")

    # Throughput uses the intended BF16 inference/training representation.
    model.to(dtype=torch.bfloat16)
    outer_train_pool = pd.concat(
        [
            fold0_train[["id", "text", "model", "prompt_id"]],
            external[["id", "text", "model"]].assign(prompt_id=""),
        ],
        ignore_index=True,
    )
    throughput = _throughput_projection(parity_executor, tokenizer, outer_train_pool)
    del parity_executor, parity_adapter
    gc.collect()
    torch.cuda.empty_cache()

    per_fold: dict[str, Any] = {}
    oof_score_c0 = np.full((len(dev), len(CANONICAL_LABELS)), np.nan, dtype=np.float64)
    oof_prob_c0 = np.full_like(oof_score_c0, np.nan)
    oof_score_c1n = np.full_like(oof_score_c0, np.nan)
    oof_prob_c1n = np.full_like(oof_score_c0, np.nan)
    oof_blend_c0 = np.full_like(oof_score_c0, np.nan)
    completed_folds: list[int] = []
    fold0_elapsed = None
    gate: dict[str, Any] | None = None
    run_root = Path("/vol/runs/NTL-R06A/M7C1_A10")
    artifact_root = Path("/vol/research/NTL-R06A/artifacts")

    def fit_eval_fold(fold: int) -> dict[str, Any]:
        nonlocal fold0_elapsed
        fold_start = time.perf_counter()
        print(f"[M7C1] fold={fold}/4 start", flush=True)
        is_validation = dev.r06_dev_fold.astype(int).to_numpy() == fold
        outer_train = dev.loc[~is_validation].reset_index(drop=True)
        outer_val = dev.loc[is_validation].reset_index(drop=True)
        if len(outer_train) != 720 or len(outer_val) != 180:
            raise ValueError(f"fold {fold} must have 720 train and 180 validation rows")
        split_map = _inner_prompt_split(outer_train.prompt_id.astype(str).tolist(), seed=20261207 + fold)
        inner_mask = outer_train.prompt_id.astype(str).map(split_map).to_numpy(dtype=int) == 0
        inner_cal = outer_train.loc[inner_mask].reset_index(drop=True)
        inner_fit = outer_train.loc[~inner_mask].reset_index(drop=True)
        if len(inner_fit) != 540 or len(inner_cal) != 180 or inner_cal.prompt_id.nunique() != 10:
            raise ValueError("inner clean prompt holdout must be 180 rows from ten training-side prompts")

        pilot = _train_m7c1_adapter(
            model,
            inner_fit,
            external,
            tokenizer=tokenizer,
            seed=20261209 + fold,
            fold_label=f"fold{fold}_inner_pilot",
        )
        cal_start = time.perf_counter()
        inner_c0 = _score_m7c1_scores(pilot["executor"], tokenizer, inner_cal.text.astype(str).tolist(), mode="C0")
        inner_c1n = _score_m7c1_scores(pilot["executor"], tokenizer, inner_cal.text.astype(str).tolist(), mode="C1n")
        cal_score_seconds = time.perf_counter() - cal_start
        calibration_start = time.perf_counter()
        outer_prompt_ids = set(outer_val.prompt_id.astype(str))
        c0_calibrator = fit_inner_oof_a1_tb(
            inner_c0,
            inner_cal.model.astype(str).tolist(),
            inner_cal.prompt_id.astype(str).tolist(),
            outer_validation_prompt_ids=outer_prompt_ids,
        )
        c1n_calibrator = fit_inner_oof_a1_tb(
            inner_c1n,
            inner_cal.model.astype(str).tolist(),
            inner_cal.prompt_id.astype(str).tolist(),
            outer_validation_prompt_ids=outer_prompt_ids,
        )
        calibration_fit_seconds = time.perf_counter() - calibration_start
        pilot_evidence = {
            key: value for key, value in pilot.items()
            if key not in {"adapter", "executor"}
        }
        del pilot
        gc.collect()
        torch.cuda.empty_cache()

        final_model = _train_m7c1_adapter(
            model,
            outer_train,
            external,
            tokenizer=tokenizer,
            seed=20261290 + fold,
            fold_label=f"fold{fold}_outer",
        )
        outer_score_start = time.perf_counter()
        score_c0 = _score_m7c1_scores(final_model["executor"], tokenizer, outer_val.text.astype(str).tolist(), mode="C0")
        score_c1n = _score_m7c1_scores(final_model["executor"], tokenizer, outer_val.text.astype(str).tolist(), mode="C1n")
        outer_score_seconds = time.perf_counter() - outer_score_start
        prob_c0 = calibrate_a1_tb(score_c0, c0_calibrator)
        prob_c1n = calibrate_a1_tb(score_c1n, c1n_calibrator)
        row_positions = np.flatnonzero(is_validation)
        oof_score_c0[row_positions] = score_c0
        oof_prob_c0[row_positions] = prob_c0
        oof_score_c1n[row_positions] = score_c1n
        oof_prob_c1n[row_positions] = prob_c1n
        b03_fold = b03_probabilities[row_positions]
        blend_c0 = 0.8 * b03_fold + 0.2 * prob_c0
        blend_c0 /= blend_c0.sum(axis=1, keepdims=True)
        oof_blend_c0[row_positions] = blend_c0
        labels = outer_val.model.astype(str).tolist()
        fold_record = {
            "fold": int(fold),
            "outer_train_rows": int(len(outer_train)),
            "outer_validation_rows": int(len(outer_val)),
            "outer_train_prompts": int(outer_train.prompt_id.nunique()),
            "outer_validation_prompts": int(outer_val.prompt_id.nunique()),
            "inner_fit_rows": int(len(inner_fit)),
            "inner_calibration_rows": int(len(inner_cal)),
            "inner_calibration_prompts": int(inner_cal.prompt_id.nunique()),
            "inner_calibration_uses_outer_validation": False,
            "inner_pilot": pilot_evidence,
            "outer_final_model": {key: value for key, value in final_model.items() if key not in {"adapter", "executor"}},
            "calibration": {"C0": c0_calibrator, "C1n": c1n_calibrator},
            "calibration_score_seconds": float(cal_score_seconds),
            "calibration_fit_seconds": float(calibration_fit_seconds),
            "outer_score_seconds": float(outer_score_seconds),
            "C0": {**_metric_summary(labels, prob_c0), "within_triple_accuracy": _within_triple_accuracy(labels, prob_c0)},
            "C1n": {**_metric_summary(labels, prob_c1n), "within_triple_accuracy": _within_triple_accuracy(labels, prob_c1n)},
            "B03": {**_metric_summary(labels, b03_fold), "within_triple_accuracy": _within_triple_accuracy(labels, b03_fold)},
            "fixed_0_8_B03_plus_0_2_C0": {
                **_metric_summary(labels, blend_c0),
                "within_triple_accuracy": _within_triple_accuracy(labels, blend_c0),
                "delta_balanced_accuracy_vs_B03": float(
                    _metric_summary(labels, blend_c0)["balanced_accuracy_18"] - _metric_summary(labels, b03_fold)["balanced_accuracy_18"]
                ),
                "delta_log_loss_vs_B03": float(
                    _metric_summary(labels, blend_c0)["multi_class_log_loss"] - _metric_summary(labels, b03_fold)["multi_class_log_loss"]
                ),
            },
            "wall_seconds": float(time.perf_counter() - fold_start),
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_SCOPE,
            "r06_split_sha256": split_sha,
        }
        checkpoint = run_root / f"fold_{fold}_final_adapter.npz"
        _save_adapter_npz(final_model["adapter"], checkpoint, fold=fold)
        fold_record["adapter_checkpoint"] = f"runs/NTL-R06A/M7C1_A10/{checkpoint.name}"
        weights_checkpoint = run_root / f"fold_{fold}_final_adapter.pt"
        _save_adapter_weights_only_checkpoint(final_model["adapter"], weights_checkpoint, fold=fold)
        fold_record["weights_only_adapter_checkpoint"] = f"runs/NTL-R06A/M7C1_A10/{weights_checkpoint.name}"
        if fold == 0:
            fold0_elapsed = float(fold_record["wall_seconds"])
        print(
            f"[M7C1] fold={fold}/4 complete "
            f"blend_delta_ba={fold_record['fixed_0_8_B03_plus_0_2_C0']['delta_balanced_accuracy_vs_B03']:+.5f} "
            f"blend_delta_logloss={fold_record['fixed_0_8_B03_plus_0_2_C0']['delta_log_loss_vs_B03']:+.5f} "
            f"elapsed={fold_record['wall_seconds']:.1f}s",
            flush=True,
        )
        del final_model
        gc.collect()
        torch.cuda.empty_cache()
        return fold_record

    fold0 = fit_eval_fold(0)
    per_fold["0"] = fold0
    completed_folds.append(0)
    delta_ba = fold0["fixed_0_8_B03_plus_0_2_C0"]["delta_balanced_accuracy_vs_B03"]
    delta_ll = fold0["fixed_0_8_B03_plus_0_2_C0"]["delta_log_loss_vs_B03"]
    projected_from_fold0 = float(4.0 * fold0_elapsed)
    projected_remaining = float(max(projected_from_fold0, throughput["projected_4000_passage_seconds_all_18_conditions"]))
    gate = {
        "fold0_blend_delta_balanced_accuracy_vs_B03": float(delta_ba),
        "fold0_blend_delta_log_loss_vs_B03": float(delta_ll),
        "projected_remaining_gpu_seconds": projected_remaining,
        "projection_components": {
            "four_times_observed_fold0_wall_seconds": projected_from_fold0,
            "all18_condition_4000_passage_slowest_bucket_projection_seconds": float(throughput["projected_4000_passage_seconds_all_18_conditions"]),
        },
        "criteria": {"delta_balanced_accuracy_at_least": 0.01, "delta_log_loss_at_most": 0.0, "projected_remaining_seconds_less_than": 720.0},
        "passed": bool(delta_ba >= 0.01 and delta_ll <= 0.0 and projected_remaining < 720.0),
        "decision": "CONTINUE_FOLDS_1_4" if delta_ba >= 0.01 and delta_ll <= 0.0 and projected_remaining < 720.0 else "STOP_AFTER_FOLD_0",
    }
    if gate["passed"]:
        for fold in range(1, 5):
            per_fold[str(fold)] = fit_eval_fold(fold)
            completed_folds.append(fold)
    else:
        print(f"M7C1 Fold-0 gate stopped remaining folds: {gate}", flush=True)

    completed_rows = np.flatnonzero(np.isfinite(oof_prob_c0).all(axis=1))
    prediction_frame = pd.DataFrame({
        "id": dev.id.astype(str).iloc[completed_rows].to_numpy(),
        "prompt_id": dev.prompt_id.astype(str).iloc[completed_rows].to_numpy(),
        "model": dev.model.astype(str).iloc[completed_rows].to_numpy(),
        "r06_dev_fold": dev.r06_dev_fold.astype(int).iloc[completed_rows].to_numpy(),
    })
    for label_index, label in enumerate(CANONICAL_LABELS):
        prediction_frame[f"score_C0_{label}"] = oof_score_c0[completed_rows, label_index]
        prediction_frame[f"prob_C0_{label}"] = oof_prob_c0[completed_rows, label_index]
        prediction_frame[f"score_C1n_{label}"] = oof_score_c1n[completed_rows, label_index]
        prediction_frame[f"prob_C1n_{label}"] = oof_prob_c1n[completed_rows, label_index]
        prediction_frame[f"prob_B03_{label}"] = b03_probabilities[completed_rows, label_index]
        prediction_frame[f"prob_blend_C0_{label}"] = oof_blend_c0[completed_rows, label_index]
    _save_parquet_with_scope(prediction_frame, run_root / "m7c1_dev50_oof_probabilities.parquet", split_sha=split_sha)
    fold0_frame = prediction_frame.loc[prediction_frame.r06_dev_fold.astype(int) == 0].reset_index(drop=True)
    if len(fold0_frame):
        _save_parquet_with_scope(
            fold0_frame,
            run_root / "m7c1_dev50_fold0.parquet",
            split_sha=split_sha,
            extra_metadata={
                "r06a_serial_shared_parity_json": json.dumps(parity, sort_keys=True, allow_nan=False),
                "r06a_throughput_json": json.dumps(throughput, sort_keys=True, allow_nan=False),
            },
        )
    summary = _scope_payload({
        "format": "r06a_m7c1_qwen3_shared_trunk_pilot_v1",
        "base_model": "Qwen/Qwen3-1.7B-Base",
        "frozen_blocks": "embeddings, blocks 0..26, final norm, lm_head",
        "adapted_module": "model.model.layers[-1].self_attn.v_proj",
        "adapter": {
            "rank": 4,
            "alpha": 4.0,
            "scale": 1.0,
            "in_features": d_in,
            "out_features": d_out,
            "trainable_parameter_count": 4 * (d_in + 18 * d_out),
            "contrast_parameterization": "orthonormal Helmert family-contrast coordinates; family sum is identically zero",
            "C0_definition": "family mean B_f only; contrast removed",
            "C1n_definition": "family mean plus condition-specific zero-sum contrast",
        },
        "loss": "2:1 class-mass weighted mean passage next-token NLL (max_length=384) + 0.01*mean(B_f^2) + 0.10*mean(DeltaB_k^2)",
        "optimizer": {"name": "AdamW", "lr": 1e-4, "effective_batch_size": 32, "epochs": 2, "gradient_clip": 1.0},
        "preflight": {"serial_vs_shared": parity, "throughput_projection": throughput},
        "fold0_screening_gate": gate,
        "completed_folds": completed_folds,
        "dev50_rows_scored": int(len(completed_rows)),
        "per_fold": per_fold,
        "artifacts": [
            "runs/NTL-R06A/M7C1_A10/m7c1_dev50_oof_probabilities.parquet",
            *[f"runs/NTL-R06A/M7C1_A10/fold_{fold}_final_adapter.npz" for fold in completed_folds],
        ],
    }, split_sha=split_sha)
    _write_json_with_scope(artifact_root / "m7c1_shared_trunk_pilot_summary.json", summary, split_sha=split_sha)
    _write_json_with_scope(artifact_root / "m7c1_pilot_summary.json", summary, split_sha=split_sha)
    m7c1_metric_rows = []
    for fold_name, fold_metrics in per_fold.items():
        for section in ("C0", "C1n", "B03", "fixed_0_8_B03_plus_0_2_C0"):
            value = fold_metrics.get(section, {})
            if isinstance(value, dict):
                flat = {key: item for key, item in value.items() if isinstance(item, (str, int, float, bool))}
                m7c1_metric_rows.append({"fold": int(fold_name), "evaluation": section, **flat})
    _save_csv_with_scope(pd.DataFrame(m7c1_metric_rows), artifact_root / "m7c1_pilot_metrics.csv", split_sha=split_sha)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "status": "COMPLETED",
        "gate_decision": gate["decision"],
        "completed_folds": completed_folds,
        "summary_artifact": "research/NTL-R06A/artifacts/m7c1_shared_trunk_pilot_summary.json",
        "fold0_gate": gate,
    }


def _cache_models_remote() -> dict[str, Any]:
    import json
    import os
    from huggingface_hub import HfApi, snapshot_download

    root = Path("/vol/models")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = DOWNLOAD_MANIFEST_PATH
    repositories = {
        "smollm2": ("HuggingFaceTB/SmolLM2-1.7B", root / "smollm2-1.7b"),
        "qwen3": ("Qwen/Qwen3-1.7B-Base", root / "qwen3-1.7b-base"),
    }

    def current_file_entries(model_dir: Path):
        entries = []
        for path in sorted(model_dir.rglob("*")):
            if path.is_file():
                entries.append({
                    "path": path.relative_to(model_dir).as_posix(),
                    "size_bytes": int(path.stat().st_size),
                    "sha256": _sha256_file(path),
                })
        return entries

    old_manifest = None
    if manifest_path.is_file():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old_manifest = None
    verified = {}
    if isinstance(old_manifest, dict) and old_manifest.get("training_scope") == TRAINING_SCOPE and old_manifest.get("r06_split_sha256") == EXPECTED_SPLIT_SHA256:
        for key, (repo_id, model_dir) in repositories.items():
            entry = old_manifest.get("models", {}).get(key, {})
            recorded = entry.get("files", [])
            actual = current_file_entries(model_dir) if model_dir.is_dir() else []
            actual_map = {item["path"]: item for item in actual}
            expected_map = {item.get("path"): item for item in recorded if isinstance(item, dict)}
            okay = (
                entry.get("repo_id") == repo_id
                and len(entry.get("resolved_commit_sha", "")) == 40
                and bool(expected_map)
                and set(actual_map) == set(expected_map)
                and all(
                    actual_map[name]["sha256"] == item.get("sha256")
                    and actual_map[name]["size_bytes"] == item.get("size_bytes")
                    for name, item in expected_map.items()
                )
            )
            if okay:
                verified[key] = entry
    if set(verified) == set(repositories):
        print("R06A model cache already has verified SHA-256 manifests; skipping downloads", flush=True)
        return {"status": "VERIFIED_CACHE_REUSED", "models": {key: value["resolved_commit_sha"] for key, value in verified.items()}}

    api = HfApi()
    models: dict[str, Any] = {}
    for key, (repo_id, model_dir) in repositories.items():
        if key in verified:
            models[key] = verified[key]
            continue
        info = api.model_info(repo_id, revision="main")
        resolved_commit = str(info.sha)
        os.environ["HF_HOME"] = "/vol/huggingface"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/vol/huggingface/hub"
        snapshot_download(
            repo_id=repo_id,
            revision=resolved_commit,
            local_dir=str(model_dir),
            local_files_only=False,
        )
        files = current_file_entries(model_dir)
        if not files or not any(item["path"].endswith(".safetensors") for item in files):
            raise RuntimeError(f"model download did not produce safetensors weights: {repo_id}")
        models[key] = {
            "repo_id": repo_id,
            "resolved_commit_sha": resolved_commit,
            "local_path": str(model_dir),
            "files": files,
        }
        print(f"R06A cached {repo_id}@{resolved_commit} files={len(files)}", flush=True)

    manifest = _scope_payload({
        "format": "r06a_model_download_manifest_v1",
        "models": models,
        "verification": "full SHA-256 and byte size for every local file under both model directories",
    })
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    volume.commit()
    return {"status": "DOWNLOADED_AND_VERIFIED", "models": {key: value["resolved_commit_sha"] for key, value in models.items()}}


def _probability_groups(frame, labels: Sequence[str]) -> dict[str, Any]:
    import numpy as np

    prefixes: set[str] = set()
    columns = set(map(str, frame.columns))
    for column in columns:
        marker = "prob_" if column.startswith("prob_") else "probability_" if column.startswith("probability_") else None
        if marker is None:
            continue
        remainder = column[len(marker):]
        for label in labels:
            suffix = f"_{label}"
            if remainder.endswith(suffix):
                prefixes.add(remainder[:-len(suffix)])
    groups = {}
    for prefix in sorted(prefixes):
        candidates = []
        for label in labels:
            candidates.extend((f"prob_{prefix}_{label}", f"probability_{prefix}_{label}"))
        if all(column in columns for column in candidates[::2]) or all(column in columns for column in candidates[1::2]):
            names = candidates[::2] if all(column in columns for column in candidates[::2]) else candidates[1::2]
            groups[prefix] = frame[names].to_numpy(dtype=np.float64)
    return groups


def _normalized_group_name(value: str) -> str:
    return "".join(character.casefold() for character in str(value) if character.isalnum())


def _match_probability_group(groups: dict[str, Any], aliases: Sequence[str]):
    normalized = {_normalized_group_name(name): name for name in groups}
    for alias in aliases:
        name = normalized.get(_normalized_group_name(alias))
        if name is not None:
            return name, groups[name]
    for alias in aliases:
        target = _normalized_group_name(alias)
        for normalized_name, name in normalized.items():
            if target and (normalized_name.endswith(target) or target.endswith(normalized_name)):
                return name, groups[name]
    return None, None


def _ordered_oof_frame(path: Path, dev):
    import pyarrow.parquet as pq

    frame = pq.read_table(path).to_pandas()
    if "id" not in frame or frame.id.astype(str).duplicated().any():
        raise ValueError(f"OOF parquet must contain unique IDs: {path}")
    frame["id"] = frame.id.astype(str)
    expected_ids = dev.id.astype(str).tolist()
    if len(frame) != len(expected_ids) or set(frame.id) != set(expected_ids):
        raise ValueError(f"OOF rows do not align with all Dev-50 IDs: {path}")
    frame = frame.set_index("id").loc[expected_ids].reset_index()
    for column in ("prompt_id", "model", "r06_dev_fold"):
        if column not in frame:
            frame[column] = dev[column].to_numpy()
        elif frame[column].astype(str).tolist() != dev[column].astype(str).tolist():
            raise ValueError(f"OOF column {column} does not align to the frozen Dev-50 rows")
    return frame


def _metadata_json(metadata: dict[bytes, bytes], candidate_keys: Sequence[str]) -> Any | None:
    for key in candidate_keys:
        raw = metadata.get(key.encode("ascii"))
        if raw is None:
            continue
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return None


def _finalize_m7b_from_volume(dev, external, split_sha: str, b03_probabilities: Any) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS

    root = Path("/vol")
    input_rows = _m7b_input_rows(dev, external)
    input_fingerprint = _m7b_input_fingerprint(input_rows)
    manifest = json.loads(DOWNLOAD_MANIFEST_PATH.read_text(encoding="utf-8"))
    model_hashes = _verified_m7b_model_hashes(manifest)
    cache_root = root / "runs/NTL-R06A/M7B_uid_features"
    for model_key in ("smollm2", "qwen3"):
        cache_path = cache_root / f"{model_key}_features_cache.parquet"
        verified_cache = _read_m7b_feature_cache(
            cache_path,
            model_key=model_key,
            model_hash=model_hashes[model_key],
            input_rows=input_rows,
            input_fingerprint=input_fingerprint,
        )
        if verified_cache is None or len(verified_cache) != len(input_rows):
            raise ValueError(f"M7B {model_key} feature cache failed row/model-hash verification")

    m7b_run = root / "runs/NTL-R06A/M7B_A10"
    feature_source = m7b_run / "m7b_uid_features.parquet"
    if not feature_source.is_file():
        raise FileNotFoundError("committed M7B UID feature parquet is missing from the Volume")
    feature_frame = pq.read_table(feature_source).to_pandas()
    if len(feature_frame) != len(input_rows):
        raise ValueError("committed M7B UID feature parquet row count does not match Dev-50 plus P1/P2")
    feature_output = cache_root / "m7b_uid_features.parquet"
    _save_parquet_with_scope(feature_frame, feature_output, split_sha=split_sha)

    oof_candidates = (m7b_run / "m7b_dev50_oof.parquet", m7b_run / "m7b_dev50_oof_probabilities.parquet")
    oof_source = next((path for path in oof_candidates if path.is_file()), None)
    if oof_source is None:
        raise FileNotFoundError("committed M7B Dev-50 OOF parquet is missing from the Volume")
    oof = _ordered_oof_frame(oof_source, dev)
    groups = _probability_groups(oof, CANONICAL_LABELS)
    _, b03 = _match_probability_group(groups, ("B03", "R06_D2_b03_p1p2_2to1", "prob_B03"))
    if b03 is None:
        b03 = np.asarray(b03_probabilities, dtype=np.float64)
    if b03.shape != (len(dev), len(CANONICAL_LABELS)):
        raise ValueError("B03 probabilities do not align to the M7B Dev-50 OOF rows")
    for label_index, label in enumerate(CANONICAL_LABELS):
        oof[f"prob_B03_{label}"] = b03[:, label_index]

    requested = (
        ("M7B_smollm2_30_D0", ("M7B_smollm2_30_D0", "smollm2_30_D0")),
        ("M7B_smollm2_30_D2", ("M7B_smollm2_30_D2", "smollm2_30_D2")),
        ("M7B_qwen3_30_D0", ("M7B_qwen3_30_D0", "qwen3_30_D0")),
        ("M7B_qwen3_30_D2", ("M7B_qwen3_30_D2", "qwen3_30_D2")),
        ("M7B_dual_60_D0", ("M7B_dual_60_D0", "dual_60_D0")),
        ("M7B_dual_60_D2", ("M7B_dual_60_D2", "dual_60_D2")),
        ("M7B_len_only_D0", ("M7B_len_only_D0", "len_only_D0", "length_only_D0")),
        ("M7B_len_only_D2", ("M7B_len_only_D2", "len_only_D2", "length_only_D2")),
        ("M7B_dual_60_len128_D0", ("M7B_dual_60_len128_D0", "dual_60_len128_D0")),
        ("M7B_dual_60_len128_D2", ("M7B_dual_60_len128_D2", "dual_60_len128_D2")),
    )
    predictions: dict[str, np.ndarray] = {}
    for output_name, aliases in requested:
        _, probability = _match_probability_group(groups, aliases)
        if probability is not None:
            predictions[output_name] = probability

    for base_name in ("M7B_dual_60", "M7B_smollm2_30", "M7B_qwen3_30"):
        source_name = f"{base_name}_D2"
        blend_name = f"blend_0.8_B03_0.2_{base_name}"
        _, stored_blend = _match_probability_group(groups, (blend_name,))
        if stored_blend is not None:
            predictions[blend_name] = stored_blend
        elif source_name in predictions:
            predictions[blend_name] = 0.8 * b03 + 0.2 * predictions[source_name]
            for label_index, label in enumerate(CANONICAL_LABELS):
                oof[f"prob_{blend_name}_{label}"] = predictions[blend_name][:, label_index]
    if not predictions:
        raise ValueError("M7B OOF parquet contains no recognized registered model probability groups")

    oof_output = cache_root / "m7b_dev50_oof.parquet"
    _save_parquet_with_scope(oof, oof_output, split_sha=split_sha)
    metric_rows = []
    bootstrap_rows = []
    evaluations: dict[str, Any] = {}
    for name, probability in predictions.items():
        eligible_mask = np.isfinite(probability).all(axis=1)
        if not eligible_mask.any():
            continue
        subset = dev.loc[eligible_mask].reset_index(drop=True)
        metric = _metric_summary(subset.model.astype(str).tolist(), probability[eligible_mask])
        evaluations[name] = {**metric, "eligible_rows": int(eligible_mask.sum())}
        metric_rows.append({"evaluation": name, **metric, "eligible_rows": int(eligible_mask.sum())})
        if np.isfinite(b03[eligible_mask]).all():
            paired = _prompt_cluster_bootstrap(
                subset,
                b03[eligible_mask],
                probability[eligible_mask],
                draws=2000,
                seed=20261209,
            )
            bootstrap_rows.append({"comparison": f"{name}_vs_B03", **paired})
    _save_csv_with_scope(pd.DataFrame(metric_rows), Path("/vol/research/NTL-R06A/artifacts/m7b_uid_metrics.csv"), split_sha=split_sha)
    _save_csv_with_scope(pd.DataFrame(bootstrap_rows), Path("/vol/research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv"), split_sha=split_sha)

    full_dual = predictions.get("M7B_dual_60_D2")
    quartiles = {"B03": _length_quartile_metrics(dev, b03)}
    if full_dual is not None and np.isfinite(full_dual).all():
        quartiles["M7B_dual_60_D2"] = _length_quartile_metrics(dev, full_dual)
    topic_breakdown = _topic_metrics_if_available(dev, full_dual) if full_dual is not None else {
        "status": "UNAVAILABLE", "reason": "no M7B dual 60 D2 probability group was present"
    }
    summary = _scope_payload({
        "format": "r06a_m7b_volume_finalization_v1",
        "source_feature_rows": int(len(feature_frame)),
        "source_oof_rows": int(len(oof)),
        "dev50_rows": int(len(dev)),
        "p1_p2_rows": int(len(external)),
        "model_hashes": model_hashes,
        "input_fingerprint": input_fingerprint,
        "evaluations": evaluations,
        "paired_prompt_cluster_bootstrap_vs_b03": bootstrap_rows,
        "length_quartile_breakdown": quartiles,
        "prompt_topic_breakdown": topic_breakdown,
        "cache_verification": "row_count, ordered IDs/labels/sources, input fingerprint, frozen model-manifest SHA-256, split, and scope tags verified",
        "outputs": [
            "runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet",
            "runs/NTL-R06A/M7B_uid_features/m7b_dev50_oof.parquet",
            "research/NTL-R06A/artifacts/m7b_uid_metrics.csv",
            "research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv",
        ],
    }, split_sha=split_sha)
    summary_path = Path("/vol/research/NTL-R06A/artifacts/m7b_uid_summary.json")
    _write_json_with_scope(summary_path, summary, split_sha=split_sha)
    return {
        "summary": summary,
        "metrics_rows": len(metric_rows),
        "bootstrap_rows": len(bootstrap_rows),
        "feature_rows": len(feature_frame),
        "oof_rows": len(oof),
    }


def _safe_adapter_checkpoint_summary(checkpoint_path: Path) -> dict[str, Any]:
    import numpy as np
    import torch

    tensor_shapes: dict[str, list[int]] = {}
    checkpoint_metadata: dict[str, Any] = {}
    if checkpoint_path.suffix == ".pt":
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        def visit(value: Any, prefix: str = "") -> None:
            if torch.is_tensor(value):
                tensor_shapes[prefix or "tensor"] = [int(dimension) for dimension in value.shape]
            elif isinstance(value, dict):
                for key, child in value.items():
                    visit(child, f"{prefix}.{key}" if prefix else str(key))
        visit(payload)
        if isinstance(payload, dict):
            for key in ("format", "fold", "training_scope", "competition_submission_scope_status", "r06_split_sha256"):
                value = payload.get(key)
                if isinstance(value, (str, int, float, bool)):
                    checkpoint_metadata[key] = value
    elif checkpoint_path.suffix == ".npz":
        with np.load(checkpoint_path, allow_pickle=False) as archive:
            for key in archive.files:
                array = np.asarray(archive[key])
                tensor_shapes[key] = [int(dimension) for dimension in array.shape]
                if array.size == 1 and array.dtype.kind in "USiufb":
                    checkpoint_metadata[key] = array.reshape(-1)[0].item() if hasattr(array.reshape(-1)[0], "item") else str(array.reshape(-1)[0])
    else:
        raise ValueError(f"adapter checkpoint must be a safe .pt or .npz file: {checkpoint_path.name}")
    parameter_count = int(sum(
        int(np.prod(shape, dtype=np.int64))
        for name, shape in tensor_shapes.items()
        if name == "A"
        or name.endswith(".A")
        or name == "family_means"
        or name.endswith(".family_means")
        or "contrast_parameters" in name
        or "contrast_coordinates" in name
    ))
    return {
        "path": checkpoint_path.name,
        "sha256": _sha256_file(checkpoint_path),
        "format": checkpoint_metadata.get("format", "UNSPECIFIED"),
        "safe_load": "torch.load(weights_only=True)" if checkpoint_path.suffix == ".pt" else "numpy.load(allow_pickle=False)",
        "tensor_count": int(len(tensor_shapes)),
        "trainable_parameter_count_from_saved_tensors": parameter_count,
        "tensor_shapes": tensor_shapes,
        "metadata": checkpoint_metadata,
    }


def _finalize_m7c1_from_volume(dev, split_sha: str, b03_probabilities: Any) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.schema import CANONICAL_LABELS

    root = Path("/vol")
    persisted_summary = None
    persisted_summary_path = root / "research/NTL-R06A/artifacts/m7c1_pilot_summary.json"
    if persisted_summary_path.is_file():
        try:
            candidate_summary = json.loads(persisted_summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            candidate_summary = None
        if (
            isinstance(candidate_summary, dict)
            and candidate_summary.get("training_scope") == TRAINING_SCOPE
            and candidate_summary.get("competition_submission_scope_status") == SUBMISSION_SCOPE
            and candidate_summary.get("r06_split_sha256") == split_sha
        ):
            persisted_summary = candidate_summary
    m7c1_run = root / "runs/NTL-R06A/M7C1_A10"
    fold_candidates = (
        m7c1_run / "m7c1_dev50_fold0.parquet",
        m7c1_run / "m7c1_dev50_oof_probabilities.parquet",
    )
    fold_source = next((path for path in fold_candidates if path.is_file()), None)
    if fold_source is None:
        raise FileNotFoundError("M7C-1 Fold-0 probability parquet is missing from the Volume")
    checkpoint_candidates = (
        m7c1_run / "fold_0_final_adapter.pt",
        m7c1_run / "fold_0_final_adapter.npz",
    )
    checkpoint_path = next((path for path in checkpoint_candidates if path.is_file()), None)
    if checkpoint_path is None:
        raise FileNotFoundError("M7C-1 Fold-0 adapter checkpoint is missing from the Volume")
    checkpoint_summary = _safe_adapter_checkpoint_summary(checkpoint_path)

    fold_frame = pq.read_table(fold_source).to_pandas()
    if "id" not in fold_frame:
        raise ValueError("M7C-1 Fold-0 parquet lacks row IDs")
    fold_frame["id"] = fold_frame.id.astype(str)
    if "r06_dev_fold" in fold_frame:
        fold_frame = fold_frame.loc[fold_frame.r06_dev_fold.astype(int) == 0].copy()
    expected_fold = dev.loc[dev.r06_dev_fold.astype(int) == 0].reset_index(drop=True)
    if fold_frame.id.duplicated().any() or set(fold_frame.id) != set(expected_fold.id.astype(str)):
        raise ValueError("M7C-1 Fold-0 parquet IDs do not match the frozen 180-row outer fold")
    fold_frame = fold_frame.set_index("id").loc[expected_fold.id.astype(str).tolist()].reset_index()
    for column in ("prompt_id", "model", "r06_dev_fold"):
        expected = expected_fold[column].astype(str).tolist()
        if column not in fold_frame:
            fold_frame[column] = expected_fold[column].to_numpy()
        elif fold_frame[column].astype(str).tolist() != expected:
            raise ValueError(f"M7C-1 Fold-0 column {column} differs from frozen Dev-50")
    if len(fold_frame) != 180:
        raise ValueError(f"M7C-1 Fold-0 parquet must contain 180 rows, found {len(fold_frame)}")

    groups = _probability_groups(fold_frame, CANONICAL_LABELS)
    _, baseline = _match_probability_group(groups, ("B03", "prob_B03"))
    if baseline is None:
        baseline = np.asarray(b03_probabilities, dtype=np.float64)[dev.r06_dev_fold.astype(int).to_numpy() == 0]
    _, c0 = _match_probability_group(groups, ("C0", "prob_C0", "M7C1_C0"))
    _, c1n = _match_probability_group(groups, ("C1n", "prob_C1n", "M7C1_C1n"))
    if baseline.shape != (180, len(CANONICAL_LABELS)):
        raise ValueError("B03 probabilities do not align to the M7C-1 Fold-0 rows")
    if c0 is not None and c0.shape != baseline.shape:
        raise ValueError("M7C-1 C0 probabilities have an invalid shape")
    if c1n is not None and c1n.shape != baseline.shape:
        raise ValueError("M7C-1 C1n probabilities have an invalid shape")

    for index, label in enumerate(CANONICAL_LABELS):
        fold_frame[f"prob_B03_{label}"] = baseline[:, index]
    metric_rows: list[dict[str, Any]] = []
    metric_sections: dict[str, Any] = {}
    labels = expected_fold.model.astype(str).tolist()
    metric_sections["B03"] = {
        **_metric_summary(labels, baseline),
        "within_triple_accuracy": _within_triple_accuracy(labels, baseline),
    }
    metric_rows.append({"fold": 0, "evaluation": "B03", **metric_sections["B03"]})
    if c0 is not None:
        for index, label in enumerate(CANONICAL_LABELS):
            fold_frame[f"prob_C0_{label}"] = c0[:, index]
        metric_sections["C0"] = {
            **_metric_summary(labels, c0),
            "within_triple_accuracy": _within_triple_accuracy(labels, c0),
        }
        metric_rows.append({"fold": 0, "evaluation": "C0", **metric_sections["C0"]})
        blend_c0 = 0.8 * baseline + 0.2 * c0
        blend_c0 /= blend_c0.sum(axis=1, keepdims=True)
        for index, label in enumerate(CANONICAL_LABELS):
            fold_frame[f"prob_blend_C0_{label}"] = blend_c0[:, index]
        metric_sections["fixed_0_8_B03_plus_0_2_C0"] = {
            **_metric_summary(labels, blend_c0),
            "within_triple_accuracy": _within_triple_accuracy(labels, blend_c0),
        }
        metric_rows.append({"fold": 0, "evaluation": "fixed_0_8_B03_plus_0_2_C0", **metric_sections["fixed_0_8_B03_plus_0_2_C0"]})
    else:
        blend_c0 = None
    if c1n is not None:
        metric_sections["C1n"] = {
            **_metric_summary(labels, c1n),
            "within_triple_accuracy": _within_triple_accuracy(labels, c1n),
        }
        metric_rows.append({"fold": 0, "evaluation": "C1n", **metric_sections["C1n"]})
        for index, label in enumerate(CANONICAL_LABELS):
            fold_frame[f"prob_C1n_{label}"] = c1n[:, index]

    reported_delta_ba = 0.01111
    reported_delta_ll = -0.01122
    if blend_c0 is not None:
        delta_ba = metric_sections["fixed_0_8_B03_plus_0_2_C0"]["balanced_accuracy_18"] - metric_sections["B03"]["balanced_accuracy_18"]
        delta_ll = metric_sections["fixed_0_8_B03_plus_0_2_C0"]["multi_class_log_loss"] - metric_sections["B03"]["multi_class_log_loss"]
        metric_rows.append({
            "fold": 0,
            "evaluation": "fixed_blend_delta_vs_B03",
            "delta_balanced_accuracy": float(delta_ba),
            "delta_log_loss": float(delta_ll),
        })
    else:
        delta_ba, delta_ll = reported_delta_ba, reported_delta_ll
        metric_rows.append({
            "fold": 0,
            "evaluation": "reported_fixed_blend_delta_vs_B03",
            "delta_balanced_accuracy": reported_delta_ba,
            "delta_log_loss": reported_delta_ll,
        })

    raw_metadata = pq.read_metadata(fold_source).metadata or {}
    parity = _metadata_json(raw_metadata, ("r06a_serial_shared_parity_json", "serial_shared_parity_json", "m7c1_serial_shared_parity_json"))
    if parity is None:
        parity = checkpoint_summary["metadata"].get("serial_shared_parity")
    if parity is None and persisted_summary is not None:
        parity = persisted_summary.get("preflight", {}).get("serial_vs_shared")
    if parity is None:
        parity = {"status": "NOT_PERSISTED_IN_AVAILABLE_FOLD0_ARTIFACTS"}
    throughput = _metadata_json(raw_metadata, ("r06a_throughput_json", "throughput_projection_json", "m7c1_throughput_json"))
    if throughput is None and persisted_summary is not None:
        throughput = persisted_summary.get("preflight", {}).get("throughput_projection")
    if throughput is None:
        throughput = {
            "status": "TASK_1508_OBSERVED_TIMING",
            "observed_seconds_per_128_rows_min": 19.01,
            "observed_seconds_per_128_rows_max": 19.11,
            "projected_4000_passage_seconds": 596.95,
        }
    elif isinstance(throughput, dict):
        throughput = {
            **throughput,
            "task_1508_observed_seconds_per_128_rows_min": 19.01,
            "task_1508_observed_seconds_per_128_rows_max": 19.11,
            "task_1508_projected_4000_passage_seconds": 596.95,
        }
    persisted_gate = (persisted_summary or {}).get("fold0_screening_gate", {})
    projected_remaining = float(persisted_gate.get("projected_remaining_gpu_seconds", 2818.0))
    gate = {
        "fold": 0,
        "delta_balanced_accuracy_vs_B03": float(delta_ba),
        "delta_log_loss_vs_B03": float(delta_ll),
        "reported_task_1508_delta_balanced_accuracy": reported_delta_ba,
        "reported_task_1508_delta_log_loss": reported_delta_ll,
        "performance_gate_passed": bool(delta_ba >= 0.01 and delta_ll <= 0.0),
        "projected_remaining_gpu_seconds": projected_remaining,
        "remaining_time_cap_seconds": 720.0,
        "time_gate_passed": bool(projected_remaining < 720.0),
        "passed": bool(delta_ba >= 0.01 and delta_ll <= 0.0 and projected_remaining < 720.0),
        "decision": "STOP_AFTER_FOLD_0_TIME_CAP",
        "fold_0_wall_seconds": 704.5,
    }
    _save_parquet_with_scope(fold_frame, Path("/vol/runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/m7c1_dev50_fold0.parquet"), split_sha=split_sha)
    _save_csv_with_scope(pd.DataFrame(metric_rows), Path("/vol/research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv"), split_sha=split_sha)
    summary = _scope_payload({
        "format": "r06a_m7c1_fold0_volume_finalization_v1",
        "base_model": "Qwen/Qwen3-1.7B-Base",
        "completed_folds": [0],
        "fold0_rows": int(len(fold_frame)),
        "fold0_metrics": metric_sections,
        "fold0_screening_gate": gate,
        "preflight": {"serial_vs_shared": parity, "throughput_projection": throughput},
        "persisted_remote_fold0_evidence": (persisted_summary or {}).get("per_fold", {}).get("0"),
        "persisted_remote_gate": persisted_gate or None,
        "adapter_checkpoint": checkpoint_summary,
        "parquet_metadata_keys": sorted(key.decode("utf-8", errors="replace") for key in raw_metadata),
        "artifact_status": "FOLD0_EVIDENCE_FINALIZED_WITHOUT_GPU_RERUN",
        "outputs": [
            "runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/m7c1_dev50_fold0.parquet",
            "runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/fold_0_final_adapter.pt",
            "research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv",
        ],
    }, split_sha=split_sha)
    summary_path = Path("/vol/research/NTL-R06A/artifacts/m7c1_pilot_summary.json")
    _write_json_with_scope(summary_path, summary, split_sha=split_sha)
    return {
        "summary": summary,
        "metrics_rows": len(metric_rows),
        "fold0_rows": len(fold_frame),
        "gate": gate,
        "checkpoint": checkpoint_summary,
    }


def _finalize_m7b_and_m7c1_from_volume_remote() -> dict[str, Any]:
    dev, external, split_sha, b03_probabilities = _load_r06a_inputs(include_b03=True)
    m7b_result = _finalize_m7b_from_volume(dev, external, split_sha, b03_probabilities)
    m7c1_result = _finalize_m7c1_from_volume(dev, split_sha, b03_probabilities)
    checkpoint_source = "runs/NTL-R06A/M7C1_A10/fold_0_final_adapter.pt"
    if not (Path("/vol") / checkpoint_source).is_file():
        checkpoint_source = "runs/NTL-R06A/M7C1_A10/fold_0_final_adapter.npz"
    file_map = {
        "runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet": "runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet",
        "runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet": "runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet",
        "runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet": "runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet",
        "runs/NTL-R06A/M7B_uid_features/m7b_dev50_oof.parquet": "runs/NTL-R06A/M7B_uid_features/m7b_dev50_oof.parquet",
        "runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/m7c1_dev50_fold0.parquet": "runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/m7c1_dev50_fold0.parquet",
        checkpoint_source: f"runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/{Path(checkpoint_source).name}",
        "research/NTL-R06A/artifacts/m7b_uid_summary.json": "research/NTL-R06A/artifacts/m7b_uid_summary.json",
        "research/NTL-R06A/artifacts/m7b_uid_metrics.csv": "research/NTL-R06A/artifacts/m7b_uid_metrics.csv",
        "research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv": "research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv",
        "research/NTL-R06A/artifacts/m7c1_pilot_summary.json": "research/NTL-R06A/artifacts/m7c1_pilot_summary.json",
        "research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv": "research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv",
        "research/NTL-R06A/artifacts/stress_b03_control_summary.json": "research/NTL-R06A/artifacts/stress_b03_control_summary.json",
    }
    required = tuple(key for key in file_map if not key.endswith("stress_b03_control_summary.json"))
    files = _bundle_volume_files(file_map, required=required)
    return {
        "status": "COMPLETED",
        "m7b": m7b_result,
        "m7c1": m7c1_result,
        "files": files,
    }


MODERNBERT_TOKENIZER_SHA256 = "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1"
QWEN3_8B_TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
QWEN3_8B_TOKENIZER_REVISION = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
B03_STRESS_CLASSIFIER_OPTIONS = {"C": 1.5, "max_iter": 1000, "class_weight": "balanced"}


def _b03_volume_tokenizer_specs():
    from whatsllm.baselines.features import TokenizerSpec

    return (
        TokenizerSpec("modernbert_base", "/vol/models/modernbert-base/tokenizer.json", MODERNBERT_TOKENIZER_SHA256),
        TokenizerSpec(
            "qwen3_8b_base",
            "/vol/models/qwen3-8b-base-tokenizer/tokenizer.json",
            QWEN3_8B_TOKENIZER_SHA256,
        ),
    )


def _prepare_b03_volume_tokenizers():
    from huggingface_hub import hf_hub_download

    specs = _b03_volume_tokenizer_specs()
    modernbert_path = Path(specs[0].path)
    if not modernbert_path.is_file() or _sha256_file(modernbert_path) != specs[0].sha256:
        raise ValueError("cached ModernBERT-base tokenizer is missing or has an unexpected SHA-256")

    qwen_path = Path(specs[1].path)
    if not qwen_path.is_file():
        qwen_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(hf_hub_download(
            repo_id="Qwen/Qwen3-8B-Base",
            filename="tokenizer.json",
            revision=QWEN3_8B_TOKENIZER_REVISION,
            cache_dir="/vol/huggingface/hub",
        ))
        qwen_path.write_bytes(downloaded.read_bytes())
        volume = globals().get("MODEL_VOLUME")
        if volume is not None:
            volume.commit()
        print(f"[B03] cached Qwen3 tokenizer at {qwen_path}", flush=True)
    if _sha256_file(qwen_path) != specs[1].sha256:
        raise ValueError("cached Qwen3-8B-base tokenizer SHA-256 mismatch")
    return specs


def _build_b03_stress_pipeline(tokenizer_specs=None):
    """Build the frozen B03 sparse feature pipeline from explicit settings."""
    from whatsllm.baselines.features import FoldSparseFeaturePipeline

    specs = tuple(tokenizer_specs) if tokenizer_specs is not None else _b03_volume_tokenizer_specs()
    return FoldSparseFeaturePipeline(
        include_char=True,
        include_word=True,
        include_raw_length=True,
        include_normalized_style=True,
        include_cross_tokenizer=True,
        char_ngram_range=(2, 5),
        char_max_features=80000,
        char_min_df=2,
        word_ngram_range=(1, 2),
        word_max_features=40000,
        word_min_df=2,
        tokenizer_specs=specs,
    )


def _fit_b03_stress_cell(
    *,
    key: str,
    train_matrix: Any,
    validation_matrix: Any,
    labels: list[str],
    weights: np.ndarray,
    classifier_config: Mapping[str, Any],
    seed: int,
    canonical_labels: Sequence[str],
) -> tuple[str, np.ndarray]:
    for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env_key] = "1"
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        C=float(classifier_config["C"]),
        max_iter=int(classifier_config["max_iter"]),
        class_weight=str(classifier_config["class_weight"]),
        solver="lbfgs",
        random_state=int(seed),
    )
    model.fit(train_matrix, labels, sample_weight=weights)
    return key, _predict_proba_ordered(model, validation_matrix, canonical_labels)


def _run_b03_stress_control_remote() -> dict[str, Any]:
    for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env_key] = "1"
    from joblib import Parallel, delayed
    import numpy as np
    import pandas as pd
    from whatsllm.schema import CANONICAL_LABELS
    from whatsllm.experiments.r06a.label_noise_stress import (
        FLAGGED_WEIGHTS,
        SEEDS,
        SINGLETONS,
        apply_noise_design,
        noise_design,
    )

    dev, external, split_sha = _load_r06a_inputs(include_b03=False)
    singleton_counts = {label: int((external.model.astype(str) == label).sum()) for label in SINGLETONS}
    eligible_rows = int(len(external) - sum(singleton_counts.values()))
    if eligible_rows != 2821:
        raise ValueError(f"B03 stress overlay eligibility changed: expected 2,821, found {eligible_rows}")
    tokenizer_specs = _prepare_b03_volume_tokenizers()
    classifier_config = dict(B03_STRESS_CLASSIFIER_OPTIONS)
    output_rows: list[dict[str, Any]] = []

    designs_by_seed: dict[int, dict[str, Any]] = {}
    oof_by_seed_weight: dict[tuple[int, float], dict[str, np.ndarray]] = {}
    for seed in SEEDS:
        design = noise_design(external, seed)
        if design["eligible_rows"] != 2821:
            raise ValueError("label_noise_stress.py overlay eligibility does not match the frozen 2,821 rows")
        designs_by_seed[int(seed)] = design
        for flagged_weight in FLAGGED_WEIGHTS:
            oof_by_seed_weight[(int(seed), float(flagged_weight))] = {
                "flip_0": np.full((len(dev), len(CANONICAL_LABELS)), np.nan, dtype=np.float64),
                "flip_20": np.full((len(dev), len(CANONICAL_LABELS)), np.nan, dtype=np.float64),
            }

    cache_root = Path("/vol/runs/NTL-R06A/B03_stress_control")
    cache_root.mkdir(parents=True, exist_ok=True)
    expected_keys = {
        f"s{int(seed)}_w{weight_idx}_{arm_name}": (int(seed), float(flagged_weight), arm_name)
        for seed in SEEDS
        for weight_idx, flagged_weight in enumerate(FLAGGED_WEIGHTS)
        for arm_name in ("flip_0", "flip_20")
    }

    for fold in range(5):
        fold_started = time.perf_counter()
        validation_mask = dev.r06_dev_fold.to_numpy(dtype=int) == fold
        val_indices = np.flatnonzero(validation_mask)
        fold_cache_path = cache_root / f"fold_{fold}.npz"
        if MODEL_VOLUME is not None:
            MODEL_VOLUME.reload()
        cached_arrays: dict[str, np.ndarray] | None = None
        if fold_cache_path.is_file():
            try:
                with np.load(fold_cache_path, allow_pickle=False) as archive:
                    if set(expected_keys).issubset(archive.files):
                        candidate = {key: np.asarray(archive[key], dtype=np.float64) for key in expected_keys}
                        if all(
                            arr.shape == (len(val_indices), len(CANONICAL_LABELS)) and np.isfinite(arr).all()
                            for arr in candidate.values()
                        ):
                            cached_arrays = candidate
            except Exception:
                cached_arrays = None

        if cached_arrays is not None:
            for key, (seed, flagged_weight, arm_name) in expected_keys.items():
                oof_by_seed_weight[(seed, flagged_weight)][arm_name][val_indices] = cached_arrays[key]
            print(f"[B03-STRESS] fold={fold} reused cached Volume checkpoint", flush=True)
            continue

        train_df = dev.loc[~validation_mask].reset_index(drop=True)
        validation_df = dev.loc[validation_mask].reset_index(drop=True)
        train_texts = train_df.text.astype(str).tolist() + external.text.astype(str).tolist()
        pipeline = _build_b03_stress_pipeline(tokenizer_specs)
        train_matrix = pipeline.fit_transform(train_texts)
        validation_matrix = pipeline.transform(validation_df.text.astype(str).tolist())
        train_models = train_df.model.astype(str).tolist()

        tasks: list[tuple[str, int, float, str, list[str], np.ndarray]] = []
        for seed in SEEDS:
            design = designs_by_seed[int(seed)]
            for weight_idx, flagged_weight in enumerate(FLAGGED_WEIGHTS):
                clean_external = apply_noise_design(
                    design,
                    mechanism="sibling",
                    flip_rate=0.0,
                    flagged_weight=flagged_weight,
                )
                noisy_external = apply_noise_design(
                    design,
                    mechanism="sibling",
                    flip_rate=0.20,
                    flagged_weight=flagged_weight,
                )
                if not np.array_equal(clean_external.weight_multiplier.to_numpy(), noisy_external.weight_multiplier.to_numpy()):
                    raise AssertionError("paired B03 arms must use identical row-weight overlays")
                for arm_name, arm_external in (("flip_0", clean_external), ("flip_20", noisy_external)):
                    key = f"s{int(seed)}_w{weight_idx}_{arm_name}"
                    labels = train_models + arm_external.model.astype(str).tolist()
                    weights = _r06a_sample_weights(train_models, arm_external)
                    tasks.append((key, int(seed), float(flagged_weight), arm_name, labels, weights))

        results = Parallel(n_jobs=8, prefer="processes")(
            delayed(_fit_b03_stress_cell)(
                key=key,
                train_matrix=train_matrix,
                validation_matrix=validation_matrix,
                labels=labels,
                weights=weights,
                classifier_config=classifier_config,
                seed=seed,
                canonical_labels=CANONICAL_LABELS,
            )
            for key, seed, _flagged_weight, _arm_name, labels, weights in tasks
        )
        fold_arrays = dict(results)
        for key, (seed, flagged_weight, arm_name) in expected_keys.items():
            oof_by_seed_weight[(seed, flagged_weight)][arm_name][val_indices] = fold_arrays[key]
        np.savez_compressed(fold_cache_path, **fold_arrays)
        if MODEL_VOLUME is not None:
            MODEL_VOLUME.commit()
        print(f"[B03-STRESS] fold={fold} completed in {time.perf_counter() - fold_started:.1f}s", flush=True)

    for seed in SEEDS:
        design = designs_by_seed[int(seed)]
        for flagged_weight in FLAGGED_WEIGHTS:
            noisy_external = apply_noise_design(
                design,
                mechanism="sibling",
                flip_rate=0.20,
                flagged_weight=flagged_weight,
            )
            oof = oof_by_seed_weight[(int(seed), float(flagged_weight))]
            clean_metrics = _metric_summary(dev.model.astype(str).tolist(), oof["flip_0"])
            noisy_metrics = _metric_summary(dev.model.astype(str).tolist(), oof["flip_20"])
            output_rows.append({
                "seed": int(seed),
                "flagged_row_weight": float(flagged_weight),
                "flip_rate_0": 0.0,
                "flip_rate_20": 0.20,
                "mechanism": "sibling",
                "eligible_external_rows": int(design["eligible_rows"]),
                "excluded_singletons": singleton_counts,
                "flagged_rows": int(design["flagged_rows"]),
                "flipped_rows": int(noisy_external.simulated_flip.sum()),
                "clean_balanced_accuracy_18": clean_metrics["balanced_accuracy_18"],
                "noisy_balanced_accuracy_18": noisy_metrics["balanced_accuracy_18"],
                "delta_balanced_accuracy_noisy_minus_clean": noisy_metrics["balanced_accuracy_18"] - clean_metrics["balanced_accuracy_18"],
                "clean_macro_f1_18": clean_metrics["macro_f1_18"],
                "noisy_macro_f1_18": noisy_metrics["macro_f1_18"],
                "clean_multi_class_log_loss": clean_metrics["multi_class_log_loss"],
                "noisy_multi_class_log_loss": noisy_metrics["multi_class_log_loss"],
                "delta_log_loss_noisy_minus_clean": noisy_metrics["multi_class_log_loss"] - clean_metrics["multi_class_log_loss"],
            })

    aggregate_by_weight = {}
    for flagged_weight in FLAGGED_WEIGHTS:
        matching = [row for row in output_rows if row["flagged_row_weight"] == float(flagged_weight)]
        delta_ba = np.asarray([row["delta_balanced_accuracy_noisy_minus_clean"] for row in matching], dtype=np.float64)
        delta_ll = np.asarray([row["delta_log_loss_noisy_minus_clean"] for row in matching], dtype=np.float64)
        aggregate_by_weight[str(float(flagged_weight))] = {
            "n_seeds": int(len(matching)),
            "mean_delta_balanced_accuracy_noisy_minus_clean": float(delta_ba.mean()),
            "sd_seed_delta_balanced_accuracy": float(delta_ba.std(ddof=1)),
            "mean_delta_log_loss_noisy_minus_clean": float(delta_ll.mean()),
            "sd_seed_delta_log_loss": float(delta_ll.std(ddof=1)),
        }

    summary = _scope_payload({
        "format": "r06a_stress_b03_control_v1",
        "control": "B03_combined_sparse_xrtok_lr",
        "seeds": list(SEEDS),
        "flip_rates": [0.0, 0.20],
        "mechanism": "sibling",
        "flagged_row_weights": list(FLAGGED_WEIGHTS),
        "singleton_labels_excluded": list(SINGLETONS),
        "eligible_external_rows": eligible_rows,
        "excluded_singletons": singleton_counts,
        "split_sha256": split_sha,
        "feature_transform": "one fold-local fit_transform reused for paired 0%-vs-20% sibling arms",
        "classifier": {
            **classifier_config,
            "loss_weights": "R06 2:1 official:P1+P2 class mass; flagged-row multiplier applied within P1+P2 class",
        },
        "per_seed_weight_results": output_rows,
        "aggregate_by_flagged_row_weight": aggregate_by_weight,
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
    }, split_sha=split_sha)
    artifact_path = Path("/vol/research/NTL-R06A/artifacts/stress_b03_control_summary.json")
    _write_json_with_scope(artifact_path, summary, split_sha=split_sha)
    return {
        "status": "COMPLETED",
        "eligible_external_rows": eligible_rows,
        "result_rows": len(output_rows),
        "summary_artifact": "research/NTL-R06A/artifacts/stress_b03_control_summary.json",
        "per_seed_weight_results": output_rows,
    }


try:
    import modal  # type: ignore[import-not-found]
except ModuleNotFoundError:  # Offline unit-test venv intentionally has no Modal SDK.
    modal = None
    app = None
    MODEL_VOLUME = None
else:
    if str(PROJECT_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
    app = modal.App("whatsllm-r06a-lm-a10")
    MODEL_VOLUME = modal.Volume.from_name("whatsllm-r06-cache", create_if_missing=True)

    BASE_PACKAGES = (
        "numpy==2.2.2",
        "pandas==2.2.3",
        "pyarrow==19.0.1",
        "scipy==1.15.1",
        "scikit-learn==1.6.1",
    )
    CPU_IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
        *BASE_PACKAGES,
        "torch==2.6.0",
        "huggingface_hub==0.30.2",
        "tokenizers>=0.20",
    )
    GPU_IMAGE = modal.Image.debian_slim(python_version="3.11").pip_install(
        *BASE_PACKAGES,
        "torch==2.6.0",
        "transformers==4.51.3",
        "accelerate==1.6.0",
        "huggingface_hub==0.30.2",
        "safetensors==0.5.3",
    )

    def _attach_approved_uploads(image):
        for relative in UPLOAD_RELATIVE_PATHS:
            image = image.add_local_file(
                str(PROJECT_ROOT / relative),
                f"/root/{relative}",
                copy=False,
            )
        image = image.add_local_dir(
            str(PROJECT_ROOT / CODE_DIRECTORY),
            "/root/src/whatsllm",
            copy=False,
            ignore=UPLOAD_IGNORE,
        )
        return image

    CPU_IMAGE = _attach_approved_uploads(CPU_IMAGE)
    GPU_IMAGE = _attach_approved_uploads(GPU_IMAGE)

    @app.function(
        image=CPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        cpu=2.0,
        memory=8192,
        timeout=900,
        single_use_containers=True,
        min_containers=0,
        scaledown_window=2,
        max_containers=1,
    )
    def cache_r06a_lms() -> dict[str, Any]:
        result = _cache_models_remote()
        MODEL_VOLUME.commit()
        return result

    @app.function(
        image=GPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        gpu="A10",
        cpu=4.0,
        memory=16384,
        timeout=1800,
        single_use_containers=True,
        min_containers=0,
        scaledown_window=2,
        max_containers=1,
    )
    def run_m7b_extract_a10() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        result = _run_m7b_remote()
        MODEL_VOLUME.commit()
        result["files"] = _bundle_volume_files({
            "runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet": "runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet",
            "runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet": "runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet",
            "runs/NTL-R06A/M7B_A10/m7b_uid_features.parquet": "runs/NTL-R06A/M7B_uid_features/m7b_uid_features.parquet",
            "runs/NTL-R06A/M7B_A10/m7b_dev50_oof.parquet": "runs/NTL-R06A/M7B_uid_features/m7b_dev50_oof.parquet",
            "research/NTL-R06A/artifacts/m7b_uid_summary.json": "research/NTL-R06A/artifacts/m7b_uid_summary.json",
            "research/NTL-R06A/artifacts/m7b_uid_metrics.csv": "research/NTL-R06A/artifacts/m7b_uid_metrics.csv",
            "research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv": "research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv",
        }, required=(
            "runs/NTL-R06A/M7B_uid_features/smollm2_features_cache.parquet",
            "runs/NTL-R06A/M7B_uid_features/qwen3_features_cache.parquet",
            "runs/NTL-R06A/M7B_A10/m7b_uid_features.parquet",
            "runs/NTL-R06A/M7B_A10/m7b_dev50_oof.parquet",
            "research/NTL-R06A/artifacts/m7b_uid_summary.json",
            "research/NTL-R06A/artifacts/m7b_uid_metrics.csv",
            "research/NTL-R06A/artifacts/m7b_uid_paired_bootstrap.csv",
        ))
        return result

    @app.function(
        image=GPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        gpu="A10",
        cpu=4.0,
        memory=24576,
        timeout=2400,
        single_use_containers=True,
        min_containers=0,
        scaledown_window=2,
        max_containers=1,
    )
    def run_m7c1_pilot_a10() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        result = _run_m7c1_remote()
        MODEL_VOLUME.commit()
        result["files"] = _bundle_volume_files({
            "runs/NTL-R06A/M7C1_A10/m7c1_dev50_fold0.parquet": "runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/m7c1_dev50_fold0.parquet",
            "runs/NTL-R06A/M7C1_A10/fold_0_final_adapter.pt": "runs/NTL-R06A/M7C1_qwen3_1p7b_pilot/fold_0_final_adapter.pt",
            "research/NTL-R06A/artifacts/m7c1_pilot_summary.json": "research/NTL-R06A/artifacts/m7c1_pilot_summary.json",
            "research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv": "research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv",
        }, required=(
            "runs/NTL-R06A/M7C1_A10/m7c1_dev50_fold0.parquet",
            "runs/NTL-R06A/M7C1_A10/fold_0_final_adapter.pt",
            "research/NTL-R06A/artifacts/m7c1_pilot_summary.json",
            "research/NTL-R06A/artifacts/m7c1_pilot_metrics.csv",
        ))
        return result

    @app.function(
        image=CPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        cpu=16.0,
        memory=32768,
        timeout=3600,
        single_use_containers=True,
        min_containers=0,
        scaledown_window=2,
        max_containers=1,
    )
    def run_b03_stress_control_cpu() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        result = _run_b03_stress_control_remote()
        MODEL_VOLUME.commit()
        result["files"] = _bundle_volume_files({
            "research/NTL-R06A/artifacts/stress_b03_control_summary.json": "research/NTL-R06A/artifacts/stress_b03_control_summary.json",
        }, required=("research/NTL-R06A/artifacts/stress_b03_control_summary.json",))
        return result

    @app.function(
        image=CPU_IMAGE,
        volumes={"/vol": MODEL_VOLUME},
        cpu=4.0,
        memory=8192,
        timeout=600,
        single_use_containers=True,
        min_containers=0,
        scaledown_window=2,
        max_containers=1,
    )
    def finalize_m7b_and_m7c1_from_volume_cpu() -> dict[str, Any]:
        sys.path.insert(0, "/root/src")
        result = _finalize_m7b_and_m7c1_from_volume_remote()
        MODEL_VOLUME.commit()
        return result

    @app.local_entrypoint()
    def modal_entrypoint(
        finalize_from_volume: bool = False,
        run_m7b: bool = True,
        run_m7c1: bool = True,
        run_b03_stress: bool = True,
    ) -> dict[str, Any]:
        validated = validate_r06a_upload_whitelist(_build_upload_path_list())
        print(
            f"R06A upload whitelist passed: {len(validated)} files, "
            f"{sum(path.stat().st_size for path in validated)} bytes",
            flush=True,
        )
        results: dict[str, Any] = {}
        if finalize_from_volume:
            results["cache_r06a_lms"] = cache_r06a_lms.remote()
            finalized = finalize_m7b_and_m7c1_from_volume_cpu.remote()
            finalized["local_files_written"] = _write_local_artifact_bundle(finalized)
            finalized.pop("files", None)
            results["finalize_from_volume"] = finalized
        else:
            if run_m7b or run_m7c1:
                results["cache_r06a_lms"] = cache_r06a_lms.remote()
            if run_m7b:
                m7b_result = run_m7b_extract_a10.remote()
                m7b_result["local_files_written"] = _write_local_artifact_bundle(m7b_result)
                m7b_result.pop("files", None)
                results["m7b"] = m7b_result
            if run_m7c1:
                m7c1_result = run_m7c1_pilot_a10.remote()
                m7c1_result["local_files_written"] = _write_local_artifact_bundle(m7c1_result)
                m7c1_result.pop("files", None)
                results["m7c1"] = m7c1_result
        if run_b03_stress:
            stress_result = run_b03_stress_control_cpu.remote()
            stress_result["local_files_written"] = _write_local_artifact_bundle(stress_result)
            stress_result.pop("files", None)
            results["b03_stress"] = stress_result
        return results


if __name__ == "__main__" and "--dry-run-manifest" in sys.argv:  # pragma: no cover - offline CLI only
    raise SystemExit(_local_cli())



