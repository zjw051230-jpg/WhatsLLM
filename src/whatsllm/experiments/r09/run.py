"""Safe, staged NTL-R09 pipeline entry point.

Thread environment limits are installed before importing NumPy, Torch, or the
R09 numerical modules. Production fitting and extraction are refused on macOS.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pathlib
import platform
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

for _thread_env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env_name, "16")

STAGE_ORDER = (
    "replay", "track_c", "track_d", "track_a_extract", "track_a",
    "track_b_pilot", "track_b", "g_r09", "eval",
)
STAGE_NAMES = frozenset(STAGE_ORDER)
DEFAULT_EVALUATORS = ("qwen3-1.7b-base", "smollm2-1.7b")
DEFAULT_SEEDS = (20261207, 20261208)
EVALUATOR_VERSION = "r09_eval_v1_fp64_integer_prompt_bootstrap"
SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"


def _configure_cpu_threads(threads: int) -> int:
    requested = int(threads)
    if requested < 1 or requested > 16:
        raise ValueError("--cpu-threads must be between 1 and 16")
    value = str(requested)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = value
    return requested


def _stage_list(value: str | Sequence[str]) -> tuple[str, ...]:
    raw = value.split(",") if isinstance(value, str) else list(value)
    stages = tuple(str(item).strip() for item in raw if str(item).strip())
    if not stages:
        raise ValueError("--stages must select at least one stage")
    unknown = sorted(set(stages) - STAGE_NAMES)
    if unknown:
        raise ValueError(f"unknown R09 stages: {unknown}")
    if len(set(stages)) != len(stages):
        raise ValueError("--stages cannot repeat a stage")
    requested = set(stages)
    return tuple(stage for stage in STAGE_ORDER if stage in requested)


def _csv_values(value: str, cast: Callable[[str], Any], *, name: str) -> tuple[Any, ...]:
    values = tuple(cast(item.strip()) for item in value.split(",") if item.strip())
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain distinct comma-separated values")
    return values


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _resolve_under(root: pathlib.Path, value: str | pathlib.Path, allowed: pathlib.Path, *, label: str) -> pathlib.Path:
    supplied = pathlib.Path(value).expanduser()
    candidate = supplied if supplied.is_absolute() else root / supplied
    candidate = pathlib.Path(os.path.abspath(os.fspath(candidate)))
    allowed_abs = pathlib.Path(os.path.abspath(os.fspath(allowed)))
    try:
        candidate.relative_to(allowed_abs)
    except ValueError as exc:
        raise ValueError(f"{label} must remain under {allowed_abs}") from exc
    return candidate


def _safe_stage_summary(result: Any) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        return {"status": "COMPLETE", "result_type": type(result).__name__}
    keep = (
        "status", "reason_code", "targets_scored", "folds_completed", "elapsed_seconds",
        "pilot_status", "device", "backend", "physical_gpu", "roster_size", "panel_name",
        "manifest_sha256", "scores_sha256", "cache_sha256", "snapshot_sha256",
        "scope_tag", "submission_clearance", "provenance_dag_verified", "peak_vram_bytes",
        "vram_measurement", "evaluators", "trajectory_cache_paths",
        "recoverable_status", "completed_shards", "lineage_sha256", "oof_count",
    )
    summary = {key: result[key] for key in keep if key in result}
    summary.setdefault("status", "COMPLETE")
    return summary


def _artifact_inventory_digest(artifacts: Sequence[Mapping[str, Any]]) -> str:
    oof = sorted(
        ({"name": str(item["name"]), "path": str(item["path"]), "sha256": str(item["sha256"])}
         for item in artifacts if item.get("role") == "r09_oof_parquet"),
        key=lambda value: (value["name"], value["path"]),
    )
    return _sha256_json(oof)


def _verify_artifact_records(
    records: Sequence[Mapping[str, Any]], *, project_root: pathlib.Path, contracts: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validated: list[tuple[dict[str, Any], pathlib.Path]] = []
    allowed_roles = {
        "r09_oof_parquet", "r09_fit_npz", "r09_track_a_cache_npz",
        "r09_track_b_scores_parquet", "r09_manifest_json",
    }
    for raw in records:
        if not isinstance(raw, Mapping):
            raise ValueError("artifact inventory entries must be mappings")
        role = str(raw.get("role", ""))
        if role not in allowed_roles:
            raise ValueError("artifact inventory contains an unregistered R09 role")
        path = contracts.validate_artifact_path(raw.get("path", ""), role, project_root=project_root)
        expected = str(raw.get("sha256", ""))
        if len(expected) != 64:
            raise ValueError("artifact inventory SHA-256 is malformed")
        validated.append((dict(raw), path))
    verified: list[dict[str, Any]] = []
    frames: dict[str, Any] = {}
    for record, path in validated:
        role = str(record["role"])
        digest = contracts.hash_and_read_bytes(path, role, project_root=project_root, expected_sha256=record["sha256"])[1]
        record["sha256"] = digest
        verified.append(record)
        if role == "r09_oof_parquet":
            frame = contracts.load_validated_parquet(path, role, project_root=project_root, expected_sha256=digest)
            name = str(record["name"])
            if name in frames:
                prior = frames[name]
                if not prior.equals(frame):
                    raise ValueError(f"conflicting verified OOF tables for {name}")
            else:
                frames[name] = frame
    return verified, frames


def discover_verified_oof_inventory(
    project_root: str | pathlib.Path,
    runs_dir: str | pathlib.Path,
    *,
    contracts_module: Any | None = None,
    exclude_attempt_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Load only OOF tables named by validated R09 stage manifests."""
    if contracts_module is None:
        from whatsllm.experiments.r09 import contracts as contracts_module
    root = pathlib.Path(project_root).expanduser().resolve()
    output_root = pathlib.Path(runs_dir).expanduser()
    if not output_root.is_absolute():
        output_root = root / output_root
    output_root = pathlib.Path(os.path.abspath(os.fspath(output_root)))
    allowed = root / "runs/NTL-R09"
    try:
        output_root.relative_to(allowed)
    except ValueError as exc:
        raise ValueError("OOF inventory search must remain under runs/NTL-R09") from exc
    latest_by_stage: dict[str, tuple[tuple[int, str], pathlib.Path, Mapping[str, Any]]] = {}
    manifest_digests: list[dict[str, str]] = []
    excluded_attempts = {str(value) for value in exclude_attempt_ids}
    for path in sorted(output_root.rglob("stage_manifest.json")):
        checked = contracts_module.validate_artifact_path(path, "r09_manifest_json", project_root=root)
        doc = contracts_module.load_validated_json(checked, "r09_manifest_json", project_root=root)
        if not isinstance(doc, Mapping) or doc.get("schema_version") != "ntl_r09_stage_manifest_v1":
            continue
        if str(doc.get("attempt_id", "")) in excluded_attempts:
            continue
        stage_name = str(doc.get("stage", ""))
        attempt_name = str(doc.get("attempt_id", ""))
        attempt_number = int(attempt_name.rsplit("-", 1)[-1]) if attempt_name.rsplit("-", 1)[-1].isdigit() else -1
        rank = (attempt_number, path.as_posix())
        prior = latest_by_stage.get(stage_name)
        if prior is None or rank > prior[0]:
            latest_by_stage[stage_name] = (rank, path, doc)
    all_records: list[dict[str, Any]] = []
    for _rank, path, doc in latest_by_stage.values():
        records = doc.get("artifacts", [])
        if not isinstance(records, list):
            raise ValueError("stage manifest artifacts must be a list")
        checked_records, _unused = _verify_artifact_records(records, project_root=root, contracts=contracts_module)
        oof_records = [item for item in checked_records if item.get("role") == "r09_oof_parquet"]
        all_records.extend(oof_records)
        if oof_records:
            manifest_digests.append({
                "path": path.relative_to(root).as_posix(),
                "sha256": contracts_module.hash_and_read_bytes(
                    path, "r09_manifest_json", project_root=root,
                )[1],
            })
    if all_records:
        _verified, frames = _verify_artifact_records(all_records, project_root=root, contracts=contracts_module)
    else:
        frames = {}
    inventory = {
        "artifacts": sorted(
            ({"name": str(row["name"]), "path": str(row["path"]), "sha256": str(row["sha256"])} for row in all_records),
            key=lambda value: (value["name"], value["path"]),
        ),
        "stage_manifests": sorted(manifest_digests, key=lambda value: value["path"]),
    }
    return {
        "sha256": _sha256_json(inventory),
        "predictors": frames,
        "artifacts": all_records,
        "stage_manifests": inventory["stage_manifests"],
    }


def _find_completed_stage(
    stage: str,
    *,
    runs_dir: pathlib.Path,
    project_root: pathlib.Path,
    expected_bindings: Mapping[str, Any],
    contracts: Any,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    candidates = sorted(runs_dir.rglob("stage_manifest.json"), key=lambda path: path.as_posix(), reverse=True)
    for manifest_path in candidates:
        checked = contracts.validate_artifact_path(manifest_path, "r09_manifest_json", project_root=project_root)
        doc = contracts.load_validated_json(checked, "r09_manifest_json", project_root=project_root)
        if not isinstance(doc, Mapping) or doc.get("schema_version") != "ntl_r09_stage_manifest_v1" or doc.get("stage") != stage:
            continue
        if doc.get("status") != "COMPLETE":
            continue
        bindings = doc.get("bindings", {})
        if any(bindings.get(key) != value for key, value in expected_bindings.items()):
            continue
        records = doc.get("artifacts", [])
        checked_records, frames = _verify_artifact_records(records, project_root=project_root, contracts=contracts)
        return dict(doc), frames
    return None


def _ensure_data(context: dict[str, Any]) -> dict[str, Any]:
    if context.get("datasets") is None:
        context["datasets"] = context["contracts"].verify_split_and_admission_r09(context["project_root"])
    return context["datasets"]


def _ensure_cache(context: dict[str, Any]) -> dict[str, Any]:
    if context.get("cache") is not None:
        return context["cache"]
    datasets = _ensure_data(context)
    cache = context["contracts"].verify_and_load_r07_cache(
        context["cache_dir"], project_root=context["project_root"], reference_data=datasets,
    )
    context["cache"] = cache
    context["cache_digests"] = dict(cache["sha256"])
    combined = context["pd"].concat([datasets["dev"], datasets["p1"], datasets["p2"]], ignore_index=True)
    indexed = combined.set_index(combined["id"].astype(str), drop=False)
    ids = cache["row_index"]["id"].astype(str).tolist()
    rows = indexed.loc[ids].reset_index(drop=True)
    context["cache_rows"] = rows
    return cache


def _run_track_d_with_per_fit_cap(
    track_d: Any, *, max_fit_seconds: float, run_args: Sequence[Any] = (),
    run_kwargs: Mapping[str, Any],
) -> Any:
    """Apply the time cap independently to each Track D base split fit."""
    original_fit_split = track_d._fit_r08_split

    def capped_fit_split(*fit_args: Any, stop_check: Callable[[], Any] | None = None, **fit_kwargs: Any) -> Any:
        fit_started = time.monotonic()

        def per_fit_stop_check() -> Any:
            if time.monotonic() - fit_started >= float(max_fit_seconds):
                raise TimeoutError("R09 per-fit time cap reached at a safe fit boundary")
            return stop_check() if stop_check is not None else None

        return original_fit_split(*fit_args, stop_check=per_fit_stop_check, **fit_kwargs)

    track_d._fit_r08_split = capped_fit_split
    try:
        return track_d.run_track_d_convergence(*run_args, **dict(run_kwargs))
    finally:
        track_d._fit_r08_split = original_fit_split


def _load_archive(context: dict[str, Any]) -> dict[str, Any]:
    if context.get("archive") is not None:
        return context["archive"]
    archive = context["contracts"].verify_r09_archived_anchors(context["project_root"])
    try:
        from whatsllm.experiments.r08 import factorial
        replay = factorial.verify_archived_r07_replay(context["project_root"])
        voters = replay.get("b8_voters")
        if voters is not None:
            archive["b8_voter_probs"] = voters
        archived_probabilities = archive.setdefault("probabilities", {})
        for source, target in (("Row06", "Row06"), ("Row07", "Row07")):
            if source in replay.get("probabilities", {}):
                archived_probabilities[target] = replay["probabilities"][source]
    except Exception:
        # The verified R09 anchor set remains usable when optional historic
        # constituents are unavailable; unavailable optional anchors stay absent.
        pass
    context["archive"] = archive
    return archive


def _make_oof_frame(
    base: Any,
    *,
    ids: Sequence[Any],
    labels: Sequence[Any],
    probabilities: Any,
    logits: Any | None = None,
    fold_by_id: Mapping[str, int] | None = None,
) -> Any:
    import numpy as np
    import pandas as pd
    from whatsllm.experiments.r09 import contracts

    id_values = [str(value) for value in ids]
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=np.float64)
    if logits is None:
        z = np.log(np.maximum(p, 1e-300))
    else:
        z = np.asarray(logits, dtype=np.float64)
    if p.shape != (len(id_values), 18) or z.shape != p.shape or y.shape != (len(id_values),):
        raise ValueError("OOF frame inputs are not aligned")
    if isinstance(base, pd.DataFrame):
        reference = base.copy()
        reference["id"] = reference["id"].astype(str)
        lookup = reference.set_index("id", drop=False)
        rows = lookup.loc[id_values].reset_index(drop=True)
        prompts = rows["prompt_id"].astype(str).tolist() if "prompt_id" in rows else id_values
    else:
        prompts = id_values
        rows = pd.DataFrame({"id": id_values, "prompt_id": prompts})
    frame = pd.DataFrame({"id": id_values, "prompt_id": prompts, "y_true": y.tolist()})
    for index in range(18):
        frame[f"prob_{index}"] = p[:, index]
        frame[f"prob_{contracts.LABELS[index]}"] = p[:, index]
        frame[f"logit_{index}"] = z[:, index]
    if fold_by_id is not None:
        frame["fold"] = [int(fold_by_id[row_id]) for row_id in id_values]
    elif "fold" in rows.columns:
        frame["fold"] = rows["fold"].to_numpy()
    frame["scope_tag"] = contracts.SCOPE_TAG
    frame["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
    return frame.sort_values("id", kind="mergesort").reset_index(drop=True)


def _stamp_oof_frame(frame: Any, reference: Any) -> Any:
    """Normalize returned OOF frames before immutable publication."""
    import numpy as np
    import pandas as pd
    from whatsllm.experiments.r09 import contracts

    if not isinstance(frame, pd.DataFrame) or "id" not in frame.columns:
        raise ValueError("OOF publication requires a DataFrame with IDs")
    result = frame.copy()
    result["id"] = result["id"].astype(str)
    if result["id"].duplicated().any():
        raise ValueError("OOF publication rejects duplicate IDs")
    if "prompt_id" not in result.columns:
        identity = reference.loc[:, ["id", "prompt_id"]].copy()
        identity["id"] = identity["id"].astype(str)
        lookup = identity.set_index("id")["prompt_id"]
        if not result["id"].isin(lookup.index).all():
            raise ValueError("OOF publication IDs are not covered by the reference")
        result["prompt_id"] = result["id"].map(lookup).astype(str)
    for index, label in enumerate(contracts.LABELS):
        canonical = f"prob_{label}"
        positional = f"prob_{index}"
        if canonical not in result.columns:
            if positional in result.columns:
                values = pd.to_numeric(result[positional], errors="raise").to_numpy(dtype=np.float64)
            elif f"logit_{index}" in result.columns:
                logits = result.loc[:, [f"logit_{j}" for j in range(18)]].to_numpy(dtype=np.float64)
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                probabilities = np.exp(shifted)
                probabilities /= probabilities.sum(axis=1, keepdims=True, dtype=np.float64)
                values = probabilities[:, index]
            else:
                raise ValueError("OOF frame lacks canonical probabilities or complete logits")
            result[canonical] = values
        if positional not in result.columns:
            result[positional] = result[canonical].to_numpy(dtype=np.float64)
    result["scope_tag"] = contracts.SCOPE_TAG
    result["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
    return result.sort_values("id", kind="mergesort").reset_index(drop=True)


def _modernbert_l100_lookup(arrays: Mapping[str, Any], cache_rows: Any) -> dict[str, Any]:
    """Build normalized ModernBERT L100 mean vectors keyed by frozen cache ID."""
    import numpy as np

    values = np.asarray(arrays["modernbert-large"], dtype=np.float32)
    ids = cache_rows["id"].astype(str).tolist()
    if values.ndim != 2 or values.shape != (len(ids), 9216) or len(ids) != len(set(ids)):
        raise ValueError("ModernBERT frozen cache rows are malformed or misaligned")
    # R08 cache layout is depth-major, pool-minor: L100 mean is (depth=2,pool=0).
    block = values[:, 6 * 1024 : 7 * 1024].astype(np.float64)
    norms = np.linalg.norm(block, axis=1, keepdims=True)
    normalized = np.divide(block, norms, out=np.zeros_like(block), where=norms > 0.0)
    return {row_id: normalized[index].copy() for index, row_id in enumerate(ids)}


def _embedding_lookup_fn(lookup: Mapping[str, Any]) -> Callable[[Any], Any]:
    def lookup_embedding(row: Any) -> Any:
        if isinstance(row, Mapping):
            row_id = next((row[key] for key in ("reference_id", "target_id", "id", "doc_id") if row.get(key) is not None), None)
        else:
            row_id = getattr(row, "reference_id", getattr(row, "target_id", getattr(row, "id", None)))
        if row_id is None or str(row_id) not in lookup:
            raise KeyError(f"frozen embedding ID is unavailable: {row_id!r}")
        return lookup[str(row_id)]
    return lookup_embedding


def _release_cuda_cache(context: dict[str, Any]) -> None:
    context.pop("b_context", None)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _stage_bindings(
    stage: str, *, base: Mapping[str, Any], args: Mapping[str, Any],
    models_dir: pathlib.Path, oof_inventory_sha256: str,
    upstream_stage_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fingerprint only a stage recipe and its declared input scope."""
    selected: dict[str, Any] = {"stage": stage}
    if stage in {"track_a", "track_c", "track_d", "g_r09"}:
        selected["seeds"] = list(args["seeds"])
    if stage in {"track_a", "track_c", "track_d"}:
        selected["epochs"] = int(args["epochs"])
        selected["pca_dim"] = int(args["pca_dim"])
    if stage in {"track_a_extract", "track_a", "track_b_pilot", "track_b"}:
        selected["evaluators"] = list(args["evaluators"])
        selected["models_dir"] = str(models_dir)
        selected["force_cpu"] = bool(args["force_cpu"])
        selected["preferred_gpu"] = int(args["preferred_gpu"])
    if stage in {"track_a_extract", "track_a", "track_b_pilot", "track_b"}:
        selected["authorize_qwen_offline"] = bool(args["authorize_qwen_offline"])
    selected["cpu_threads"] = int(args["cpu_threads"])
    if stage in {"track_b", "track_d"}:
        selected["max_fit_minutes"] = float(args["max_fit_minutes"])
    if stage in {"track_a_extract", "track_b_pilot"}:
        selected["max_extract_minutes"] = float(args["max_extract_minutes"])
    if stage == "eval":
        selected["input_verified_oof_inventory_sha256"] = str(oof_inventory_sha256)
    if upstream_stage_sha256:
        selected["upstream_stage_manifests"] = dict(upstream_stage_sha256)
    result = dict(base)
    result["stage_recipe_sha256"] = _sha256_json(selected)
    if upstream_stage_sha256:
        result["upstream_stage_manifests"] = dict(upstream_stage_sha256)
    if stage == "eval":
        result["input_verified_oof_inventory_sha256"] = str(oof_inventory_sha256)
    return result


def _upstream_stage_manifests(
    stage: str, *, runs_dir: pathlib.Path, project_root: pathlib.Path, contracts: Any,
) -> dict[str, str]:
    dependencies = {
        "track_a": ("track_a_extract",),
        "track_b": ("track_b_pilot",),
        "g_r09": ("track_a", "track_c", "track_d", "track_b"),
    }.get(stage, ())
    output: dict[str, str] = {}
    for upstream in dependencies:
        candidates: list[tuple[tuple[int, str], pathlib.Path, Mapping[str, Any]]] = []
        for manifest_path in runs_dir.rglob("stage_manifest.json"):
            checked = contracts.validate_artifact_path(manifest_path, "r09_manifest_json", project_root=project_root)
            document = contracts.load_validated_json(checked, "r09_manifest_json", project_root=project_root)
            if not isinstance(document, Mapping) or document.get("schema_version") != "ntl_r09_stage_manifest_v1" or document.get("stage") != upstream:
                continue
            attempt = str(document.get("attempt_id", ""))
            suffix = attempt.rsplit("-", 1)[-1]
            number = int(suffix) if suffix.isdigit() else -1
            candidates.append(((number, manifest_path.as_posix()), checked, document))
        if not candidates:
            output[upstream] = "MISSING"
            continue
        _rank, path, document = max(candidates, key=lambda row: row[0])
        output[upstream] = contracts.hash_and_read_bytes(
            path, "r09_manifest_json", project_root=project_root,
        )[1]
    return output


def _oof_bundle(frame: Any) -> dict[str, Any]:
    import numpy as np

    rows = frame.sort_values("id", kind="mergesort")
    logit_columns = [f"logit_{index}" for index in range(18)]
    if not set(logit_columns).issubset(rows.columns):
        raise ValueError("strict G_r09 inputs require saved held-out logits")
    return {
        "ids": rows["id"].astype(str).tolist(),
        "logits": rows.loc[:, logit_columns].to_numpy(dtype=np.float64),
        "labels": rows["y_true"].tolist(),
    }


def _encode_nested_frame(frame: Any, dev: Any) -> dict[str, Any]:
    import numpy as np

    bundle = _oof_bundle(frame)
    ids = dev["id"].astype(str).tolist()
    position = {row_id: index for index, row_id in enumerate(ids)}
    return {
        "dev_indices": np.asarray([position[row_id] for row_id in bundle["ids"]], dtype=np.int64),
        "logits_fp64": np.asarray(bundle["logits"], dtype=np.float64),
    }


def _encode_nested_bundle(bundle: Mapping[str, Any], dev: Any) -> dict[str, Any]:
    import numpy as np

    ids = [str(value) for value in bundle["ids"]]
    dev_ids = dev["id"].astype(str).tolist()
    position = {row_id: index for index, row_id in enumerate(dev_ids)}
    logits = np.asarray(bundle["logits"], dtype=np.float64)
    if logits.shape != (len(ids), 18) or len(set(ids)) != len(ids):
        raise ValueError("nested candidate logits and IDs are misaligned")
    return {"dev_indices": np.asarray([position[row_id] for row_id in ids], dtype=np.int64), "logits_fp64": logits}


def _decode_nested_artifact(path: pathlib.Path, digest: str, *, context: Mapping[str, Any]) -> Any:
    import io
    import numpy as np
    import pandas as pd

    contracts = context["contracts"]
    payload, _checked_digest = contracts.hash_and_read_bytes(
        path, "r09_fit_npz", project_root=context["project_root"], expected_sha256=digest,
    )
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        indices = np.asarray(archive["dev_indices"], dtype=np.int64).copy()
        logits = np.asarray(archive["logits_fp64"], dtype=np.float64).copy()
    dev = context["datasets"]["dev"].reset_index(drop=True)
    if indices.ndim != 1 or logits.shape != (len(indices), 18) or np.any(indices < 0) or np.any(indices >= len(dev)):
        raise ValueError("verified nested fit artifact contains invalid row indices or logits")
    rows = dev.iloc[indices].copy().reset_index(drop=True)
    frame = pd.DataFrame({
        "id": rows["id"].astype(str),
        "prompt_id": rows["prompt_id"].astype(str) if "prompt_id" in rows else rows["prompt_key"].astype(str),
        "y_true": rows["model"].astype(str),
        "fold": pd.to_numeric(rows["fold"], errors="raise").astype(np.int64),
    })
    for index in range(18):
        frame[f"logit_{index}"] = logits[:, index]
    return frame.sort_values("id", kind="mergesort").reset_index(drop=True)


def _restore_nested_artifacts(stage: str, records: Sequence[Mapping[str, Any]], context: dict[str, Any]) -> None:
    for record in records:
        if record.get("role") != "r09_fit_npz":
            continue
        name = str(record.get("name", ""))
        # G candidate arrays use a different, ID-coded layout. They are
        # hydrated by _load_persisted_g_candidate_bundles after SHA checks.
        if name.startswith("g_candidate_arrays_"):
            continue
        path = context["contracts"].validate_artifact_path(record["path"], "r09_fit_npz", project_root=context["project_root"])
        frame = _decode_nested_artifact(path, str(record["sha256"]), context=context)
        if stage == "track_a" and name.startswith("track_a_inner_"):
            parts = name.split("_")
            arm = parts[3].upper()
            pair = int(parts[4].removeprefix("pair"))
            context.setdefault("track_a_inner", {}).setdefault(pair, {})[arm] = frame
        elif stage == "track_c" and name.startswith("track_c_inner_"):
            parts = name.split("_")
            arm = parts[3].upper()
            seed = int(parts[4].removeprefix("seed"))
            pair = int(parts[5].removeprefix("pair"))
            context.setdefault("track_c_inner", {}).setdefault(seed, {}).setdefault(pair, {})[f"R09-{arm}"] = frame
        elif stage == "track_d" and name.startswith("track_d_inner_"):
            parts = name.split("_")
            seed = int(parts[4].removeprefix("seed"))
            fold = int(parts[5].removeprefix("outer"))
            context.setdefault("track_d_inner", {}).setdefault(seed, {})[fold] = _oof_bundle(frame)
        elif stage == "track_d" and name.startswith("track_d_pair_"):
            context.setdefault("track_d_pair_predictions", {})[name] = _oof_bundle(frame)


def _restore_json_artifacts(records: Sequence[Mapping[str, Any]], context: dict[str, Any]) -> None:
    contracts = context["contracts"]
    restored: dict[str, Any] = {}
    for record in records:
        if record.get("role") != "r09_manifest_json" or not str(record.get("name", "")).startswith(("track_d_", "track_a_extract_")):
            continue
        path = contracts.validate_artifact_path(record["path"], "r09_manifest_json", project_root=context["project_root"])
        document = contracts.load_validated_json(
            path, "r09_manifest_json", project_root=context["project_root"], expected_sha256=record["sha256"],
        )
        if not isinstance(document, Mapping) or document.get("scope_tag") != contracts.SCOPE_TAG or document.get("submission_clearance") != contracts.SUBMISSION_CLEARANCE:
            raise ValueError("persisted R09 lineage JSON is missing its required scope tags")
        restored[str(record["name"])] = document.get("payload")
    if restored:
        context.setdefault("stage_json_artifacts", {}).update(restored)
        context["track_d_lineage"] = {
            key: value for key, value in restored.items() if key.startswith("track_d_")
        }


def _candidate_rows(value: Any, *, candidate_id: str, side: str, fold: int) -> tuple[Any, Any, Any]:
    import numpy as np
    from whatsllm.experiments.r09 import contracts

    if not isinstance(value, Mapping):
        raise ValueError(f"{candidate_id} {side} fold {fold} is not a prediction bundle")
    ids = np.asarray([str(item) for item in value.get("ids", ())], dtype=np.str_)
    labels_value = value.get("labels", value.get("y"))
    labels = np.asarray(labels_value)
    if labels.ndim != 1 or labels.dtype.kind not in "biufSU":
        raise ValueError(f"{candidate_id} {side} fold {fold} labels must be a safe numeric or string array")
    if labels.dtype.kind in "SU":
        try:
            labels = np.asarray([contracts.LABEL_TO_IDX[str(item)] for item in labels.tolist()], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"{candidate_id} {side} fold {fold} has an unknown class label") from error
    elif labels.dtype.kind in "biuf":
        if labels.dtype.kind == "f" and (not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all()):
            raise ValueError(f"{candidate_id} {side} fold {fold} class indices must be integers")
        labels = labels.astype(np.int64, copy=False)
    else:
        raise ValueError(f"{candidate_id} {side} fold {fold} labels must be safe class indices or labels")
    if np.any((labels < 0) | (labels >= 18)):
        raise ValueError(f"{candidate_id} {side} fold {fold} class indices are outside 0..17")
    logits = np.asarray(value.get("logits"), dtype=np.float64)
    if not len(ids) or len(set(ids.tolist())) != len(ids) or labels.shape != (len(ids),):
        raise ValueError(f"{candidate_id} {side} fold {fold} IDs and labels are incomplete or misaligned")
    if logits.shape != (len(ids), 18) or not np.isfinite(logits).all():
        raise ValueError(f"{candidate_id} {side} fold {fold} logits are malformed")
    return ids, labels, logits


def _g_json_safe(value: Any) -> Any:
    import numpy as np

    if isinstance(value, np.ndarray):
        return _g_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _g_json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): _g_json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_g_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("G candidate metadata cannot contain non-finite values")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported G candidate metadata type: {type(value).__name__}")


def _sanitize_provenance_dag_for_json(dag_dict: Any) -> dict[str, Any]:
    """Convert a provenance DAG to strict JSON data without embedding logits."""
    import numpy as np

    if hasattr(dag_dict, "to_dict"):
        dag_dict = dag_dict.to_dict()
    if not isinstance(dag_dict, Mapping):
        raise TypeError("provenance DAG must be a mapping")

    def convert(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.size > 8192:
                raise ValueError("provenance DAG contains an oversized non-logit array")
            return convert(value.tolist())
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, Mapping):
            is_directed_slice = str(value.get("scope_kind", "")) == "directed_inner_slice"
            result: dict[str, Any] = {}
            for key, item in value.items():
                if is_directed_slice and str(key) == "metadata" and isinstance(item, Mapping):
                    result[str(key)] = {
                        str(meta_key): convert(meta_value)
                        for meta_key, meta_value in item.items()
                        if str(meta_key) != "logits"
                    }
                else:
                    result[str(key)] = convert(item)
            return result
        if isinstance(value, (tuple, list)):
            return [convert(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"unsupported provenance DAG JSON value: {type(value).__name__}")

    converted = convert(dag_dict)
    if not isinstance(converted, dict) or not isinstance(converted.get("nodes"), list):
        raise ValueError("provenance DAG requires a nodes list")
    return converted


def _encode_g_candidate_artifacts(
    stage: str, bundles: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode genuine panel candidates as safe NPZ arrays plus JSON lineage."""
    import numpy as np
    from whatsllm.experiments.r09 import contracts

    if isinstance(bundles, Mapping):
        values = [bundles] if "registry_id" in bundles else list(bundles.values())
    elif isinstance(bundles, Sequence) and not isinstance(bundles, (str, bytes)):
        values = list(bundles)
    else:
        raise ValueError("g_candidate_bundles must be a sequence or registry mapping")
    fit_outputs: dict[str, Any] = {}
    json_outputs: dict[str, Any] = {}
    for candidate in values:
        if not isinstance(candidate, Mapping):
            raise ValueError("G candidate bundle must be a mapping")
        track = str(candidate.get("track", "")).upper()
        registry_id = str(candidate.get("registry_id", ""))
        if not registry_id or track not in {"A", "B", "C", "D"}:
            raise ValueError("G candidate bundle needs a registered track and registry ID")
        expected_track = {"track_a": "A", "track_b": "B", "track_c": "C", "track_d": "D"}.get(stage)
        if expected_track is not None and track != expected_track:
            raise ValueError(f"{stage} cannot publish a Track {track} candidate bundle")
        if candidate.get("global_oof") is not None or candidate.get("source_scope") in {"global_oof", "outer_oof"}:
            raise ValueError("global OOF tables cannot be persisted as G candidate bundles")
        fit_artifacts = candidate.get("fit_artifacts")
        graph = candidate.get("provenance_dag")
        if not isinstance(fit_artifacts, Mapping) or not fit_artifacts:
            raise ValueError(f"{registry_id} lacks fitter-attached fit_artifacts")
        graph = _sanitize_provenance_dag_for_json(graph)
        if not isinstance(graph, Mapping) or not graph.get("nodes") or not isinstance(graph.get("directed_slices"), list):
            raise ValueError(f"{registry_id} lacks an authentic provenance DAG")
        inner = candidate.get("inner")
        outer = candidate.get("outer")
        if not isinstance(inner, Mapping) or not isinstance(outer, Mapping):
            raise ValueError(f"{registry_id} lacks its inner or outer prediction bundles")
        if set(map(int, inner)) != set(range(5)) or set(map(int, outer)) != set(range(5)):
            raise ValueError(f"{registry_id} must have five inner and five outer prediction bundles")
        source_seed = int(candidate.get("source_seed", DEFAULT_SEEDS[0]))
        stem = f"{track}_{registry_id.replace('/', '_').replace('-', '_')}_seed{source_seed}"
        arrays_name = f"g_candidate_arrays_{stem}"
        metadata_name = f"g_candidate_bundle_{stem}"
        arrays: dict[str, Any] = {}
        sides: dict[str, dict[str, Any]] = {"inner": {}, "outer": {}}
        for side, bundles_by_fold in (("inner", inner), ("outer", outer)):
            for raw_fold, bundle in bundles_by_fold.items():
                fold = int(raw_fold)
                ids, labels, logits = _candidate_rows(bundle, candidate_id=registry_id, side=side, fold=fold)
                key = f"{side}_{fold}"
                arrays[f"{key}_id_codes"] = np.arange(len(ids), dtype=np.int64)
                arrays[f"{key}_labels"] = labels
                arrays[f"{key}_logits_fp64"] = logits
                sides[side][str(fold)] = {"array_prefix": key, "ids": ids.tolist()}
        fit_outputs[arrays_name] = arrays
        metadata: dict[str, Any] = {
            "schema_version": "ntl_r09_g_candidate_bundle_v1",
            "track": track,
            "registry_id": registry_id,
            "provenance_voter": str(candidate.get("provenance_voter", registry_id)),
            "fit_artifacts": _g_json_safe(fit_artifacts),
            "provenance_dag": _g_json_safe(graph),
            "arrays_artifact_name": arrays_name,
            "inner": sides["inner"],
            "outer": sides["outer"],
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }
        for field_name in (
            "source_seed", "eligible", "shuffled_control_registry_id", "supported_classes_by_pair",
            "p1_gate_pass", "timing_pass", "ancestry_pass", "fresh_pair_fitted",
        ):
            if field_name in candidate:
                metadata[field_name] = _g_json_safe(candidate[field_name])
        json_outputs[metadata_name] = metadata
    return fit_outputs, json_outputs


def _decode_g_candidate_artifacts(
    metadata: Mapping[str, Any], array_record: Mapping[str, Any], *, context: Mapping[str, Any],
) -> dict[str, Any]:
    import io
    import numpy as np

    contracts = context["contracts"]
    if (metadata.get("schema_version") != "ntl_r09_g_candidate_bundle_v1"
            or metadata.get("scope_tag") != contracts.SCOPE_TAG
            or metadata.get("submission_clearance") != contracts.SUBMISSION_CLEARANCE):
        raise ValueError("persisted G candidate metadata is not a scoped R09 bundle")
    if array_record.get("name") != metadata.get("arrays_artifact_name") or array_record.get("role") != "r09_fit_npz":
        raise ValueError("G candidate array reference does not resolve to its verified NPZ artifact")
    path = contracts.validate_artifact_path(array_record["path"], "r09_fit_npz", project_root=context["project_root"])
    payload, _digest = contracts.hash_and_read_bytes(
        path, "r09_fit_npz", project_root=context["project_root"], expected_sha256=array_record["sha256"],
    )
    arrays: dict[str, Any] = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]).copy() for key in archive.files}
    candidate: dict[str, Any] = {
        "track": str(metadata["track"]),
        "registry_id": str(metadata["registry_id"]),
        "provenance_voter": str(metadata["provenance_voter"]),
        "fit_artifacts": dict(metadata["fit_artifacts"]),
        "provenance_dag": dict(metadata["provenance_dag"]),
        "inner": {},
        "outer": {},
    }
    for field_name in (
        "source_seed", "eligible", "shuffled_control_registry_id", "supported_classes_by_pair",
        "p1_gate_pass", "timing_pass", "ancestry_pass", "fresh_pair_fitted",
    ):
        if field_name in metadata:
            candidate[field_name] = metadata[field_name]
    for side in ("inner", "outer"):
        fold_map = metadata.get(side)
        if not isinstance(fold_map, Mapping) or set(map(int, fold_map)) != set(range(5)):
            raise ValueError(f"persisted {candidate['registry_id']} has incomplete {side} fold references")
        for raw_fold, prefix in fold_map.items():
            fold = int(raw_fold)
            if not isinstance(prefix, Mapping) or not isinstance(prefix.get("ids"), list):
                raise ValueError(f"persisted {candidate['registry_id']} {side} fold {fold} has malformed ID metadata")
            array_prefix = str(prefix.get("array_prefix", ""))
            ids = np.asarray([str(value) for value in prefix["ids"]], dtype=np.str_)
            id_codes = arrays[f"{array_prefix}_id_codes"]
            labels = arrays[f"{array_prefix}_labels"]
            logits = arrays[f"{array_prefix}_logits_fp64"]
            if id_codes.shape != ids.shape or not np.array_equal(id_codes, np.arange(len(ids), dtype=np.int64)):
                raise ValueError(f"persisted {candidate['registry_id']} {side} fold {fold} ID codes are invalid")
            if ids.ndim != 1 or labels.shape != ids.shape or logits.shape != (len(ids), 18):
                raise ValueError(f"persisted {candidate['registry_id']} {side} fold {fold} is misaligned")
            if len(set(ids.astype(str).tolist())) != len(ids) or not np.isfinite(logits).all():
                raise ValueError(f"persisted {candidate['registry_id']} {side} fold {fold} contains invalid arrays")
            candidate[side][fold] = {
                "ids": ids.astype(str).tolist(), "labels": labels.copy(), "y": labels.copy(),
                "logits": logits.astype(np.float64, copy=False),
            }
    return candidate


def _load_persisted_g_candidate_bundles(context: dict[str, Any]) -> list[dict[str, Any]]:
    """Hydrate only stage-manifested candidate bundles after verifying every digest."""
    contracts = context["contracts"]
    runs_dir = pathlib.Path(context["runs_dir"])
    latest: dict[str, tuple[tuple[int, str], Mapping[str, Any]]] = {}
    for manifest_path in runs_dir.rglob("stage_manifest.json"):
        checked = contracts.validate_artifact_path(manifest_path, "r09_manifest_json", project_root=context["project_root"])
        document = contracts.load_validated_json(checked, "r09_manifest_json", project_root=context["project_root"])
        if not isinstance(document, Mapping) or document.get("schema_version") != "ntl_r09_stage_manifest_v1":
            continue
        stage = str(document.get("stage", ""))
        if stage not in {"track_a", "track_b", "track_c", "track_d"} or document.get("status") != "COMPLETE":
            continue
        attempt = str(document.get("attempt_id", ""))
        suffix = attempt.rsplit("-", 1)[-1]
        number = int(suffix) if suffix.isdigit() else -1
        rank = (number, manifest_path.as_posix())
        if stage not in latest or rank > latest[stage][0]:
            latest[stage] = (rank, document)

    records_by_name: dict[str, Mapping[str, Any]] = {}
    metadata_rows: list[tuple[Mapping[str, Any], str]] = []
    for _rank, document in latest.values():
        records = document.get("artifacts", [])
        if not isinstance(records, list):
            raise ValueError("stage manifest artifacts must be a list")
        for record in records:
            if not isinstance(record, Mapping):
                raise ValueError("stage manifest artifact entry is malformed")
            records_by_name[str(record.get("name", ""))] = record
        for record in records:
            name = str(record.get("name", ""))
            if record.get("role") != "r09_manifest_json" or not name.startswith("g_candidate_bundle_"):
                continue
            path = contracts.validate_artifact_path(record["path"], "r09_manifest_json", project_root=context["project_root"])
            document_json = contracts.load_validated_json(
                path, "r09_manifest_json", project_root=context["project_root"], expected_sha256=record["sha256"],
            )
            if not isinstance(document_json, Mapping) or document_json.get("scope_tag") != contracts.SCOPE_TAG or document_json.get("submission_clearance") != contracts.SUBMISSION_CLEARANCE:
                raise ValueError("persisted G candidate lineage JSON is missing its scope tags")
            payload = document_json.get("payload")
            if not isinstance(payload, Mapping):
                raise ValueError("persisted G candidate lineage payload is malformed")
            metadata_rows.append((payload, str(document.get("stage"))))

    allowed_registry_ids = {
        "A": {"R09-A02", "R09-A03", "R09-A04", "R09-A05"},
        "C": {"R09-C02", "R09-C04"},
        "D": {"R09-D03", "R09-D04"},
        "B": {"R09-B01", "R09-B02", "R09-B03", "R07-C2"},
    }
    bundles: list[dict[str, Any]] = []
    for metadata, stage in metadata_rows:
        track = str(metadata.get("track", "")).upper()
        registry_id = str(metadata.get("registry_id", ""))
        if registry_id not in allowed_registry_ids.get(track, set()):
            continue
        expected_stage = {"A": "track_a", "B": "track_b", "C": "track_c", "D": "track_d"}[track]
        if stage != expected_stage:
            raise ValueError("G candidate bundle was published by the wrong track stage")
        source_seed = metadata.get("source_seed")
        if source_seed is not None and int(source_seed) != DEFAULT_SEEDS[0]:
            continue
        array_record = records_by_name.get(str(metadata.get("arrays_artifact_name", "")))
        if array_record is None:
            raise ValueError(f"persisted {registry_id} candidate arrays are missing from the stage manifest")
        bundles.append(_decode_g_candidate_artifacts(metadata, array_record, context=context))
    return bundles


def _assemble_g_candidate_bundles(context: dict[str, Any]) -> list[dict[str, Any]]:
    """Hydrate and verify authentic fitted bundles; never promote global OOF slices."""
    candidates = context.get("g_candidate_bundles")
    if candidates is None:
        if all(key in context for key in ("contracts", "runs_dir", "project_root")):
            candidates = _load_persisted_g_candidate_bundles(context)
        else:
            candidates = []
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        return []
    verified: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ValueError("G candidates must be mappings with fit-produced provenance")
        if candidate.get("global_oof") is not None or candidate.get("source_scope") in {"global_oof", "outer_oof"}:
            raise ValueError("sliced global OOF cannot be promoted to authentic G fit lineage")
        if not candidate.get("fit_artifacts") or not candidate.get("provenance_dag"):
            raise ValueError("G candidate is missing fitter-attached fit_artifacts or provenance_dag")
        if not isinstance(candidate.get("inner"), Mapping) or not isinstance(candidate.get("outer"), Mapping):
            raise ValueError("G candidate is missing persisted pair and outer predictions")
        registry_id = str(candidate.get("registry_id", ""))
        track = str(candidate.get("track", "")).upper()
        if registry_id in {"R09-A06", "R09-C05"}:
            raise ValueError("A06 and C05 are excluded from G candidate selection")
        if track not in {"A", "B", "C", "D"}:
            raise ValueError("G candidate has an unknown track")
        allowed_ids = {
            "A": {"R09-A02", "R09-A03", "R09-A04", "R09-A05"},
            "B": {"R09-B01", "R09-B02", "R09-B03", "R07-C2"},
            "C": {"R09-C02", "R09-C04"},
            "D": {"R09-D03", "R09-D04"},
        }
        if registry_id not in allowed_ids[track]:
            raise ValueError(f"{registry_id} is not an eligible registered G candidate")
        if set(map(int, candidate["inner"])) != set(range(5)) or set(map(int, candidate["outer"])) != set(range(5)):
            raise ValueError(f"{registry_id} candidate must have five inner and five outer folds")
        verified.append(dict(candidate))
    if verified and "datasets" in context and context.get("datasets") is not None:
        from whatsllm.experiments.r09 import track_d_convergence
        dev = context["datasets"]["dev"]
        fold_ids = {
            fold: dev.loc[dev["fold"].astype(int).eq(fold), "id"].astype(str).sort_values(kind="mergesort").tolist()
            for fold in range(5)
        }
        ext = context["datasets"]["p1"]["id"].astype(str).tolist() + context["datasets"]["p2"]["id"].astype(str).tolist()
        for candidate in verified:
            graph = candidate["provenance_dag"]
            voter = str(candidate.get("provenance_voter", candidate["registry_id"]))
            track_d_convergence.verify_r09_provenance_dag(graph, fold_ids, voters=(voter,), external_fit_ids=ext)
    by_registry = {str(candidate["registry_id"]): candidate for candidate in verified}
    if len(by_registry) != len(verified):
        raise ValueError("G candidate registry IDs must be unique")
    for candidate in verified:
        if str(candidate["registry_id"]) == "R09-A02":
            control_id = candidate.get("shuffled_control_registry_id")
            if control_id != "R09-A03" or control_id not in by_registry:
                raise ValueError("R09-A02 must bind its persisted R09-A03 shuffled control")
    return verified


def _dag_parts(split_graph: Any) -> tuple[Sequence[Any], Sequence[Any]]:
    """Read a provenance DAG from either its JSON mapping or DAG object form."""
    if isinstance(split_graph, Mapping):
        nodes = split_graph.get("nodes", [])
        directed_slices = split_graph.get("directed_slices", [])
    else:
        nodes = getattr(split_graph, "nodes", [])
        directed_slices = getattr(split_graph, "directed_slices", [])
    nodes = [] if nodes is None else nodes
    directed_slices = [] if directed_slices is None else directed_slices
    if (not isinstance(nodes, Sequence) or isinstance(nodes, (str, bytes))
            or not isinstance(directed_slices, Sequence) or isinstance(directed_slices, (str, bytes))):
        raise ValueError("Track A provenance DAG nodes and directed_slices must be sequences")
    return nodes, directed_slices


def _build_track_a_g_candidate_bundles(
    outer_fits: Mapping[str, Mapping[int, Mapping[str, Any]]],
    pair_fits: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    *, fold_by_id: Mapping[str, int], seed: int, track_d: Any,
) -> list[dict[str, Any]]:
    """Assemble Track A candidates directly from fit-produced split outputs and DAGs."""
    import numpy as np

    output: list[dict[str, Any]] = []
    for arm in ("A02", "A03", "A04", "A05"):
        if len(outer_fits.get(arm, {})) != 5 or len(pair_fits.get(arm, {})) != 10:
            raise ValueError(f"Track A {arm} needs five outer and ten pair-fitted splits for G")
        graph = track_d.ProvenanceDAG()
        artifacts: dict[str, Any] = {}
        for pair, fit in sorted(pair_fits[arm].items()):
            split_graph = fit.get("provenance_dag")
            if split_graph is None or not fit.get("fit_artifacts"):
                raise ValueError(f"Track A {arm} pair fit lacks its authentic lineage")
            split_nodes, split_slices = _dag_parts(split_graph)
            graph.nodes.extend(split_nodes)
            graph.directed_slices.extend(split_slices)
            artifacts[f"inner_pair:{pair[0]}-{pair[1]}"] = dict(fit["fit_artifacts"])
        for fold, fit in sorted(outer_fits[arm].items()):
            split_graph = fit.get("provenance_dag")
            if split_graph is None or not fit.get("fit_artifacts"):
                raise ValueError(f"Track A {arm} outer fit lacks its authentic lineage")
            split_nodes, split_slices = _dag_parts(split_graph)
            graph.nodes.extend(split_nodes)
            graph.directed_slices.extend(split_slices)
            artifacts[f"outer_fold:{fold}"] = dict(fit["fit_artifacts"])
        inner: dict[int, dict[str, Any]] = {}
        for outer_fold in range(5):
            rows: list[tuple[str, Any, Any]] = []
            for target_fold in range(5):
                if target_fold == outer_fold:
                    continue
                pair = tuple(sorted((outer_fold, target_fold)))
                fit = pair_fits[arm][pair]
                for index, row_id in enumerate(fit["val_ids"]):
                    if int(fold_by_id[str(row_id)]) == target_fold:
                        rows.append((str(row_id), fit["y_true"][index], fit["logits"][index]))
            rows.sort(key=lambda item: item[0])
            ids = [row[0] for row in rows]
            labels = np.asarray([row[1] for row in rows], dtype=np.int64)
            logits = np.stack([row[2] for row in rows]).astype(np.float64, copy=False)
            inner[outer_fold] = {"ids": ids, "y": labels, "labels": labels, "logits": logits}
        outer: dict[int, dict[str, Any]] = {}
        for fold, fit in sorted(outer_fits[arm].items()):
            labels = np.asarray(fit["y_true"], dtype=np.int64)
            outer[fold] = {
                "ids": [str(value) for value in fit["val_ids"]],
                "y": labels.copy(), "labels": labels.copy(),
                "logits": np.asarray(fit["logits"], dtype=np.float64),
            }
        registry_id = f"R09-{arm}"
        candidate: dict[str, Any] = {
            "track": "A", "registry_id": registry_id, "provenance_voter": registry_id,
            "fit_artifacts": artifacts, "provenance_dag": graph.to_dict(),
            "inner": inner, "outer": outer, "source_seed": int(seed),
            "eligible": arm in {"A02", "A04", "A05"},
        }
        if arm == "A02":
            candidate["shuffled_control_registry_id"] = "R09-A03"
        output.append(candidate)
    return output


def _build_track_d_g_candidate_bundles(result: Mapping[str, Any], dev: Any, track_d: Any) -> list[dict[str, Any]]:
    """Make primary-seed D candidates from Track D's authentic fits and per-voter DAGs."""
    import numpy as np
    from whatsllm.experiments.r09 import contracts

    seed = DEFAULT_SEEDS[0]
    labels_by_id = {
        str(row.id): int(contracts.LABEL_TO_IDX[str(row.model)])
        for row in dev.loc[:, ["id", "model"]].itertuples(index=False)
    }
    fold_ids = {
        fold: dev.loc[dev["fold"].astype(int).eq(fold), "id"].astype(str).sort_values(kind="mergesort").tolist()
        for fold in range(5)
    }
    output: list[dict[str, Any]] = []
    for arm in ("R09-D03", "R09-D04"):
        voter = f"{arm}_s{seed}"
        graph = result.get("provenance_dag_by_voter", {}).get(voter)
        if not isinstance(graph, Mapping) or not graph.get("nodes"):
            return []
        inner: dict[int, dict[str, Any]] = {}
        outer: dict[int, dict[str, Any]] = {}
        artifacts: dict[str, Any] = {}
        for fold in range(5):
            inner_source = result["inner"][seed][fold].get(arm)
            outer_source = result["outer"][seed][fold].get(arm)
            if not isinstance(inner_source, Mapping) or not isinstance(outer_source, Mapping):
                raise ValueError(f"Track D {arm} is missing a primary-seed inner or outer fit")
            inner_labels = np.asarray(inner_source["labels"], dtype=np.int64)
            inner[fold] = {
                "ids": [str(value) for value in inner_source["ids"]],
                "y": inner_labels.copy(), "labels": inner_labels.copy(),
                "logits": np.asarray(inner_source["logits"], dtype=np.float64),
            }
            outer_logits = np.asarray(outer_source["logits"], dtype=np.float64)
            ids = fold_ids[fold]
            if outer_logits.shape != (len(ids), 18):
                raise ValueError(f"Track D {arm} outer logits do not align with its canonical fold IDs")
            outer_labels = np.asarray([labels_by_id[row_id] for row_id in ids], dtype=np.int64)
            outer[fold] = {"ids": ids, "y": outer_labels, "labels": outer_labels.copy(), "logits": outer_logits}
            fit_artifacts = outer_source.get("fit_artifacts")
            if not isinstance(fit_artifacts, Mapping) or not fit_artifacts:
                raise ValueError(f"Track D {arm} outer fitter did not expose fit_artifacts")
            artifacts[f"outer_fold:{fold}"] = dict(fit_artifacts)
        output.append({
            "track": "D", "registry_id": arm, "provenance_voter": voter,
            "fit_artifacts": artifacts, "provenance_dag": dict(graph),
            "inner": inner, "outer": outer, "source_seed": seed, "eligible": True,
        })
    return output


def _model_path(models_dir: pathlib.Path, evaluator: str) -> pathlib.Path:
    aliases = {
        "qwen3-1.7b-base": ("Qwen3-1.7B-Base", "Qwen3-1.7B", "qwen3-1.7b-base"),
        "smollm2-1.7b": ("SmolLM2-1.7B", "smollm2-1.7b"),
    }
    for name in aliases.get(evaluator, (evaluator,)):
        candidate = models_dir / name
        if candidate.is_dir():
            return candidate
    return models_dir / aliases.get(evaluator, (evaluator,))[0]


def _load_b_scorer(context: dict[str, Any], *, require_gpu: bool) -> tuple[Any | None, Any | None, Any | None, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from whatsllm.experiments.r09 import track_b_condlik

    contracts = context["contracts"]
    selection = contracts.select_r09_device(
        preferred_gpu=4,
        fallback_cpu_threads=context["args"]["cpu_threads"],
        allow_cuda=not context["args"]["force_cpu"],
        require_threadpool_limit=True,
    )
    device = str(selection["device"])
    monitor = contracts.ContentionMonitor(gpu_id=4) if device.startswith("cuda") else None
    if require_gpu and not device.startswith("cuda"):
        return None, None, monitor, "GPU4_UNAVAILABLE"
    datasets = _ensure_data(context)
    p1 = datasets["p1"].copy()
    p1.attrs["r09_qwen_offline_allowance"] = bool(context["args"]["authorize_qwen_offline"])
    if not p1.attrs["r09_qwen_offline_allowance"]:
        return None, None, monitor, "QWEN_OFFLINE_AUTHORIZATION_DISABLED"
    model_path = _model_path(context["models_dir"], "qwen3-1.7b-base")
    if not model_path.is_dir():
        return None, None, monitor, "LOCAL_QWEN_SNAPSHOT_UNAVAILABLE"
    model_path = contracts.validate_artifact_path(model_path, "local_model_dir", project_root=context["project_root"])
    if monitor is not None:
        monitor.check_if_due(force=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype="auto",
    )
    model.eval()
    model.to(device)
    snapshot = pathlib.Path(model_path).name
    scorer = track_b_condlik.ConditionalLikelihoodScorer(model, tokenizer, snapshot_id=snapshot)
    if monitor is not None:
        monitor.in_flight = True
        monitor.check_if_due(force=True)
    context["b_context"] = {"scorer": scorer, "tokenizer": tokenizer, "device": device, "p1": p1}
    return scorer, tokenizer, monitor, device


def _production_stage(stage: str, context: dict[str, Any]) -> dict[str, Any]:
    """Run one registered production stage with its owning R09 module."""
    import numpy as np
    import pandas as pd

    contracts = context["contracts"]
    args = context["args"]
    predictors = context.setdefault("predictors", {})
    started = time.perf_counter()
    if stage == "replay":
        archive = _load_archive(context)
        return {"status": "COMPLETE", "anchor_count": len(archive.get("metrics", {})), "archive": archive}
    if stage == "track_a_extract":
        datasets = _ensure_data(context)
        rows = pd.concat([datasets["dev"], datasets["p1"], datasets["p2"]], ignore_index=True)
        rows.attrs["r09_qwen_offline_allowance"] = bool(args["authorize_qwen_offline"])
        if rows["id"].astype(str).duplicated().any():
            raise ValueError("extraction rows must have unique IDs")
        outputs: dict[str, Any] = {}
        recoverable: dict[str, Any] = {}
        for evaluator in args["evaluators"]:
            if evaluator == "qwen3-1.7b-base" and not args["authorize_qwen_offline"]:
                outputs[evaluator] = {"status": "SKIPPED", "reason_code": "QWEN_OFFLINE_AUTHORIZATION_DISABLED"}
                continue
            cache_root = context["runs_dir"] / "track_a_cache" / evaluator
            cache_root.mkdir(parents=True, exist_ok=True)
            cache_path = cache_root / f"{evaluator}_trajectory_cache.npz"
            manifest_path = cache_root / f"{evaluator}_trajectory_manifest.json"
            try:
                loaded = context["track_a"].load_reference_trajectory_cache(cache_path, manifest_path, project_root=context["project_root"])
                manifest_sha = contracts.hash_and_read_bytes(
                    manifest_path, "r09_manifest_json", project_root=context["project_root"],
                )[1]
                outputs[evaluator] = {
                    "status": "COMPLETE", "loaded": loaded,
                    "cache_path": cache_path, "manifest_path": manifest_path,
                    "cache_sha256": loaded["manifest"].get("cache_sha256"),
                    "manifest_sha256": manifest_sha,
                }
                continue
            except (OSError, ValueError, KeyError):
                if cache_path.exists() or manifest_path.exists():
                    cache_root = cache_root / f"attempt-{context['attempt_dir'].name}"
                    cache_root.mkdir(parents=True, exist_ok=True)
                    cache_path = cache_root / f"{evaluator}_trajectory_cache.npz"
                    manifest_path = cache_root / f"{evaluator}_trajectory_manifest.json"
            model_path = _model_path(context["models_dir"], evaluator)
            if not model_path.is_dir():
                outputs[evaluator] = {"status": "SKIPPED", "reason_code": "LOCAL_MODEL_SNAPSHOT_UNAVAILABLE"}
                continue
            model_path = contracts.validate_artifact_path(model_path, "local_model_dir", project_root=context["project_root"])
            selection = contracts.select_r09_device(
                preferred_gpu=4, fallback_cpu_threads=args["cpu_threads"],
                allow_cuda=not args["force_cpu"], require_threadpool_limit=True,
            )
            monitor = contracts.ContentionMonitor(gpu_id=4) if selection["device"].startswith("cuda") else None
            try:
                if monitor is not None:
                    monitor.check_if_due(force=True)
            except contracts.ComputeContentionError as error:
                outputs[evaluator] = {"status": "CAP_REFUSED", "reason_code": "GPU_CONTENTION_BEFORE_EXTRACTION"}
                recoverable[evaluator] = {"status": "CONTENT_STOPPED_NO_SHARD_SAVED", "gpu_status": error.status}
                continue
            row_arg = rows.copy()
            row_arg.attrs["r09_qwen_offline_allowance"] = bool(args["authorize_qwen_offline"])
            elapsed_start = time.perf_counter()
            try:
                extracted = context["track_a"].extract_reference_trajectory_cache(
                    model_path, row_arg, cache_root, evaluator_name=evaluator,
                    device=selection["device"], max_length=1024, contention_monitor=monitor,
                    project_root=context["project_root"], time_cap_seconds=args["max_extract_minutes"] * 60.0,
                )
            except (TimeoutError, contracts.ComputeContentionError) as error:
                error_status = getattr(error, "status", {})
                shards = getattr(error, "completed_shards", [])
                outputs[evaluator] = {
                    "status": "CAP_REFUSED",
                    "reason_code": str(error_status.get("code", "EXTRACTION_STOPPED")),
                    "elapsed_seconds": time.perf_counter() - elapsed_start,
                }
                recoverable[evaluator] = {
                    "status": error_status or {"code": "EXTRACTION_STOPPED"},
                    "completed_shards": [
                        {
                            key: (str(shard.get(key)) if isinstance(shard.get(key), pathlib.Path) else shard.get(key))
                            for key in ("shard_index", "cache_path", "manifest_path", "cache_sha256", "manifest_sha256", "start_row", "end_row")
                        }
                        for shard in shards if isinstance(shard, Mapping)
                    ],
                }
                continue
            elapsed = time.perf_counter() - elapsed_start
            peak_vram_bytes = 0
            if str(selection["device"]).startswith("cuda"):
                import torch
                peak_vram_bytes = int(torch.cuda.max_memory_allocated())
            if elapsed > args["max_extract_minutes"] * 60.0:
                outputs[evaluator] = {"status": "CAP_REFUSED", "reason_code": "EXTRACTION_STAGE_CAP", "elapsed_seconds": elapsed,
                                      "peak_vram_bytes": peak_vram_bytes, "vram_measurement": "torch.cuda.max_memory_allocated"}
            else:
                loaded = context["track_a"].load_reference_trajectory_cache(
                    extracted["cache_path"], extracted["manifest_path"], project_root=context["project_root"],
                )
                outputs[evaluator] = {"status": "COMPLETE", "loaded": loaded, **extracted, "elapsed_seconds": elapsed,
                                      "peak_vram_bytes": peak_vram_bytes,
                                      "vram_measurement": "torch.cuda.max_memory_allocated" if peak_vram_bytes else "CPU_or_CUDA_unavailable"}
        context["trajectory_caches"] = outputs
        peak_vram = max((int(value.get("peak_vram_bytes", 0)) for value in outputs.values()), default=0)
        measurements = sorted({str(value.get("vram_measurement")) for value in outputs.values() if value.get("vram_measurement")})
        stage_status = "CAP_REFUSED" if any(value.get("status") == "CAP_REFUSED" for value in outputs.values()) else "COMPLETE"
        cache_paths = {
            evaluator: {
                "cache_path": str(value["cache_path"]),
                "manifest_path": str(value["manifest_path"]),
                "cache_sha256": str(value.get("cache_sha256", value.get("loaded", {}).get("manifest", {}).get("cache_sha256", ""))),
                "manifest_sha256": str(value.get("manifest_sha256", "")),
            }
            for evaluator, value in outputs.items()
            if value.get("status") == "COMPLETE" and value.get("cache_path") is not None and value.get("manifest_path") is not None
        }
        json_outputs = ({"track_a_extract_recoverable": {"recoverable_status": recoverable}} if recoverable else {})
        return {"status": stage_status, "evaluators": {key: value.get("status") for key, value in outputs.items()},
                "elapsed_seconds": time.perf_counter() - started, "peak_vram_bytes": peak_vram,
                "vram_measurement": ",".join(measurements) if measurements else "not_measured",
                "trajectory_cache_paths": cache_paths, "recoverable_status": recoverable,
                "json_outputs": json_outputs}
    if stage == "track_c":
        _ensure_cache(context)
        track_c = context["track_c"]
        outputs: dict[str, Any] = {}
        stage_oof_outputs: dict[str, Any] = {}
        g_candidate_bundles: list[dict[str, Any]] = []
        for seed in args["seeds"]:
            result = track_c.run_track_c_cv(
                context["cache"]["arrays"], context["cache_rows"], d=args["pca_dim"], seed=seed,
                include_inner_pairs=True,
                artifact_dir=context["attempt_dir"] / "track_c" / f"seed-{seed}",
                project_root=context["project_root"],
            )
            outputs[str(seed)] = result
            for candidate in result.g_candidate_bundles.values():
                persisted_candidate = dict(candidate)
                persisted_candidate["source_seed"] = int(seed)
                g_candidate_bundles.append(persisted_candidate)
            for config_id, frame in result.outer_oof.items():
                name = f"{config_id}@seed-{seed}"
                if config_id == "R09-C04":
                    support_by_fold = {}
                    for fold, fold_diagnostics in result.diagnostics.get("outer", {}).items():
                        config_diagnostics = fold_diagnostics.get("split", {}).get("configs", {}).get(config_id, {})
                        if "mixture_supported_classes" in config_diagnostics:
                            support_by_fold[str(fold)] = int(config_diagnostics["mixture_supported_classes"])
                    frame.attrs["mixture_supported_classes_by_fold"] = support_by_fold
                predictors[name] = frame
                stage_oof_outputs[name] = frame
        context["track_c_results"] = outputs
        context["track_c_inner"] = {
            int(seed): result.inner_oof for seed, result in ((int(key), value) for key, value in outputs.items())
        }
        fit_outputs: dict[str, Any] = {}
        for seed, result in ((int(key), value) for key, value in outputs.items()):
            for pair_code, tables in result.inner_oof.items():
                for config_id in ("R09-C01", "R09-C02", "R09-C03", "R09-C04"):
                    frame = tables.get(config_id)
                    if frame is not None:
                        fit_outputs[f"track_c_inner_{config_id.removeprefix('R09-')}_seed{seed}_pair{pair_code}"] = _encode_nested_frame(
                            frame, context["datasets"]["dev"],
                        )
        return {"status": "COMPLETE", "seed_count": len(outputs), "elapsed_seconds": time.perf_counter() - started,
                "oof_outputs": stage_oof_outputs, "fit_outputs": fit_outputs,
                "g_candidate_bundles": g_candidate_bundles}
    if stage == "track_d":
        _ensure_cache(context)
        track_d = context["track_d"]
        rows = context["cache_rows"]
        archive = _load_archive(context)
        b8_members = archive.get("b8_voter_probs")
        b8_row_ids = None
        if b8_members is not None:
            b8_members = np.asarray(b8_members, dtype=np.float64)
            archive_dev = archive.get("dev")
            if not isinstance(archive_dev, pd.DataFrame) or "id" not in archive_dev.columns:
                raise ValueError("verified archived B8 members require the archived Dev ID sequence")
            b8_row_ids = archive_dev["id"].astype(str).tolist()
        limits = context["contracts"]._set_cpu_thread_limits(args["cpu_threads"], require_threadpool_limit=True)
        deadline = context["started_monotonic"] + args["max_total_hours"] * 3600.0
        def stop_check() -> bool:
            if time.monotonic() >= deadline:
                raise TimeoutError("R09 total-time cap reached at a safe fit boundary")
            return False
        result = _run_track_d_with_per_fit_cap(
            track_d,
            max_fit_seconds=args["max_fit_minutes"] * 60.0,
            run_args=(
                context["cache"]["arrays"], rows["model"].astype(str).to_numpy(),
                rows["prompt_key"].astype(str).to_numpy(), rows["source_group"].astype(str).to_numpy(),
                rows["row_pool"].astype(str).to_numpy(), rows["fold"].to_numpy(dtype=np.int64),
                rows["id"].astype(str).to_numpy(),
            ),
            run_kwargs={
                "b8_member_probabilities": b8_members,
                "b8_row_ids": b8_row_ids,
                "epochs": args["epochs"],
                "device": "cpu",
                "strict_frozen_counts": True,
                "run_no14b": True,
                "contention_monitor": None,
                "stop_check": stop_check,
            },
        )
        context["track_d_result"] = result
        context["track_d_inner"] = {
            int(seed): {int(fold): arms["R09-D04"] for fold, arms in fold_map.items()}
            for seed, fold_map in result["inner"].items()
        }
        dev = context["datasets"]["dev"]
        oof_outputs: dict[str, Any] = {}
        for seed, frames in result["oof_dataframes_by_seed"].items():
            for config_name, frame in frames.items():
                name = f"{config_name}@seed-{seed}"
                published = _stamp_oof_frame(frame, dev)
                published.attrs["backend"] = "cpu"
                predictors[name] = published
                oof_outputs[name] = published
        context["track_d_oof"] = oof_outputs
        fit_outputs = {
            f"track_d_inner_D04_seed{seed}_outer{fold}": _encode_nested_bundle(bundle, dev)
            for seed, folds in context["track_d_inner"].items()
            for fold, bundle in folds.items()
        }
        for seed, fold_map in result["inner"].items():
            for outer_fold, arms in fold_map.items():
                for arm, bundle in arms.items():
                    for directed in bundle.get("directed_slices", []):
                        target_fold = int(directed["target_fold"])
                        pair_code = track_d.exclusion_pair_code(int(outer_fold), target_fold)
                        ids = [str(value) for value in directed["ids"]]
                        id_index = {str(value): index for index, value in enumerate(dev["id"].astype(str).tolist())}
                        fit_outputs[
                            f"track_d_pair_{arm}_seed{seed}_outer{outer_fold}_pair{pair_code}_target{target_fold}"
                        ] = {
                            "dev_indices": np.asarray([id_index[row_id] for row_id in ids], dtype=np.int64),
                            "logits_fp64": np.asarray(directed["logits"], dtype=np.float64),
                        }
        json_outputs: dict[str, Any] = {}
        for voter, graph in result.get("provenance_dag_by_voter", {}).items():
            json_outputs[f"track_d_voter_dag_{voter}"] = _sanitize_provenance_dag_for_json(graph)
        for seed, fold_map in result["outer"].items():
            for fold, arms in fold_map.items():
                for arm, fit in arms.items():
                    if fit.get("fit_artifacts"):
                        json_outputs[f"track_d_fit_artifacts_{arm}_seed{seed}_outer{fold}"] = dict(fit["fit_artifacts"])
                    graph = fit.get("fit_provenance_dag")
                    if graph is not None:
                        json_outputs[f"track_d_fit_dag_{arm}_seed{seed}_outer{fold}"] = _sanitize_provenance_dag_for_json(graph)
        context["track_d_lineage"] = json_outputs
        g_candidate_bundles = _build_track_d_g_candidate_bundles(result, dev, track_d)
        return {"status": "COMPLETE", "elapsed_seconds": time.perf_counter() - started,
                "device": "cpu", "backend": "cpu", "scope_tag": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE, "oof_outputs": dict(oof_outputs),
                "fit_outputs": fit_outputs, "json_outputs": json_outputs,
                "g_candidate_bundles": g_candidate_bundles}
    if stage == "track_a":
        _ensure_data(context)
        _ensure_cache(context)
        track_a = context["track_a"]
        trajectory_state = context.get("trajectory_caches", {})
        needed = [name for name in args["evaluators"] if trajectory_state.get(name, {}).get("status") == "COMPLETE"]
        if not needed:
            return {"status": "UNAVAILABLE", "reason_code": "NO_VERIFIED_TRAJECTORY_CACHE"}
        records_by_evaluator: dict[str, dict[str, Any]] = {}
        for evaluator in needed:
            loaded = trajectory_state[evaluator].get("loaded")
            if loaded is None:
                loaded = track_a.load_reference_trajectory_cache(
                    trajectory_state[evaluator]["cache_path"], trajectory_state[evaluator]["manifest_path"],
                    project_root=context["project_root"],
                )
            records_by_evaluator[evaluator] = {str(row["doc_id"]): row for row in loaded["records"]}
        if "qwen3-1.7b-base" not in records_by_evaluator:
            context["backend_log"].append({"stage": "track_a", "status": "SMOLLM_ONLY", "backend": "smollm2-1.7b"})
            combined = [records_by_evaluator["smollm2-1.7b"][row_id] for row_id in sorted(records_by_evaluator["smollm2-1.7b"])]
        elif "smollm2-1.7b" in records_by_evaluator:
            combined = track_a.combine_evaluator_trajectory_records(records_by_evaluator["qwen3-1.7b-base"], records_by_evaluator["smollm2-1.7b"])
        else:
            combined = [records_by_evaluator["qwen3-1.7b-base"][row_id] for row_id in sorted(records_by_evaluator["qwen3-1.7b-base"])]
        trajectory_cache = {str(record["doc_id"]): record for record in combined}
        frame = context["cache_rows"].copy()
        frame["model"] = frame["label"].astype(str)
        frame["source_group"] = frame["source_group"].astype(str)
        dev = context["datasets"]["dev"]
        anchor = _load_archive(context)
        b8 = np.asarray(anchor["probabilities"]["B8"], dtype=np.float64)
        b8_ids = anchor["dev"]["id"].astype(str).tolist()
        b8_lookup = {row_id: b8[index] for index, row_id in enumerate(b8_ids)}
        oof_parts: dict[str, list[Any]] = {}
        nested_parts: dict[str, dict[int, Any]] = {}
        g_outer_fits: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in ("A02", "A03", "A04", "A05")}
        g_pair_fits: dict[str, dict[tuple[int, int], dict[str, Any]]] = {arm: {} for arm in ("A02", "A03", "A04", "A05")}
        arms = ("A01", "A02", "A03", "A04", "A05", "A05_PERMUTED", "A06")
        for seed in args["seeds"]:
            for fold in range(5):
                validation = dev.loc[dev["fold"].astype(int).eq(fold)].copy()
                train = frame.loc[~((frame["source_group"].astype(str) == "official") & frame["fold"].astype(int).eq(fold))].copy()
                validation_ids = validation["id"].astype(str).tolist()
                base_by_id = validation.set_index(validation["id"].astype(str), drop=False)
                for arm in arms:
                    lineage_kwargs = (
                        {"_provenance_excluded_folds": (fold,), "_provenance_fold_column": "fold"}
                        if seed == DEFAULT_SEEDS[0] and arm in g_outer_fits else {}
                    )
                    result = track_a.fit_predict_track_a_split(
                        train, validation, trajectory_cache, arm=arm, seed=seed, fold=fold,
                        b8_probabilities=np.vstack([b8_lookup[row_id] for row_id in validation_ids]) if arm == "A06" else None,
                        **lineage_kwargs,
                    )
                    if lineage_kwargs:
                        g_outer_fits[arm][fold] = result
                    output_name = f"R09-{arm}@seed-{seed}"
                    main_name = output_name.replace("-A05_PERMUTED", "-A05_permuted")
                    main_probs = result["probabilities"]
                    main_logits = result["logits"]
                    oof_parts.setdefault(main_name, []).append(_make_oof_frame(
                        validation, ids=result["val_ids"], labels=result["y_true"], probabilities=main_probs,
                        logits=main_logits, fold_by_id={row_id: fold for row_id in validation_ids},
                    ))
                    if arm == "A06":
                        for readout, probs_key, logits_key in (
                            ("", "overlay_probabilities", "overlay_logits"),
                            ("_tail_disabled", "tail_disabled_overlay_probabilities", "tail_disabled_overlay_logits"),
                            ("_edge_permuted", "edge_permuted_overlay_probabilities", "edge_permuted_overlay_logits"),
                        ):
                            if probs_key in result and logits_key in result:
                                oof_parts.setdefault(f"R09-A06{readout}__B8_overlay@seed-{seed}", []).append(_make_oof_frame(
                                    validation, ids=result["val_ids"], labels=result["y_true"],
                                    probabilities=result[probs_key], logits=result[logits_key],
                                    fold_by_id={row_id: fold for row_id in validation_ids},
                                ))
                        for readout, logits_key in (
                            ("tail_disabled", "tail_disabled_logits"),
                            ("permuted", "edge_permuted_logits"),
                        ):
                            if logits_key in result:
                                logits = np.asarray(result[logits_key], dtype=np.float64)
                                shifted = logits - np.max(logits, axis=1, keepdims=True)
                                probabilities = np.exp(shifted)
                                probabilities /= probabilities.sum(axis=1, keepdims=True, dtype=np.float64)
                                oof_parts.setdefault(f"R09-A06_{readout}@seed-{seed}", []).append(_make_oof_frame(
                                    validation, ids=result["val_ids"], labels=result["y_true"],
                                    probabilities=probabilities, logits=logits,
                                    fold_by_id={row_id: fold for row_id in validation_ids},
                                ))
            if seed == 20261207:
                for left in range(5):
                    for right in range(left + 1, 5):
                        pair_code = context["track_d"].exclusion_pair_code(left, right)
                        validation = dev.loc[dev["fold"].astype(int).isin((left, right))].copy()
                        train = frame.loc[~((frame["source_group"].astype(str) == "official") & frame["fold"].astype(int).isin((left, right)))].copy()
                        nested_parts[pair_code] = {}
                        for arm in ("A02", "A03", "A04", "A05"):
                            excluded_pair = (left, right)
                            result = track_a.fit_predict_track_a_split(
                                train, validation, trajectory_cache, arm=arm, seed=seed, fold=pair_code,
                                _provenance_excluded_folds=excluded_pair, _provenance_fold_column="fold",
                            )
                            g_pair_fits[arm][excluded_pair] = result
                            nested_parts[pair_code][arm] = _make_oof_frame(
                                validation, ids=result["val_ids"], labels=result["y_true"],
                                probabilities=result["probabilities"], logits=result["logits"],
                                fold_by_id={row_id: int(dev.set_index(dev["id"].astype(str)).loc[row_id, "fold"]) for row_id in result["val_ids"]},
                            )
        for name, parts in oof_parts.items():
            predictors[name] = pd.concat(parts, ignore_index=True).sort_values("id", kind="mergesort").reset_index(drop=True)
            predictors[name].attrs["backend"] = "cpu"
        stage_oof_outputs = {name: predictors[name] for name in oof_parts}
        context["track_a_inner"] = nested_parts
        context["track_a_frame"] = frame
        fit_outputs = {
            f"track_a_inner_{arm}_pair{pair_code}": _encode_nested_frame(arms[arm], dev)
            for pair_code, arms in nested_parts.items()
            for arm in ("A02", "A03", "A04", "A05") if arm in arms
        }
        fold_by_id = dict(zip(dev["id"].astype(str), dev["fold"].astype(int), strict=True))
        g_candidate_bundles = (
            _build_track_a_g_candidate_bundles(
                g_outer_fits, g_pair_fits, fold_by_id=fold_by_id,
                seed=DEFAULT_SEEDS[0], track_d=context["track_d"],
            )
            if all(len(g_outer_fits[arm]) == 5 and len(g_pair_fits[arm]) == 10 for arm in g_outer_fits)
            else []
        )
        return {"status": "COMPLETE", "seed_count": len(args["seeds"]), "elapsed_seconds": time.perf_counter() - started,
                "oof_outputs": stage_oof_outputs, "fit_outputs": fit_outputs,
                "g_candidate_bundles": g_candidate_bundles}
    if stage == "track_b_pilot":
        try:
            scorer, tokenizer, monitor, device = _load_b_scorer(context, require_gpu=True)
        except contracts.ComputeContentionError as error:
            _release_cuda_cache(context)
            context["track_b_pilot_result"] = {
                "status": "PILOT_STOPPED", "passed": False, "reason_code": "GPU_CONTENTION",
            }
            return {"status": "PILOT_STOPPED", "pilot_status": "PILOT_STOPPED",
                    "reason_code": "GPU_CONTENTION", "gpu_status": error.status,
                    "elapsed_seconds": time.perf_counter() - started}
        if scorer is None:
            return {"status": "PILOT_STOPPED", "reason_code": device, "elapsed_seconds": time.perf_counter() - started}
        _ensure_cache(context)
        embedding_fn = _embedding_lookup_fn(_modernbert_l100_lookup(context["cache"]["arrays"], context["cache_rows"]))
        try:
            result = context["track_b"].run_track_b_pilot_gate(
                context["b_context"]["p1"], scorer, tokenizer=tokenizer, embedding_fn=embedding_fn,
                contention_monitor=monitor,
                time_cap_seconds=min(30.0 * 60.0, args["max_extract_minutes"] * 60.0),
                expected_outer_targets=900, inner_slice_targets=3600, seed=20261207,
            )
        except contracts.ComputeContentionError as error:
            result = {"status": "PILOT_STOPPED", "reason_code": "GPU_CONTENTION", "gpu_status": error.status}
        finally:
            scorer = tokenizer = monitor = embedding_fn = None
            _release_cuda_cache(context)
        context["track_b_pilot_result"] = result
        status = result.get("status", "PILOT_STOPPED")
        return {"status": "COMPLETE" if status == "PILOT_PASSED" else "PILOT_STOPPED",
                "pilot_status": status, "elapsed_seconds": time.perf_counter() - started,
                "device": device, "backend": "cuda:4"}
    if stage == "track_b":
        pilot = context.get("track_b_pilot_result")
        if not isinstance(pilot, Mapping) or pilot.get("status") != "PILOT_PASSED" or not pilot.get("passed", False):
            return {"status": "PILOT_STOPPED", "reason_code": "PILOT_GATE_NOT_PASSED"}
        try:
            scorer, tokenizer, monitor, device = _load_b_scorer(context, require_gpu=True)
        except contracts.ComputeContentionError as error:
            _release_cuda_cache(context)
            return {"status": "CAP_REFUSED", "reason_code": "GPU_CONTENTION",
                    "gpu_status": error.status, "elapsed_seconds": time.perf_counter() - started}
        if scorer is None:
            return {"status": "CAP_REFUSED", "reason_code": device}
        datasets = _ensure_data(context)
        _ensure_cache(context)
        embedding_fn = _embedding_lookup_fn(_modernbert_l100_lookup(context["cache"]["arrays"], context["cache_rows"]))
        try:
            result = context["track_b"].run_track_b_cv(
                datasets["dev"], datasets["p1"], scorer, tokenizer=tokenizer, embedding_fn=embedding_fn,
                contention_monitor=monitor, output_dir=str(context["attempt_dir"] / "track_b"),
                project_root=str(context["project_root"]), outer_stage_cap_seconds=min(30.0 * 60.0, args["max_fit_minutes"] * 60.0),
                pilot_time_cap_seconds=min(30.0 * 60.0, args["max_fit_minutes"] * 60.0), seed=20261207,
            )
        except contracts.ComputeContentionError as error:
            result = {"status": "CAP_REFUSED", "reason_code": "GPU_CONTENTION", "gpu_status": error.status}
        finally:
            scorer = tokenizer = monitor = embedding_fn = None
            _release_cuda_cache(context)
        oof_outputs: dict[str, Any] = {}
        if result.get("status") == "COMPLETE":
            records = result["records"]
            ids = [str(row["target_id"]) for row in records]
            labels = [str(row["label"]) for row in records]
            for arm in ("b01", "b02", "b03", "no_reference"):
                probs = np.asarray([[row[f"{arm}_p_{index:02d}"] for index in range(18)] for row in records], dtype=np.float64)
                name = "R09-" + {"b01": "B01", "b02": "B02", "b03": "B03", "no_reference": "B_no_reference"}[arm]
                oof_outputs[name] = _make_oof_frame(datasets["dev"], ids=ids, labels=labels, probabilities=probs)
                oof_outputs[name].attrs["backend"] = "qwen3-1.7b-base"
                predictors[name] = oof_outputs[name]
        return {"status": result.get("status", "PILOT_STOPPED"), "targets_scored": result.get("targets_scored", 0),
                "elapsed_seconds": time.perf_counter() - started, "device": device, "backend": "cuda:4",
                "oof_outputs": oof_outputs}
    if stage == "g_r09":
        datasets = _ensure_data(context)
        candidates = _assemble_g_candidate_bundles(context)
        if not candidates:
            return {"status": "UNAVAILABLE", "reason_code": "AUTHENTIC_TRACK_A_C_LINEAGE_UNAVAILABLE",
                    "provenance_dag_verified": False}
        tracks = {str(item.get("track", "")).upper() for item in candidates if isinstance(item, Mapping)}
        if not {"A", "C", "D"}.issubset(tracks):
            return {"status": "UNAVAILABLE", "reason_code": "AUTHENTIC_TRACK_A_C_LINEAGE_UNAVAILABLE",
                    "provenance_dag_verified": False}
        dev = datasets["dev"]
        outer_ids = {
            fold: dev.loc[dev["fold"].astype(int).eq(fold), "id"].astype(str).sort_values(kind="mergesort").tolist()
            for fold in range(5)
        }
        outer_labels = {
            fold: dev.set_index(dev["id"].astype(str)).loc[outer_ids[fold], "model"].astype(str).tolist()
            for fold in range(5)
        }
        result = context["track_d"].run_g_r09_panel(
            candidates, outer_ids, outer_labels_by_fold=outer_labels,
            official_labels_by_id=dict(zip(dev["id"].astype(str), dev["model"].astype(str), strict=True)),
            external_fit_ids=context["datasets"]["p1"]["id"].astype(str).tolist() + context["datasets"]["p2"]["id"].astype(str).tolist(),
            expected_inner_rows=720,
        )
        if not bool(result.get("provenance_dag_verified")):
            raise ValueError("Track D G panel returned an unverified provenance DAG")
        context["g_r09_result"] = result
        outputs: dict[str, list[Any]] = {}
        panel_name = str(result.get("panel_name", "G_r09"))
        candidate_by_id = {str(item["registry_id"]): item for item in candidates}
        selected_arms_by_fold: dict[str, Any] = {}
        for fold, bundle in result["folds"].items():
            fold_key = str(int(fold))
            selected_ids = [str(value) for value in bundle.get("registry_ids", [])]
            selected_arms_by_fold[fold_key] = {
                "registry_ids": selected_ids,
                "best_single_registry_id": str(bundle.get("best_single_registry_id", "")),
            }
            ids = outer_ids[int(fold)]
            labels = outer_labels[int(fold)]
            for suffix, key in (
                ("raw", f"{panel_name}_raw"), ("temp", f"{panel_name}_temp"),
                ("best_single", "best_single_temp"),
            ):
                name = f"{panel_name}_{suffix}"
                outputs.setdefault(name, []).append(_make_oof_frame(dev, ids=ids, labels=labels, probabilities=bundle[key]))
            expected_loo_tracks = {
                str(candidate_by_id[registry_id]["track"]).upper() for registry_id in selected_ids
            }
            observed_loo_tracks: set[str] = set()
            for voter, probs in bundle["loo_temp"].items():
                candidate = candidate_by_id.get(str(voter))
                if candidate is None:
                    raise ValueError(f"G_r09 LOO voter {voter!r} lacks a registered candidate track")
                track = str(candidate["track"]).upper()
                if track in observed_loo_tracks:
                    raise ValueError(f"G_r09 selected multiple LOO voters from Track {track} in one fold")
                observed_loo_tracks.add(track)
                name = f"{panel_name}_temp__LOO_track_{track}"
                outputs.setdefault(name, []).append(_make_oof_frame(dev, ids=ids, labels=labels, probabilities=probs))
            if observed_loo_tracks != expected_loo_tracks:
                raise ValueError("G_r09 LOO outputs do not cover each selected track in the outer fold")
        oof_outputs = {}
        for name, parts in outputs.items():
            oof_outputs[name] = pd.concat(parts, ignore_index=True).sort_values("id", kind="mergesort").reset_index(drop=True)
            predictors[name] = oof_outputs[name]
        merged_graph = _sanitize_provenance_dag_for_json(result["provenance_dag"])
        json_outputs = {
            "g_r09_provenance_dag": {
                "panel_name": panel_name,
                "selected_arms_by_fold": selected_arms_by_fold,
                "provenance_dag_verified": True,
                "provenance_dag": merged_graph,
                "scope_tag": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE,
            },
        }
        return {"status": "COMPLETE", "panel_name": result.get("panel_name"), "roster_size": result.get("roster_size"),
                "provenance_dag_verified": bool(result.get("provenance_dag_verified")),
                "elapsed_seconds": time.perf_counter() - started, "oof_outputs": oof_outputs,
                "json_outputs": json_outputs}
    if stage == "eval":
        datasets = _ensure_data(context)
        archive = _load_archive(context)
        inventory = discover_verified_oof_inventory(context["project_root"], context["runs_dir"], contracts_module=contracts)
        for name, frame in inventory["predictors"].items():
            predictors.setdefault(name, frame)
        context["oof_inventory_sha256"] = inventory["sha256"]
        run_name = context["attempt_dir"].name
        output_dir = context["research_dir"] / "aggregates" / run_name
        output = context["evaluate"].evaluate_r09_run(
            predictors, project_root=context["project_root"], output_dir=output_dir,
            registry=(context["registry"], context["registry_sha256"]), reference=datasets["dev"],
            expected_n=900, archived_replay=archive, b8_voter_probs=archive.get("b8_voter_probs"),
            backend_log=context.get("backend_log", []), cache_digests=context.get("cache_digests", {}),
            oof_inventory_sha256=inventory["sha256"],
            resource_ledger_path=context["resource_ledger_path"],
        )
        context["evaluation_result"] = output
        return {"status": "COMPLETE", "elapsed_seconds": time.perf_counter() - started,
                "aggregate_sha256": output.get("aggregate_sha256", {}),
                "complete_predictor_count": output["report"].get("complete_predictor_count", 0)}
    raise ValueError(f"stage is not wired: {stage}")


def run_pipeline(
    *,
    project_dir: str | pathlib.Path = ".",
    cache_dir: str | pathlib.Path = "runs/NTL-R07/frozen_embeddings_v2",
    models_dir: str | pathlib.Path = "../models",
    runs_dir: str | pathlib.Path = "runs/NTL-R09",
    research_dir: str | pathlib.Path = "research/NTL-R09",
    stages: str | Sequence[str] = STAGE_ORDER,
    evaluators: str | Sequence[str] = DEFAULT_EVALUATORS,
    authorize_qwen_offline: bool = False,
    preferred_gpu: int = 4,
    cpu_threads: int = 16,
    force_cpu: bool = False,
    seeds: str | Sequence[int] = DEFAULT_SEEDS,
    epochs: int = 45,
    pca_dim: int = 48,
    skip_completed: bool = False,
    max_fit_minutes: float = 20.0,
    max_extract_minutes: float = 30.0,
    max_total_hours: float = 10.0,
    stage_handlers: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None,
    registry: Mapping[str, Any] | None = None,
    registry_path: str | pathlib.Path = "research/NTL-R09/EXPERIMENT_REGISTRY.json",
    cache_digests: Mapping[str, Any] | None = None,
    reference_data: Mapping[str, Any] | None = None,
    archive: Mapping[str, Any] | None = None,
    oof_inventory_sha256: str | None = None,
) -> dict[str, Any]:
    """Run selected stages with immutable checkpoints and verified resume keys."""
    thread_count = _configure_cpu_threads(cpu_threads)
    selected = _stage_list(stages)
    evaluator_values = _csv_values(evaluators, str, name="--evaluators") if isinstance(evaluators, str) else tuple(evaluators)
    if set(evaluator_values) - set(DEFAULT_EVALUATORS):
        raise ValueError("--evaluators supports qwen3-1.7b-base and smollm2-1.7b only")
    seed_values = _csv_values(seeds, int, name="--seeds") if isinstance(seeds, str) else tuple(int(value) for value in seeds)
    if set(seed_values) - set(DEFAULT_SEEDS):
        raise ValueError("--seeds must use the frozen 20261207 and 20261208 pair")
    if not 1 <= thread_count <= 16 or not 1 <= int(epochs) <= 45 or int(pca_dim) != 48:
        raise ValueError("R09 CPU threads, epochs, or PCA dimension violate the frozen run contract")
    if min(float(max_fit_minutes), float(max_extract_minutes), float(max_total_hours)) <= 0.0:
        raise ValueError("all stage caps must be positive")
    root = pathlib.Path(project_dir).expanduser().resolve(strict=True)
    runs_path = _resolve_under(root, runs_dir, root / "runs/NTL-R09", label="--runs-dir")
    research_path = _resolve_under(root, research_dir, root / "research/NTL-R09", label="--research-dir")
    cache_path = pathlib.Path(cache_dir).expanduser()
    if not cache_path.is_absolute():
        cache_path = root / cache_path
    models_path = pathlib.Path(models_dir).expanduser()
    if not models_path.is_absolute():
        models_path = root / models_path
    models_path = pathlib.Path(os.path.abspath(os.fspath(models_path)))
    if sys.platform == "darwin" and stage_handlers is None and any(stage not in {"replay", "eval"} for stage in selected):
        raise PermissionError("R09 fitting and batch extraction run only on the approved remote host")
    # Numerical imports occur only after the thread environment has been set.
    from whatsllm.experiments.r09 import contracts
    contracts._set_cpu_thread_limits(thread_count, require_threadpool_limit=stage_handlers is None and any(stage not in {"replay", "eval"} for stage in selected))
    if registry is None:
        registry_value, registry_sha = contracts.load_r09_registry(registry_path, project_root=root)
    else:
        registry_value = dict(registry)
        registry_sha = _sha256_json(registry_value)
    attempt_dir = contracts.allocate_attempt_dir(runs_path, prefix="run", project_root=root)
    resource_ledger_path = runs_path / "resource_ledger.json"
    initial_inventory = discover_verified_oof_inventory(root, runs_path, contracts_module=contracts)
    if oof_inventory_sha256 is not None and str(oof_inventory_sha256) != initial_inventory["sha256"]:
        raise ValueError("supplied verified OOF inventory SHA-256 does not match the discovered inventory")
    initial_inventory_sha = initial_inventory["sha256"]
    data_value = dict(reference_data) if reference_data is not None else None
    resolved_cache_digests = dict(cache_digests or {})
    if stage_handlers is None and any(stage in {"track_a", "track_a_extract", "track_b_pilot", "track_b", "track_c", "track_d", "g_r09"} for stage in selected):
        if data_value is None:
            data_value = contracts.verify_split_and_admission_r09(root)
        if not resolved_cache_digests:
            cache_check = contracts.verify_and_load_r07_cache(cache_path, project_root=root, reference_data=data_value)
            resolved_cache_digests = dict(cache_check["sha256"])
    context: dict[str, Any] = {
        "project_root": root,
        "runs_dir": runs_path,
        "research_dir": research_path,
        "cache_dir": cache_path,
        "models_dir": models_path,
        "attempt_dir": attempt_dir,
        "resource_ledger_path": resource_ledger_path,
        "args": {
            "stages": selected, "evaluators": evaluator_values, "authorize_qwen_offline": bool(authorize_qwen_offline),
            "preferred_gpu": int(preferred_gpu), "cpu_threads": thread_count, "force_cpu": bool(force_cpu),
            "seeds": seed_values, "epochs": int(epochs), "pca_dim": int(pca_dim),
            "skip_completed": bool(skip_completed), "max_fit_minutes": float(max_fit_minutes),
            "max_extract_minutes": float(max_extract_minutes), "max_total_hours": float(max_total_hours),
        },
        "contracts": contracts,
        "registry": registry_value,
        "registry_sha256": registry_sha,
        "datasets": data_value,
        "archive": dict(archive) if archive is not None else None,
        "cache_digests": resolved_cache_digests,
        "oof_inventory_sha256": initial_inventory_sha,
        "backend_log": [],
        "predictors": {},
        "started_monotonic": time.monotonic(),
    }
    context["pd"] = None
    context["evaluate"] = None
    context["track_a"] = None
    context["track_b"] = None
    context["track_c"] = None
    context["track_d"] = None
    if stage_handlers is None:
        import pandas as pd
        from whatsllm.experiments.r09 import evaluate, track_a_dynamics, track_b_condlik, track_c_generative, track_d_convergence
        context.update({"pd": pd, "evaluate": evaluate, "track_a": track_a_dynamics,
                        "track_b": track_b_condlik, "track_c": track_c_generative, "track_d": track_d_convergence})
    else:
        # The injected path is reserved for offline deterministic adapters.
        import pandas as pd
        context["pd"] = pd
    handlers = dict(stage_handlers or {})
    all_artifacts: list[dict[str, Any]] = []
    stage_records: list[dict[str, Any]] = []
    started = time.monotonic()
    contracts.record_resource_event(resource_ledger_path, {
        "event": "run_started", "attempt_id": attempt_dir.name, "stages": list(selected),
        "cpu_threads": thread_count, "authorize_qwen_offline": bool(authorize_qwen_offline),
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }, project_root=root)
    base_bindings = {
        "cache_digests": resolved_cache_digests,
        "split_sha256": SPLIT_SHA256,
        "registry_sha256": registry_sha,
        "evaluator_version": EVALUATOR_VERSION,
    }
    for stage in selected:
        elapsed_total = time.monotonic() - started
        if elapsed_total >= float(max_total_hours) * 3600.0:
            stage_result: dict[str, Any] = {"status": "CAP_REFUSED", "reason_code": "TOTAL_TIME_CAP"}
            stage_records.append({"stage": stage, **_safe_stage_summary(stage_result)})
            break
        resumed = None
        stage_bindings = _stage_bindings(
            stage, base=base_bindings, args=context["args"], models_dir=models_path,
            oof_inventory_sha256=discover_verified_oof_inventory(root, runs_path, contracts_module=contracts)["sha256"],
            upstream_stage_sha256=_upstream_stage_manifests(
                stage, runs_dir=runs_path, project_root=root, contracts=contracts,
            ),
        )
        if skip_completed:
            resumed = _find_completed_stage(stage, runs_dir=runs_path, project_root=root,
                                            expected_bindings=stage_bindings, contracts=contracts)
        stage_started = time.monotonic()
        stage_dir = attempt_dir / "stages" / stage
        stage_dir.mkdir(parents=True, exist_ok=True)
        if resumed is not None:
            previous_manifest, resumed_frames = resumed
            context["predictors"].update({key: value for key, value in resumed_frames.items()})
            stage_result = {**previous_manifest.get("summary", {}), "status": previous_manifest["status"], "resumed": True}
            if stage == "track_b_pilot":
                pilot_status = str(stage_result.get("pilot_status", "PILOT_STOPPED"))
                context["track_b_pilot_result"] = {"status": pilot_status, "passed": pilot_status == "PILOT_PASSED"}
            artifact_records = list(previous_manifest.get("artifacts", []))
            if stage in {"track_a", "track_c", "track_d"}:
                _restore_nested_artifacts(stage, artifact_records, context)
            _restore_json_artifacts(artifact_records, context)
            if stage == "track_a_extract":
                for evaluator, record in stage_result.get("trajectory_cache_paths", {}).items():
                    loaded = context["track_a"].load_reference_trajectory_cache(
                        record["cache_path"], record["manifest_path"], project_root=root,
                    )
                    context.setdefault("trajectory_caches", {})[evaluator] = {
                        "status": "COMPLETE", "loaded": loaded,
                        "cache_path": pathlib.Path(record["cache_path"]),
                        "manifest_path": pathlib.Path(record["manifest_path"]),
                        "cache_sha256": record["cache_sha256"],
                        "manifest_sha256": record["manifest_sha256"],
                    }
        else:
            if stage == "eval" and stage_handlers is not None:
                inventory = discover_verified_oof_inventory(root, runs_path, contracts_module=contracts)
                context["predictors"].update(inventory["predictors"])
                context["oof_inventory_sha256"] = inventory["sha256"]
            try:
                if stage in handlers:
                    stage_result = handlers[stage](context)
                elif stage_handlers is not None:
                    raise ValueError(f"no injected handler provided for stage {stage!r}")
                else:
                    stage_result = _production_stage(stage, context)
            except TimeoutError:
                stage_result = {
                    "status": "CAP_REFUSED",
                    "reason_code": "STAGE_TIMEOUT",
                    "recoverable_status": "Stopped at a safe timeout boundary",
                }
            if not isinstance(stage_result, Mapping):
                stage_result = {"status": "COMPLETE", "result_type": type(stage_result).__name__}
            stage_result = dict(stage_result)
            candidate_bundles = stage_result.get("g_candidate_bundles")
            if candidate_bundles is not None:
                candidate_fit_outputs, candidate_json_outputs = _encode_g_candidate_artifacts(stage, candidate_bundles)
                merged_fit_outputs = dict(stage_result.get("fit_outputs", {}))
                merged_json_outputs = dict(stage_result.get("json_outputs", {}))
                for name, value in candidate_fit_outputs.items():
                    if name in merged_fit_outputs:
                        raise ValueError(f"duplicate G candidate array artifact name: {name}")
                    merged_fit_outputs[name] = value
                for name, value in candidate_json_outputs.items():
                    if name in merged_json_outputs:
                        raise ValueError(f"duplicate G candidate metadata artifact name: {name}")
                    merged_json_outputs[name] = value
                stage_result["fit_outputs"] = merged_fit_outputs
                stage_result["json_outputs"] = merged_json_outputs
            artifact_records = []
            oof_outputs = stage_result.get("oof_outputs", {})
            if isinstance(oof_outputs, Mapping):
                for name, frame in oof_outputs.items():
                    if not isinstance(frame, pd.DataFrame):
                        continue
                    safe_name = str(name).replace("/", "_").replace("\\", "_")
                    output_path = stage_dir / "oof" / f"{safe_name}.parquet"
                    reference = context["datasets"]["dev"] if context.get("datasets") is not None else frame
                    frame = _stamp_oof_frame(frame, reference)
                    digest = contracts.write_immutable_parquet(output_path, frame, "r09_oof_parquet", project_root=root)
                    record = {"name": str(name), "path": str(output_path), "role": "r09_oof_parquet", "sha256": digest}
                    artifact_records.append(record)
                    context["predictors"][str(name)] = frame
                    all_artifacts.append(record)
            fit_outputs = stage_result.get("fit_outputs", {})
            if isinstance(fit_outputs, Mapping):
                for name, arrays in fit_outputs.items():
                    safe_name = str(name).replace("/", "_").replace("\\", "_")
                    output_path = stage_dir / "nested" / f"{safe_name}.npz"
                    digest = contracts.write_immutable_npz(
                        output_path, arrays, "r09_fit_npz", project_root=root,
                    )
                    artifact_records.append({
                        "name": str(name), "path": str(output_path),
                        "role": "r09_fit_npz", "sha256": digest,
                    })
            json_outputs = stage_result.get("json_outputs", {})
            if isinstance(json_outputs, Mapping):
                for name, payload in json_outputs.items():
                    safe_name = str(name).replace("/", "_").replace("\\", "_")
                    output_path = stage_dir / "lineage" / f"{safe_name}.json"
                    digest = contracts.write_immutable_json(
                        output_path,
                        {"scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                         "payload": payload},
                        "r09_manifest_json", project_root=root,
                    )
                    artifact_records.append({
                        "name": str(name), "path": str(output_path),
                        "role": "r09_manifest_json", "sha256": digest,
                    })
                    context.setdefault("stage_json_artifacts", {})[str(name)] = payload
                    if str(name).startswith("track_d_"):
                        context.setdefault("track_d_lineage", {})[str(name)] = payload
                if json_outputs:
                    stage_result.setdefault("lineage_sha256", _sha256_json(json_outputs))
            artifact_records, _loaded_frames = _verify_artifact_records(artifact_records, project_root=root, contracts=contracts)
            status = str(stage_result.get("status", "COMPLETE"))
            has_oof = any(item.get("role") == "r09_oof_parquet" for item in artifact_records)
            manifest = {
                "schema_version": "ntl_r09_stage_manifest_v1",
                "stage": stage,
                "status": status,
                "attempt_id": attempt_dir.name,
                "bindings": dict(stage_bindings),
                "verified_oof_inventory_sha256": _artifact_inventory_digest(artifact_records),
                "artifacts": artifact_records,
                "summary": _safe_stage_summary(stage_result),
                "elapsed_seconds": float(time.monotonic() - stage_started),
                "scope_tag": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                "raw_text_emitted": False,
                "row_level_oof_emitted": has_oof,
                "row_level_oof_or_labels_emitted": has_oof,
            }
            contracts.write_immutable_json(stage_dir / "stage_manifest.json", manifest, "r09_manifest_json", project_root=root)
        stage_elapsed = max(0.0, time.monotonic() - stage_started)
        stage_status = str(stage_result.get("status", "COMPLETE"))
        stage_records.append({"stage": stage, **_safe_stage_summary(stage_result), "elapsed_seconds": stage_elapsed, "resumed": bool(resumed)})
        contracts.record_resource_event(resource_ledger_path, {
            "event": "stage_completed", "stage": stage, "status": stage_status,
            "attempt_id": attempt_dir.name, "elapsed_seconds": stage_elapsed,
            "cpu_threads": thread_count, "artifact_count": len(artifact_records),
            "peak_vram_bytes": stage_result.get("peak_vram_bytes", 0),
            "vram_measurement": stage_result.get("vram_measurement", "not_measured"),
            "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        }, project_root=root)
        if stage_status in {"PILOT_STOPPED", "CAP_REFUSED", "UNAVAILABLE"}:
            # B/G resource gates are terminal for their branch; later evaluation can still report the verified completed OOFs.
            if stage == "track_b_pilot" and "track_b" in selected:
                context["track_b_pilot_result"] = {"status": stage_result.get("pilot_status", stage_status), "passed": False}
    final_inventory = discover_verified_oof_inventory(root, runs_path, contracts_module=contracts)
    evaluation = context.get("evaluation_result") or {}
    aggregate_hashes = evaluation.get("aggregate_sha256", {}) if isinstance(evaluation, Mapping) else {}
    run_manifest = {
        "schema_version": "ntl_r09_run_manifest_v1",
        "attempt_id": attempt_dir.name,
        "completed_stages": [record["stage"] for record in stage_records],
        "stage_records": stage_records,
        "cache_digests": resolved_cache_digests,
        "split_sha256": SPLIT_SHA256,
        "registry_sha256": registry_sha,
        "evaluator_version": EVALUATOR_VERSION,
        "verified_oof_inventory_sha256": final_inventory["sha256"],
        "oof_artifacts": final_inventory["artifacts"],
        "aggregate_sha256": aggregate_hashes,
        "aggregate_paths": evaluation.get("aggregate_paths", {}) if isinstance(evaluation, Mapping) else {},
        "resource_ledger_path": str(resource_ledger_path),
        "elapsed_seconds": float(time.monotonic() - started),
        "cpu_thread_environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        )},
        "sanitized_bundle_manifest": {
            "included_aggregates": sorted(aggregate_hashes),
            "contains_raw_text": False,
            "contains_row_level_oof_or_labels": False,
            "contains_secrets": False,
        },
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    contracts.write_immutable_json(attempt_dir / "run_manifest.json", run_manifest, "r09_manifest_json", project_root=root)
    contracts.record_resource_event(resource_ledger_path, {
        "event": "run_completed", "attempt_id": attempt_dir.name,
        "elapsed_seconds": run_manifest["elapsed_seconds"], "completed_stage_count": len(stage_records),
        "verified_oof_inventory_sha256": final_inventory["sha256"],
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }, project_root=root)
    return {
        "status": "COMPLETE" if all(record.get("status") not in {"CAP_REFUSED"} for record in stage_records) else "CAP_REFUSED",
        "attempt_dir": attempt_dir,
        "completed_stages": [record["stage"] for record in stage_records],
        "stage_records": stage_records,
        "run_manifest": run_manifest,
        "predictors": context["predictors"],
        "evaluation": evaluation,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the staged NTL-R09 research pipeline")
    parser.add_argument("--project-dir", default=".")
    parser.add_argument("--cache-dir", default="runs/NTL-R07/frozen_embeddings_v2")
    parser.add_argument("--models-dir", default="../models")
    parser.add_argument("--runs-dir", default="runs/NTL-R09")
    parser.add_argument("--research-dir", default="research/NTL-R09")
    parser.add_argument("--registry", default="research/NTL-R09/EXPERIMENT_REGISTRY.json")
    parser.add_argument("--stages", default=",".join(STAGE_ORDER))
    parser.add_argument("--evaluators", default=",".join(DEFAULT_EVALUATORS))
    parser.add_argument("--authorize-qwen-offline", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--preferred-gpu", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--seeds", default=",".join(str(value) for value in DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--pca-dim", type=int, default=48)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--max-fit-minutes", type=float, default=20.0)
    parser.add_argument("--max-extract-minutes", type=float, default=30.0)
    parser.add_argument("--max-total-hours", type=float, default=10.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        thread_count = _configure_cpu_threads(args.cpu_threads)
        result = run_pipeline(
            project_dir=args.project_dir, cache_dir=args.cache_dir, models_dir=args.models_dir,
            runs_dir=args.runs_dir, research_dir=args.research_dir, stages=args.stages,
            registry_path=args.registry,
            evaluators=args.evaluators, authorize_qwen_offline=args.authorize_qwen_offline,
            preferred_gpu=args.preferred_gpu, cpu_threads=thread_count, force_cpu=args.force_cpu,
            seeds=args.seeds, epochs=args.epochs, pca_dim=args.pca_dim,
            skip_completed=args.skip_completed, max_fit_minutes=args.max_fit_minutes,
            max_extract_minutes=args.max_extract_minutes, max_total_hours=args.max_total_hours,
        )
    except Exception as exc:
        print(f"NTL-R09 runner stopped safely: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "attempt_dir": str(result["attempt_dir"]),
                      "completed_stages": result["completed_stages"], "cpu_threads": thread_count}, sort_keys=True))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["STAGE_ORDER", "build_parser", "discover_verified_oof_inventory", "main", "run_pipeline"]
