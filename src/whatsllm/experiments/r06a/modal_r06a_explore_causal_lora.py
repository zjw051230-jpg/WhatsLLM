"""R06A E2 causal-LM exploration on ephemeral Modal Nvidia L40S.

Importing this module is offline-safe. The local dry-run validates only the
approved Dev-50 projection metadata and frozen split digest; model access and
training live exclusively in Modal functions.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    import modal
except ModuleNotFoundError:  # Import and deterministic CPU tests need no Modal SDK.
    modal = None  # type: ignore[assignment]


class DataContractError(ValueError):
    """Raised when an E2 data, artifact, or compute contract fails."""


PROJECT_ROOT = Path(__file__).resolve().parents[4]
APP_NAME = "whatsllm-r06a-explore-e2-l40s"
VOLUME_NAME = "whatsllm-r06-cache"
E2_MODEL_MANIFEST_PATH = "/vol/models/r06a_e2_download_manifest.json"
LM_MODEL_MANIFEST_PATH = "/vol/models/r06a_lm_download_manifest.json"
EXPECTED_MODAL_VERSION = "1.5.0"
EXPECTED_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261207
GLOBAL_SEED = 20261207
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
    "train.csv", "holdout", "lockbox", "remote_gpu", ".modal.toml",
    ".env", "secret", "prompt_bank", "private_key", "credential",
)
IGNORED_CODE_SUFFIXES = {".pyc", ".pt", ".parquet", ".csv", ".npz"}
CODE_UPLOAD_IGNORE = [
    "**/__pycache__/**", "**/*.pyc", "**/*.pt", "**/*.parquet", "**/*.csv",
    "**/*.npz", "**/*prompt_bank*", "**/*holdout*", "**/*lockbox*",
    "**/*secret*", "**/*.env", "**/.env", "**/*.modal.toml",
    "**/*remote_gpu*", "**/*credential*", "**/*private_key*",
]

E2A_ID = "E2a_qwen3_4b_lora_d2_512"
M7C1_RUN_ID = "M7C1_qwen3_1p7b_full5_l40s"
M7C1_C0_ID = "M7C1_qwen3_1p7b_C0_l40s"
M7C1_C1N_ID = "M7C1_qwen3_1p7b_C1n_l40s"
E2A_MODEL = {
    "repo_id": "Qwen/Qwen3-4B-Base",
    "license": "Apache-2.0",
    "local_path": "/vol/models/qwen3-4b-base",
    "experiment_id": E2A_ID,
    "max_length": 512,
    "lora_rank": 16,
    "lora_alpha": 32.0,
    "lora_dropout": 0.05,
    "target_modules": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "microbatch": 8,
    "grad_accum": 4,
    "effective_batch": 32,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.10,
    "max_grad_norm": 1.0,
    "epochs": 3,
}
M7C1_MODEL = {
    "repo_id": "Qwen/Qwen3-1.7B-Base",
    "local_path": "/vol/models/qwen3-1.7b-base",
    "experiment_id": M7C1_RUN_ID,
    "adapter_rank": 4,
    "adapter_alpha": 4.0,
    "max_length": 384,
    "epochs": 2,
    "effective_batch": 32,
    "learning_rate": 1e-4,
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
    "memory": 32768,
    "timeout": 2700,
    **RELEASE_CONFIG,
}
MODAL_FUNCTION_OPTIONS = {
    "cache_e2_models": dict(CACHE_FUNCTION_OPTIONS),
    "run_e2_qwen3_4b_lora_l40s": dict(GPU_FUNCTION_OPTIONS),
    "run_e2_m7c1_full5fold_l40s": dict(GPU_FUNCTION_OPTIONS),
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
    """Read only Dev-50 index columns and the label-free frozen split file."""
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
        holdout_excluded = metadata.get(b"holdout_100_excluded", b"") == b"true"
    except ModuleNotFoundError as missing:
        if missing.name != "pyarrow":
            raise
        venv_python = root / "reproduction/.venvs/ntl-r01-n09-mps/bin/python"
        if not venv_python.is_file():
            raise DataContractError("PyArrow is missing and the offline verification venv is unavailable") from missing
        checker = (
            "import json,sys; import pyarrow.parquet as pq; p=sys.argv[1]; "
            "t=pq.read_table(p,columns=['id','prompt_id']); m=pq.read_metadata(p).metadata or {}; "
            "print(json.dumps({'rows':t.num_rows,'prompts':len(set(map(str,t['prompt_id'].to_pylist()))),"
            "'split_sha':m.get(b'r06_split_sha256',b'').decode('ascii'),"
            "'holdout_excluded':m.get(b'holdout_100_excluded',b'')==b'true'}))"
        )
        result = subprocess.run(
            [str(venv_python), "-c", checker, str(projection_path)], cwd=root,
            check=False, capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 0:
            raise DataContractError("offline PyArrow verifier could not read the Dev-50 projection")
        try:
            parsed = json.loads(result.stdout.strip().splitlines()[-1])
            rows = int(parsed["rows"])
            prompts = int(parsed["prompts"])
            split_binding = str(parsed["split_sha"])
            holdout_excluded = bool(parsed["holdout_excluded"])
        except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise DataContractError("offline PyArrow verifier returned malformed output") from exc
    except Exception as exc:
        raise DataContractError(f"Dev-50 projection read failed: {type(exc).__name__}") from exc
    if rows != 900 or prompts != 50:
        raise DataContractError("Dev-50 projection must contain exactly 900 rows and 50 prompts")
    if split_binding != EXPECTED_SPLIT_SHA256 or not holdout_excluded:
        raise DataContractError("Dev-50 projection split or sealed-scope metadata differs from the frozen contract")
    return {
        "path": APPROVED_DATA_UPLOADS[0],
        "rows": rows,
        "prompts": prompts,
        "split_file_sha256": split_sha,
        "r06_split_sha256": split_binding,
        "holdout_100_excluded": holdout_excluded,
    }


def validate_e2_upload_whitelist(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Accept only the six approved files and filtered src/whatsllm code."""
    if isinstance(paths, (str, os.PathLike)):
        raise DataContractError("upload paths must be passed as a sequence")
    root = PROJECT_ROOT.resolve()
    allowed = {Path(value) for value in APPROVED_DATA_UPLOADS}
    uploaded: set[Path] = set()
    code_directory_seen = False
    seen: set[Path] = set()
    normalized: list[Path] = []
    for supplied in paths:
        if _forbidden_filename(supplied):
            raise DataContractError(f"forbidden filename in Modal upload list: {supplied}")
        candidate = Path(supplied)
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve(strict=False)
        try:
            relative = candidate.relative_to(root)
        except ValueError as exc:
            raise DataContractError(f"Modal upload path escapes the project root: {supplied}") from exc
        if relative in seen:
            raise DataContractError(f"duplicate Modal upload path: {relative.as_posix()}")
        seen.add(relative)
        if relative in allowed:
            if not candidate.is_file():
                raise DataContractError(f"approved Modal input is missing: {relative.as_posix()}")
            uploaded.add(relative)
            normalized.append(candidate)
            continue
        if relative == Path(CODE_UPLOAD_DIRECTORY):
            if not candidate.is_dir():
                raise DataContractError("approved src/whatsllm code directory is unavailable")
            code_directory_seen = True
            for child in sorted(candidate.rglob("*")):
                if child.is_dir():
                    continue
                resolved = child.resolve(strict=False)
                try:
                    child_relative = resolved.relative_to(root)
                except ValueError as exc:
                    raise DataContractError("source symlink escapes the project root") from exc
                if child_relative.parts[:2] != ("src", "whatsllm"):
                    raise DataContractError("source upload contains a path outside src/whatsllm")
                if "__pycache__" in child_relative.parts or child.suffix.casefold() in IGNORED_CODE_SUFFIXES:
                    continue
                if _forbidden_filename(child_relative):
                    continue
                normalized.append(resolved)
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
    missing = sorted(path.as_posix() for path in allowed - uploaded)
    if missing or not code_directory_seen:
        raise DataContractError(f"upload must contain exactly the approved inputs and src/whatsllm; missing={missing}")
    _validate_dev50_upload()
    return sorted(set(normalized))


def _build_upload_path_list() -> list[Path]:
    return [PROJECT_ROOT / item for item in APPROVED_DATA_UPLOADS] + [PROJECT_ROOT / CODE_UPLOAD_DIRECTORY]


def dry_run_manifest() -> dict[str, Any]:
    """Return the offline compute plan without model access or Modal execution."""
    validate_e2_upload_whitelist(_build_upload_path_list())
    projection = _validate_dev50_upload()
    return {
        "format": "r06a_explore_e2_causal_lora_manifest_v1",
        "app": APP_NAME,
        "volume": VOLUME_NAME,
        "model_download_manifest": E2_MODEL_MANIFEST_PATH,
        "model_download_manifest_fallback": LM_MODEL_MANIFEST_PATH,
        "modal_api_version": EXPECTED_MODAL_VERSION,
        **_scope_metadata(),
        "approved_data_uploads": list(APPROVED_DATA_UPLOADS),
        "code_upload_directory": CODE_UPLOAD_DIRECTORY,
        "code_upload_ignored": list(CODE_UPLOAD_IGNORE),
        "projection_preflight": projection,
        "models": {
            "E2a": {key: list(value) if isinstance(value, tuple) else value for key, value in E2A_MODEL.items()},
            "M7C1": {key: value for key, value in M7C1_MODEL.items()},
        },
        "functions": MODAL_FUNCTION_OPTIONS,
        "e2a_training_contract": {
            "training_rows_per_fold": 3953,
            "folds": 5,
            "bf16_frozen_base": True,
            "fp32_trainable_lora_and_head": True,
            "weighted_cross_entropy": "per-class 2:1 Dev-50:P1+P2 class mass; sample weights mean-normalized to 1",
            "effective_batch_size": E2A_MODEL["effective_batch"],
        },
        "m7c1_training_contract": {
            "folds": 5,
            "inner_oof_a1_tb": True,
            "serial_shared_fp32_parity_rows": 8,
            "outputs": [M7C1_C0_ID, M7C1_C1N_ID],
        },
        "cold_start_contract": {
            "all_folds": "same-batch BF16 reload max_abs_diff < 2e-3 and zero argmax mismatch",
            "fold_0_fp32": "batch1-vs-batch4 < 1e-4; reload-vs-batch4 < 1e-5; zero mismatch",
            "m7c1_fold_0": "8-row serial-vs-shared FP32 max nat/token difference < 1e-4",
        },
        "paired_prompt_cluster_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "no_local_modal_run": True,
        "no_local_model_load_or_training": True,
        "no_pickle": True,
    }


def compute_d2_class_mass_weights(
    official_labels: Sequence[str], external_labels: Sequence[str],
) -> np.ndarray:
    """Return mean-one per-row weights with 2:1 official:external mass per class."""
    canonical = _canonical_labels()
    official = np.asarray(list(map(str, official_labels)), dtype=object)
    external = np.asarray(list(map(str, external_labels)), dtype=object)
    if not len(official) or not len(external):
        raise DataContractError("D2 weights require non-empty official and external rows")
    if set(official).difference(canonical) or set(external).difference(canonical):
        raise DataContractError("D2 weights received a non-canonical label")
    weights = np.zeros(len(official) + len(external), dtype=np.float64)
    for label in canonical:
        official_mask = official == label
        external_mask = external == label
        if not official_mask.any() or not external_mask.any():
            raise DataContractError(f"D2 class-mass support is incomplete for {label}")
        weights[: len(official)][official_mask] = 2.0 / int(official_mask.sum())
        weights[len(official) :][external_mask] = 1.0 / int(external_mask.sum())
    weights *= len(weights) / weights.sum(dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights <= 0) or not math.isclose(float(weights.mean()), 1.0, abs_tol=1e-12):
        raise DataContractError("D2 class-mass weights are invalid or not mean-normalized")
    return weights


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper for one frozen linear projection."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError("LoRALinear requires a torch.nn.Linear base module")
        if r <= 0 or lora_alpha <= 0 or not 0.0 <= lora_dropout < 1.0:
            raise ValueError("invalid LoRA rank, alpha, or dropout")
        self.base_linear = base_linear
        self.base_linear.requires_grad_(False)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.r
        self.lora_dropout = nn.Dropout(float(lora_dropout))
        self.lora_A = nn.Parameter(
            torch.empty(self.r, int(base_linear.in_features), dtype=torch.float32, device=base_linear.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(int(base_linear.out_features), self.r, dtype=torch.float32, device=base_linear.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_linear(inputs)
        adapter_input = self.lora_dropout(inputs).to(dtype=self.lora_A.dtype)
        low_rank = F.linear(F.linear(adapter_input, self.lora_A), self.lora_B) * self.scaling
        return base_output + low_rank.to(dtype=base_output.dtype)


def _install_lora_adapters(
    model: nn.Module,
    *,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
) -> tuple[str, ...]:
    """Freeze a causal model and wrap q/k/v/o projections in every block."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    core = getattr(model, "model", model)
    layers = getattr(core, "layers", None)
    if layers is None or len(layers) == 0:
        raise DataContractError("causal model does not expose transformer layers")
    names: list[str] = []
    for layer_index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise DataContractError(f"transformer block {layer_index} lacks self_attn")
        for target in E2A_MODEL["target_modules"]:
            base_linear = getattr(attention, target, None)
            if not isinstance(base_linear, nn.Linear):
                raise DataContractError(f"transformer block {layer_index} lacks linear {target}")
            setattr(attention, target, LoRALinear(base_linear, r, lora_alpha, lora_dropout))
            names.append(f"model.layers.{layer_index}.self_attn.{target}")
    if len(names) != len(layers) * 4:
        raise AssertionError("LoRA projection coverage differs from all transformer blocks")
    return tuple(names)


def prepare_lora_classifier(
    model: nn.Module,
    *,
    hidden_size: int | None = None,
    num_labels: int = 18,
) -> tuple[nn.Linear, tuple[str, ...]]:
    """Install E2a LoRA and return the separate trainable FP32 head."""
    names = _install_lora_adapters(model)
    if hidden_size is None:
        hidden_size = int(model.config.hidden_size)
    device = next(model.parameters()).device
    head = nn.Linear(2 * int(hidden_size), int(num_labels), dtype=torch.float32, device=device)
    return head, names


def _trainable_parameter_names(model: nn.Module, head: nn.Module) -> set[str]:
    names = {
        f"base.{name}"
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    names.update(f"head.{name}" for name, parameter in head.named_parameters() if parameter.requires_grad)
    return names


def _assert_lora_head_only_trainable(model: nn.Module, head: nn.Module) -> None:
    expected = {
        name for name in _trainable_parameter_names(model, head)
        if ".lora_A" in name or ".lora_B" in name or name.startswith("head.")
    }
    actual = _trainable_parameter_names(model, head)
    if not actual or actual != expected:
        raise DataContractError("only LoRA A/B and classification-head parameters may be trainable")
    if any(parameter.dtype != torch.float32 for parameter in head.parameters()):
        raise DataContractError("classification head master parameters must be FP32")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and not (".lora_A" in name or ".lora_B" in name):
            raise DataContractError(f"unexpected trainable base parameter: {name}")


def _reset_lora_classifier(model: nn.Module, head: nn.Module, seed: int) -> None:
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LoRALinear):
                nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
                module.lora_B.zero_()
        head.reset_parameters()


def _model_file_entries(model_dir: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            entries.append({
                "path": path.relative_to(model_dir).as_posix(),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            })
    return entries


def _model_manifest_digest(files: Sequence[Mapping[str, Any]]) -> str:
    body = json.dumps(list(files), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes(body)


def _local_snapshot_revision(model_dir: Path) -> str | None:
    """Read the commit recorded by Hugging Face local_dir download metadata."""
    candidates: set[str] = set()
    metadata_root = model_dir / ".cache/huggingface/download"
    if metadata_root.is_dir():
        for metadata_path in metadata_root.rglob("*.metadata"):
            try:
                lines = metadata_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            if len(lines) > 1 and re.fullmatch(r"[0-9a-f]{40}", lines[1].strip()):
                candidates.add(lines[1].strip())
    for config_name in ("config.json", "tokenizer_config.json"):
        config_path = model_dir / config_name
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        revision = config.get("_commit_hash")
        if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision):
            candidates.add(revision)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _entry_from_local_model_cache(repo_id: str, model_dir: Path) -> dict[str, Any] | None:
    """Build a full-hash entry from an existing HF local_dir without network."""
    if not model_dir.is_dir():
        return None
    revision = _local_snapshot_revision(model_dir)
    if revision is None:
        return None
    files = _model_file_entries(model_dir)
    if not files or not any(Path(item["path"]).suffix.casefold() == ".safetensors" for item in files):
        return None
    return {
        "repo_id": repo_id,
        "resolved_commit_sha": revision,
        "local_path": str(model_dir),
        "files": files,
        "files_manifest_sha256": _model_manifest_digest(files),
        "safetensors_manifest_sha256": _model_manifest_digest(
            [item for item in files if Path(item["path"]).suffix.casefold() == ".safetensors"]
        ),
    }


def _verify_model_entry(entry: Mapping[str, Any], repo_id: str, model_dir: Path) -> dict[str, Any] | None:
    if entry.get("repo_id") != repo_id or not re.fullmatch(r"[0-9a-f]{40}", str(entry.get("resolved_commit_sha", ""))):
        return None
    recorded = entry.get("files")
    if not isinstance(recorded, list) or not recorded or not model_dir.is_dir():
        return None
    actual = _model_file_entries(model_dir)
    actual_map = {item["path"]: item for item in actual}
    expected_map = {item.get("path"): item for item in recorded if isinstance(item, dict)}
    if not expected_map or set(actual_map) != set(expected_map):
        return None
    for relative, item in expected_map.items():
        actual_item = actual_map[relative]
        if actual_item.get("sha256") != item.get("sha256") or actual_item.get("size_bytes") != item.get("size_bytes"):
            return None
    if not any(Path(item["path"]).suffix.casefold() == ".safetensors" for item in actual):
        return None
    digest = _model_manifest_digest(recorded)
    if entry.get("files_manifest_sha256") not in (None, digest):
        return None
    return {
        **dict(entry),
        "local_path": str(model_dir),
        "files": recorded,
        "files_manifest_sha256": digest,
        "safetensors_manifest_sha256": _model_manifest_digest(
            [item for item in recorded if Path(str(item.get("path", ""))).suffix.casefold() == ".safetensors"]
        ),
    }


def _verified_entry_from_manifest(
    manifest_path: Path,
    model_key: str,
    repo_id: str,
    model_dir: Path,
) -> dict[str, Any] | None:
    """Read one existing manifest entry and verify its complete local inventory."""
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    models = manifest.get("models") if isinstance(manifest, dict) else None
    if not isinstance(models, dict):
        return None
    entry = models.get(model_key)
    if not isinstance(entry, dict):
        return None
    return _verify_model_entry(entry, repo_id, model_dir)


def _cache_e2_models_remote() -> dict[str, Any]:
    """Cache both Qwen bases on CPU and verify a full SHA-256 inventory."""
    from huggingface_hub import HfApi, snapshot_download

    started = time.perf_counter()
    models_root = Path("/vol/models")
    models_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(E2_MODEL_MANIFEST_PATH)
    if manifest_path.is_file():
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old_manifest = {}
    else:
        old_manifest = {}
    old_models = old_manifest.get("models", {}) if isinstance(old_manifest, dict) else {}
    if not isinstance(old_models, dict):
        old_models = {}
    model_specs = {
        "qwen3_4b_base": (E2A_MODEL["repo_id"], Path(E2A_MODEL["local_path"])),
        "qwen3": (M7C1_MODEL["repo_id"], Path(M7C1_MODEL["local_path"])),
    }
    verified: dict[str, dict[str, Any]] = {}
    for key, (repo_id, local_path) in model_specs.items():
        entry = old_models.get(key)
        if key == "qwen3" and not entry:
            entry = old_models.get("qwen3_1p7b_base")
        valid = _verify_model_entry(entry, repo_id, local_path) if isinstance(entry, dict) else None
        if valid is None and key == "qwen3":
            valid = _verified_entry_from_manifest(
                Path(LM_MODEL_MANIFEST_PATH),
                "qwen3",
                repo_id,
                local_path,
            )
        if valid is None:
            valid = _entry_from_local_model_cache(repo_id, local_path)
        if valid is not None:
            verified[key] = valid
        elif key == "qwen3" and local_path.is_dir():
            raise DataContractError(
                "Qwen3-1.7B-Base is present but its local Hugging Face commit metadata is unavailable; "
                "refusing to re-download or guess its revision"
            )
    api = None
    downloaded_models: set[str] = set()
    if set(verified) != set(model_specs):
        os.environ["HF_HOME"] = "/vol/huggingface"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/vol/huggingface/hub"
        for key, (repo_id, local_path) in model_specs.items():
            if key in verified:
                continue
            if api is None:
                api = HfApi()
            revision = str(api.model_info(repo_id, revision="main").sha)
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise DataContractError(f"Hugging Face did not resolve a full commit SHA for {repo_id}")
            local_path.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(local_path))
            files = _model_file_entries(local_path)
            if not files or not any(Path(item["path"]).suffix.casefold() == ".safetensors" for item in files):
                raise DataContractError(f"model download produced no safetensors files for {repo_id}")
            verified[key] = {
                "repo_id": repo_id,
                "resolved_commit_sha": revision,
                "local_path": str(local_path),
                "files": files,
                "files_manifest_sha256": _model_manifest_digest(files),
            }
            verified[key]["safetensors_manifest_sha256"] = _model_manifest_digest(
                [item for item in files if Path(item["path"]).suffix.casefold() == ".safetensors"]
            )
            downloaded_models.add(key)
    # Preserve other verified model entries already sharing this Volume manifest.
    merged = dict(old_models)
    merged.update({key: {k: v for k, v in value.items() if k != "safetensors_manifest_sha256"} for key, value in verified.items()})
    manifest = {
        "format": "r06a_e2_causal_lora_download_manifest_v1",
        **_scope_metadata(),
        "models": merged,
        "file_integrity": "full SHA-256 and byte size for every cached model file",
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    # Verify the just-written manifest and all requested models before commit.
    reread = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, (repo_id, local_path) in model_specs.items():
        entry = reread["models"].get(key)
        if key == "qwen3" and not entry:
            entry = reread["models"].get("qwen3_1p7b_base")
        checked = _verify_model_entry(entry, repo_id, local_path) if isinstance(entry, dict) else None
        if checked is None:
            raise DataContractError(f"cached Qwen model failed full SHA-256 verification: {key}")
        verified[key] = checked
    return {
        "status": "DOWNLOADED_AND_VERIFIED" if downloaded_models else "VERIFIED_CACHE_REUSED",
        "models": {
            key: {
                "repo_id": value["repo_id"],
                "resolved_commit_sha": value["resolved_commit_sha"],
                "files_manifest_sha256": value["files_manifest_sha256"],
                "safetensors_manifest_sha256": value["safetensors_manifest_sha256"],
            }
            for key, value in verified.items()
        },
        "download_manifest_sha256": _sha256_file(manifest_path),
        "wall_seconds": float(time.perf_counter() - started),
        **_scope_metadata(),
    }


def _verified_cached_qwen_models() -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(E2_MODEL_MANIFEST_PATH)
    if not path.is_file():
        raise DataContractError(f"track-specific E2 model manifest is missing: {E2_MODEL_MANIFEST_PATH}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in _scope_metadata().items():
        if manifest.get(key) != expected:
            raise DataContractError(f"cached Qwen manifest scope mismatch for {key}")
    models = manifest.get("models")
    if not isinstance(models, dict):
        raise DataContractError("cached Qwen manifest lacks a model inventory")
    result: dict[str, Any] = {}
    for key, repo_id, path_value in (
        ("qwen3_4b_base", E2A_MODEL["repo_id"], E2A_MODEL["local_path"]),
        ("qwen3", M7C1_MODEL["repo_id"], M7C1_MODEL["local_path"]),
    ):
        entry = models.get(key)
        if key == "qwen3" and not entry:
            entry = models.get("qwen3_1p7b_base")
        checked = _verify_model_entry(entry, repo_id, Path(path_value)) if isinstance(entry, dict) else None
        if checked is None:
            raise DataContractError(f"cached Qwen model SHA-256 verification failed: {key}")
        result[key] = checked
    return manifest, result


def _runtime_project_root() -> Path:
    fixed = Path("/root")
    if (fixed / APPROVED_DATA_UPLOADS[0]).is_file():
        return fixed
    if (PROJECT_ROOT / APPROVED_DATA_UPLOADS[0]).is_file():
        return PROJECT_ROOT
    raise FileNotFoundError("Modal container lacks approved R06A inputs under /root")


def _load_remote_inputs():
    """Reuse the existing strict loader for the six whitelisted inputs."""
    from whatsllm.experiments.r06a.modal_r06a_explore_encoders import _load_remote_inputs as load

    return load()


def _validate_l40s() -> tuple[torch.device, str]:
    if not torch.cuda.is_available():
        raise DataContractError("E2 training requires the authorized Modal Nvidia L40S GPU")
    torch.cuda.set_device(0)
    name = torch.cuda.get_device_name(0)
    if "L40S" not in name.upper():
        raise DataContractError(f"Modal GPU is not Nvidia L40S: {name}")
    return torch.device("cuda"), name


def _write_json(path: Path, payload: Mapping[str, Any]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = (json.dumps(dict(payload), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.write_bytes(body)
    return body


def _artifact_manifest(
    experiment_id: str,
    fold: int,
    files: Mapping[str, bytes],
    *,
    checkpoint_dtype: str = "float32",
) -> bytes:
    manifest = {
        "format": "r06a_e2_fold_artifact_manifest_v1",
        "experiment_id": experiment_id,
        "fold": int(fold),
        "checkpoint_dtype": checkpoint_dtype,
        "files": {
            name: {"size_bytes": len(payload), "sha256": _sha256_bytes(payload)}
            for name, payload in sorted(files.items())
        },
        **_scope_metadata(),
    }
    return (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_fold_artifacts(fold_dir: Path, files: Mapping[str, bytes], experiment_id: str, fold: int) -> dict[str, bytes]:
    result = dict(files)
    result["artifact_manifest.json"] = _artifact_manifest(experiment_id, fold, result)
    fold_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in result.items():
        (fold_dir / name).write_bytes(payload)
    return result


def _read_verified_fold(
    fold_dir: Path,
    *,
    experiment_id: str,
    fold: int,
    required_files: Sequence[str] = ("checkpoint.pt", "predictions.npz", "fold_report.json"),
) -> dict[str, bytes] | None:
    manifest_path = fold_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("experiment_id") != experiment_id
            or manifest.get("fold") != fold
            or any(manifest.get(key) != value for key, value in _scope_metadata().items())
        ):
            return None
        records = manifest.get("files")
        if not isinstance(records, dict) or set(records) != set(required_files):
            return None
        payloads: dict[str, bytes] = {}
        for name in required_files:
            path = fold_dir / name
            if not path.is_file():
                return None
            payload = path.read_bytes()
            record = records.get(name)
            if (
                not isinstance(record, dict)
                or record.get("size_bytes") != len(payload)
                or record.get("sha256") != _sha256_bytes(payload)
            ):
                return None
            payloads[name] = payload
        report = json.loads(payloads["fold_report.json"].decode("utf-8"))
        if (
            report.get("experiment_id") != experiment_id
            or report.get("fold") != fold
            or any(report.get(key) != value for key, value in _scope_metadata().items())
        ):
            return None
        return payloads
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _serialize_oof_parquet(frame: Any, *, metadata: Mapping[str, str] | None = None) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(frame, preserve_index=False)
    values = {**_scope_metadata(), **dict(metadata or {})}
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata.update({key.encode("ascii"): str(value).encode("utf-8") for key, value in values.items()})
    table = table.replace_schema_metadata(schema_metadata)
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd")
    return buffer.getvalue()


def _serialize_npz(**arrays: Any) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _read_prediction_archive(payload: bytes, *, expected_ids: Sequence[str], expected_fields: Sequence[str]) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
    except (KeyError, ValueError, OSError) as exc:
        raise DataContractError("fold predictions are malformed or use an unsafe object array") from exc
    if "ids" not in arrays or arrays["ids"].dtype.kind not in {"U", "S"}:
        raise DataContractError("fold prediction IDs must be a non-object string array")
    if arrays["ids"].astype(str).tolist() != list(map(str, expected_ids)):
        raise DataContractError("fold prediction IDs or order differ from the frozen validation fold")
    for key, value in _scope_metadata().items():
        if key not in arrays or arrays[key].dtype.kind not in {"U", "S"} or arrays[key].astype(str).tolist() != [value]:
            raise DataContractError(f"fold prediction scope mismatch for {key}")
    for field in expected_fields:
        if field not in arrays:
            raise DataContractError(f"fold predictions lack {field}")
    return arrays


def _encode_e2a_texts(tokenizer: Any, texts: Sequence[str], *, max_length: int = 512) -> tuple[list[list[int]], int]:
    if max_length < 2:
        raise ValueError("E2a max_length must leave room for a start token and text")
    start_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if start_id is None:
        raise DataContractError("Qwen tokenizer has neither BOS nor EOS token")
    if pad_id is None:
        pad_id = int(start_id)
    encoded: list[list[int]] = []
    for value in texts:
        token_ids = tokenizer.encode(str(value), add_special_tokens=False)
        encoded.append([int(start_id), *map(int, token_ids[: max_length - 1])])
    if any(len(row) < 2 for row in encoded):
        raise DataContractError("E2a input contains a text with no non-special tokens")
    return encoded, int(pad_id)


def _padded_token_batch(
    sequences: Sequence[Sequence[int]],
    indices: Sequence[int],
    *,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    selected = [sequences[int(index)] for index in indices]
    width = max(len(row) for row in selected)
    input_ids = torch.full((len(selected), width), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(selected), width), dtype=torch.long, device=device)
    for row_index, row in enumerate(selected):
        input_ids[row_index, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        attention_mask[row_index, : len(row)] = 1
    return input_ids, attention_mask


def _masked_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
    lengths = attention_mask.sum(dim=1).clamp_min(1)
    mean = (hidden * mask).sum(dim=1) / lengths.to(hidden.dtype).unsqueeze(-1)
    last = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths - 1]
    return torch.cat([mean, last], dim=-1).to(dtype=torch.float32)


def _backbone_hidden(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    output = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    return output.last_hidden_state


def _predict_e2a_logits(
    model: nn.Module,
    head: nn.Module,
    sequences: Sequence[Sequence[int]],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int,
    precision: str,
) -> np.ndarray:
    if batch_size <= 0 or precision not in {"bf16", "fp32"}:
        raise ValueError("invalid E2a prediction batch size or precision")
    from torch.nn.attention import SDPBackend, sdpa_kernel

    model.eval()
    head.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            indices = list(range(start, min(len(sequences), start + batch_size)))
            input_ids, attention_mask = _padded_token_batch(sequences, indices, pad_id=pad_id, device=device)
            if precision == "bf16":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden = _backbone_hidden(model, input_ids, attention_mask)
            else:
                with sdpa_kernel(SDPBackend.MATH), torch.autocast("cuda", enabled=False):
                    hidden = _backbone_hidden(model, input_ids, attention_mask)
            pooled = _masked_pool(hidden, attention_mask)
            with torch.autocast("cuda", enabled=False):
                logits = head(pooled).to(dtype=torch.float32)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("E2a produced non-finite logits")
            outputs.append(logits.detach().cpu().numpy().astype(np.float64))
            del input_ids, attention_mask, hidden, pooled, logits
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, 18), dtype=np.float64)


def _e2a_checkpoint_bytes(
    model: nn.Module,
    head: nn.Module,
    *,
    fold: int,
    seed: int,
    base_model_revision: str,
    base_model_safetensors_sha256: str,
) -> bytes:
    state: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        if ".lora_A" in name or ".lora_B" in name:
            state[f"base.{name}"] = parameter.detach().to(device="cpu", dtype=torch.float32).clone()
    for name, parameter in head.named_parameters():
        state[f"head.{name}"] = parameter.detach().to(device="cpu", dtype=torch.float32).clone()
    if not state or any(value.dtype != torch.float32 for value in state.values()):
        raise DataContractError("E2a compact checkpoint must contain FP32 LoRA and head tensors only")
    payload = {
        "format": "r06a_e2a_pytorch_lora_checkpoint_v1",
        "state_dict": state,
        "label_order": list(_canonical_labels()),
        "fold": int(fold),
        "seed": int(seed),
        "base_model_repo_id": E2A_MODEL["repo_id"],
        "base_model_revision": base_model_revision,
        "base_model_safetensors_sha256": base_model_safetensors_sha256,
        "adapter_rank": 16,
        "adapter_alpha": 32.0,
        "adapter_dropout": 0.05,
        "label_order": list(_canonical_labels()),
        "checkpoint_dtype": "float32",
        **_scope_metadata(),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    result = buffer.getvalue()
    if len(result) >= 150 * 1024 * 1024:
        raise DataContractError("E2a adapter checkpoint exceeds the 150 MB compact-artifact limit")
    return result


def _load_e2a_checkpoint(payload: bytes, model: nn.Module, head: nn.Module) -> dict[str, Any]:
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != "r06a_e2a_pytorch_lora_checkpoint_v1":
        raise DataContractError("E2a checkpoint format is invalid")
    for key, value in _scope_metadata().items():
        if checkpoint.get(key) != value:
            raise DataContractError(f"E2a checkpoint scope mismatch for {key}")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise DataContractError("E2a checkpoint has no safe tensor state_dict")
    base_parameters = dict(model.named_parameters())
    head_parameters = dict(head.named_parameters())
    with torch.no_grad():
        for key, value in state.items():
            if key.startswith("base."):
                name = key[len("base.") :]
                target = base_parameters.get(name)
            elif key.startswith("head."):
                target = head_parameters.get(key[len("head.") :])
            else:
                target = None
            if target is None or not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
                raise DataContractError("E2a checkpoint contains an unexpected or non-FP32 state tensor")
            target.copy_(value.to(device=target.device, dtype=torch.float32))
    expected_count = sum(1 for name, _ in model.named_parameters() if ".lora_A" in name or ".lora_B" in name)
    if len(state) != expected_count + len(head_parameters):
        raise DataContractError("E2a checkpoint does not cover every LoRA and classifier-head parameter")
    return checkpoint


def _softmax64(logits: Any) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def _probability_metrics(labels: Sequence[str], probabilities: Any) -> dict[str, float]:
    canonical = _canonical_labels()
    probability = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray([canonical.index(str(label)) for label in labels], dtype=np.int64)
    if probability.shape != (len(truth), len(canonical)) or not np.isfinite(probability).all():
        raise DataContractError("metric probabilities must be finite 18-class vectors")
    predicted = probability.argmax(axis=1)
    recalls = [float(np.mean(predicted[truth == index] == index)) for index in range(len(canonical)) if np.any(truth == index)]
    f1s = []
    for index in range(len(canonical)):
        tp = int(np.sum((truth == index) & (predicted == index)))
        fp = int(np.sum((truth != index) & (predicted == index)))
        fn = int(np.sum((truth == index) & (predicted != index)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2.0 * precision * recall / (precision + recall) if precision + recall else 0.0)
    selected = probability[np.arange(len(truth)), truth]
    return {
        "balanced_accuracy_18": float(np.mean(recalls)),
        "macro_f1_18": float(np.mean(f1s)),
        "multi_class_log_loss": float(-np.mean(np.log(np.clip(selected, np.finfo(np.float64).tiny, 1.0)))),
        "accuracy": float(np.mean(predicted == truth)),
    }


def _d2_mass_report(official: Sequence[str], external: Sequence[str], weights: np.ndarray) -> dict[str, Any]:
    canonical = _canonical_labels()
    n_official = len(official)
    labels = np.asarray([*map(str, official), *map(str, external)], dtype=object)
    result = {}
    for label in canonical:
        mask = labels == label
        official_mass = float(weights[:n_official][np.asarray(list(map(str, official)), dtype=object) == label].sum())
        external_mass = float(weights[n_official:][np.asarray(list(map(str, external)), dtype=object) == label].sum())
        result[label] = {
            "total_mass": float(weights[mask].sum()),
            "official_mass": official_mass,
            "external_mass": external_mass,
            "official_to_external_ratio": official_mass / external_mass,
        }
    return result


def _train_e2a_fold(
    model: nn.Module,
    head: nn.Module,
    tokenizer: Any,
    training_frame: Any,
    external: Any,
    *,
    seed: int,
    fold: int,
    device: torch.device,
) -> dict[str, Any]:
    import pandas as pd
    from torch.nn.utils import clip_grad_norm_

    _reset_lora_classifier(model, head, seed)
    _assert_lora_head_only_trainable(model, head)
    external_frame = external[["id", "text", "model"]].copy().reset_index(drop=True)
    official_frame = training_frame[["id", "text", "model", "prompt_id"]].copy().reset_index(drop=True)
    combined = pd.concat([official_frame, external_frame], ignore_index=True)
    if len(combined) != 3953:
        raise DataContractError(f"E2a fold training rows must equal 3,953; found {len(combined)}")
    sequences, pad_id = _encode_e2a_texts(tokenizer, combined.text.astype(str).tolist(), max_length=512)
    labels = np.asarray([_canonical_labels().index(str(label)) for label in combined.model], dtype=np.int64)
    weights = compute_d2_class_mass_weights(official_frame.model.astype(str).tolist(), external_frame.model.astype(str).tolist())
    if len(sequences) != len(labels) or len(labels) != len(weights):
        raise DataContractError("E2a token, label, and 2:1 sample-weight arrays do not align")
    label_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
    weight_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable.extend(parameter for parameter in head.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(E2A_MODEL["learning_rate"]),
        weight_decay=float(E2A_MODEL["weight_decay"]),
    )
    effective_batch = int(E2A_MODEL["effective_batch"])
    microbatch = int(E2A_MODEL["microbatch"])
    epochs = int(E2A_MODEL["epochs"])
    steps_per_epoch = math.ceil(len(combined) / effective_batch)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(math.ceil(total_steps * float(E2A_MODEL["warmup_ratio"]))))

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)
    rng = np.random.default_rng(seed)
    epoch_losses: list[float] = []
    model.eval()
    head.train()
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_dropout.train()
    started = time.perf_counter()
    optimizer_steps = 0
    for epoch in range(epochs):
        order = rng.permutation(len(combined))
        epoch_sum = 0.0
        epoch_rows = 0
        for group_start in range(0, len(order), effective_batch):
            group_indices = order[group_start : group_start + effective_batch]
            denominator = float(len(group_indices))
            optimizer.zero_grad(set_to_none=True)
            for micro_start in range(0, len(group_indices), microbatch):
                micro_indices = group_indices[micro_start : micro_start + microbatch]
                input_ids, attention_mask = _padded_token_batch(sequences, micro_indices, pad_id=pad_id, device=device)
                selected = torch.as_tensor(micro_indices, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden = _backbone_hidden(model, input_ids, attention_mask)
                pooled = _masked_pool(hidden, attention_mask)
                with torch.autocast("cuda", enabled=False):
                    logits = head(pooled).float()
                    per_row = F.cross_entropy(logits, label_tensor[selected], reduction="none")
                    weighted_sum = (per_row * weight_tensor[selected]).sum()
                    loss = weighted_sum / denominator
                if not torch.isfinite(loss):
                    raise FloatingPointError("E2a generated a non-finite weighted CE loss")
                loss.backward()
                epoch_sum += float(weighted_sum.detach().cpu())
                epoch_rows += len(micro_indices)
                del input_ids, attention_mask, hidden, pooled, logits, per_row, weighted_sum, loss, selected
            clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer_steps += 1
        epoch_losses.append(float(epoch_sum / max(epoch_rows, 1)))
        print(
            f"[E2a] fold={fold} epoch={epoch + 1}/3 weighted_ce={epoch_losses[-1]:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.8g}",
            flush=True,
        )
    return {
        "training_seconds": float(time.perf_counter() - started),
        "training_rows": int(len(combined)),
        "official_rows": int(len(official_frame)),
        "external_rows": int(len(external_frame)),
        "effective_batch_size": effective_batch,
        "microbatch_size": microbatch,
        "gradient_accumulation_steps": int(E2A_MODEL["grad_accum"]),
        "optimizer_steps": int(optimizer_steps),
        "warmup_steps": int(warmup_steps),
        "epoch_weighted_mean_ce": epoch_losses,
        "sample_weight_mean": float(weights.mean()),
        "sample_weight_min": float(weights.min()),
        "sample_weight_max": float(weights.max()),
        "training_class_mass": _d2_mass_report(official_frame.model.astype(str).tolist(), external_frame.model.astype(str).tolist(), weights),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in trainable)),
        "lora_target_layers": int(len([name for name, module in model.named_modules() if isinstance(module, LoRALinear)])),
        "seed": int(seed),
    }


def _serialize_e2a_oof(dev: Any, logits: np.ndarray, probabilities: np.ndarray) -> bytes:
    import pandas as pd

    if logits.shape != (len(dev), 18) or probabilities.shape != logits.shape:
        raise DataContractError("E2a OOF arrays must cover the complete 900-row Dev-50 projection")
    frame = pd.DataFrame({
        "id": dev.id.astype(str),
        "prompt_id": dev.prompt_id.astype(str),
        "model": dev.model.astype(str),
        "r06_dev_fold": dev.r06_dev_fold.astype(int),
    })
    for index, label in enumerate(_canonical_labels()):
        frame[f"logit_{label}"] = logits[:, index]
        frame[f"prob_{label}"] = probabilities[:, index]
    return _serialize_oof_parquet(frame, metadata={"experiment_id": E2A_ID, "label_order": "|".join(_canonical_labels())})


def _run_e2a_remote(*, reuse_volume_folds: bool = True) -> dict[str, Any]:
    """Run or SHA-verify all five E2a folds on one ephemeral L40S."""
    import gc
    import pandas as pd
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    root, dev, external, _, split_sha = _load_remote_inputs()
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise DataContractError("remote R06 split SHA differs from the frozen contract")
    MODEL_VOLUME.reload()
    _, cached = _verified_cached_qwen_models()
    cache_entry = cached["qwen3_4b_base"]
    device, device_name = _validate_l40s()
    tokenizer = AutoTokenizer.from_pretrained(
        E2A_MODEL["local_path"], local_files_only=True, use_fast=True, trust_remote_code=False,
    )
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise DataContractError("Qwen tokenizer has no usable padding token")
    run_root = Path(f"/vol/runs/NTL-R06A/{E2A_ID}")
    fold_payloads: dict[int, dict[str, bytes]] = {}
    for fold in range(5):
        fold_dir = run_root / f"fold_{fold}"
        payloads = _read_verified_fold(fold_dir, experiment_id=E2A_ID, fold=fold) if reuse_volume_folds else None
        fold_payloads[fold] = payloads or {}
    need_training = any(not value for value in fold_payloads.values())
    model = head = None
    lora_names: tuple[str, ...] = ()
    if need_training:
        model = AutoModelForCausalLM.from_pretrained(
            E2A_MODEL["local_path"], local_files_only=True, use_safetensors=True,
            trust_remote_code=False, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(device)
        model.config.use_cache = False
        if not hasattr(model, "model") or not hasattr(model.model, "layers"):
            raise DataContractError("Qwen3-4B-Base architecture lacks expected transformer blocks")
        head, lora_names = prepare_lora_classifier(model, hidden_size=int(model.config.hidden_size))
        _assert_lora_head_only_trainable(model, head)
        if any(parameter.dtype != torch.bfloat16 for name, parameter in model.named_parameters() if not parameter.requires_grad):
            raise DataContractError("all frozen Qwen3-4B-Base parameters must remain BF16")
    oof_logits = np.full((len(dev), 18), np.nan, dtype=np.float64)
    oof_probabilities = np.full_like(oof_logits, np.nan)
    cold_start: dict[int, dict[str, Any]] = {}
    fold_reports: dict[int, dict[str, Any]] = {}
    for fold in range(5):
        validation_mask = dev.r06_dev_fold.astype(int).to_numpy() == fold
        outer_train = dev.loc[~validation_mask].reset_index(drop=True)
        outer_val = dev.loc[validation_mask].reset_index(drop=True)
        if len(outer_train) != 720 or len(outer_val) != 180:
            raise DataContractError(f"E2a fold {fold} must contain 720 train and 180 validation rows")
        if fold_payloads[fold]:
            payloads = fold_payloads[fold]
            report = json.loads(payloads["fold_report.json"].decode("utf-8"))
            arrays = _read_prediction_archive(
                payloads["predictions.npz"], expected_ids=outer_val.id.astype(str).tolist(),
                expected_fields=("logits", "probabilities"),
            )
            if (
                arrays["logits"].shape != (len(outer_val), 18)
                or arrays["probabilities"].shape != (len(outer_val), 18)
                or not np.isfinite(arrays["logits"]).all()
                or not np.isfinite(arrays["probabilities"]).all()
                or np.any(arrays["probabilities"] < 0)
                or not np.allclose(arrays["probabilities"].sum(axis=1), 1.0, atol=1e-6)
            ):
                raise DataContractError(f"reused E2a fold {fold} predictions have invalid shapes or values")
            oof_logits[validation_mask] = arrays["logits"].astype(np.float64)
            oof_probabilities[validation_mask] = arrays["probabilities"].astype(np.float64)
            cold = report.get("cold_start", {})
            if not cold.get("bf16_same_batch_reload", {}).get("passed", False):
                raise DataContractError(f"reused E2a fold {fold} lacks a passing BF16 reload gate")
            if fold == 0 and not cold.get("fp32_fold0", {}).get("passed", False):
                raise DataContractError("reused E2a Fold-0 lacks a passing FP32 parity gate")
            cold_start[fold] = cold
            fold_reports[fold] = report
            MODEL_VOLUME.commit()
            continue

        assert model is not None and head is not None
        seed = GLOBAL_SEED + fold
        fold_started = time.perf_counter()
        training = _train_e2a_fold(
            model, head, tokenizer, outer_train, external,
            seed=seed, fold=fold, device=device,
        )
        validation_sequences, validation_pad_id = _encode_e2a_texts(
            tokenizer, outer_val.text.astype(str).tolist(), max_length=512,
        )
        if validation_pad_id != int(pad_id):
            raise DataContractError("Qwen tokenizer padding ID changed within the E2a run")
        logits = _predict_e2a_logits(
            model, head, validation_sequences, pad_id=int(pad_id), device=device,
            batch_size=8, precision="bf16",
        )
        probabilities = _softmax64(logits)
        checkpoint_bytes = _e2a_checkpoint_bytes(
            model, head, fold=fold, seed=seed,
            base_model_revision=str(cache_entry["resolved_commit_sha"]),
            base_model_safetensors_sha256=str(cache_entry["safetensors_manifest_sha256"]),
        )
        checkpoint = _load_e2a_checkpoint(checkpoint_bytes, model, head)
        reloaded_logits = _predict_e2a_logits(
            model, head, validation_sequences, pad_id=int(pad_id), device=device,
            batch_size=8, precision="bf16",
        )
        reload_diff = float(np.max(np.abs(logits - reloaded_logits)))
        reload_mismatch = float(np.mean(logits.argmax(axis=1) != reloaded_logits.argmax(axis=1)))
        bf16_gate = {
            "batch_size": 8,
            "max_abs_logit_diff": reload_diff,
            "label_mismatch_rate": reload_mismatch,
            "max_abs_diff_below_2e_3": bool(reload_diff < 2e-3),
            "zero_label_mismatch": bool(reload_mismatch == 0.0),
            "passed": bool(reload_diff < 2e-3 and reload_mismatch == 0.0),
        }
        if not bf16_gate["passed"]:
            raise DataContractError(f"E2a fold {fold} BF16 same-batch reload parity failed: {bf16_gate}")
        cold = {"bf16_same_batch_reload": bf16_gate}
        if fold == 0:
            # Convert the frozen 4B base to FP32 for the approved small Fold-0
            # determinism check, then return frozen weights to BF16 before Fold 1.
            model.to(dtype=torch.float32)
            fp32_batch1 = _predict_e2a_logits(
                model, head, validation_sequences, pad_id=int(pad_id), device=device,
                batch_size=1, precision="fp32",
            )
            fp32_batch4 = _predict_e2a_logits(
                model, head, validation_sequences, pad_id=int(pad_id), device=device,
                batch_size=4, precision="fp32",
            )
            _load_e2a_checkpoint(checkpoint_bytes, model, head)
            fp32_reloaded = _predict_e2a_logits(
                model, head, validation_sequences, pad_id=int(pad_id), device=device,
                batch_size=4, precision="fp32",
            )
            batch_diff = float(np.max(np.abs(fp32_batch1 - fp32_batch4)))
            reload_fp32_diff = float(np.max(np.abs(fp32_batch4 - fp32_reloaded)))
            batch_mismatch = float(np.mean(fp32_batch1.argmax(axis=1) != fp32_batch4.argmax(axis=1)))
            reload_fp32_mismatch = float(np.mean(fp32_batch4.argmax(axis=1) != fp32_reloaded.argmax(axis=1)))
            fp32_gate = {
                "batch1_vs_batch4_max_abs_logit_diff": batch_diff,
                "batch1_vs_batch4_label_mismatch_rate": batch_mismatch,
                "batch4_vs_reloaded_max_abs_logit_diff": reload_fp32_diff,
                "batch4_vs_reloaded_label_mismatch_rate": reload_fp32_mismatch,
                "passed": bool(batch_diff < 1e-4 and batch_mismatch == 0.0 and reload_fp32_diff < 1e-5 and reload_fp32_mismatch == 0.0),
            }
            cold["fp32_fold0"] = fp32_gate
            if not fp32_gate["passed"]:
                raise DataContractError(f"E2a Fold-0 FP32 determinism/reload parity failed: {fp32_gate}")
            for parameter in model.parameters():
                if not parameter.requires_grad:
                    parameter.data = parameter.data.to(dtype=torch.bfloat16)
            model.eval()
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_dropout.train()
        logits = reloaded_logits
        probabilities = _softmax64(logits)
        report = {
            "format": "r06a_e2a_fold_report_v1",
            "experiment_id": E2A_ID,
            "fold": fold,
            "seed": seed,
            "validation_rows": int(len(outer_val)),
            "validation_prompts": int(outer_val.prompt_id.nunique()),
            "training": training,
            "base_model_repo_id": E2A_MODEL["repo_id"],
            "base_model_license": E2A_MODEL["license"],
            "base_model_revision": str(cache_entry["resolved_commit_sha"]),
            "base_model_safetensors_sha256": str(cache_entry["safetensors_manifest_sha256"]),
            "lora": {
                "rank": 16, "alpha": 32.0, "dropout": 0.05,
                "targets": list(E2A_MODEL["target_modules"]),
                "wrapped_modules": len(lora_names),
            },
            "head": "FP32 Linear(2*hidden_size, 18) over masked mean pool concatenated with last nonpad token",
            "validation_metrics": _probability_metrics(outer_val.model.astype(str).tolist(), probabilities),
            "cold_start": cold,
            "checkpoint_dtype": "float32",
            "checkpoint_size_bytes": len(checkpoint_bytes),
            "fold_wall_seconds": float(time.perf_counter() - fold_started),
            **_scope_metadata(split_sha),
        }
        predictions_bytes = _serialize_npz(
            ids=np.asarray(outer_val.id.astype(str).tolist(), dtype=str),
            logits=logits.astype(np.float32),
            probabilities=probabilities.astype(np.float32),
            fold=np.asarray([fold], dtype=np.int64),
            **{key: np.asarray([value], dtype=str) for key, value in _scope_metadata(split_sha).items()},
        )
        report_bytes = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        written = _write_fold_artifacts(
            run_root / f"fold_{fold}",
            {"checkpoint.pt": checkpoint_bytes, "predictions.npz": predictions_bytes, "fold_report.json": report_bytes},
            E2A_ID,
            fold,
        )
        if _read_verified_fold(run_root / f"fold_{fold}", experiment_id=E2A_ID, fold=fold) is None:
            raise DataContractError(f"E2a fold {fold} failed immediate SHA-256 artifact verification")
        oof_logits[validation_mask] = logits
        oof_probabilities[validation_mask] = probabilities
        cold_start[fold] = cold
        fold_reports[fold] = report
        MODEL_VOLUME.commit()
        gc.collect()
        torch.cuda.empty_cache()

    if not np.isfinite(oof_logits).all() or not np.isfinite(oof_probabilities).all():
        raise DataContractError("E2a OOF does not cover all 900 Dev-50 rows")
    oof_bytes = _serialize_e2a_oof(dev, oof_logits, oof_probabilities)
    (run_root / "oof.parquet").write_bytes(oof_bytes)
    MODEL_VOLUME.commit()
    result_files: dict[str, bytes] = {f"runs/NTL-R06A/{E2A_ID}/oof.parquet": oof_bytes}
    for fold in range(5):
        verified = _read_verified_fold(run_root / f"fold_{fold}", experiment_id=E2A_ID, fold=fold)
        if verified is None:
            raise DataContractError(f"E2a fold {fold} artifacts failed post-commit SHA-256 verification")
        result_files.update({
            f"runs/NTL-R06A/{E2A_ID}/fold_{fold}/{name}": payload
            for name, payload in verified.items()
            if name != "checkpoint.pt"
        })
        result_files[f"runs/NTL-R06A/{E2A_ID}/fold_{fold}/artifact_manifest.json"] = (run_root / f"fold_{fold}/artifact_manifest.json").read_bytes()
    elapsed = float(time.perf_counter() - started)
    del model, head, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "status": "COMPLETED",
        "architecture": "Qwen3-4B-Base-LoRA",
        "experiment_id": E2A_ID,
        "model_repo_id": E2A_MODEL["repo_id"],
        "model_license": E2A_MODEL["license"],
        "base_model_revision": str(cache_entry["resolved_commit_sha"]),
        "base_model_safetensors_sha256": str(cache_entry["safetensors_manifest_sha256"]),
        "device": device_name,
        "gpu_invocation_wall_seconds": elapsed,
        "completed_folds": list(range(5)),
        "cold_start_contract": {str(key): value for key, value in cold_start.items()},
        "per_fold": {str(key): value for key, value in fold_reports.items()},
        "files": result_files,
        **_scope_metadata(split_sha),
    }


def _m7c1_checkpoint_bytes(
    adapter: nn.Module,
    *,
    fold: int,
    base_model_revision: str,
    base_model_safetensors_sha256: str,
) -> bytes:
    state = {
        name: value.detach().to(device="cpu", dtype=torch.float32).clone()
        for name, value in adapter.state_dict().items()
    }
    payload = {
        "format": "r06a_m7c1_shared_trunk_checkpoint_v1",
        "state_dict": state,
        "fold": int(fold),
        "base_model_repo_id": M7C1_MODEL["repo_id"],
        "base_model_revision": base_model_revision,
        "base_model_safetensors_sha256": base_model_safetensors_sha256,
        "adapter_rank": 4,
        "adapter_alpha": 4.0,
        "label_order": list(_canonical_labels()),
        "checkpoint_dtype": "float32",
        **_scope_metadata(),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _serialize_m7c1_oof(
    dev: Any,
    scores: np.ndarray,
    probabilities: np.ndarray,
    *,
    experiment_id: str,
    arm: str,
) -> bytes:
    import pandas as pd

    if scores.shape != (len(dev), 18) or probabilities.shape != scores.shape:
        raise DataContractError(f"M7C1 {arm} OOF arrays must cover all 900 Dev-50 rows")
    frame = pd.DataFrame({
        "id": dev.id.astype(str),
        "prompt_id": dev.prompt_id.astype(str),
        "model": dev.model.astype(str),
        "r06_dev_fold": dev.r06_dev_fold.astype(int),
    })
    for index, label in enumerate(_canonical_labels()):
        frame[f"score_{label}"] = scores[:, index]
        frame[f"prob_{label}"] = probabilities[:, index]
    return _serialize_oof_parquet(
        frame,
        metadata={"experiment_id": experiment_id, "scoring_arm": arm, "label_order": "|".join(_canonical_labels())},
    )


def _run_m7c1_full5_remote(*, reuse_volume_folds: bool = True) -> dict[str, Any]:
    """Complete five M7C1 folds with the registered inner-OOF A1-TB path."""
    import gc
    import pandas as pd
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
    from whatsllm.experiments.r06a.m7c1_shared_trunk import (
        Qwen3SharedTrunkExecutor,
        SharedTrunkValueAdapter,
        calibrate_a1_tb,
        fit_inner_oof_a1_tb,
    )
    from whatsllm.experiments.r06a.modal_r06a_lm import (
        _inner_prompt_split,
        _load_r06a_inputs,
        _metric_summary,
        _nll_from_hidden,
        _nll_from_logits,
        _padded_batch,
        _probability_metrics,
        _score_m7c1_scores,
        _serial_shared_parity,
        _train_m7c1_adapter,
        _within_triple_accuracy,
    )

    started = time.perf_counter()
    dev, external, split_sha, b03_probabilities = _load_r06a_inputs(include_b03=True)
    if split_sha != EXPECTED_SPLIT_SHA256 or len(dev) != 900 or len(external) != 3233:
        raise DataContractError("M7C1 inputs do not satisfy the frozen Dev-50/P1/P2 contract")
    MODEL_VOLUME.reload()
    _, cached = _verified_cached_qwen_models()
    cache_entry = cached["qwen3"]
    device, device_name = _validate_l40s()
    run_root = Path(f"/vol/runs/NTL-R06A/{M7C1_RUN_ID}")
    fold_payloads: dict[int, dict[str, bytes]] = {}
    for fold in range(5):
        payloads = _read_verified_fold(
            run_root / f"fold_{fold}", experiment_id=M7C1_RUN_ID, fold=fold,
        ) if reuse_volume_folds else None
        fold_payloads[fold] = payloads or {}
    need_training = any(not value for value in fold_payloads.values())
    tokenizer = None
    model = None
    parity: dict[str, Any]
    if need_training:
        tokenizer = AutoTokenizer.from_pretrained(
            M7C1_MODEL["local_path"], local_files_only=True, use_fast=True, trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            M7C1_MODEL["local_path"], local_files_only=True, use_safetensors=True,
            trust_remote_code=False, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        ).to(device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if len(model.model.layers) != 28:
            raise DataContractError(f"Qwen3-1.7B-Base must expose 28 blocks, found {len(model.model.layers)}")
        value_projection = model.model.layers[-1].self_attn.v_proj
        d_in, d_out = int(value_projection.in_features), int(value_projection.out_features)
        if d_in != int(model.config.hidden_size):
            raise DataContractError("M7C1 final-block v_proj dimension differs from hidden_size")
        torch.manual_seed(20261209)
        parity_adapter = SharedTrunkValueAdapter(
            conditions=CANONICAL_LABELS,
            families=[LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS],
            in_features=d_in,
            out_features=d_out,
            rank=4,
            alpha=4.0,
        ).to(device, dtype=torch.float32)
        with torch.no_grad():
            parity_adapter.family_means.normal_(mean=0.0, std=1e-3)
            for contrast in parity_adapter.contrast_parameters:
                contrast.normal_(mean=0.0, std=1e-3)
        parity_executor = Qwen3SharedTrunkExecutor(model, parity_adapter)
        fold0_train = dev.loc[dev.r06_dev_fold.astype(int) != 0].reset_index(drop=True)
        if len(fold0_train) != 720 or fold0_train.prompt_id.nunique() != 40:
            raise DataContractError("M7C1 Fold-0 training side must contain 720 rows from 40 prompts")
        parity = _serial_shared_parity(
            parity_executor, tokenizer, fold0_train.text.iloc[:8].astype(str).tolist(), tolerance=1e-4,
        )
        parity["comparison_dtype"] = "float32"
        parity["v_proj_dimensions"] = {"in_features": d_in, "out_features": d_out}
        if not parity["passed"]:
            raise DataContractError(f"M7C1 serial-vs-shared FP32 parity failed: {parity}")
        model.to(dtype=torch.bfloat16)
        del parity_executor, parity_adapter
        gc.collect()
        torch.cuda.empty_cache()
    else:
        first_report = json.loads(fold_payloads[0]["fold_report.json"].decode("utf-8"))
        parity = first_report.get("serial_shared_fp32_parity", {})
        if not parity.get("passed", False) or parity.get("rows") != 8:
            raise DataContractError("reused M7C1 folds lack the required 8-row FP32 serial/shared parity evidence")

    score_c0 = np.full((len(dev), len(CANONICAL_LABELS)), np.nan, dtype=np.float64)
    prob_c0 = np.full_like(score_c0, np.nan)
    score_c1n = np.full_like(score_c0, np.nan)
    prob_c1n = np.full_like(score_c0, np.nan)
    fold_reports: dict[int, dict[str, Any]] = {}
    for fold in range(5):
        mask = dev.r06_dev_fold.astype(int).to_numpy() == fold
        outer_train = dev.loc[~mask].reset_index(drop=True)
        outer_val = dev.loc[mask].reset_index(drop=True)
        if len(outer_train) != 720 or len(outer_val) != 180:
            raise DataContractError(f"M7C1 fold {fold} must contain 720 train and 180 validation rows")
        if fold_payloads[fold]:
            payloads = fold_payloads[fold]
            report = json.loads(payloads["fold_report.json"].decode("utf-8"))
            arrays = _read_prediction_archive(
                payloads["predictions.npz"], expected_ids=outer_val.id.astype(str).tolist(),
                expected_fields=("scores_C0", "probabilities_C0", "scores_C1n", "probabilities_C1n"),
            )
            for field in ("scores_C0", "probabilities_C0", "scores_C1n", "probabilities_C1n"):
                if arrays[field].shape != (len(outer_val), 18) or not np.isfinite(arrays[field]).all():
                    raise DataContractError(f"reused M7C1 fold {fold} has invalid {field}")
            for field in ("probabilities_C0", "probabilities_C1n"):
                if np.any(arrays[field] < 0) or not np.allclose(arrays[field].sum(axis=1), 1.0, atol=1e-6):
                    raise DataContractError(f"reused M7C1 fold {fold} has unnormalized {field}")
            score_c0[mask] = arrays["scores_C0"].astype(np.float64)
            prob_c0[mask] = arrays["probabilities_C0"].astype(np.float64)
            score_c1n[mask] = arrays["scores_C1n"].astype(np.float64)
            prob_c1n[mask] = arrays["probabilities_C1n"].astype(np.float64)
            fold_reports[fold] = report
            MODEL_VOLUME.commit()
            continue

        assert model is not None and tokenizer is not None
        fold_started = time.perf_counter()
        inner_split = _inner_prompt_split(outer_train.prompt_id.astype(str).tolist(), seed=20261207 + fold)
        inner_mask = outer_train.prompt_id.astype(str).map(inner_split).to_numpy(dtype=int) == 0
        inner_cal = outer_train.loc[inner_mask].reset_index(drop=True)
        inner_fit = outer_train.loc[~inner_mask].reset_index(drop=True)
        if len(inner_fit) != 540 or len(inner_cal) != 180 or inner_cal.prompt_id.nunique() != 10:
            raise DataContractError("M7C1 inner calibration must contain 180 rows from ten training-side prompts")
        pilot = _train_m7c1_adapter(
            model, inner_fit, external, tokenizer=tokenizer,
            seed=20261209 + fold, fold_label=f"fold{fold}_inner_pilot",
        )
        cal_start = time.perf_counter()
        inner_c0 = _score_m7c1_scores(pilot["executor"], tokenizer, inner_cal.text.astype(str).tolist(), mode="C0")
        inner_c1n = _score_m7c1_scores(pilot["executor"], tokenizer, inner_cal.text.astype(str).tolist(), mode="C1n")
        cal_score_seconds = time.perf_counter() - cal_start
        outer_prompts = set(outer_val.prompt_id.astype(str))
        calibration_start = time.perf_counter()
        c0_calibrator = fit_inner_oof_a1_tb(
            inner_c0, inner_cal.model.astype(str).tolist(), inner_cal.prompt_id.astype(str).tolist(),
            outer_validation_prompt_ids=outer_prompts,
        )
        c1n_calibrator = fit_inner_oof_a1_tb(
            inner_c1n, inner_cal.model.astype(str).tolist(), inner_cal.prompt_id.astype(str).tolist(),
            outer_validation_prompt_ids=outer_prompts,
        )
        calibration_fit_seconds = time.perf_counter() - calibration_start
        pilot_evidence = {key: value for key, value in pilot.items() if key not in {"adapter", "executor"}}
        del pilot
        gc.collect()
        torch.cuda.empty_cache()
        final_model = _train_m7c1_adapter(
            model, outer_train, external, tokenizer=tokenizer,
            seed=20261290 + fold, fold_label=f"fold{fold}_outer",
        )
        scoring_start = time.perf_counter()
        fold_score_c0 = _score_m7c1_scores(final_model["executor"], tokenizer, outer_val.text.astype(str).tolist(), mode="C0")
        fold_score_c1n = _score_m7c1_scores(final_model["executor"], tokenizer, outer_val.text.astype(str).tolist(), mode="C1n")
        scoring_seconds = time.perf_counter() - scoring_start
        fold_prob_c0 = calibrate_a1_tb(fold_score_c0, c0_calibrator)
        fold_prob_c1n = calibrate_a1_tb(fold_score_c1n, c1n_calibrator)
        score_c0[mask] = fold_score_c0
        prob_c0[mask] = fold_prob_c0
        score_c1n[mask] = fold_score_c1n
        prob_c1n[mask] = fold_prob_c1n
        b03_fold = b03_probabilities[mask]
        blend_c0 = 0.8 * b03_fold + 0.2 * fold_prob_c0
        blend_c0 /= blend_c0.sum(axis=1, keepdims=True)
        labels = outer_val.model.astype(str).tolist()
        fold_report = {
            "format": "r06a_m7c1_full5_fold_report_v1",
            "experiment_id": M7C1_RUN_ID,
            "fold": fold,
            "outer_train_rows": len(outer_train),
            "outer_validation_rows": len(outer_val),
            "outer_train_prompts": int(outer_train.prompt_id.nunique()),
            "outer_validation_prompts": int(outer_val.prompt_id.nunique()),
            "inner_fit_rows": len(inner_fit),
            "inner_calibration_rows": len(inner_cal),
            "inner_calibration_prompts": int(inner_cal.prompt_id.nunique()),
            "inner_calibration_uses_outer_validation": False,
            "inner_pilot": pilot_evidence,
            "outer_final_model": {key: value for key, value in final_model.items() if key not in {"adapter", "executor"}},
            "calibration": {"C0": c0_calibrator, "C1n": c1n_calibrator},
            "calibration_score_seconds": float(cal_score_seconds),
            "calibration_fit_seconds": float(calibration_fit_seconds),
            "outer_score_seconds": float(scoring_seconds),
            "C0": {**_metric_summary(labels, fold_prob_c0), "within_triple_accuracy": _within_triple_accuracy(labels, fold_prob_c0)},
            "C1n": {**_metric_summary(labels, fold_prob_c1n), "within_triple_accuracy": _within_triple_accuracy(labels, fold_prob_c1n)},
            "B03_D2": {**_metric_summary(labels, b03_fold), "within_triple_accuracy": _within_triple_accuracy(labels, b03_fold)},
            "fixed_0_8_B03_plus_0_2_C0": {
                **_metric_summary(labels, blend_c0),
                "within_triple_accuracy": _within_triple_accuracy(labels, blend_c0),
                "delta_balanced_accuracy_vs_B03": float(_metric_summary(labels, blend_c0)["balanced_accuracy_18"] - _metric_summary(labels, b03_fold)["balanced_accuracy_18"]),
                "delta_log_loss_vs_B03": float(_metric_summary(labels, blend_c0)["multi_class_log_loss"] - _metric_summary(labels, b03_fold)["multi_class_log_loss"]),
            },
            "serial_shared_fp32_parity": parity if fold == 0 else None,
            "base_model_repo_id": M7C1_MODEL["repo_id"],
            "base_model_revision": str(cache_entry["resolved_commit_sha"]),
            "base_model_safetensors_sha256": str(cache_entry["safetensors_manifest_sha256"]),
            "wall_seconds": float(time.perf_counter() - fold_started),
            **_scope_metadata(split_sha),
        }
        checkpoint_bytes = _m7c1_checkpoint_bytes(
            final_model["adapter"], fold=fold,
            base_model_revision=str(cache_entry["resolved_commit_sha"]),
            base_model_safetensors_sha256=str(cache_entry["safetensors_manifest_sha256"]),
        )
        with torch.no_grad():
            reloaded = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
        if not isinstance(reloaded, dict) or reloaded.get("format") != "r06a_m7c1_shared_trunk_checkpoint_v1":
            raise DataContractError("M7C1 safe adapter checkpoint did not reload")
        predictions_bytes = _serialize_npz(
            ids=np.asarray(outer_val.id.astype(str).tolist(), dtype=str),
            scores_C0=fold_score_c0.astype(np.float32),
            probabilities_C0=fold_prob_c0.astype(np.float32),
            scores_C1n=fold_score_c1n.astype(np.float32),
            probabilities_C1n=fold_prob_c1n.astype(np.float32),
            fold=np.asarray([fold], dtype=np.int64),
            **{key: np.asarray([value], dtype=str) for key, value in _scope_metadata(split_sha).items()},
        )
        report_bytes = (json.dumps(fold_report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        _write_fold_artifacts(
            run_root / f"fold_{fold}",
            {"checkpoint.pt": checkpoint_bytes, "predictions.npz": predictions_bytes, "fold_report.json": report_bytes},
            M7C1_RUN_ID,
            fold,
        )
        if _read_verified_fold(run_root / f"fold_{fold}", experiment_id=M7C1_RUN_ID, fold=fold) is None:
            raise DataContractError(f"M7C1 fold {fold} failed immediate SHA-256 artifact verification")
        fold_reports[fold] = fold_report
        del final_model, checkpoint_bytes, reloaded
        gc.collect()
        torch.cuda.empty_cache()
        MODEL_VOLUME.commit()

    if any(not np.isfinite(matrix).all() for matrix in (score_c0, prob_c0, score_c1n, prob_c1n)):
        raise DataContractError("M7C1 full-five-fold OOF arrays are incomplete")
    c0_oof = _serialize_m7c1_oof(dev, score_c0, prob_c0, experiment_id=M7C1_C0_ID, arm="C0")
    c1n_oof = _serialize_m7c1_oof(dev, score_c1n, prob_c1n, experiment_id=M7C1_C1N_ID, arm="C1n")
    c0_path = Path(f"/vol/runs/NTL-R06A/{M7C1_C0_ID}/oof.parquet")
    c1n_path = Path(f"/vol/runs/NTL-R06A/{M7C1_C1N_ID}/oof.parquet")
    c0_path.parent.mkdir(parents=True, exist_ok=True)
    c1n_path.parent.mkdir(parents=True, exist_ok=True)
    c0_path.write_bytes(c0_oof)
    c1n_path.write_bytes(c1n_oof)
    MODEL_VOLUME.commit()
    result_files: dict[str, bytes] = {
        f"runs/NTL-R06A/{M7C1_C0_ID}/oof.parquet": c0_oof,
        f"runs/NTL-R06A/{M7C1_C1N_ID}/oof.parquet": c1n_oof,
    }
    for fold in range(5):
        fold_dir = run_root / f"fold_{fold}"
        verified = _read_verified_fold(fold_dir, experiment_id=M7C1_RUN_ID, fold=fold)
        if verified is None:
            raise DataContractError(f"M7C1 fold {fold} failed post-commit SHA-256 verification")
        result_files.update({
            f"runs/NTL-R06A/{M7C1_RUN_ID}/fold_{fold}/{name}": payload
            for name, payload in verified.items()
            if name != "checkpoint.pt"
        })
        result_files[f"runs/NTL-R06A/{M7C1_RUN_ID}/fold_{fold}/artifact_manifest.json"] = (fold_dir / "artifact_manifest.json").read_bytes()
    elapsed = float(time.perf_counter() - started)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "status": "COMPLETED",
        "architecture": "Qwen3-1.7B-Base-M7C1-shared-trunk",
        "experiment_id": M7C1_RUN_ID,
        "model_repo_id": M7C1_MODEL["repo_id"],
        "base_model_revision": str(cache_entry["resolved_commit_sha"]),
        "base_model_safetensors_sha256": str(cache_entry["safetensors_manifest_sha256"]),
        "device": device_name,
        "gpu_invocation_wall_seconds": elapsed,
        "completed_folds": list(range(5)),
        "serial_shared_fp32_parity": parity,
        "per_fold": {str(key): value for key, value in fold_reports.items()},
        "files": result_files,
        **_scope_metadata(split_sha),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        payload = bytes(value)
        return {"size_bytes": len(payload), "sha256": _sha256_bytes(payload)}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _resolve_output_payload(files: Mapping[str, bytes], relative_path: str) -> bytes:
    payload = files.get(relative_path)
    if payload is not None:
        if not isinstance(payload, bytes):
            raise DataContractError(f"compact pullback payload is not bytes: {relative_path}")
        return payload
    local_path = PROJECT_ROOT / relative_path
    if local_path.is_file():
        return local_path.read_bytes()
    raise DataContractError(f"required OOF artifact is unavailable locally and remotely: {relative_path}")


def _read_scoped_oof(
    files: Mapping[str, bytes],
    relative_path: str,
    *,
    experiment_id: str,
):
    import pyarrow.parquet as pq

    payload = _resolve_output_payload(files, relative_path)
    table = pq.read_table(io.BytesIO(payload))
    metadata = table.schema.metadata or {}
    for key, value in _scope_metadata().items():
        if metadata.get(key.encode("ascii")) != value.encode("ascii"):
            raise DataContractError(f"OOF scope metadata is invalid for {experiment_id}: {key}")
    if metadata.get(b"experiment_id", b"").decode("utf-8") != experiment_id:
        raise DataContractError(f"OOF experiment_id metadata is invalid for {experiment_id}")
    frame = table.to_pandas()
    if len(frame) != 900 or frame.id.astype(str).duplicated().any():
        raise DataContractError(f"OOF must contain 900 unique rows for {experiment_id}")
    labels = _canonical_labels()
    columns = [f"prob_{label}" for label in labels]
    if not set(["id", "prompt_id", "model", "r06_dev_fold", *columns]).issubset(frame.columns):
        raise DataContractError(f"OOF schema lacks truth, fold, or probability columns for {experiment_id}")
    probabilities = frame[columns].to_numpy(dtype=np.float64)
    if (
        probabilities.shape != (900, 18)
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    ):
        raise DataContractError(f"OOF probabilities are invalid for {experiment_id}")
    frame["id"] = frame.id.astype(str)
    frame["prompt_id"] = frame.prompt_id.astype(str)
    frame["model"] = frame.model.astype(str)
    return frame.reset_index(drop=True), probabilities


def _analyze_compact_outputs(
    files: Mapping[str, bytes],
    gpu_results: Sequence[Mapping[str, Any]],
    cache_result: Mapping[str, Any],
) -> tuple[dict[str, Any], str, str]:
    import pandas as pd
    import pyarrow.parquet as pq
    from whatsllm.metrics import evaluate_predictions, paired_prompt_cluster_bootstrap
    from whatsllm.schema import CANONICAL_LABELS
    from whatsllm.experiments.r06a.modal_r06a_lm import _within_triple_accuracy

    oof_paths = {
        E2A_ID: f"runs/NTL-R06A/{E2A_ID}/oof.parquet",
        M7C1_C0_ID: f"runs/NTL-R06A/{M7C1_C0_ID}/oof.parquet",
        M7C1_C1N_ID: f"runs/NTL-R06A/{M7C1_C1N_ID}/oof.parquet",
    }
    oof_data: dict[str, tuple[Any, np.ndarray]] = {}
    missing = []
    for experiment_id, relative in oof_paths.items():
        if relative not in files and not (PROJECT_ROOT / relative).is_file():
            missing.append(experiment_id)
            continue
        oof_data[experiment_id] = _read_scoped_oof(files, relative, experiment_id=experiment_id)
    if missing:
        partial = {
            "format": "r06a_explore_e2_causal_lora_summary_v1",
            "status": "PARTIAL_INPUTS_UNAVAILABLE",
            "missing_oof_experiments": missing,
            "available_oof_experiments": sorted(oof_data),
            "cache": _json_safe(cache_result),
            "gpu_invocations": [
                {
                    "experiment_id": item.get("experiment_id"),
                    "model_repo_id": item.get("model_repo_id"),
                    "device": item.get("device"),
                    "gpu_invocation_wall_seconds": item.get("gpu_invocation_wall_seconds"),
                }
                for item in gpu_results
            ],
            "paired_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            **_scope_metadata(),
        }
        metrics_csv = pd.DataFrame(columns=["prediction_id", "balanced_accuracy_18", "macro_f1_18", "multi_class_log_loss", "l40s_gpu_seconds"]).to_csv(index=False, lineterminator="\n")
        bootstrap_csv = pd.DataFrame(columns=["comparison", "control", "treatment", "n_prompt_clusters", "n_resamples", "delta_mean", "delta_ci95_low", "delta_ci95_high"]).to_csv(index=False, lineterminator="\n")
        return partial, metrics_csv, bootstrap_csv

    truth = oof_data[E2A_ID][0][["id", "prompt_id", "model"]].copy()
    ids = truth.id.astype(str).tolist()
    reference_labels = truth.model.astype(str).tolist()
    reference_prompts = truth.prompt_id.astype(str).tolist()
    reference_folds = oof_data[E2A_ID][0].r06_dev_fold.astype(int).tolist()
    for experiment_id, (frame, _) in oof_data.items():
        if (
            frame.id.astype(str).tolist() != ids
            or frame.model.astype(str).tolist() != reference_labels
            or frame.prompt_id.astype(str).tolist() != reference_prompts
            or frame.r06_dev_fold.astype(int).tolist() != reference_folds
        ):
            raise DataContractError(f"OOF row order or truth differs for {experiment_id}")

    b03_path = PROJECT_ROOT / APPROVED_DATA_UPLOADS[5]
    b03_table = pq.read_table(b03_path)
    b03_metadata = b03_table.schema.metadata or {}
    for key, value in _scope_metadata().items():
        if b03_metadata.get(key.encode("ascii")) != value.encode("ascii"):
            raise DataContractError("local B03_D2 OOF scope metadata is invalid")
    b03_frame = b03_table.select(["id", *[f"prob_{label}" for label in CANONICAL_LABELS]]).to_pandas()
    b03_frame["id"] = b03_frame.id.astype(str)
    if len(b03_frame) != 900 or b03_frame.id.duplicated().any() or set(b03_frame.id) != set(ids):
        raise DataContractError("B03_D2 comparator must align to all 900 Dev-50 IDs")
    b03_frame = b03_frame.set_index("id").loc[ids]
    b03_probabilities = b03_frame[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    if not np.isfinite(b03_probabilities).all() or not np.allclose(b03_probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise DataContractError("B03_D2 comparator probabilities are invalid")

    e2a_probabilities = oof_data[E2A_ID][1]
    c0_probabilities = oof_data[M7C1_C0_ID][1]
    c1n_probabilities = oof_data[M7C1_C1N_ID][1]
    probability_map: dict[str, np.ndarray] = {
        "B03_D2": b03_probabilities,
        E2A_ID: e2a_probabilities,
        M7C1_C0_ID: c0_probabilities,
        M7C1_C1N_ID: c1n_probabilities,
        "blend_0p5_E2a_0p5_B03_D2": 0.5 * e2a_probabilities + 0.5 * b03_probabilities,
        "blend_0p8_B03_D2_0p2_M7C1_C0": 0.8 * b03_probabilities + 0.2 * c0_probabilities,
        "blend_0p8_B03_D2_0p2_E2a": 0.8 * b03_probabilities + 0.2 * e2a_probabilities,
    }
    for key, probability in probability_map.items():
        probability_map[key] = probability / probability.sum(axis=1, keepdims=True)
    gpu_by_experiment: dict[str, float] = {}
    for result in gpu_results:
        experiment_id = result.get("experiment_id")
        if isinstance(experiment_id, str):
            gpu_by_experiment[experiment_id] = float(result.get("gpu_invocation_wall_seconds", 0.0))
    prediction_gpu_seconds = {
        "B03_D2": 0.0,
        E2A_ID: gpu_by_experiment.get(E2A_ID),
        M7C1_C0_ID: gpu_by_experiment.get(M7C1_RUN_ID),
        M7C1_C1N_ID: gpu_by_experiment.get(M7C1_RUN_ID),
        "blend_0p5_E2a_0p5_B03_D2": gpu_by_experiment.get(E2A_ID),
        "blend_0p8_B03_D2_0p2_M7C1_C0": gpu_by_experiment.get(M7C1_RUN_ID),
        "blend_0p8_B03_D2_0p2_E2a": gpu_by_experiment.get(E2A_ID),
    }
    metric_results: dict[str, Any] = {}
    prediction_frames: dict[str, Any] = {}
    metric_rows = []
    for prediction_id, probabilities in probability_map.items():
        predicted = pd.DataFrame({"id": ids, "model": [CANONICAL_LABELS[index] for index in probabilities.argmax(axis=1)]})
        probability_frame = pd.DataFrame(probabilities, columns=list(CANONICAL_LABELS))
        probability_frame.insert(0, "id", ids)
        library_metrics = evaluate_predictions(truth, predicted, probability_frame)
        metric = _probability_metrics(reference_labels, probabilities)
        brier_truth = np.asarray([CANONICAL_LABELS.index(label) for label in reference_labels], dtype=np.int64)
        metric["multi_class_brier_score"] = float(np.mean(np.sum((probabilities - np.eye(18)[brier_truth]) ** 2, axis=1)))
        metric["within_triple_accuracy"] = _within_triple_accuracy(reference_labels, probabilities)
        metric["l40s_gpu_seconds"] = prediction_gpu_seconds[prediction_id]
        metric["library_metrics"] = _json_safe(library_metrics)
        metric_results[prediction_id] = metric
        prediction_frames[prediction_id] = predicted
        row = {
            **_scope_metadata(),
            "prediction_id": prediction_id,
            "balanced_accuracy_18": metric["balanced_accuracy_18"],
            "macro_f1_18": metric["macro_f1_18"],
            "multi_class_log_loss": metric["multi_class_log_loss"],
            "multi_class_brier_score": metric["multi_class_brier_score"],
            "accuracy": metric["accuracy"],
            "n_rows": len(ids),
            "l40s_gpu_seconds": metric["l40s_gpu_seconds"],
        }
        for name, score in metric["within_triple_accuracy"].items():
            row[f"within_triple_accuracy_{name}"] = score
        metric_rows.append(row)

    comparisons = [
        ("E2a_vs_B03_D2", "B03_D2", E2A_ID),
        ("M7C1_C0_vs_B03_D2", "B03_D2", M7C1_C0_ID),
        ("M7C1_C1n_vs_B03_D2", "B03_D2", M7C1_C1N_ID),
        ("blend_E2a_B03_vs_B03_D2", "B03_D2", "blend_0p5_E2a_0p5_B03_D2"),
        ("blend_B03_M7C1_C0_vs_B03_D2", "B03_D2", "blend_0p8_B03_D2_0p2_M7C1_C0"),
        ("blend_B03_E2a_vs_B03_D2", "B03_D2", "blend_0p8_B03_D2_0p2_E2a"),
    ]
    bootstrap_results: dict[str, Any] = {}
    bootstrap_rows = []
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
            **_json_safe(result),
        }
        delta = result["delta_b_minus_a"]
        bootstrap_rows.append({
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
        })
    measured_gpu_seconds = float(sum(float(result.get("gpu_invocation_wall_seconds", 0.0)) for result in gpu_results))
    summary = {
        "format": "r06a_explore_e2_causal_lora_summary_v1",
        "status": "COMPLETED",
        "app": APP_NAME,
        "gpu": "Nvidia L40S",
        "gpu_usd_per_hour": L40S_USD_PER_HOUR,
        "gpu_invocations": [
            {
                "experiment_id": result.get("experiment_id"),
                "model_repo_id": result.get("model_repo_id"),
                "base_model_revision": result.get("base_model_revision"),
                "base_model_safetensors_sha256": result.get("base_model_safetensors_sha256"),
                "device": result.get("device"),
                "gpu_invocation_wall_seconds": result.get("gpu_invocation_wall_seconds"),
                "estimated_l40s_cost_usd": float(result.get("gpu_invocation_wall_seconds", 0.0)) / 3600.0 * L40S_USD_PER_HOUR,
                "per_fold_gpu_wall_seconds": {
                    str(fold): report.get("fold_wall_seconds", report.get("wall_seconds"))
                    for fold, report in result.get("per_fold", {}).items()
                },
            }
            for result in gpu_results
        ],
        "total_l40s_container_wall_seconds": measured_gpu_seconds,
        "estimated_l40s_cost_usd": measured_gpu_seconds / 3600.0 * L40S_USD_PER_HOUR,
        "billing_reserve_multiplier": BILLING_RESERVE_MULTIPLIER,
        "estimated_l40s_cost_with_reserve_usd": measured_gpu_seconds / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER,
        "cache": _json_safe(cache_result),
        "prediction_metrics": metric_results,
        "paired_prompt_cluster_bootstrap": bootstrap_results,
        "paired_bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "paired_bootstrap_seed": BOOTSTRAP_SEED,
        "comparisons": [item[0] for item in comparisons],
        "within_triple_metric": "argmax restricted to each registered sibling triple",
        **_scope_metadata(),
    }
    metrics_csv = pd.DataFrame(metric_rows).to_csv(index=False, lineterminator="\n")
    bootstrap_csv = pd.DataFrame(bootstrap_rows).to_csv(index=False, lineterminator="\n")
    return summary, metrics_csv, bootstrap_csv


def _write_compact_pullback(files: Mapping[str, bytes]) -> list[str]:
    root = PROJECT_ROOT.resolve()
    written = []
    for relative, payload in sorted(files.items()):
        path_part = Path(relative)
        if path_part.is_absolute() or ".." in path_part.parts or path_part.parts[:2] != ("runs", "NTL-R06A"):
            raise DataContractError(f"Modal returned an unapproved pullback path: {relative}")
        if _forbidden_filename(relative) or not isinstance(payload, bytes):
            raise DataContractError(f"Modal returned an unsafe pullback artifact: {relative}")
        destination = (root / path_part).resolve(strict=False)
        try:
            destination.relative_to(root)
        except ValueError as exc:
            raise DataContractError("compact pullback path escapes the project root") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        written.append(path_part.as_posix())
    return written


def _write_cost_ledger(
    *,
    started_at_utc: str,
    completed_at_utc: str,
    cache_result: Mapping[str, Any],
    gpu_results: Sequence[Mapping[str, Any]],
) -> None:
    artifact_root = PROJECT_ROOT / "research/NTL-R06A/artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    ledger_path = artifact_root / "modal_cost_ledger.json"
    if ledger_path.is_file():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataContractError("existing Modal cost ledger is malformed; refusing to replace it") from exc
        if not isinstance(ledger, dict):
            raise DataContractError("existing Modal cost ledger must be a JSON object")
    else:
        ledger = {"format_version": "modal_cost_ledger_v1", "runs": []}
    if "runs" not in ledger:
        ledger["runs"] = []
    entries = ledger["runs"]
    if not isinstance(entries, list):
        raise DataContractError("existing Modal cost ledger runs field must be a list")
    seconds = float(sum(float(item.get("gpu_invocation_wall_seconds", 0.0)) for item in gpu_results))
    est_reserve = seconds / 3600.0 * L40S_USD_PER_HOUR * BILLING_RESERVE_MULTIPLIER
    entries.append({
        "app": APP_NAME,
        "started_at_utc": started_at_utc,
        "completed_at_utc": completed_at_utc,
        "gpu": "Nvidia L40S",
        "gpu_usd_per_hour": L40S_USD_PER_HOUR,
        "gpu_invocation_wall_seconds": seconds,
        "estimated_cost_usd": seconds / 3600.0 * L40S_USD_PER_HOUR,
        "estimated_cost_with_15pct_reserve_usd": est_reserve,
        "models": [item.get("model_repo_id") for item in gpu_results],
        "cpu_cache_status": cache_result.get("status"),
        **_scope_metadata(),
    })
    profiles = ledger.get("profiles")
    if isinstance(profiles, dict) and isinstance(profiles.get("modal_new_01"), dict):
        prev = float(profiles["modal_new_01"].get("conservative_cumulative_usd", 0.0))
        profiles["modal_new_01"]["conservative_cumulative_usd"] = prev + est_reserve
    ledger["updated_at_iso"] = completed_at_utc
    ledger_path.write_text(
        json.dumps(ledger, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _run_modal_job(*, run_e2a: bool = True, run_m7c1: bool = True) -> dict[str, Any]:
    if modal is None:
        raise RuntimeError("Modal is not installed; use --dry-run-manifest for offline validation")
    validate_e2_upload_whitelist(_build_upload_path_list())
    started = time.time()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    if not run_e2a and not run_m7c1:
        return {"status": "NO_GPU_RUN_REQUESTED", **_scope_metadata()}
    cache_result = cache_e2_models.remote()
    gpu_results = []
    if run_e2a:
        gpu_results.append(run_e2_qwen3_4b_lora_l40s.remote(reuse_volume_folds=True))
    if run_m7c1:
        gpu_results.append(run_e2_m7c1_full5fold_l40s.remote(reuse_volume_folds=True))
    combined_files: dict[str, bytes] = {}
    for result in gpu_results:
        returned = result.get("files")
        if not isinstance(returned, dict):
            raise DataContractError("Modal E2 GPU function did not return compact artifact bytes")
        overlap = set(combined_files).intersection(returned)
        if overlap:
            raise DataContractError(f"Modal E2 outputs collide: {sorted(overlap)}")
        combined_files.update(returned)
    pulled_back = _write_compact_pullback(combined_files)
    summary, metrics_csv, bootstrap_csv = _analyze_compact_outputs(combined_files, gpu_results, cache_result)
    artifacts_root = PROJECT_ROOT / "research/NTL-R06A/artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    outputs = {
        "explore_e2_causal_lora_summary.json": (json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        "explore_e2_causal_lora_metrics.csv": metrics_csv.encode("utf-8"),
        "explore_e2_causal_lora_paired_bootstrap.csv": bootstrap_csv.encode("utf-8"),
    }
    for name, payload in outputs.items():
        (artifacts_root / name).write_bytes(payload)
    completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time()))
    _write_cost_ledger(
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        cache_result=cache_result,
        gpu_results=gpu_results,
    )
    return {
        "status": summary.get("status", "COMPLETED"),
        **_scope_metadata(),
        "pulled_back_files": pulled_back,
        "summary_artifacts": sorted(outputs),
        "gpu_invocation_wall_seconds": float(sum(item.get("gpu_invocation_wall_seconds", 0.0) for item in gpu_results)),
        "estimated_l40s_cost_usd": float(sum(item.get("gpu_invocation_wall_seconds", 0.0) for item in gpu_results)) / 3600.0 * L40S_USD_PER_HOUR,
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
            "safetensors==0.5.3",
            "numpy==2.2.2",
            "pandas==2.2.3",
            "pyarrow==19.0.1",
            "scikit-learn==1.6.1",
            "scipy==1.15.1",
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
        IMAGE = IMAGE.add_local_file(str(PROJECT_ROOT / _relative), remote_path=f"/root/{_relative}", copy=False)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **CACHE_FUNCTION_OPTIONS)
    def cache_e2_models() -> dict[str, Any]:
        result = _cache_e2_models_remote()
        MODEL_VOLUME.commit()
        return result

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e2_qwen3_4b_lora_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_e2a_remote(reuse_volume_folds=reuse_volume_folds)

    @app.function(image=IMAGE, volumes={"/vol": MODEL_VOLUME}, **GPU_FUNCTION_OPTIONS)
    def run_e2_m7c1_full5fold_l40s(reuse_volume_folds: bool = True) -> dict[str, Any]:
        return _run_m7c1_full5_remote(reuse_volume_folds=reuse_volume_folds)

    @app.local_entrypoint()
    def modal_r06a_explore_e2(run_e2a: bool = True, run_m7c1: bool = True) -> dict[str, Any]:
        return _run_modal_job(run_e2a=run_e2a, run_m7c1=run_m7c1)
else:
    class _OfflineApp:
        def __init__(self, name: str) -> None:
            self.name = name

    app = _OfflineApp(APP_NAME)
    MODEL_VOLUME = None
    IMAGE = None
    cache_e2_models = None
    run_e2_qwen3_4b_lora_l40s = None
    run_e2_m7c1_full5fold_l40s = None
    modal_r06a_explore_e2 = None


def _local_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline R06A E2 Modal manifest verifier")
    parser.add_argument("--dry-run-manifest", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run_manifest:
        parser.error("only --dry-run-manifest is available in the offline local CLI")
    print(json.dumps(dry_run_manifest(), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return _local_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())



