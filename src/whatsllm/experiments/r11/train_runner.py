"""R11 train/readout CLI with deterministic fits and a physical-GPU guard.

This module never downloads a model and never invokes remote transport. Run it
inside the already provisioned, isolated research host for GPU execution.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from whatsllm.experiments.r11.contracts import (
    ALLOWED_PHYSICAL_GPUS,
    EXCLUDED_PHYSICAL_GPUS,
    FOLDS,
    REGISTRY_SHA256,
    SEEDS,
    R11ContractError,
    assert_no_leakage,
    build_d2_fit_frame,
    load_r11_data,
    read_numeric_npz,
    sha256_file,
    validate_artifact_path,
    verify_backbone_bundle,
    verify_data_hashes,
    verify_registry_lock,
    write_json,
    write_numeric_npz,
    write_safetensors,
)
from whatsllm.experiments.r11.losses_and_batches import (
    build_epoch_plan,
    group_microbatch_positions,
    step_microbatch_objective,
)
from whatsllm.experiments.r11.contracts import GROUP_NAMES
from whatsllm.experiments.r11.model import (
    DebertaAttributionModel,
    MAX_TOKENS,
    TokenizedBatch,
    tokenize_texts,
)

REGISTRY_GPU_UUIDS = {
    0: "GPU-4e3abd3e-d64a-6769-8127-4bb3656d3f2f",
    1: "GPU-2c7aa8aa-778b-bfeb-63be-6b7c69a98e10",
    2: "GPU-75cd9486-7148-0a42-83bc-3eae3cd2b8a2",
    5: "GPU-58fe38d6-37a5-fad6-c356-5396d39b57d0",
}


def deterministic_seed(seed: int, excluded: Sequence[int]) -> int:
    raw = f"NTL-R11|{seed}|{','.join(map(str, sorted(excluded)))}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") % (2**32)


def _set_cpu_thread_budget() -> int:
    requested = int(os.environ.get("NTL_R11_CPU_THREADS", "16"))
    if requested < 1 or requested > 16:
        raise R11ContractError("R11 process CPU thread budget must be between 1 and 16")
    torch.set_num_threads(requested)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=requested)
    except ImportError:
        pass
    return requested


def _runtime_versions(registry: Mapping[str, Any]) -> dict[str, str]:
    import importlib.metadata
    import transformers

    observed = {
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "peft": str(importlib.metadata.version("peft")),
    }
    expected = registry["resources"]["software"]
    if any(observed[name] != str(expected[name]) for name in observed):
        raise R11ContractError("Remote Python package versions differ from the frozen R11 registry")
    return observed


def seed_everything(seed: int, excluded: Sequence[int]) -> None:
    value = deterministic_seed(seed, excluded)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.use_deterministic_algorithms(True, warn_only=True)


def parse_nvidia_smi_rows(output: str) -> dict[int, tuple[str, int, int]]:
    """Parse index, physical UUID, used and free MiB without host metadata."""
    result: dict[int, tuple[str, int, int]] = {}
    for raw in output.splitlines():
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 4:
            continue
        try:
            index, used, free = int(parts[0]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        result[index] = (parts[1], used, free)
    return result


def gpu_preflight(gpu_index: int, *, expected_uuid: str | None = None) -> dict[str, Any]:
    """Read telemetry for one explicitly allowed physical device; fail closed."""
    index = int(gpu_index)
    if index in EXCLUDED_PHYSICAL_GPUS or index not in ALLOWED_PHYSICAL_GPUS:
        raise R11ContractError("R11 GPU index is not on the physical allowlist")
    query = [
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free",
        "--format=csv,noheader,nounits", "-i", str(index),
    ]
    try:
        completed = subprocess.run(query, check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise R11ContractError("Unable to verify physical GPU telemetry") from exc
    rows = parse_nvidia_smi_rows(completed.stdout)
    if set(rows) != {index}:
        raise R11ContractError("GPU telemetry did not return exactly the requested physical GPU")
    uuid, used_mib, free_mib = rows[index]
    pinned = expected_uuid or REGISTRY_GPU_UUIDS[index]
    if uuid != pinned:
        raise R11ContractError("Physical GPU UUID differs from the frozen registry pin")
    if used_mib >= 2000:
        raise R11ContractError("R11 GPU is not idle: used VRAM must be below 2000 MiB")
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader", "-i", str(index)],
        check=True, capture_output=True, text=True, timeout=15,
    )
    if any(line.strip() and uuid in line for line in apps.stdout.splitlines()):
        raise R11ContractError("R11 GPU has an existing compute process or reservation")
    return {"physical_index": index, "gpu_uuid": uuid, "memory_used_mib": used_mib, "memory_free_mib": free_mib}


def _choose_device(gpu_index: int | None) -> tuple[torch.device, dict[str, Any] | None]:
    if platform.system() == "Darwin":
        raise R11ContractError("R11 model execution is disabled on the local Mac; use the isolated remote runner")
    if gpu_index is None:
        return torch.device("cpu"), None
    telemetry = gpu_preflight(gpu_index)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() not in {str(gpu_index), ""}:
        raise R11ContractError("CUDA_VISIBLE_DEVICES conflicts with the physical GPU request")
    if not torch.cuda.is_available():
        raise R11ContractError("Requested allowed GPU is not visible to PyTorch")
    logical = 0 if visible == str(gpu_index) else gpu_index
    torch.cuda.set_device(logical)
    return torch.device(f"cuda:{logical}"), telemetry


def _token_batch_for_indices(batch: TokenizedBatch, indices: Sequence[int], device: torch.device) -> TokenizedBatch:
    index = torch.as_tensor(indices, dtype=torch.long)
    ids = batch.input_ids.index_select(0, index)
    mask = batch.attention_mask.index_select(0, index)
    special = batch.special_tokens_mask.index_select(0, index)
    # Strip only common right padding for less work; token masks retain exact rows.
    length = int(mask.sum(dim=1).max().item())
    return TokenizedBatch(ids[:, :length].to(device), mask[:, :length].to(device), special[:, :length].to(device), batch.truncation_rate)


def _autocast_context(device: torch.device):
    enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def _optimizer(model: DebertaAttributionModel) -> torch.optim.Optimizer:
    lora_decay, lora_no_decay = [], []
    for name, parameter in model.backbone.named_parameters():
        if not parameter.requires_grad:
            continue
        (lora_no_decay if name.endswith("bias") else lora_decay).append(parameter)
    head_decay = [model.classifier.weight]
    head_no_decay = [model.classifier.bias]
    groups = [
        {"params": lora_decay, "lr": 1e-4, "base_lr": 1e-4, "weight_decay": 0.01},
        {"params": lora_no_decay, "lr": 1e-4, "base_lr": 1e-4, "weight_decay": 0.0},
        {"params": head_decay, "lr": 5e-4, "base_lr": 5e-4, "weight_decay": 0.01},
        {"params": head_no_decay, "lr": 5e-4, "base_lr": 5e-4, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def _lr_scale(update: int, total: int) -> float:
    warmup = max(1, math.ceil(0.1 * total))
    if update <= warmup:
        return update / warmup
    progress = min(1.0, (update - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _train_frame(
    frame: Any,
    tokenizer: Any,
    model: DebertaAttributionModel,
    *,
    arm: str,
    seed: int,
    excluded: Sequence[int],
    device: torch.device,
    epochs: int = 3,
    max_steps: int | None = None,
) -> dict[str, Any]:
    from whatsllm.experiments.r11.contracts import LABEL_TO_INDEX

    tokens = tokenize_texts(tokenizer, frame["text"].astype(str).tolist(), max_tokens=MAX_TOKENS)
    row_weights = None
    import whatsllm.experiments.r11.losses_and_batches as batch_ops
    plan0 = batch_ops.build_epoch_plan(frame, seed=seed, excluded_folds=excluded, epoch=0)
    row_weights = plan0.row_weights
    model.to(device).train()
    optimizer = _optimizer(model)
    steps_per_epoch = 111 if len(excluded) == 1 else 106
    total_updates = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)
    warmup = math.ceil(0.1 * epochs * steps_per_epoch)
    update = 0
    grad_norms: list[float] = []
    start = time.perf_counter()
    for epoch in range(epochs):
        plan = plan0 if epoch == 0 else batch_ops.build_epoch_plan(
            frame, seed=seed, excluded_folds=excluded, epoch=epoch
        )
        for step in plan.steps:
            if max_steps is not None and update >= max_steps:
                break
            batch = _token_batch_for_indices(tokens, step.row_indices, device)
            labels = [frame.iloc[index]["label"] for index in step.row_indices]
            optimizer.zero_grad(set_to_none=True)
            # Forward/backward the three complete confusion-group slices in
            # canonical 14/8/14 order, accumulating before one optimizer step.
            group_losses: list[torch.Tensor] = []
            for group_name, positions in zip(GROUP_NAMES, group_microbatch_positions(labels)):
                if len(positions) == 0:
                    continue
                index = torch.as_tensor(positions, dtype=torch.long, device=device)
                group_ids = batch.input_ids.index_select(0, index)
                group_mask = batch.attention_mask.index_select(0, index)
                group_special = batch.special_tokens_mask.index_select(0, index)
                group_labels = [labels[int(position)] for position in positions]
                with _autocast_context(device):
                    logits, _, normed = model.forward_details(group_ids, group_mask, group_special)
                loss = step_microbatch_objective(
                    logits, group_labels, row_weights, frame=frame, step=step,
                    arm=arm, n_steps=steps_per_epoch, group_name=group_name,
                    group_positions=positions, auxiliary="sc" if arm == "SC" else "swap",
                    features=normed,
                )
                loss.backward()
                group_losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            grad_norms.append(float(sum(
                p.grad.detach().float().norm().item() ** 2
                for p in model.parameters() if p.requires_grad and p.grad is not None
            ) ** 0.5))
            update += 1
            scale = _lr_scale(update, total_updates)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale
            optimizer.step()
        if max_steps is not None and update >= max_steps:
            break
    elapsed = time.perf_counter() - start
    return {
        "updates": update,
        "elapsed_seconds": elapsed,
        "steps_per_second": update / max(elapsed, 1e-12),
        "grad_norm_min": float(min(grad_norms, default=0.0)),
        "grad_norm_max": float(max(grad_norms, default=0.0)),
        "truncation_rate": tokens.truncation_rate,
        "warmup_updates": warmup,
    }


def _project_root() -> Path:
    return Path.cwd().resolve()


def _assert_isolated_remote_root(project_root: str | os.PathLike[str]) -> Path:
    root = Path(project_root).resolve()
    safe_root = (Path.home() / "文档" / "WLLM").resolve()
    try:
        root.relative_to(safe_root)
    except ValueError as exc:
        raise R11ContractError("Remote R11 reads/writes must remain under ~/文档/WLLM") from exc
    return root


def _output_folder(arm: str, excluded: Sequence[int], seed: int,
                   project_root: str | os.PathLike[str] | None = None) -> Path:
    suffix = "fold-" + "-".join(map(str, sorted(excluded)))
    rel = Path("runs/NTL-R11") / f"{arm}-{suffix}-seed-{seed}"
    root = Path(project_root).resolve() if project_root is not None else _project_root()
    target = validate_artifact_path(root, rel / "manifest.json").parent
    if target.exists():
        raise R11ContractError("Run directory already exists; R11 never overwrites completed or partial runs")
    return target


def run_lora_fit(
    *, arm: str, excluded_folds: Sequence[int], seed: int, gpu_index: int | None,
    project_root: str | os.PathLike[str] = ".", smoke: bool = False,
) -> dict[str, Any]:
    if arm not in {"L", "M", "X", "SC"} or seed not in SEEDS:
        raise R11ContractError("Invalid R11 LoRA arm or seed")
    excluded = tuple(sorted(int(value) for value in excluded_folds))
    if len(excluded) not in (1, 2) or not set(excluded).issubset(FOLDS):
        raise R11ContractError("LoRA run needs one outer fold or two excluded folds")
    if len(excluded) == 2 and arm != "M":
        raise R11ContractError("Double-excluded fits are shared M fits for Branches P/N only")
    root = _assert_isolated_remote_root(project_root)
    registry = verify_registry_lock(root)
    software = _runtime_versions(registry)
    _set_cpu_thread_budget()
    device, gpu_info = _choose_device(gpu_index)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise R11ContractError("R11 registry requires BF16 support on the selected remote GPU")
    seed_everything(seed, excluded)
    dev, p1, p2 = load_r11_data(root, include_text=True, smoke_fold=excluded[0] if smoke else None)
    if smoke and (len(excluded) != 1 or excluded[0] != 0):
        raise R11ContractError("Smoke mode is fixed to train-only fold 0")
    frame = build_d2_fit_frame(dev, p1, p2, excluded)
    model_dir = Path.home() / "文档" / "WLLM" / "models" / "deberta-v3-large"
    bundle_hashes = verify_backbone_bundle(model_dir, registry)
    model_load_started = time.perf_counter()
    model = DebertaAttributionModel(model_dir=model_dir, use_lora=True, verify_backbone=False)
    model_load_seconds = time.perf_counter() - model_load_started
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    metrics = _train_frame(
        frame, model.tokenizer, model, arm=arm, seed=seed, excluded=excluded,
        device=device, epochs=3, max_steps=1 if smoke else None,
    )
    metrics["peak_vram_mib"] = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    )
    metrics["initial_vram_mib"] = float(gpu_info["memory_used_mib"]) if gpu_info else 0.0
    metrics["empty_pool_rows"] = model.empty_pool_rows
    if smoke:
        # A smoke run deliberately has no held-out predictions or evaluation access.
        return {"status": "SMOKE_COMPLETE", "training_rows": len(frame), "metrics": metrics, "gpu": gpu_info}
    eval_rows = dev.loc[dev["fold"].astype(int).isin(excluded)].reset_index(drop=True)
    assert_no_leakage(frame["id"].astype(str), eval_rows["id"].astype(str),
                      frame["prompt_id"].astype(str), eval_rows["prompt_id"].astype(str))
    inference_started = time.perf_counter()
    eval_tokens = tokenize_texts(model.tokenizer, eval_rows["text"].astype(str).tolist())
    model.eval()
    logits_out, pooled_out = [], []
    with torch.no_grad():
        for start in range(0, len(eval_rows), 36):
            indices = range(start, min(start + 36, len(eval_rows)))
            batch = _token_batch_for_indices(eval_tokens, list(indices), device)
            with _autocast_context(device):
                logits, pooled, _ = model.forward_details(batch.input_ids, batch.attention_mask, batch.special_tokens_mask)
            logits_out.append(logits.double().cpu().numpy())
            pooled_out.append(pooled.double().cpu().numpy())
    logits_array = np.concatenate(logits_out)
    pooled_array = np.concatenate(pooled_out)
    log_probs = logits_array - np.logaddexp.reduce(logits_array, axis=1, keepdims=True)
    probs = np.exp(log_probs)
    inference_seconds = time.perf_counter() - inference_started
    out = _output_folder(arm, excluded, seed, root)
    out.mkdir(parents=True, exist_ok=False)
    prediction_sha = write_numeric_npz(
        out / "predictions.npz", logits=logits_array.astype(np.float64),
        probabilities=probs.astype(np.float64), pooled_features=pooled_array.astype(np.float64),
        ids=np.asarray(eval_rows["id"].astype(str).tolist(), dtype=str),
        prompts=np.asarray(eval_rows["prompt_id"].astype(str).tolist(), dtype=str),
        folds=eval_rows["fold"].to_numpy(dtype=np.int64),
        labels=np.asarray(eval_rows["label"].astype(str).tolist(), dtype=str),
    )
    state = model.state_dict()
    safe_state = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in state.items()
        if ".lora_A" in name or ".lora_B" in name or name.startswith("classifier.")
    }
    weights_sha = write_safetensors(out / "weights.safetensors", safe_state)
    manifest = {
        "schema": "ntl_r11_run_v1", "status": "COMPLETE", "arm": arm,
        "excluded_folds": list(excluded), "seed": int(seed), "fit_rows": len(frame),
        "evaluation_rows": len(eval_rows), "epochs": 3, "updates": metrics["updates"],
        "registry_sha256": REGISTRY_SHA256, "prediction_sha256": prediction_sha,
        "weights_sha256": weights_sha, "metrics": metrics,
        "input_sha256": verify_data_hashes(root),
        "backbone_sha256": bundle_hashes,
        "code_sha256": _current_code_hashes(),
        "software": {**software, "cuda": str(torch.version.cuda),
                     "bf16_supported": bool(device.type == "cuda" and torch.cuda.is_bf16_supported()),
                     "compute_precision": "BF16_autocast_FP32_loss_master" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "FP32"},
        "resource_metrics": {"model_load_seconds": model_load_seconds,
                             "new_model_inference_seconds": inference_seconds,
                             "single_passage_equivalent_seconds": inference_seconds / max(len(eval_rows), 1),
                             "system_seconds_including_p0": "not_measured"},
        "training_config": {"epochs": 3, "steps_per_epoch": 111 if len(excluded) == 1 else 106,
                            "warmup_updates": math.ceil(0.1 * 3 * (111 if len(excluded) == 1 else 106)),
                            "optimizer": "AdamW", "lr_lora": 1e-4, "lr_head": 5e-4,
                            "weight_decay": 0.01, "clip_grad_norm": 1.0},
        "gpu": {key: gpu_info[key] for key in ("physical_index", "gpu_uuid")} if gpu_info else None,
        "scope_tag": registry["scope_tag"], "submission_clearance": registry["submission_clearance"],
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def _current_code_hashes() -> dict[str, str]:
    return {name: sha256_file(Path(__file__).with_name(name))
            for name in ("contracts.py", "losses_and_batches.py", "model.py", "train_runner.py")}


def verify_completed_run(
    run_dir: str | os.PathLike[str], *, expected_input_sha256: Mapping[str, str] | None = None,
) -> bool:
    path = Path(run_dir)
    try:
        if path.is_symlink():
            return False
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        pred = path / "predictions.npz"
        weights = path / "weights.safetensors"
        pca = path / "pca.npz"
        if (manifest.get("status") != "COMPLETE" or manifest.get("registry_sha256") != REGISTRY_SHA256
                or not pred.is_file() or not weights.is_file() or pred.is_symlink() or weights.is_symlink()):
            return False
        if manifest.get("code_sha256") != _current_code_hashes():
            return False
        if manifest.get("arm") == "C296":
            if not pca.is_file() or pca.is_symlink() or sha256_file(pca) != manifest.get("pca_sha256"):
                return False
        if expected_input_sha256 is not None and manifest.get("input_sha256") != dict(expected_input_sha256):
            return False
        return sha256_file(pred) == manifest.get("prediction_sha256") and sha256_file(weights) == manifest.get("weights_sha256")
    except (OSError, ValueError, KeyError):
        return False


def _orchestrate(gpu_indices: Sequence[int], *, project_root: Path) -> dict[str, Any]:
    project_root = _assert_isolated_remote_root(project_root)
    orchestration_start = time.perf_counter()
    registry = verify_registry_lock(project_root)
    _runtime_versions(registry)
    expected_input_hashes = verify_data_hashes(project_root)
    eligible: list[int] = []
    for index in gpu_indices:
        if index in EXCLUDED_PHYSICAL_GPUS or index not in ALLOWED_PHYSICAL_GPUS:
            raise R11ContractError("Orchestrator requested a GPU outside 0/1/2/5")
        gpu_preflight(index)
        eligible.append(index)
    if not eligible:
        raise R11ContractError("No verified idle GPU is available")
    tasks = [
        (arm, fold, seed) for seed in SEEDS for arm in ("L", "M", "X") for fold in FOLDS
    ]
    runs_root = project_root / "runs" / "NTL-R11"
    validate_artifact_path(project_root, Path("runs/NTL-R11") / "orchestrator.json")
    runs_root.mkdir(parents=True, exist_ok=True)
    queue = list(tasks)
    active: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    while queue or active:
        while queue and len(active) < min(4, len(eligible)):
            arm, fold, seed = queue.pop(0)
            run_dir = runs_root / f"{arm}-fold-{fold}-seed-{seed}"
            if verify_completed_run(run_dir, expected_input_sha256=expected_input_hashes):
                records.append({"arm": arm, "fold": fold, "seed": seed, "status": "SKIPPED_HASH_VERIFIED"})
                continue
            used_gpus = {item["gpu"] for item in active}
            free_gpus = [g for g in eligible if g not in used_gpus]
            gpu = free_gpus[0]
            gpu_preflight(gpu)
            command = [sys.executable, "-m", "whatsllm.experiments.r11.train_runner", "--mode", "lora",
                       "--arm", arm, "--fold", str(fold), "--seed", str(seed), "--gpu-index", str(gpu)]
            env = dict(os.environ)
            env["PYTHONPATH"] = str(project_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            worker_threads = max(1, 16 // min(4, len(eligible)))
            env["NTL_R11_CPU_THREADS"] = str(worker_threads)
            env["OMP_NUM_THREADS"] = str(worker_threads)
            env["MKL_NUM_THREADS"] = str(worker_threads)
            env["OPENBLAS_NUM_THREADS"] = str(worker_threads)
            log_dir = runs_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_fh = (log_dir / f"{arm}-fold-{fold}-seed-{seed}.log").open("wb")
            worker = subprocess.Popen(command, cwd=project_root, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            active.append({"process": worker, "log_fh": log_fh, "gpu": gpu, "arm": arm, "fold": fold,
                           "seed": seed, "pid": worker.pid, "started": time.perf_counter(),
                           "gpu_uuid": REGISTRY_GPU_UUIDS[gpu]})
        still_active: list[dict[str, Any]] = []
        for item in active:
            code = item["process"].poll()
            if code is None:
                still_active.append(item)
                continue
            item["log_fh"].close()
            records.append({"arm": item["arm"], "fold": item["fold"], "seed": item["seed"],
                            "gpu": item["gpu"], "pid": item["pid"], "exit_code": int(code),
                            "gpu_uuid": item["gpu_uuid"],
                            "run_seconds": time.perf_counter() - item["started"],
                            "status": "COMPLETE" if code == 0 else "FAILED"})
        active = still_active
        if active:
            time.sleep(1.0)
    wall_seconds = time.perf_counter() - orchestration_start
    gpu_hours = sum(float(item.get("run_seconds", 0.0)) for item in records) / 3600.0
    summary = {"schema": "ntl_r11_orchestrator_v1", "records": records,
               "completed": sum(item["status"] == "COMPLETE" for item in records),
               "failed": sum(item["status"] == "FAILED" for item in records),
               "gpu_hours": gpu_hours, "wall_seconds": wall_seconds,
               "registry_sha256": REGISTRY_SHA256}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(runs_root / f"orchestrator-{stamp}.json", summary)
    return summary


def _parse_fold_set(value: str | None, fold: int | None) -> tuple[int, ...]:
    if value:
        items = tuple(int(part.strip()) for part in value.split(",") if part.strip())
        if len(items) != 2 or items[0] == items[1]:
            raise argparse.ArgumentTypeError("--exclude-folds requires two distinct comma-separated folds")
        return tuple(sorted(items))
    if fold is None:
        raise argparse.ArgumentTypeError("Provide --fold or --exclude-folds")
    return (int(fold),)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ntl-r11-train")
    parser.add_argument("--mode", choices=("smoke", "frozen", "lora", "orchestrate"), required=True)
    parser.add_argument("--arm", choices=("L", "M", "X", "SC"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--exclude-folds")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--project-root", default=".")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.project_root).resolve()
    try:
        if args.mode == "orchestrate":
            gpu_ids = tuple(int(part) for part in args.gpus.split(",") if part.strip())
            print(json.dumps(_orchestrate(gpu_ids, project_root=root), sort_keys=True))
            return 0
        if args.mode == "frozen":
            from whatsllm.experiments.r11.train_runner import run_frozen_sweep
            print(json.dumps(run_frozen_sweep(root, args.gpu_index), sort_keys=True))
            return 0
        if args.mode == "smoke":
            manifest = run_lora_fit(arm=args.arm or "M", excluded_folds=(0,), seed=args.seed,
                                    gpu_index=args.gpu_index, project_root=root, smoke=True)
        else:
            excluded = _parse_fold_set(args.exclude_folds, args.fold)
            manifest = run_lora_fit(arm=args.arm or "M", excluded_folds=excluded, seed=args.seed,
                                    gpu_index=args.gpu_index, project_root=root)
        print(json.dumps(manifest, sort_keys=True))
        return 0
    except (R11ContractError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "REFUSED", "reason": str(exc)}), file=sys.stderr)
        return 2


def run_frozen_sweep(project_root: str | os.PathLike[str], gpu_index: int | None) -> dict[str, Any]:
    """Extract or hash-verify one 4,133-row cache, then fit all 30 readouts."""
    root = _assert_isolated_remote_root(project_root)
    registry = verify_registry_lock(root)
    software = _runtime_versions(registry)
    _set_cpu_thread_budget()
    device, gpu_info = _choose_device(gpu_index)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise R11ContractError("R11 registry requires BF16 support on the selected remote GPU")
    dev, p1, p2 = load_r11_data(root, include_text=True)
    all_rows = __import__("pandas").concat((dev, p1, p2), ignore_index=True)
    if len(all_rows) != 4133:
        raise R11ContractError("Frozen sweep must contain exactly 4,133 admitted rows")
    model_dir = Path.home() / "文档" / "WLLM" / "models" / "deberta-v3-large"
    bundle_hashes = verify_backbone_bundle(model_dir)
    input_hashes = verify_data_hashes(root)
    code_hashes = _current_code_hashes()
    skipped: list[str] = []
    for seed in SEEDS:
        for fold in FOLDS:
            for arm in ("C296", "F", "FM"):
                run_dir = root / "runs" / "NTL-R11" / f"{arm}-fold-{fold}-seed-{seed}"
                if run_dir.exists():
                    if verify_completed_run(run_dir, expected_input_sha256=input_hashes):
                        skipped.append(run_dir.name)
                    else:
                        raise R11ContractError("An existing readout attempt is partial or hash-mismatched")
    out = root / "runs" / "NTL-R11" / "frozen-cache"
    if out.exists() and not (out / "manifest.json").is_file():
        attempt = 2
        while (root / "runs" / "NTL-R11" / f"frozen-cache-attempt-{attempt}").exists() and not (
            root / "runs" / "NTL-R11" / f"frozen-cache-attempt-{attempt}" / "manifest.json"
        ).is_file():
            attempt += 1
        out = root / "runs" / "NTL-R11" / f"frozen-cache-attempt-{attempt}"
    validate_artifact_path(root, Path("runs/NTL-R11") / out.name / "manifest.json")
    cache_path = out / "features.npz"
    if out.exists():
        if out.is_symlink():
            raise R11ContractError("Frozen cache directory cannot be a symlink")
        manifest_path = out / "manifest.json"
        if not manifest_path.is_file() or not cache_path.is_file():
            raise R11ContractError("Existing frozen cache is incomplete and will not be reused")
        cache_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (cache_manifest.get("status") != "COMPLETE" or cache_manifest.get("registry_sha256") != REGISTRY_SHA256
                or cache_manifest.get("input_sha256") != input_hashes
                or cache_manifest.get("backbone_sha256") != bundle_hashes
                or cache_manifest.get("code_sha256") != code_hashes
                or sha256_file(cache_path) != cache_manifest.get("feature_sha256")):
            raise R11ContractError("Existing frozen cache hashes do not match current R11 pins")
        cached = read_numeric_npz(cache_path)
        metadata_aligned = all(
            np.array_equal(cached.get(cache_key), np.asarray(all_rows[column].astype(str).tolist(), dtype=str) if column in {"id", "prompt_id", "label", "source_group"}
                           else all_rows[column].to_numpy(dtype=np.int64))
            for cache_key, column in (("ids", "id"), ("prompt_ids", "prompt_id"), ("folds", "fold"),
                                      ("labels", "label"), ("source_group", "source_group"))
        )
        if cached.get("pooled_features", np.empty((0,))).shape != (4133, 2048) or not metadata_aligned:
            raise R11ContractError("Frozen cache rows or feature dimensions do not match admitted data")
        feature_matrix = cached["pooled_features"].astype(np.float64)
        digest = cache_manifest["feature_sha256"]
        truncation_rate = float(cache_manifest.get("truncation_rate", 0.0))
        empty_pool_rows = int(cache_manifest.get("empty_pool_rows", 0))
        feature_cache_seconds = float(cache_manifest.get("feature_extraction_seconds", 0.0))
        reused_cache = True
    else:
        seed_everything(SEEDS[0], ())
        model_load_started = time.perf_counter()
        model = DebertaAttributionModel(model_dir=model_dir, use_lora=False, verify_backbone=False).to(device).eval()
        model_load_seconds = time.perf_counter() - model_load_started
        token_batch = tokenize_texts(model.tokenizer, all_rows["text"].astype(str).tolist())
        pools = []
        batch_size = 32
        extraction_started = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(all_rows), batch_size):
                indices = range(start, min(start + batch_size, len(all_rows)))
                batch = _token_batch_for_indices(token_batch, list(indices), device)
                with _autocast_context(device):
                    _, pooled, _ = model.forward_details(batch.input_ids, batch.attention_mask, batch.special_tokens_mask)
                pools.append(pooled.cpu().numpy().astype(np.float32))
        feature_matrix = np.concatenate(pools).astype(np.float64)
        truncation_rate = token_batch.truncation_rate
        empty_pool_rows = model.empty_pool_rows
        feature_cache_seconds = time.perf_counter() - extraction_started
        out.mkdir(parents=True, exist_ok=True)
        digest = write_numeric_npz(out / "features.npz",
                                   ids=np.asarray(all_rows["id"].astype(str).tolist(), dtype=str),
                                   prompt_ids=np.asarray(all_rows["prompt_id"].astype(str).tolist(), dtype=str),
                                   folds=all_rows["fold"].to_numpy(dtype=np.int64),
                                   labels=np.asarray(all_rows["label"].astype(str).tolist(), dtype=str),
                                   source_group=np.asarray(all_rows["source_group"].astype(str).tolist(), dtype=str),
                                   pooled_features=feature_matrix.astype(np.float32))
        write_json(out / "manifest.json", {"schema": "ntl_r11_frozen_cache_v1", "status": "COMPLETE",
            "rows": len(all_rows), "truncation_rate": truncation_rate,
            "empty_pool_rows": empty_pool_rows,
            "model_load_seconds": model_load_seconds,
            "feature_extraction_seconds": feature_cache_seconds,
            "feature_rows_per_second": len(all_rows) / max(feature_cache_seconds, 1e-12),
            "peak_vram_mib": torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0,
            "feature_sha256": digest, "registry_sha256": REGISTRY_SHA256,
            "input_sha256": input_hashes, "backbone_sha256": bundle_hashes,
            "code_sha256": code_hashes,
        "software": {**software, "cuda": str(torch.version.cuda),
                         "bf16_supported": bool(device.type == "cuda" and torch.cuda.is_bf16_supported())},
            "gpu": {key: gpu_info[key] for key in ("physical_index", "gpu_uuid")} if gpu_info else None})
        model.cpu()
        del model, token_batch, pools
        reused_cache = False
    by_id = {str(row_id): ix for ix, row_id in enumerate(all_rows["id"].astype(str))}
    outputs: list[dict[str, Any]] = []
    for seed in SEEDS:
        for fold in FOLDS:
            for arm in ("C296", "F", "FM"):
                if f"{arm}-fold-{fold}-seed-{seed}" in skipped:
                    continue
                seed_everything(seed, (fold,))
                train_frame = build_d2_fit_frame(dev, p1, p2, (fold,))
                train_ix = np.asarray([by_id[str(value)] for value in train_frame["id"]], dtype=np.int64)
                if arm == "C296":
                    from whatsllm.experiments.r11.model import fit_centered_pca
                    pca = fit_centered_pca(feature_matrix[train_ix], components=296)
                    readout_features = pca.transform_reconstruct(feature_matrix)
                else:
                    pca = None
                    readout_features = feature_matrix
                fit_features = torch.as_tensor(readout_features, dtype=torch.float32, device=device)
                head = torch.nn.Sequential(
                    torch.nn.LayerNorm(2048, elementwise_affine=False, dtype=torch.float32),
                    torch.nn.Dropout(0.1), torch.nn.Linear(2048, 18, dtype=torch.float32),
                ).to(device)
                # Use the same head initialization stream across readout arms.
                frame = train_frame.reset_index(drop=True)
                positions = np.asarray([by_id[str(value)] for value in frame["id"]], dtype=np.int64)
                steps = build_epoch_plan(frame, seed=seed, excluded_folds=(fold,), epoch=0)
                optimizer = torch.optim.AdamW(
                    [{"params": [head[2].weight], "lr": 5e-4, "base_lr": 5e-4, "weight_decay": 0.01},
                     {"params": [head[2].bias], "lr": 5e-4, "base_lr": 5e-4, "weight_decay": 0.0}],
                    betas=(0.9, 0.999), eps=1e-8,
                )
                update = 0
                total_updates = 3 * 111
                started = time.perf_counter()
                for epoch in range(3):
                    plan = steps if epoch == 0 else build_epoch_plan(frame, seed=seed, excluded_folds=(fold,), epoch=epoch)
                    for step in plan.steps:
                        local_global = positions[np.asarray(step.row_indices, dtype=np.int64)]
                        pooled = fit_features[torch.as_tensor(local_global, dtype=torch.long, device=device)]
                        optimizer.zero_grad(set_to_none=True)
                        labels = [frame.iloc[index]["label"] for index in step.row_indices]
                        for group_name, group_positions in zip(GROUP_NAMES, group_microbatch_positions(labels)):
                            if len(group_positions) == 0:
                                continue
                            group_ix = torch.as_tensor(group_positions, dtype=torch.long, device=device)
                            logits = head(pooled.index_select(0, group_ix))
                            group_labels = [labels[int(index)] for index in group_positions]
                            micro_loss = step_microbatch_objective(
                                logits, group_labels, plan.row_weights, frame=frame, step=step,
                                arm="FM" if arm == "FM" else "L", n_steps=plan.n_steps,
                                group_name=group_name, group_positions=group_positions,
                            )
                            micro_loss.backward()
                        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                        update += 1
                        scale = _lr_scale(update, total_updates)
                        for group in optimizer.param_groups:
                            group["lr"] = group["base_lr"] * scale
                        optimizer.step()
                elapsed = time.perf_counter() - started
                val_rows = dev.loc[dev["fold"].astype(int).eq(fold)].reset_index(drop=True)
                val_ix = torch.as_tensor([by_id[str(value)] for value in val_rows["id"]], dtype=torch.long, device=device)
                head.eval()
                with torch.no_grad():
                    val_logits = head(fit_features.index_select(0, val_ix)).double().cpu().numpy()
                val_log_probs = val_logits - np.logaddexp.reduce(val_logits, axis=1, keepdims=True)
                val_probs = np.exp(val_log_probs)
                out = _output_folder(arm, (fold,), seed, root)
                out.mkdir(parents=True, exist_ok=False)
                pred_sha = write_numeric_npz(
                    out / "predictions.npz", logits=val_logits, probabilities=val_probs,
                    pooled_features=readout_features[[by_id[str(value)] for value in val_rows["id"]]],
                    ids=np.asarray(val_rows["id"].astype(str).tolist(), dtype=str),
                    prompts=np.asarray(val_rows["prompt_id"].astype(str).tolist(), dtype=str),
                    folds=val_rows["fold"].to_numpy(dtype=np.int64),
                    labels=np.asarray(val_rows["label"].astype(str).tolist(), dtype=str),
                )
                weight_sha = write_safetensors(
                    out / "weights.safetensors",
                    {key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()},
                )
                pca_sha = None
                if pca is not None:
                    pca_sha = write_numeric_npz(out / "pca.npz", mean=pca.mean, components=pca.components)
                manifest = {
                    "schema": "ntl_r11_readout_v1", "status": "COMPLETE", "arm": arm,
                    "excluded_folds": [fold], "seed": int(seed), "fit_rows": len(frame),
                    "evaluation_rows": len(val_rows), "updates": update,
                    "elapsed_seconds": elapsed, "steps_per_second": update / max(elapsed, 1e-12),
                    "pca_components": 296 if arm == "C296" else None,
                    "pca_fit_rows": len(train_ix) if arm == "C296" else None,
                    "pca_sha256": pca_sha,
                    "feature_cache_sha256": digest, "prediction_sha256": pred_sha,
                    "empty_pool_rows": empty_pool_rows, "truncation_rate": truncation_rate,
                    "weights_sha256": weight_sha, "registry_sha256": REGISTRY_SHA256,
                    "input_sha256": input_hashes, "backbone_sha256": bundle_hashes,
                    "code_sha256": code_hashes,
                    "software": {**software, "cuda": str(torch.version.cuda)},
                    "scope_tag": "LOCAL_RESEARCH_ONLY", "submission_clearance": "NOT_SUBMISSION_CLEARED",
                }
                write_json(out / "manifest.json", manifest)
                outputs.append(manifest)
    return {"status": "COMPLETE", "feature_rows": len(all_rows), "feature_cache_sha256": digest,
            "reused_frozen_cache": reused_cache, "feature_extraction_seconds": feature_cache_seconds,
            "readout_runs": len(outputs), "readout_runs_skipped": len(skipped),
            "gpu": {key: gpu_info[key] for key in ("physical_index", "gpu_uuid")} if gpu_info else None}


if __name__ == "__main__":
    raise SystemExit(main())
