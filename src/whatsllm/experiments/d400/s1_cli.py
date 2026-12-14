"""CLI for synthetic S1 preflight, the frozen run queue, and fail-closed gates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .s1_registry import (
    LOCKED_REGISTRY_PATH,
    RegistryError,
    load_locked_registry,
    load_runtime_registry,
    strict_json_loads,
    verify_runtime_bindings,
    verify_scientific_projection,
)
from .s1_scheduler import EPOCHS, POSITIONS_PER_EPOCH, POSITIONS_PER_FIT, UPDATES_PER_EPOCH, run_synthetic_preflight_checks


REPO_ROOT = Path(__file__).resolve().parents[4]
PREFLIGHT_OUT = REPO_ROOT / "research/NTL-D400/S1/S1_SYNTHETIC_PREFLIGHT.json"
RUN_MATRIX_OUT = REPO_ROOT / "research/NTL-D400/S1/RUN_MATRIX.csv"
RESOURCE_LEDGER = REPO_ROOT / "research/NTL-R11/resource_ledger.json"
R11_REGISTRY = REPO_ROOT / "research/NTL-R11/EXPERIMENT_REGISTRY.json"
ALLOWED_OUTPUTS = {PREFLIGHT_OUT.resolve(), RUN_MATRIX_OUT.resolve()}


class CliError(ValueError):
    """Raised for unsafe output paths or invalid command inputs."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = strict_json_loads(path.read_bytes())
    except (OSError, RegistryError) as exc:
        raise CliError(f"cannot read required repository JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise CliError("required JSON root must be an object")
    return value


def _allowed_output(path: str | Path, expected: Path) -> Path:
    requested = Path(path)
    resolved = requested.resolve() if requested.is_absolute() else (REPO_ROOT / requested).resolve()
    if resolved not in ALLOWED_OUTPUTS or resolved != expected.resolve():
        raise CliError("output path is outside the task's two generated artifact paths")
    if not resolved.parent.is_dir():
        raise CliError("output directory does not exist")
    return resolved


def _write_json(path: Path, value: dict[str, Any]) -> None:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(raw, encoding="utf-8", newline="\n")


def _estimate_l40_budget(registry: dict[str, Any]) -> dict[str, Any]:
    ledger = _read_json(RESOURCE_LEDGER)
    r11 = _read_json(R11_REGISTRY)
    l40_name = str(ledger.get("gpu_used", {}).get("model", ""))
    if "L40" not in l40_name:
        raise CliError("R11 resource ledger no longer identifies L40 telemetry")
    arm = ledger.get("arm_completion_summary", {}).get("L")
    if not isinstance(arm, dict):
        raise CliError("R11 resource ledger is missing completed L-arm telemetry")
    completed_fits = int(arm.get("completed", 0))
    total_seconds = float(arm.get("total_seconds", 0.0))
    r11_backbone = r11.get("backbone")
    if r11_backbone != "microsoft/deberta-v3-large":
        raise CliError("R11 fit-size reference is not DeBERTa-v3-large")
    r11_fit_rows = int(r11.get("data", {}).get("d2_fit_rows", {}).get("outer", 0))
    r11_epochs = int(r11.get("optimizer", {}).get("epochs", 0))
    if completed_fits <= 0 or total_seconds <= 0 or r11_fit_rows <= 0 or r11_epochs <= 0:
        raise CliError("R11 telemetry or fit-size reference is incomplete")
    r11_total_presentations = r11_fit_rows * r11_epochs
    scale_ratio = POSITIONS_PER_FIT / r11_total_presentations
    r11_seconds_per_fit = total_seconds / completed_fits
    s1_seconds_per_fit = r11_seconds_per_fit * scale_ratio
    hours_per_fit = s1_seconds_per_fit / 3600.0
    return {
        "gpu_model": l40_name,
        "arm": "L",
        "completed_fits": completed_fits,
        "completed_total_seconds": total_seconds,
        "seconds_per_fit": r11_seconds_per_fit,
        "fit_unique_rows": r11_fit_rows,
        "epochs": r11_epochs,
        "row_presentations_per_fit": r11_total_presentations,
        "s1_positions_per_fit": POSITIONS_PER_FIT,
        "linear_position_scale": scale_ratio,
        "estimated_s1_seconds_per_fit": s1_seconds_per_fit,
        "estimated_s1_gpu_hours_per_fit": hours_per_fit,
        "estimates_gpu_hours": {
            "D0_10_fits": hours_per_fit * 10,
            "primary_D0_plus_Dk_20_fits": hours_per_fit * 20,
            "full_five_tier_50_fits": hours_per_fit * 50,
        },
        "method": "R11 L-arm elapsed seconds per completed fit scaled linearly by total training-position count",
        "registry_fit_positions_per_epoch": POSITIONS_PER_EPOCH,
        "registry_updates_per_epoch": UPDATES_PER_EPOCH,
        "r11_and_s1_backbone": r11_backbone,
        "measured_s1_time": False,
        "resource_permission": "not granted by this estimate",
        "s1_registry_status": registry.get("status"),
    }


def _run_matrix_rows(registry: dict[str, Any], estimate: dict[str, Any]) -> list[dict[str, Any]]:
    budget_tiers = registry.get("budget", {}).get("tiers", {})
    seeds = registry.get("seeds")
    folds = registry.get("outer_folds")
    if seeds != [20261207, 20261208] or folds != [0, 1, 2, 3, 4]:
        raise CliError("locked fold or seed schedule changed")
    current_n = registry.get("current_admitted_complete_prompts_N")
    if isinstance(current_n, bool) or not isinstance(current_n, int) or current_n < 0:
        raise CliError("locked admitted prompt count is invalid")
    hours_per_fit = float(estimate["estimated_s1_gpu_hours_per_fit"])
    rows: list[dict[str, Any]] = []
    for arm in ("D0", "D50", "D100", "D200", "D400"):
        tier = budget_tiers.get(arm)
        if not isinstance(tier, dict):
            raise CliError(f"locked budget is missing {arm}")
        arm_status = "READY_PENDING_AUTH" if arm == "D0" else (
            "BLOCKED_N_LT_50" if current_n < int(arm[1:]) else "READY_PENDING_AUTH"
        )
        arm_total_hours = hours_per_fit * len(folds) * len(seeds)
        for fold in folds:
            for seed in seeds:
                rows.append(
                    {
                        "fit_id": f"{arm}-F{fold}-S{seed}",
                        "arm": arm,
                        "fold": fold,
                        "seed": seed,
                        "plan_status": arm_status,
                        "training_permission": registry.get("training_permission"),
                        "scoring_permission": registry.get("scoring_permission"),
                        "admitted_N_at_lock": current_n,
                        "tier_prompts_required": int(tier.get("external_prompts", 0)),
                        "positions_per_epoch": POSITIONS_PER_EPOCH,
                        "positions_per_fit": POSITIONS_PER_FIT,
                        "updates_per_epoch": UPDATES_PER_EPOCH,
                        "updates_per_fit": int(registry.get("recipe", {}).get("optimizer", {}).get("updates_per_fit", 0)),
                        "micro_batch": int(registry.get("recipe", {}).get("optimizer", {}).get("micro_batch", 0)),
                        "accumulation": int(registry.get("recipe", {}).get("optimizer", {}).get("accumulation", 0)),
                        "unique_training_rows_per_fold": int(tier.get("unique_training_rows_per_fold", 0)),
                        "expected_gpu_hours_per_fit": f"{hours_per_fit:.9f}",
                        "expected_gpu_hours_per_arm_10_fits": f"{arm_total_hours:.9f}",
                        "r11_l_completed_fits": estimate["completed_fits"],
                        "r11_l_total_seconds": f"{estimate['completed_total_seconds']:.2f}",
                        "r11_seconds_per_fit": f"{estimate['seconds_per_fit']:.3f}",
                        "r11_fit_rows": estimate["fit_unique_rows"],
                        "r11_epochs": estimate["epochs"],
                        "r11_total_presentations_per_fit": estimate["row_presentations_per_fit"],
                        "linear_position_scale": f"{estimate['linear_position_scale']:.9f}",
                        "gpu_model_reference": "NVIDIA L40",
                        "resource_authorization": "PENDING_CONTROLLER",
                        "execution_status": "NOT_STARTED",
                    }
                )
    if len(rows) != 50:
        raise AssertionError("locked run matrix must contain exactly 50 fit rows")
    return rows


def generate_run_matrix(out: str | Path = RUN_MATRIX_OUT) -> dict[str, Any]:
    registry = load_locked_registry()
    digest = verify_scientific_projection(registry)
    estimate = _estimate_l40_budget(registry)
    rows = _run_matrix_rows(registry, estimate)
    output = _allowed_output(out, RUN_MATRIX_OUT)
    fieldnames = list(rows[0])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    matrix_digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return {
        "status": "PLAN_ONLY",
        "output": "research/NTL-D400/S1/RUN_MATRIX.csv",
        "rows": len(rows),
        "fits_per_arm": 10,
        "primary_fit_count": 20,
        "maximum_fit_count": 50,
        "registry_scientific_sha256": digest,
        "run_matrix_sha256": matrix_digest,
        "l40_estimate": estimate,
        "real_training_executed": False,
        "gpu_hours_used": 0,
    }


def generate_synthetic_preflight(out: str | Path = PREFLIGHT_OUT) -> dict[str, Any]:
    registry = load_locked_registry()
    digest = verify_scientific_projection(registry)
    receipt = run_synthetic_preflight_checks(digest)
    receipt["receipt_schema"] = "NTL-D400-S1-synthetic-preflight-v1"
    receipt["registry_path"] = "research/NTL-D400/S1/S1_REGISTRY.json"
    receipt["generated_artifacts"] = [
        "research/NTL-D400/S1/S1_SYNTHETIC_PREFLIGHT.json"
    ]
    output = _allowed_output(out, PREFLIGHT_OUT)
    _write_json(output, receipt)
    return {
        "status": receipt["status"],
        "output": "research/NTL-D400/S1/S1_SYNTHETIC_PREFLIGHT.json",
        "positions_per_epoch": receipt["positions"]["positions_per_epoch"],
        "gradient_max_abs": receipt["gradient_accumulation"]["max_abs_diff"],
        "gradient_max_rel": receipt["gradient_accumulation"]["max_rel_diff"],
        "draws_sha256": receipt["bootstrap_draw_matrix_sha256_le_i8_C"],
        "continuation_gate_passed": receipt["bootstrap_and_metrics"]["continuation_gate"]["passed_count"],
        "continuation_gate_total": receipt["bootstrap_and_metrics"]["continuation_gate"]["criterion_count"],
        "gpu_hours_used": 0,
    }


def _runtime_gate(mode: str, registry_path: str | Path, authorization_dir: str | Path | None) -> tuple[int, dict[str, Any]]:
    current_n = 0
    data_status = "WAITING_A400"
    try:
        selected_registry = Path(registry_path)
        if not selected_registry.is_absolute():
            selected_registry = REPO_ROOT / selected_registry
        registry = load_runtime_registry(selected_registry)
        current_n = int(registry.get("current_admitted_complete_prompts_N", 0))
        data_status = str(registry.get("data_status", "WAITING_A400"))
        if authorization_dir is None:
            auth_paths = {
                "training": REPO_ROOT / "research/NTL-D400/S1/TRAINING_AUTHORIZATION.json",
                "scoring": REPO_ROOT / "research/NTL-D400/S1/SCORING_AUTHORIZATION.json",
            }
        else:
            auth_root = Path(authorization_dir)
            if not auth_root.is_absolute():
                auth_root = REPO_ROOT / auth_root
            auth_paths = {
                "training": auth_root / "TRAINING_AUTHORIZATION.json",
                "scoring": auth_root / "SCORING_AUTHORIZATION.json",
            }
        verify_runtime_bindings(
            registry,
            require_scoring=(mode == "score"),
            authorization_documents=auth_paths,
        )
        training_authorization = _read_json(auth_paths["training"])
        training_scope = training_authorization["scope"]
        current_n = int(training_scope["admitted_N"])
        allowed_training_arms = training_scope["arms"]
        data_status = "WAITING_A400" if current_n < 50 else "ADMITTED_N_GE_50"
        scoring_scope = None
        if mode == "score":
            scoring_scope = _read_json(auth_paths["scoring"])["scope"]
    except (RegistryError, OSError, ValueError, TypeError) as exc:
        blocker = "READY_PENDING_AUTH"
        result = {
            "status": "BLOCKED",
            "mode": mode,
            "blocker": blocker,
            "data_status": data_status,
            "current_admitted_complete_prompts_N": current_n,
            "reason": str(exc),
            "real_training_executed": False,
            "real_scoring_executed": False,
            "gpu_hours_used": 0,
        }
        return 2, result
    if current_n < 50:
        d0_only_training = allowed_training_arms == ["D0"] and training_scope.get("d0_only") is True
        if mode == "train" and not d0_only_training:
            return 2, {
                "status": "BLOCKED",
                "mode": mode,
                "blocker": "WAITING_A400",
                "data_status": data_status,
                "current_admitted_complete_prompts_N": current_n,
                "reason": "below N=50, only an explicitly scoped D0-only authorization can advance",
                "real_training_executed": False,
                "real_scoring_executed": False,
                "gpu_hours_used": 0,
            }
        if mode == "score" and not (
            scoring_scope is not None
            and scoring_scope.get("arms") == ["D0"]
            and scoring_scope.get("d0_only") is True
        ):
            return 2, {
                "status": "BLOCKED",
                "mode": mode,
                "blocker": "WAITING_A400",
                "data_status": data_status,
                "current_admitted_complete_prompts_N": current_n,
                "reason": "below N=50, scoring must be explicitly scoped to D0-only sealed predictions",
                "real_training_executed": False,
                "real_scoring_executed": False,
                "gpu_hours_used": 0,
            }
    else:
        for scope, mode_name in ((training_scope, "training"), *(([(scoring_scope, "scoring")] if mode == "score" else []))):
            if scope.get("d0_only") is True:
                if scope.get("arms") != ["D0"] or scope.get("primary_tier") is not None:
                    return 2, {
                        "status": "BLOCKED",
                        "mode": mode,
                        "blocker": "READY_PENDING_AUTH",
                        "data_status": data_status,
                        "current_admitted_complete_prompts_N": current_n,
                        "reason": f"{mode_name} D0-only scope is inconsistent",
                        "real_training_executed": False,
                        "real_scoring_executed": False,
                        "gpu_hours_used": 0,
                    }
                continue
            primary_tier = scope.get("primary_tier") if scope is not None else None
            try:
                tier_size = int(str(primary_tier)[1:]) if isinstance(primary_tier, str) and primary_tier.startswith("D") else 0
            except ValueError:
                tier_size = 0
            if (
                "D0" not in scope.get("arms", [])
                or primary_tier not in scope.get("arms", [])
                or tier_size < 50
                or tier_size > current_n
            ):
                return 2, {
                    "status": "BLOCKED",
                    "mode": mode,
                    "blocker": "WAITING_A400",
                    "data_status": data_status,
                    "current_admitted_complete_prompts_N": current_n,
                    "reason": f"{mode_name} scope does not bind D0 plus a feasible admitted Dk",
                    "real_training_executed": False,
                    "real_scoring_executed": False,
                    "gpu_hours_used": 0,
                }
    return 3, {
        "status": "BLOCKED",
        "mode": mode,
        "blocker": "EXECUTION_BACKEND_NOT_BOUND",
        "data_status": data_status,
        "current_admitted_complete_prompts_N": current_n,
        "reason": "authorization gates passed, but no real-data training or scoring backend is bound by this synthetic-only package",
        "real_training_executed": False,
        "real_scoring_executed": False,
        "gpu_hours_used": 0,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="whatsllm.experiments.d400.s1_cli")
    parser.add_argument(
        "--mode",
        required=True,
        choices=("preflight-synthetic", "generate-run-matrix", "train", "score"),
    )
    parser.add_argument("--out", help="the specific allowlisted generated artifact path")
    parser.add_argument("--registry", default=str(LOCKED_REGISTRY_PATH.relative_to(REPO_ROOT)))
    parser.add_argument("--authorization-dir")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.mode == "preflight-synthetic":
            summary = generate_synthetic_preflight(args.out or PREFLIGHT_OUT)
            exit_code = 0
        elif args.mode == "generate-run-matrix":
            summary = generate_run_matrix(args.out or RUN_MATRIX_OUT)
            exit_code = 0
        else:
            exit_code, summary = _runtime_gate(
                args.mode,
                args.registry,
                args.authorization_dir,
            )
    except (CliError, RegistryError, OSError, ValueError, AssertionError) as exc:
        exit_code = 2
        summary = {
            "status": "BLOCKED",
            "mode": args.mode,
            "blocker": "PREFLIGHT_OR_PATH_VALIDATION_FAILED",
            "reason": str(exc),
            "real_training_executed": False,
            "real_scoring_executed": False,
            "gpu_hours_used": 0,
        }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
