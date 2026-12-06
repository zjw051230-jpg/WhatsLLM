#!/usr/bin/env python3
"""Summarize per-class recall changes from the saved N05 LR54/LR115 OOF runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NPZ = HERE / "lr_feature_group_sensitivity_oof.npz"
OUT = HERE / "lr_feature_class_recall_sensitivity.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    data = np.load(NPZ, allow_pickle=False)
    y = data["y"].astype(np.int64)
    labels = data["labels"].astype(str)
    lr54 = data["lr54"].argmax(axis=2)
    lr115 = data["lr115"].argmax(axis=2)

    per_class = []
    for class_id, label in enumerate(labels):
        mask = y == class_id
        recall54 = np.mean(np.mean(lr54[:, mask] == class_id, axis=1))
        recall115 = np.mean(np.mean(lr115[:, mask] == class_id, axis=1))
        deltas = np.mean(lr115[:, mask] == class_id, axis=1) - np.mean(
            lr54[:, mask] == class_id, axis=1
        )
        per_class.append(
            {
                "class_id": class_id,
                "label": label,
                "support": int(mask.sum()),
                "lr54_recall_mean": float(recall54),
                "lr115_recall_mean": float(recall115),
                "delta_recall_mean": float(np.mean(deltas)),
                "delta_recall_min_seed": float(np.min(deltas)),
                "delta_recall_max_seed": float(np.max(deltas)),
                "seeds_improved": int(np.sum(deltas > 0)),
                "seeds_tied": int(np.sum(deltas == 0)),
                "seeds_declined": int(np.sum(deltas < 0)),
            }
        )

    result = {
        "experiment": "N05 LR54 vs LR115 class-level OOF recall sensitivity",
        "scope": (
            "Descriptive breakdown of the five existing shuffled prompt-group OOF runs. "
            "Same rows are reused across split seeds; seed ranges are not confidence intervals. "
            "Component only, not full N05 ensemble performance."
        ),
        "inputs": {
            "npz": NPZ.name,
            "npz_sha256": sha256(NPZ),
            "rows": int(len(y)),
            "split_seeds": int(lr54.shape[0]),
            "classes": int(len(labels)),
        },
        "summary": {
            "classes_improved_in_all_seeds": [
                item["label"] for item in per_class if item["seeds_improved"] == lr54.shape[0]
            ],
            "classes_declined_in_all_seeds": [
                item["label"] for item in per_class if item["seeds_declined"] == lr54.shape[0]
            ],
            "top_five_gains": [
                item["label"] for item in sorted(per_class, key=lambda x: x["delta_recall_mean"], reverse=True)[:5]
            ],
            "top_five_declines": [
                item["label"] for item in sorted(per_class, key=lambda x: x["delta_recall_mean"])[:5]
            ],
        },
        "per_class": per_class,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
