#!/usr/bin/env python3
"""Summarize class recalls and recurring confusions from N01's saved SVC OOF."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NPZ = HERE / "char_svc_group_cv_oof.npz"
OUT = HERE / "char_svc_group_cv_error_analysis.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    data = np.load(NPZ, allow_pickle=False)
    y = data["y"].astype(np.int64)
    labels = data["labels"].astype(str)
    predictions = data["predictions"].astype(str)
    label_to_id = {label: index for index, label in enumerate(labels)}
    pred_ids = np.vectorize(label_to_id.__getitem__, otypes=[np.int64])(predictions)

    confusion_per_seed = np.zeros((len(predictions), len(labels), len(labels)), dtype=np.int64)
    for seed_index in range(len(predictions)):
        np.add.at(confusion_per_seed[seed_index], (y, pred_ids[seed_index]), 1)

    pairs = []
    for true_id in range(len(labels)):
        for pred_id in range(len(labels)):
            if true_id == pred_id:
                continue
            counts = confusion_per_seed[:, true_id, pred_id]
            total = int(counts.sum())
            if total:
                pairs.append(
                    {
                        "true_label": labels[true_id],
                        "predicted_label": labels[pred_id],
                        "total_errors_across_seeds": total,
                        "mean_errors_per_oof_run": float(total / len(predictions)),
                        "seeds_with_this_confusion": int(np.sum(counts > 0)),
                        "seed_error_counts": counts.astype(int).tolist(),
                    }
                )
    pairs.sort(key=lambda row: row["total_errors_across_seeds"], reverse=True)

    class_metrics = []
    for class_id, label in enumerate(labels):
        mask = y == class_id
        recalls = np.mean(pred_ids[:, mask] == class_id, axis=1)
        class_metrics.append(
            {
                "label": label,
                "support": int(mask.sum()),
                "mean_recall": float(np.mean(recalls)),
                "min_seed_recall": float(np.min(recalls)),
                "max_seed_recall": float(np.max(recalls)),
            }
        )

    result = {
        "experiment": "N01 character-SVC prompt-group OOF error structure",
        "scope": (
            "Descriptive analysis of the five saved OOF runs for the exact FAST_COMMIT SVC recipe. "
            "The runs reuse the same labeled rows; this is not an independent significance test or full N01 score."
        ),
        "input": {"path": NPZ.name, "sha256": sha256(NPZ), "seeds": int(len(predictions))},
        "top_confusions": pairs[:12],
        "lowest_mean_recall_classes": sorted(class_metrics, key=lambda row: row["mean_recall"])[:6],
        "per_class": class_metrics,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"top_confusions": result["top_confusions"][:8], "lowest_mean_recall_classes": result["lowest_mean_recall_classes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
