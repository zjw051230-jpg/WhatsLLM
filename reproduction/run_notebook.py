"""Run the downloaded v1 control notebook with local validation and artifacts."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    notebook, data, run = (path.resolve() for path in (args.notebook, args.data, args.run))
    inputs = [data / name for name in ("train.csv", "test.csv", "sample_submission.parquet")]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [notebook, *inputs]}
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    run.mkdir(parents=True, exist_ok=True)
    os.environ["NTL_DATA_DIR"] = str(data)
    os.chdir(run)

    scope = {"__name__": "__main__"}
    durations = {}
    for number, cell in enumerate(cells, start=1):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if number == 4:
            source = source.replace("LOCAL_CV_FOLDS = 3", "LOCAL_CV_FOLDS = 5", 1)
        if number == 6:
            # Infer validation groups using only the texts in each held-out batch.
            source = source.replace(
                "facet_weight=FACET_WEIGHT", 'facet_weight=FACET_WEIGHT, grouping_scope="fold"', 1
            ).replace("n_splits=LOCAL_CV_FOLDS", "n_splits=LOCAL_CV_FOLDS, return_oof=True", 1)
        print(f"Running Notebook cell {number}", flush=True)
        start = perf_counter()
        exec(compile(source, f"{notebook.name}:cell-{number}", "exec"), scope)
        durations[f"cell_{number}"] = round(perf_counter() - start, 3)

    train, test = scope["train"], scope["test"]
    cv = scope["cv"].copy()
    truth, predictions, labels = train["model"], cv.pop("oof"), scope["LABELS"]
    fold_ids = np.full(len(train), -1)
    for fold, (fit, valid) in enumerate(
        GroupKFold(n_splits=5).split(train, truth, train["prompt_id"]), start=1
    ):
        if set(train.iloc[fit]["prompt_id"]) & set(train.iloc[valid]["prompt_id"]):
            raise RuntimeError("Prompt group crosses training and validation")
        fold_ids[valid] = fold
    if len(train) != 2699 or train["prompt_id"].nunique() != 150 or set(truth) != set(labels):
        raise RuntimeError("Unexpected official training data")
    if not train["id"].is_unique or (fold_ids < 1).any() or not set(predictions) <= set(labels):
        raise RuntimeError("Invalid or incomplete held-out predictions")
    oof = train[["id", "prompt_id", "model"]].assign(fold=fold_ids, predicted_model=predictions)
    oof.to_csv("held_out_predictions.csv", index=False)

    matrix = pd.DataFrame(confusion_matrix(truth, predictions, labels=labels), index=labels, columns=labels)
    matrix.to_csv("confusion_matrix.csv", index_label="true_model")
    recall = pd.Series(np.diag(matrix) / matrix.sum(axis=1), index=labels, name="recall")
    if not np.isclose(recall.mean(), cv["balanced_accuracy"]):
        raise RuntimeError("Balanced accuracy disagrees with mean per-class recall")
    recall.to_csv("per_class_recall.csv", index_label="model")

    submission = pd.read_parquet(scope["out"])
    sample = pd.read_parquet(data / "sample_submission.parquet")
    problems = scope["submit"].validate_submission(submission, test["id"])
    if problems or submission["id"].tolist() != test["id"].tolist() or set(test["id"]) != set(sample["id"]):
        raise RuntimeError(f"Submission schema or ID check failed: {problems}")
    scope["out"].replace("submission.parquet")
    metrics = {
        "validation": "Five-fold GroupKFold by prompt_id with validation grouping inferred within each held-out fold",
        "balanced_accuracy": cv,
        "training_rows": len(train),
        "training_prompts": train["prompt_id"].nunique(),
        "external_pool_rows": len(scope["pool"]),
        "example_prediction_rows": len(submission),
        "input_sha256": hashes,
        "submission_sha256": hashlib.sha256(Path("submission.parquet").read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cell_seconds": durations,
    }
    Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Local validation passed. Artifacts: {run}")


if __name__ == "__main__":
    main()
