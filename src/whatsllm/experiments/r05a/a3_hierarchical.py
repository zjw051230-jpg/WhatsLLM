"""Fold-local hierarchical family classifier on the frozen R04 B03 features."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ...baselines.artifacts import _restore_vectorizer, _vectorizer_state
from ...baselines.common import authenticate_dev_frame, fold_id_digests, load_authenticated_dev_with_folds
from ...baselines.features import DEFAULT_TOKENIZER_SPECS, FoldSparseFeaturePipeline, TokenizerSpec
from ...baselines.infer import _validate_input
from ...baselines.m2_sparse import _pipeline_for
from ...metrics import validate_probability_matrix
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ...split import PROJECT_ROOT
from .common import RUNS_R05A, build_and_save_r05a_oof, protocol_config

EXPERIMENT_ID = "A3_hier_family_b03_lr"
RUN_ROOT = PROJECT_ROOT / "runs/NTL-R05A"
R04_PROTOCOL = PROJECT_ROOT / "research/NTL-R04/protocol_config.json"
FAMILY_ORDER = tuple(sorted(set(LABEL_TO_FAMILY.values())))
FAMILY_MEMBERS = {family: tuple(label for label in CANONICAL_LABELS if LABEL_TO_FAMILY[label] == family)
                  for family in FAMILY_ORDER}


def validate_hierarchical_training_labels(labels: Sequence[str]) -> None:
    values = [str(label) for label in labels]
    unknown = sorted(set(values).difference(CANONICAL_LABELS))
    if unknown:
        raise ValueError(f"hierarchical training has unknown canonical labels: {unknown}")
    families_present = {LABEL_TO_FAMILY[label] for label in values}
    missing_families = sorted(set(FAMILY_ORDER).difference(families_present))
    if missing_families:
        raise ValueError(f"hierarchical training fold is missing family classes: {missing_families}")
    missing_labels = sorted(set(CANONICAL_LABELS).difference(values))
    if missing_labels:
        raise ValueError(f"hierarchical training fold is missing member classes: {missing_labels}")


def combine_hierarchical_probabilities(
    family_probabilities: Any,
    conditional_probabilities: dict[str, Any],
) -> np.ndarray:
    """Soft family/member product in canonical order; no family hard gating."""
    family_probs = np.asarray(family_probabilities, dtype=np.float64)
    if family_probs.ndim != 2 or family_probs.shape[1] != len(FAMILY_ORDER) or not np.isfinite(family_probs).all():
        raise ValueError(f"family probabilities must be finite n x {len(FAMILY_ORDER)}")
    if np.any(family_probs < 0) or not np.allclose(family_probs.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("family probabilities must be normalized")
    n = family_probs.shape[0]
    output = np.zeros((n, len(CANONICAL_LABELS)), dtype=np.float64)
    for family_index, family in enumerate(FAMILY_ORDER):
        members = FAMILY_MEMBERS[family]
        if len(members) == 1:
            conditional = np.ones((n, 1), dtype=np.float64)
        else:
            if family not in conditional_probabilities:
                raise ValueError(f"missing conditional probabilities for family {family}")
            conditional = np.asarray(conditional_probabilities[family], dtype=np.float64)
            if conditional.shape != (n, len(members)) or not np.isfinite(conditional).all():
                raise ValueError(f"invalid conditional probabilities for family {family}")
            if np.any(conditional < 0) or not np.allclose(conditional.sum(axis=1), 1.0, atol=1e-8):
                raise ValueError(f"conditional probabilities for {family} must be normalized")
        for member_index, label in enumerate(members):
            output[:, CANONICAL_LABELS.index(label)] = family_probs[:, family_index] * conditional[:, member_index]
    if not np.isfinite(output).all() or np.any(output < 0) or not np.allclose(output.sum(axis=1), 1.0, atol=1e-8):
        raise AssertionError("hierarchical soft combination failed probability normalization")
    return output


def _ordered_model_probabilities(model: LogisticRegression, matrix: Any, classes: Sequence[str]) -> np.ndarray:
    raw = np.asarray(model.predict_proba(matrix), dtype=np.float64)
    output = np.zeros((raw.shape[0], len(classes)), dtype=np.float64)
    for j, label in enumerate(model.classes_):
        output[:, list(classes).index(str(label))] = raw[:, j]
    return output


def _new_classifier(c: float, max_iter: int) -> LogisticRegression:
    return LogisticRegression(C=float(c), max_iter=int(max_iter), class_weight="balanced",
                              solver="lbfgs", random_state=20261207)


def _pipeline_payload(pipeline: FoldSparseFeaturePipeline) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    arrays: dict[str, np.ndarray] = {}
    state: dict[str, Any] = {
        "include_char": bool(pipeline.include_char), "include_word": bool(pipeline.include_word),
        "include_raw_length": bool(pipeline.include_raw_length),
        "include_normalized_style": bool(pipeline.include_normalized_style),
        "include_cross_tokenizer": bool(pipeline.include_cross_tokenizer),
        "style_fitted": bool(pipeline._style_fitted),
        "tokenizer_specs": [_serialized_tokenizer_spec(s)
            for s in (pipeline.tokenizer_specs or DEFAULT_TOKENIZER_SPECS)],
    }
    if pipeline.char_vectorizer is not None:
        state["char_vectorizer"], arrays["char_idf"] = _vectorizer_state(pipeline.char_vectorizer)
    if pipeline.word_vectorizer is not None:
        state["word_vectorizer"], arrays["word_idf"] = _vectorizer_state(pipeline.word_vectorizer)
    if pipeline._style_fitted:
        arrays.update({"scaler_scale":np.asarray(pipeline.scaler.scale_,dtype=np.float64),
                       "scaler_mean":np.asarray(pipeline.scaler.mean_,dtype=np.float64),
                       "scaler_var":np.asarray(pipeline.scaler.var_,dtype=np.float64)})
        state["scaler_n_features_in"] = int(pipeline.scaler.n_features_in_)
        state["scaler_n_samples_seen"] = int(pipeline.scaler.n_samples_seen_)
    return state, arrays


def _serialized_tokenizer_spec(spec: Any) -> dict[str, str]:
    if isinstance(spec, TokenizerSpec):
        name, raw_path, digest = spec.name, spec.path, spec.sha256
    else:
        name, raw_path, digest = str(spec["name"]), str(spec["path"]), str(spec["sha256"])
    path = Path(raw_path).expanduser()
    try:
        stored_path = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        stored_path = str(path)
    return {"name": str(name), "path": stored_path, "sha256": str(digest)}


def _resolve_tokenizer_specs(serialized: Sequence[dict[str, Any]]) -> tuple[TokenizerSpec, ...]:
    defaults = tuple(DEFAULT_TOKENIZER_SPECS)
    resolved: list[TokenizerSpec] = []
    for spec in serialized:
        name, digest = str(spec["name"]), str(spec["sha256"])
        serialized_path = Path(str(spec["path"])).expanduser()
        candidate = serialized_path if serialized_path.is_absolute() else PROJECT_ROOT / serialized_path
        if candidate.is_file():
            resolved.append(TokenizerSpec(name, str(candidate), digest))
            continue
        matches = [item for item in defaults if item.name == name and item.sha256 == digest]
        if len(matches) != 1:
            raise ValueError(f"no exact local tokenizer name/SHA-256 match for {name}")
        local = Path(matches[0].path).expanduser()
        if not local.is_absolute():
            local = PROJECT_ROOT / local
        if not local.is_file():
            raise ValueError(f"verified local tokenizer path is missing for {name}")
        resolved.append(TokenizerSpec(name, str(local), digest))
    return tuple(resolved)


def _restore_pipeline(state: dict[str, Any], arrays: dict[str, np.ndarray]) -> FoldSparseFeaturePipeline:
    cs, ws = state.get("char_vectorizer") or {}, state.get("word_vectorizer") or {}
    specs=_resolve_tokenizer_specs(state["tokenizer_specs"])
    pipeline=FoldSparseFeaturePipeline(include_char=bool(state["include_char"]),include_word=bool(state["include_word"]),
        include_raw_length=bool(state["include_raw_length"]),include_normalized_style=bool(state["include_normalized_style"]),
        include_cross_tokenizer=bool(state["include_cross_tokenizer"]),char_ngram_range=tuple(cs.get("ngram_range",(2,5))),
        char_max_features=int(cs.get("max_features",80000)),char_min_df=int(cs.get("min_df",2)),
        word_ngram_range=tuple(ws.get("ngram_range",(1,2))),word_max_features=int(ws.get("max_features",40000)),
        word_min_df=int(ws.get("min_df",2)),tokenizer_specs=specs)
    if pipeline.char_vectorizer is not None:_restore_vectorizer(pipeline.char_vectorizer,cs,arrays["char_idf"])
    if pipeline.word_vectorizer is not None:_restore_vectorizer(pipeline.word_vectorizer,ws,arrays["word_idf"])
    if state.get("style_fitted"):
        pipeline.scaler.scale_=arrays["scaler_scale"];pipeline.scaler.mean_=arrays["scaler_mean"];pipeline.scaler.var_=arrays["scaler_var"]
        pipeline.scaler.n_features_in_=int(state["scaler_n_features_in"]);pipeline.scaler.n_samples_seen_=int(state["scaler_n_samples_seen"])
        pipeline._style_fitted=True
    return pipeline


def _save_a3_artifact(fold_dir: Path, state: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    fold_dir.mkdir(parents=True,exist_ok=True)
    (fold_dir/"model_state.json").write_text(json.dumps(state,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
    np.savez_compressed(fold_dir/"model_arrays.npz",**arrays)
    files={}
    for name in ("model_state.json","model_arrays.npz"):
        h=hashlib.sha256((fold_dir/name).read_bytes()).hexdigest()
        files[name]={"sha256":h,"size_bytes":int((fold_dir/name).stat().st_size)}
    manifest={"format_version":"r05a_a3_safe_artifact_v1","kind":"a3_hierarchical","experiment_id":EXPERIMENT_ID,
        "label_order":list(CANONICAL_LABELS),"required_files":["model_state.json","model_arrays.npz"],"files":files,
        "protocol_sha256":state["protocol_sha256"],"train_ids_sha256":state["train_ids_sha256"],"val_ids_sha256":state["val_ids_sha256"]}
    (fold_dir/"artifact_manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return manifest


def verify_a3_manifest(fold_dir: str | Path, *, required_files: tuple[str,...]=( "model_state.json","model_arrays.npz")) -> dict[str,Any]:
    path=Path(fold_dir);manifest_path=path/"artifact_manifest.json"
    if not manifest_path.is_file():raise FileNotFoundError(f"missing A3 artifact manifest: {manifest_path}")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version")!="r05a_a3_safe_artifact_v1" or manifest.get("kind")!="a3_hierarchical" or manifest.get("experiment_id")!=EXPERIMENT_ID:
        raise ValueError("A3 artifact manifest identity mismatch")
    if manifest.get("label_order")!=list(CANONICAL_LABELS):raise ValueError("A3 artifact label order mismatch")
    files=manifest.get("files");declared=manifest.get("required_files")
    if not isinstance(files,dict) or not isinstance(declared,list) or not set(required_files).issubset(files) or not set(required_files).issubset(declared):
        raise ValueError("A3 manifest missing required file entries")
    for name in required_files:
        if "/" in name or "\\" in name:raise ValueError("invalid A3 artifact filename")
        target=path/name;meta=files[name]
        if not target.is_file() or target.stat().st_size!=int(meta["size_bytes"]) or hashlib.sha256(target.read_bytes()).hexdigest()!=meta["sha256"]:
            raise ValueError(f"A3 artifact SHA-256 verification failed: {name}")
    return manifest


def _model_arrays(model: LogisticRegression, prefix: str, arrays: dict[str,np.ndarray]) -> dict[str,Any]:
    arrays[f"{prefix}_coef"]=np.asarray(model.coef_,dtype=np.float64)
    arrays[f"{prefix}_intercept"]=np.asarray(model.intercept_,dtype=np.float64)
    return {"classes":[str(x) for x in model.classes_],"n_features":int(model.coef_.shape[1]),"n_classes":int(len(model.classes_))}


def _fit_fold(train: pd.DataFrame, val: pd.DataFrame, r04_cfg: dict[str,Any], a3_cfg: dict[str,Any]):
    labels=train.model.astype(str).tolist();validate_hierarchical_training_labels(labels)
    pipeline=_pipeline_for("B03_combined_sparse_xrtok_lr",r04_cfg["m2_sparse_experiments"])
    train_matrix=pipeline.fit_transform(train.text.astype(str).tolist())
    val_matrix=pipeline.transform(val.text.astype(str).tolist())
    family_labels=np.asarray([LABEL_TO_FAMILY[x] for x in labels],dtype=object)
    family_model=_new_classifier(a3_cfg["family_C"],a3_cfg["max_iter"]).fit(train_matrix,family_labels)
    conditional_models={}
    for family,members in FAMILY_MEMBERS.items():
        if len(members)<=1:continue
        mask=family_labels==family;observed=set(np.asarray(labels,dtype=object)[mask]);missing=sorted(set(members)-observed)
        if missing:raise ValueError(f"hierarchical training fold missing member classes for {family}: {missing}")
        conditional_models[family]=_new_classifier(a3_cfg["within_family_C"],a3_cfg["max_iter"]).fit(train_matrix[mask],np.asarray(labels,dtype=object)[mask])
    family_probs=_ordered_model_probabilities(family_model,val_matrix,FAMILY_ORDER)
    conditional={family:_ordered_model_probabilities(model,val_matrix,FAMILY_MEMBERS[family]) for family,model in conditional_models.items()}
    probs=combine_hierarchical_probabilities(family_probs,conditional)
    logits=np.log(np.clip(probs,1e-15,1.0))
    arrays={};family_state=_model_arrays(family_model,"family",arrays)
    within_state={f:_model_arrays(m,f"within_{FAMILY_ORDER.index(f)}",arrays) for f,m in conditional_models.items()}
    pstate,parrays=_pipeline_payload(pipeline);arrays.update(parrays)
    state={"kind":"a3_hierarchical","experiment_id":EXPERIMENT_ID,"label_order":list(CANONICAL_LABELS),
        "family_order":list(FAMILY_ORDER),"family_members":{k:list(v) for k,v in FAMILY_MEMBERS.items()},
        "family_model":family_state,"conditional_models":within_state,"pipeline":pstate}
    return probs,logits,state,arrays


def run_a3(dev_df: pd.DataFrame | None = None, *, save: bool=True) -> tuple[pd.DataFrame,dict[str,Any]]:
    dev=load_authenticated_dev_with_folds() if dev_df is None else authenticate_dev_frame(dev_df)
    config,protocol_hash=protocol_config();a3_cfg=config["a3_hierarchical_family"]
    r04_cfg=json.loads(R04_PROTOCOL.read_text(encoding="utf-8"));n=len(dev)
    probabilities=np.zeros((n,len(CANONICAL_LABELS)));logits=np.zeros_like(probabilities);folds={}
    for fold in range(5):
        started=time.perf_counter();train=dev[dev.dev_fold!=fold].reset_index(drop=True);val=dev[dev.dev_fold==fold].reset_index(drop=True)
        p,z,state,arrays=_fit_fold(train,val,r04_cfg,a3_cfg);indices=dev.index[dev.dev_fold==fold];probabilities[indices]=p;logits[indices]=z
        digests=fold_id_digests(dev,fold);state.update({"protocol_sha256":protocol_hash,"train_ids_sha256":digests["train_ids_sha256"],
            "val_ids_sha256":digests["val_ids_sha256"],"fold":fold})
        folds[str(fold)]={"fit_scope":"train_fold_only","train_rows":len(train),"validation_rows":len(val),**digests,
            "wall_seconds":float(time.perf_counter()-started),"family_order":list(FAMILY_ORDER),"family_members":{k:list(v) for k,v in FAMILY_MEMBERS.items()}}
        if save:_save_a3_artifact(RUN_ROOT/EXPERIMENT_ID/f"fold_{fold}",state,arrays)
        print(f"{EXPERIMENT_ID}: completed outer fold {fold} in {folds[str(fold)]['wall_seconds']:.1f}s",flush=True)
    provenance={"model_name":EXPERIMENT_ID,"protocol_sha256":protocol_hash,"folds":folds}
    return build_and_save_r05a_oof(dev,probabilities,logits,provenance,exp_id=EXPERIMENT_ID,save=save)


def _classifier_proba(matrix: Any, meta: dict[str,Any], prefix: str, arrays: dict[str,np.ndarray]) -> np.ndarray:
    # Reuse sklearn's fitted-estimator probability path from the authenticated
    # primitive arrays; this also preserves exact R05A OOF floating-point results.
    model=LogisticRegression()
    model.classes_=np.asarray(meta["classes"],dtype=object)
    model.coef_=np.asarray(arrays[f"{prefix}_coef"],dtype=np.float64)
    model.intercept_=np.asarray(arrays[f"{prefix}_intercept"],dtype=np.float64)
    model.n_features_in_=int(meta["n_features"])
    return np.asarray(model.predict_proba(matrix),dtype=np.float64)


def predict_a3_single_model(artifact_dir: str|Path,input_df: pd.DataFrame)->pd.DataFrame:
    _validate_input(input_df);path=Path(artifact_dir).expanduser().resolve()
    try:relative=path.relative_to(RUN_ROOT.resolve())
    except ValueError as exc:raise ValueError("A3 artifacts must be under runs/NTL-R05A") from exc
    if len(relative.parts)<2 or relative.parts[0]!=EXPERIMENT_ID:raise ValueError("unsupported A3 fold artifact directory")
    verify_a3_manifest(path);state=json.loads((path/"model_state.json").read_text(encoding="utf-8"))
    with np.load(path/"model_arrays.npz",allow_pickle=False) as bundle:arrays={k:bundle[k] for k in bundle.files}
    pipeline=_restore_pipeline(state["pipeline"],arrays);matrix=pipeline.transform(input_df.text.tolist())
    fmeta=state["family_model"];family_raw=_classifier_proba(matrix,fmeta,"family",arrays);family_probs=np.zeros((len(input_df),len(FAMILY_ORDER)))
    for j,label in enumerate(fmeta["classes"]):family_probs[:,FAMILY_ORDER.index(label)]=family_raw[:,j]
    conditional={}
    for family,meta in state["conditional_models"].items():
        prefix=f"within_{FAMILY_ORDER.index(family)}";raw=_classifier_proba(matrix,meta,prefix,arrays);ordered=np.zeros((len(input_df),len(FAMILY_MEMBERS[family])))
        for j,label in enumerate(meta["classes"]):ordered[:,FAMILY_MEMBERS[family].index(label)]=raw[:,j]
        conditional[family]=ordered
    probs=combine_hierarchical_probabilities(family_probs,conditional)
    ids=input_df.id.astype(str).tolist();probs=validate_probability_matrix(probs,ids,ids,CANONICAL_LABELS)
    out=pd.DataFrame(probs,columns=[f"prob_{x}" for x in CANONICAL_LABELS]);out.insert(0,"model",np.asarray(CANONICAL_LABELS,dtype=object)[probs.argmax(1)]);out.insert(0,"id",ids)
    return out


def main(argv: Sequence[str]|None=None)->int:
    parser=argparse.ArgumentParser();parser.add_argument("--no-save",action="store_true");args=parser.parse_args(argv)
    _,metrics=run_a3(save=not args.no_save);print(json.dumps(metrics,sort_keys=True,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())
