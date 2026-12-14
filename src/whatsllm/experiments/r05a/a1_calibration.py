"""Strictly nested, fold-isolated M5b calibration for NTL-R05A Task A1."""
from __future__ import annotations

import argparse
import hashlib
import json
import itertools
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ...baselines.artifacts import (file_sha256, load_ngram_artifact,
                                    verify_artifact_manifest)
from ...baselines.common import (authenticate_dev_frame, fold_id_digests,
                                 load_authenticated_dev_with_folds)
from ...baselines.m5b_ngram_lm import SourceConditionedNgramLM
from ...baselines.infer import _validate_input
from ...metrics import paired_prompt_cluster_bootstrap, validate_probability_matrix
from ...schema import CANONICAL_LABELS
from ...split import PROJECT_ROOT
from .common import (ARTIFACTS_R05A, RUNS_R05A, build_and_save_r05a_oof,
                     protocol_config)

RUNS_R04 = PROJECT_ROOT / "runs/NTL-R04"
EXPERIMENTS = {"M5b_byte_ngram5_interp": ("A1_T_byte", "A1_TB_byte"),
               "M5b_char_ngram4_add_alpha": ("A1_T_char", "A1_TB_char")}


def assert_nested_disjointness(outer_train: pd.DataFrame, outer_val: pd.DataFrame,
                               inner_train: pd.DataFrame, inner_val: pd.DataFrame) -> None:
    for key in ("id", "prompt_id"):
        outer = set(outer_val[key].astype(str)); train = set(inner_train[key].astype(str)); val = set(inner_val[key].astype(str))
        if train.intersection(val) or train.intersection(outer) or val.intersection(outer):
            raise AssertionError(f"nested {key} sets overlap")
    if set(inner_train.id.astype(str)).union(inner_val.id.astype(str)) != set(outer_train.id.astype(str)):
        raise AssertionError("inner folds do not partition outer train IDs")


def _balanced_nll(scores: np.ndarray, indices: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * (logsumexp(scores, axis=1) - scores[np.arange(len(indices)), indices])) / weights.sum())


def _exact_zero_sum_bias(values: Any) -> np.ndarray:
    """Make Python sum and NumPy float64 sum exactly zero, including JSON reload."""
    bias=np.asarray(values,dtype=np.float64).copy()
    if bias.shape!=(len(CANONICAL_LABELS),) or not np.isfinite(bias).all():
        raise ValueError("bias must be a finite canonical 18-vector")
    peak=float(np.max(np.abs(bias)))
    if peak>5.0:bias*=5.0/peak
    if float(np.sum(bias))==0.0 and sum(float(x) for x in bias.tolist())==0.0:
        candidate=bias
    else:
        candidates=sorted((i for i in range(len(bias)-1) if abs(float(bias[i]))<4.9),key=lambda i:abs(float(bias[i])))
        if len(candidates)<2:
            bias*=min(1.0,4.89/max(float(np.max(np.abs(bias))),1e-300))
            candidates=sorted(range(len(bias)-1),key=lambda i:abs(float(bias[i])))
        candidate=None
        for count,steps in ((8,32),(12,64),(17,128)):
            chosen=candidates[:count]
            offsets={}
            for i in chosen:
                vals=[float(bias[i])];lo=hi=float(bias[i])
                for _ in range(steps):
                    lo=float(np.nextafter(lo,-np.inf));hi=float(np.nextafter(hi,np.inf));vals.extend((lo,hi))
                offsets[i]=vals
            for i,j in itertools.combinations(chosen,2):
                for vi in offsets[i]:
                    bias[i]=vi
                    for vj in offsets[j]:
                        bias[j]=vj
                        bias[-1]=-sum(float(x) for x in bias[:-1].tolist())
                        if abs(float(bias[-1]))>5.0:continue
                        if sum(float(x) for x in bias.tolist())==0.0 and float(np.sum(bias,dtype=np.float64))==0.0:
                            candidate=bias.copy();break
                    if candidate is not None:break
                if candidate is not None:break
            if candidate is not None:break
            bias=np.asarray(values,dtype=np.float64).copy()
            if float(np.max(np.abs(bias)))>5.0:bias*=5.0/float(np.max(np.abs(bias)))
        if candidate is None:
            raise AssertionError("could not enforce literal exact zero-sum bias")
    if float(np.max(np.abs(candidate)))>5.0 or float(np.sum(candidate,dtype=np.float64))!=0.0 or sum(float(x) for x in candidate.tolist())!=0.0:
        raise AssertionError("literal zero-sum bias constraint failed")
    reloaded=json.loads(json.dumps(candidate.tolist(),allow_nan=False))
    restored=np.asarray(reloaded,dtype=np.float64)
    if sum(reloaded)!=0.0 or float(np.sum(restored,dtype=np.float64))!=0.0 or max(abs(x) for x in reloaded)>5.0:
        raise AssertionError("bias does not retain literal zero sum after JSON round-trip")
    return restored


def _assert_state_bias_exact(state: dict[str,Any])->None:
    bias=state.get("bias")
    if not isinstance(bias,dict) or list(bias)!=list(CANONICAL_LABELS):
        raise ValueError("calibrator bias must follow canonical label order")
    values=[float(bias[label]) for label in CANONICAL_LABELS]
    if sum(values)!=0.0 or float(np.sum(np.asarray(values,dtype=np.float64)))!=0.0 or max(abs(x) for x in values)>5.0:
        raise ValueError("calibrator bias must satisfy literal zero sum and bounds")
    roundtrip=json.loads(json.dumps(values,allow_nan=False))
    if sum(roundtrip)!=0.0 or float(np.sum(np.asarray(roundtrip,dtype=np.float64)))!=0.0 or max(abs(x) for x in roundtrip)>5.0:
        raise ValueError("calibrator bias JSON round-trip lost exact zero sum")


def fit_temperature_and_bias(scores: Any, labels: Sequence[str], *, fit_bias: bool = True,
                              l2_reg: float = 0.05) -> tuple[float, np.ndarray, dict[str, float]]:
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 18 or not len(x) or not np.isfinite(x).all():
        raise ValueError("scores must be a finite non-empty n x 18 matrix")
    if len(labels) != len(x): raise ValueError("score and label row counts differ")
    try: y = np.asarray([CANONICAL_LABELS.index(str(label)) for label in labels], dtype=int)
    except ValueError as exc: raise ValueError("unmapped label") from exc
    counts = np.bincount(y, minlength=18)
    if np.any(counts == 0): raise ValueError("all 18 classes must occur in calibration labels")
    n = len(y); weights = n / (18.0 * counts[y]); weights /= weights.mean()
    log_bounds = (np.log(0.005), np.log(50.0))
    before = _balanced_nll(x, y, weights)
    if not fit_bias:
        def obj(v): return _balanced_nll(x / np.exp(v[0]), y, weights)
        res = minimize(obj, np.array([0.0]), method="L-BFGS-B", bounds=[log_bounds])
        if not res.success or not np.isfinite(res.fun): raise RuntimeError("temperature fit failed")
        t, b = float(np.exp(res.x[0])), np.zeros(18)
    else:
        # Orthonormal zero-sum basis makes the identifiability constraint exact.
        basis = np.zeros((18, 17), dtype=float)
        for j in range(17):
            basis[:j+1, j] = 1 / np.sqrt((j+1)*(j+2)); basis[j+1, j] = -(j+1) / np.sqrt((j+1)*(j+2))
        def unpack(v): return np.exp(v[0]), basis @ v[1:]
        def obj(v):
            temp, bias = unpack(v); return _balanced_nll(x / temp + bias, y, weights) + 0.5*l2_reg*float(bias@bias)
        def constraints(v):
            bias = basis @ v[1:]; return np.r_[5.0-bias, 5.0+bias]
        initial = np.zeros(18)
        res = minimize(obj, initial, method="SLSQP", bounds=[log_bounds]+[(None, None)]*17,
                       constraints=[{"type":"ineq", "fun": constraints}], options={"ftol":1e-12,"maxiter":1000})
        if not res.success or not np.isfinite(res.fun): raise RuntimeError(f"temperature/bias fit failed: {res.message}")
        t, b = unpack(res.x); b = b - b.mean()
        # Remove solver roundoff at an active bound while retaining zero sum.
        peak = float(np.max(np.abs(b)))
        if peak > 5.0:
            b *= 5.0 / peak
        b=_exact_zero_sum_bias(b)
        if float(np.sum(b,dtype=np.float64))!=0.0 or sum(float(x) for x in b.tolist())!=0.0 or np.max(np.abs(b))>5.0:
            raise AssertionError("bias constraints violated")
    after = _balanced_nll(x / t + b, y, weights)
    return t, b, {"inner_nll_before": before, "inner_nll_after": after, "fit_objective": float(res.fun)}


def _new_model(cfg: dict[str, Any]) -> SourceConditionedNgramLM:
    return SourceConditionedNgramLM(unit=cfg["unit"], order=int(cfg["order"]), alpha=float(cfg["alpha"]), interp_weights=cfg["interp_weights"])


def _digest_ids(df: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(sorted(df.id.astype(str))).encode()).hexdigest()


def _digest_prompts(df: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(sorted(df.prompt_id.astype(str).unique())).encode()).hexdigest()


def _save_calibrator(path: Path, state: dict[str, Any]) -> dict[str, Any]:
    _assert_state_bias_exact(state)
    path.mkdir(parents=True, exist_ok=True)
    (path/"calibrator_state.json").write_text(json.dumps(state, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    payload=path/"calibrator_state.json"
    manifest={"format_version":"r04_safe_artifact_v1","kind":"a1_calibrator","experiment_id":state["experiment_id"],
              "label_order":list(CANONICAL_LABELS),"files":{"calibrator_state.json":{"sha256":file_sha256(payload),"size_bytes":payload.stat().st_size}},
              **{k:state[k] for k in ("protocol_sha256","source_model","source_fold_manifest_sha256","train_ids_sha256","val_ids_sha256","temperature","bias","label_order","fit_objective")}}
    (path/"artifact_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return manifest


def _load_calibrator(path: Path, exp_id: str) -> dict[str, Any]:
    manifest=verify_artifact_manifest(path, exp_id, "a1_calibrator", required_files=("calibrator_state.json",))
    state=json.loads((path/"calibrator_state.json").read_text(encoding="utf-8"))
    _assert_state_bias_exact(state)
    for key in ("protocol_sha256","source_model","source_fold_manifest_sha256","train_ids_sha256","val_ids_sha256","temperature","bias","label_order","fit_objective"):
        if manifest.get(key)!=state.get(key): raise ValueError(f"calibrator manifest/state mismatch: {key}")
    return state


def run_a1_source(source_model: str, dev_df: pd.DataFrame | None = None, *, save: bool = True) -> dict[str, Any]:
    if source_model not in EXPERIMENTS: raise ValueError(f"unsupported A1 source model: {source_model}")
    dev=load_authenticated_dev_with_folds() if dev_df is None else authenticate_dev_frame(dev_df)
    config, protocol_hash=protocol_config(); r04_config=json.loads((PROJECT_ROOT/"research/NTL-R04/protocol_config.json").read_text())
    cfg=r04_config["m5b_generative_ngram_lm"][source_model]
    source_oof=pd.read_parquet(RUNS_R04/source_model/"oof.parquet").set_index("id")
    n=len(dev); outputs={exp:np.zeros((n,18)) for exp in EXPERIMENTS[source_model]}; logits={k:np.zeros((n,18)) for k in outputs}
    provenance={exp:{"model_name":exp,"protocol_sha256":protocol_hash,"source_model":source_model,"folds":{}} for exp in outputs}
    for fold in range(5):
        fold_started = time.perf_counter()
        train=dev[dev.dev_fold!=fold].reset_index(drop=True); val=dev[dev.dev_fold==fold].reset_index(drop=True)
        inner_scores=np.zeros((len(train),18)); outer_ids=set(val.id.astype(str)); inner_prov=[]
        for inner_fold in sorted(train.dev_fold.unique()):
            iv=train[train.dev_fold==inner_fold].reset_index(drop=True); it=train[train.dev_fold!=inner_fold].reset_index(drop=True)
            assert_nested_disjointness(train, val, it, iv)
            model=_new_model(cfg).fit(it.text.astype(str).tolist(),it.model.astype(str).tolist())
            inner_scores[train.dev_fold.to_numpy()==inner_fold]=model.raw_log_likelihoods(iv.text.astype(str).tolist())
            inner_prov.append({"fold":int(inner_fold),"train_ids_sha256":_digest_ids(it),"val_ids_sha256":_digest_ids(iv),
                "train_prompts_sha256":_digest_prompts(it),"val_prompts_sha256":_digest_prompts(iv),"outer_val_ids_disjoint":not bool(outer_ids.intersection(set(it.id.astype(str))|set(iv.id.astype(str))))})
        source_dir=RUNS_R04/source_model/f"fold_{fold}"
        source_manifest=verify_artifact_manifest(source_dir,source_model,"ngram_lm",required_files=("model_state.json.gz",))
        source=load_ngram_artifact(source_dir,source_model); raw=source["model"].raw_log_likelihoods(val.text.astype(str).tolist())
        expected=np.column_stack([source_oof.loc[val.id.astype(str),f"raw_ll_{label}"].to_numpy(float) for label in CANONICAL_LABELS])
        if not np.allclose(raw,expected,rtol=0,atol=1e-10): raise AssertionError("authenticated source scores differ from R04 OOF")
        for exp in outputs:
            fit_bias="_TB_" in exp
            t,b,fit=fit_temperature_and_bias(inner_scores,train.model.astype(str).tolist(),fit_bias=fit_bias,l2_reg=float(config["a1_m5b_calibration"]["bias_l2_reg"]))
            calibrated=raw/t+b; probs=softmax(calibrated,axis=1); loc=dev.index[dev.dev_fold==fold]
            outputs[exp][loc]=probs; logits[exp][loc]=calibrated
            digests = fold_id_digests(dev, fold)
            record={"fit_scope":"train_fold_only",**digests,"outer_train_ids_sha256":_digest_ids(train),"outer_val_ids_sha256":_digest_ids(val),
                "outer_train_prompts_sha256":_digest_prompts(train),"outer_val_prompts_sha256":_digest_prompts(val),"inner_folds":inner_prov,
                "temperature":t,"bias":dict(zip(CANONICAL_LABELS,map(float,b))),**fit,"wall_seconds":float(time.perf_counter()-fold_started)}
            provenance[exp]["folds"][str(fold)]=record
            print(f"{exp}: outer fold {fold} done in {record['wall_seconds']:.1f}s (T={t:.5g}, max|b|={float(np.max(np.abs(b))):.4f})", flush=True)
            if save:
                state={"kind":"a1_calibrator","experiment_id":exp,"protocol_sha256":protocol_hash,"source_model":source_model,
                    "source_fold_manifest_sha256":hashlib.sha256((source_dir/"artifact_manifest.json").read_bytes()).hexdigest(),
                    "train_ids_sha256":_digest_ids(train),"val_ids_sha256":_digest_ids(val),"temperature":t,
                    "bias":dict(zip(CANONICAL_LABELS,map(float,b))),"label_order":list(CANONICAL_LABELS),"fit_objective":fit["fit_objective"]}
                _save_calibrator(RUNS_R05A/exp/f"fold_{fold}",state)
    results={}
    for exp in outputs:
        _,results[exp]=build_and_save_r05a_oof(dev,outputs[exp],logits[exp],provenance[exp],exp_id=exp,save=save,
            extra_oof_columns={f"raw_ll_{label}":np.concatenate([[]]) for label in []})
    return results


def predict_a1_single_model(artifact_dir: str | Path, input_df: pd.DataFrame) -> pd.DataFrame:
    _validate_input(input_df)
    path=Path(artifact_dir).expanduser().resolve()
    try:
        path.relative_to(RUNS_R05A.resolve())
    except ValueError as exc:
        raise ValueError("A1 inference artifacts must be located under runs/NTL-R05A") from exc
    exp=path.parent.name
    state=_load_calibrator(path,exp); fold=int(path.name.split("_")[-1]); source=state["source_model"]
    source_dir=RUNS_R04/source/f"fold_{fold}"
    verify_artifact_manifest(source_dir,source,"ngram_lm",required_files=("model_state.json.gz",))
    if hashlib.sha256((source_dir/"artifact_manifest.json").read_bytes()).hexdigest()!=state["source_fold_manifest_sha256"]:
        raise ValueError("referenced R04 source fold manifest changed")
    artifact=load_ngram_artifact(source_dir,source); b=np.asarray([state["bias"][label] for label in CANONICAL_LABELS])
    rows=[softmax(artifact["model"].raw_log_likelihoods([text])[0]/float(state["temperature"])+b) for text in input_df.text.tolist()]
    matrix=np.asarray(rows,dtype=np.float64).reshape(len(input_df),18)
    ids=input_df.id.astype(str).tolist()
    validate_probability_matrix(matrix,ids,ids,CANONICAL_LABELS)
    result=pd.DataFrame(matrix,columns=[f"prob_{x}" for x in CANONICAL_LABELS])
    result.insert(0,"model",np.asarray(CANONICAL_LABELS,dtype=object)[matrix.argmax(axis=1)]); result.insert(0,"id",ids); return result


def evaluate_a1_and_blends() -> dict[str, Any]:
    from ...metrics import evaluate_predictions
    dev=load_authenticated_dev_with_folds(); dev_ids=dev["id"].astype(str).tolist()
    names={"B03":"B03_combined_sparse_xrtok_lr","M5":"M5b_byte_ngram5_interp","M3":"M3_modernbert_base"}
    frames={k:pd.read_parquet(RUNS_R04/v/"oof.parquet").assign(id=lambda d: d["id"].astype(str)).set_index("id").loc[dev_ids] for k,v in names.items()}
    a1={x:pd.read_parquet(RUNS_R05A/x/"oof.parquet").assign(id=lambda d: d["id"].astype(str)).set_index("id").loc[dev_ids] for x in ("A1_T_byte","A1_TB_byte","A1_T_char","A1_TB_char")}
    def probs(frame): return frame[[f"prob_{x}" for x in CANONICAL_LABELS]].to_numpy(float)
    combos={"F0_r04_ref":[frames["B03"],frames["M5"],frames["M3"]],"F1_a1_t":[frames["B03"],a1["A1_T_byte"],frames["M3"]],"F2_a1_tb":[frames["B03"],a1["A1_TB_byte"],frames["M3"]]}
    metrics={}; prob_by={}
    for k,v in combos.items():
        p=np.mean([probs(x) for x in v],axis=0); prob_by[k]=p
        pred=pd.DataFrame({"id":dev.id,"model":np.asarray(CANONICAL_LABELS)[p.argmax(axis=1)]})
        pdf=pd.DataFrame(p,columns=list(CANONICAL_LABELS));pdf.insert(0,"id",dev.id)
        metrics[k]={"tag":"EXPLORATORY_FIXED_EQUAL_WEIGHT_NOT_M6","weights":[1/3]*3,"metrics":evaluate_predictions(dev[["id","prompt_id","dev_fold","model"]],pred,pdf)}
    # Paired cluster bootstrap on the exact declared comparison set.
    comparisons=[("A1_TB_byte","A1_T_byte"),("F2_a1_tb","F0_r04_ref"),("A1_TB_byte","R04_M5b_byte"),("F1_a1_t","F0_r04_ref"),("A1_TB_char","A1_T_char")]
    boot={}
    truth=dev[["id","prompt_id","model"]]
    for aa,bb in comparisons:
        pa=prob_by.get(aa,probs(a1[aa]) if aa in a1 else probs(frames["M5"]))
        pb=prob_by.get(bb,probs(a1[bb]) if bb in a1 else probs(frames["M5"]))
        ad=pd.DataFrame({"id":dev.id,"model":np.asarray(CANONICAL_LABELS)[pa.argmax(axis=1)]}); bd=pd.DataFrame({"id":dev.id,"model":np.asarray(CANONICAL_LABELS)[pb.argmax(axis=1)]})
        boot[f"{aa}__vs__{bb}"]=paired_prompt_cluster_bootstrap(truth,ad,bd,n_resamples=2000,seed=20261207)
    result={"protocol_sha256":protocol_config()[1],"blends":metrics,"paired_prompt_cluster_bootstrap":boot}
    ARTIFACTS_R05A.mkdir(parents=True,exist_ok=True);(ARTIFACTS_R05A/"a1_summary.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser=argparse.ArgumentParser();parser.add_argument("--sources",nargs="+",choices=tuple(EXPERIMENTS),default=list(EXPERIMENTS));args=parser.parse_args(argv)
    for source in args.sources: run_a1_source(source)
    evaluate_a1_and_blends(); return 0

if __name__ == "__main__": raise SystemExit(main())
