"""Read-only unified metrics and paired prompt-cluster analysis for NTL-R05A."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...baselines.common import load_authenticated_dev_with_folds
from ...metrics import evaluate_predictions
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from .common import ARTIFACTS_R05A, RUNS_R05A, calibration_diagnostics, protocol_config

R04_RUNS=RUNS_R05A.parent/"NTL-R04"
R04_MODELS={"R04_B03":"B03_combined_sparse_xrtok_lr","R04_M5b_byte":"M5b_byte_ngram5_interp",
            "R04_M5b_char":"M5b_char_ngram4_add_alpha","R04_M3":"M3_modernbert_base"}
R05A_MODELS=("A1_T_byte","A1_TB_byte","A1_T_char","A1_TB_char","A2_CE_modernbert","A2_SC_modernbert","A3_hier_family_b03_lr")


def _aligned_oof(path:Path,dev_ids:list[str])->pd.DataFrame:
    frame=pd.read_parquet(path)
    if "id" not in frame or frame.id.astype(str).duplicated().any():raise ValueError(f"invalid OOF IDs in {path}")
    frame=frame.assign(id=frame.id.astype(str)).set_index("id").loc[dev_ids]
    if len(frame)!=len(dev_ids):raise ValueError(f"OOF row count mismatch in {path}")
    return frame


def _probabilities(frame:pd.DataFrame)->np.ndarray:
    cols=[f"prob_{label}" for label in CANONICAL_LABELS]
    matrix=frame[cols].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all() or np.any(matrix<0) or not np.allclose(matrix.sum(axis=1),1.0,atol=1e-5):
        raise ValueError("OOF probability matrix is invalid")
    return matrix


def _error_shares(truth:np.ndarray,pred:np.ndarray)->dict[str,Any]:
    wrong=pred!=truth;within=np.asarray([LABEL_TO_FAMILY[a]==LABEL_TO_FAMILY[b] for a,b in zip(truth,pred)])&wrong
    between=np.asarray([LABEL_TO_FAMILY[a]!=LABEL_TO_FAMILY[b] for a,b in zip(truth,pred)])&wrong
    count=int(wrong.sum())
    return {"n_errors":count,"within_family_errors":int(within.sum()),"between_family_errors":int(between.sum()),
            "within_family_error_share_of_errors":float(within.sum()/count) if count else 0.0,
            "between_family_error_share_of_errors":float(between.sum()/count) if count else 0.0,
            "within_family_error_rate":float(within.mean()),"between_family_error_rate":float(between.mean())}


def _score_model(dev:pd.DataFrame,probs:np.ndarray)->dict[str,Any]:
    ids=dev.id.astype(str).tolist();truth_labels=dev.model.astype(str).to_numpy()
    pred_labels=np.asarray(CANONICAL_LABELS,dtype=object)[probs.argmax(axis=1)]
    pred=pd.DataFrame({"id":ids,"model":pred_labels});pdf=pd.DataFrame(probs,columns=list(CANONICAL_LABELS));pdf.insert(0,"id",ids)
    truth=dev[["id","prompt_id","dev_fold","model"]].copy()
    pooled=evaluate_predictions(truth,pred,pdf)
    per_fold={}
    for fold in range(5):
        mask=dev.dev_fold.to_numpy()==fold
        metrics=evaluate_predictions(truth.loc[mask].reset_index(drop=True),pred.loc[mask].reset_index(drop=True),
            pdf.loc[mask].reset_index(drop=True),allow_incomplete_classes=True)
        per_fold[str(fold)]=metrics["balanced_accuracy_18"] if metrics["balanced_accuracy_18"] is not None else metrics["supported_class_mean_recall"]
    fold_values=np.asarray([x for x in per_fold.values() if x is not None],dtype=float)
    lengths=dev.text.map(lambda x:len(str(x).split())).to_numpy()
    buckets={}
    for name,mask in {"<=70":lengths<=70,"71-130":(lengths>70)&(lengths<=130),">130":lengths>130}.items():
        if not mask.any():buckets[name]=None
        else:
            result=evaluate_predictions(truth.loc[mask].reset_index(drop=True),pred.loc[mask].reset_index(drop=True),
                pdf.loc[mask].reset_index(drop=True),allow_incomplete_classes=True)
            buckets[name]=result["balanced_accuracy_18"] if result["balanced_accuracy_18"] is not None else result["supported_class_mean_recall"]
    out={"pooled_balanced_accuracy":pooled["balanced_accuracy_18"],"fold_balanced_accuracy":per_fold,
        "fold_balanced_accuracy_mean":float(fold_values.mean()) if len(fold_values) else None,
        "fold_balanced_accuracy_std":float(fold_values.std(ddof=1)) if len(fold_values)>1 else (0.0 if len(fold_values)==1 else None),
        "macro_f1":pooled["macro_f1"],"multi_class_log_loss":pooled["multi_class_log_loss"],
        **calibration_diagnostics(truth_labels,probs),"per_class_recall":pooled["per_class_recall"],
        "confusion_matrix_18":pooled["confusion_matrix_18"],"within_family_balanced_accuracy":pooled["within_family_balanced_accuracy"],
        "within_between_family_errors":_error_shares(truth_labels,pred_labels),"length_bucket_balanced_accuracy":buckets}
    return out


def _summary(values:list[float])->dict[str,float|None]:
    if not values:return {"mean":None,"ci95_low":None,"ci95_high":None}
    lo,hi=np.percentile(np.asarray(values),[2.5,97.5])
    return {"mean":float(np.mean(values)),"ci95_low":float(lo),"ci95_high":float(hi)}


def per_row_log_loss(truth_labels:Any,probabilities:Any)->np.ndarray:
    """Match sklearn.metrics.log_loss clipping exactly for float64 class probs.

    The R04 scorer's ``validate_probability_matrix`` checks row sums but does not
    renormalize. sklearn then clips to machine epsilon and sums one-hot xlogy
    losses; it does not normalize rows in the installed project version.
    """
    truth=np.asarray(truth_labels,dtype=object);probs=np.asarray(probabilities,dtype=np.float64)
    if probs.ndim!=2 or probs.shape!=(len(truth),len(CANONICAL_LABELS)) or not np.isfinite(probs).all():
        raise ValueError("probabilities must be a finite n x 18 matrix aligned with truth")
    if np.any(probs<0) or np.any(probs>1):raise ValueError("probability entries must be in [0, 1]")
    try:indices=np.asarray([CANONICAL_LABELS.index(str(x)) for x in truth],dtype=np.int64)
    except ValueError as exc:raise ValueError("unmapped truth label") from exc
    eps=np.finfo(probs.dtype).eps
    clipped=np.clip(probs,eps,1.0-eps)
    return -np.log(clipped[np.arange(len(indices)),indices])


def paired_prompt_bootstrap_delta(dev:pd.DataFrame,probs_a:np.ndarray,probs_b:np.ndarray,*,n_resamples:int=2000,seed:int=20261207)->dict[str,Any]:
    """Paired cluster bootstrap; positive deltas mean B exceeds A for BA and loss."""
    truth=np.asarray([CANONICAL_LABELS.index(str(x)) for x in dev.model],dtype=np.int64)
    prompts=dev.prompt_id.astype(str).to_numpy();unique=sorted(set(prompts.tolist()))
    rows={p:np.flatnonzero(prompts==p) for p in unique};rng=np.random.default_rng(seed);ba_delta=[];ll_delta=[];unscorable=0
    loga=per_row_log_loss(dev.model.astype(str).to_numpy(),probs_a);logb=per_row_log_loss(dev.model.astype(str).to_numpy(),probs_b)
    classes=np.arange(len(CANONICAL_LABELS))
    for _ in range(n_resamples):
        draw=rng.integers(0,len(unique),size=len(unique));idx=np.concatenate([rows[unique[int(i)]] for i in draw])
        yt=truth[idx];pa=probs_a[idx].argmax(axis=1);pb=probs_b[idx].argmax(axis=1)
        ll_delta.append(float(np.mean(logb[idx])-np.mean(loga[idx])))
        support=np.bincount(yt,minlength=len(CANONICAL_LABELS))
        if np.any(support==0):unscorable+=1;continue
        reca=np.bincount(yt[pa==yt],minlength=18)/support;recb=np.bincount(yt[pb==yt],minlength=18)/support
        ba_delta.append(float(np.mean(recb-reca)))
    return {"n_prompt_clusters":len(unique),"n_resamples":n_resamples,"n_scoreable_ba_draws":len(ba_delta),
        "n_unscoreable_ba_draws":unscorable,"seed":seed,"delta_balanced_accuracy_b_minus_a":_summary(ba_delta),
        "delta_multi_class_log_loss_b_minus_a":_summary(ll_delta)}


def _load_a2_representation_diagnostics()->dict[str,Any]:
    categories=("same_model_different_prompt","same_prompt_different_model","different_model_different_prompt","same_family_different_model")
    result={}
    for category in categories:
        result[category]={}
        fold_means={}
        for exp in ("A2_CE_modernbert","A2_SC_modernbert"):
            values=[]
            for fold in range(5):
                path=RUNS_R05A/exp/f"fold_{fold}"/"fold_report.json"
                if not path.is_file():continue
                report=json.loads(path.read_text(encoding="utf-8"));diag=report.get("representation_diagnostics",{}).get(category)
                if isinstance(diag,dict) and diag.get("mean_cosine_similarity") is not None:
                    values.append({"fold":fold,"mean":float(diag["mean_cosine_similarity"]),"n_pairs":int(diag.get("n_pairs",0))})
            fold_means[exp]=values
            all_n=sum(x["n_pairs"] for x in values)
            result[category][exp]={"completed_folds":len(values),"pair_weighted_mean_cosine":
                float(sum(x["mean"]*x["n_pairs"] for x in values)/all_n) if all_n else None,"folds":values}
        ce={x["fold"]:x["mean"] for x in fold_means["A2_CE_modernbert"]};sc={x["fold"]:x["mean"] for x in fold_means["A2_SC_modernbert"]}
        common=sorted(set(ce)&set(sc));result[category]["A2_SC_minus_A2_CE"]={"completed_paired_folds":len(common),
            "mean_fold_delta":float(np.mean([sc[f]-ce[f] for f in common])) if common else None,
            "fold_deltas":{str(f):float(sc[f]-ce[f]) for f in common}}
    return result


def analyze_r05a(*,n_resamples:int=2000,seed:int=20261207)->dict[str,Any]:
    """Read frozen OOFs and completed A1/A2/A3 outputs; writes unified reports."""
    dev=load_authenticated_dev_with_folds();dev=dev.assign(id=dev.id.astype(str));dev_ids=dev.id.tolist()
    probabilities:dict[str,np.ndarray]={};aligned_frames={}
    for key,exp in R04_MODELS.items():
        path=R04_RUNS/exp/"oof.parquet"
        if path.is_file():
            frame=_aligned_oof(path,dev_ids);aligned_frames[key]=frame;probabilities[key]=_probabilities(frame)
    for exp in R05A_MODELS:
        path=RUNS_R05A/exp/"oof.parquet"
        if path.is_file():
            frame=_aligned_oof(path,dev_ids);aligned_frames[exp]=frame;probabilities[exp]=_probabilities(frame)
    if not probabilities:raise FileNotFoundError("no frozen R04 or completed R05A OOF files found")
    blend_members={"F0_r04_ref":["R04_B03","R04_M5b_byte","R04_M3"],
        "F1_a1_t":["R04_B03","A1_T_byte","R04_M3"],"F2_a1_tb":["R04_B03","A1_TB_byte","R04_M3"],
        "F_CE_a2_ce":["R04_B03","R04_M5b_byte","A2_CE_modernbert"],
        "F3_a2_sc":["R04_B03","R04_M5b_byte","A2_SC_modernbert"],
        "F4_a1tb_a2sc":["R04_B03","A1_TB_byte","A2_SC_modernbert"]}
    for name,members in blend_members.items():
        if set(members).issubset(probabilities):
            p=np.mean([probabilities[x] for x in members],axis=0);p/=p.sum(axis=1,keepdims=True);probabilities[name]=p
    model_metrics={};recall_rows=[];comparison_rows=[]
    for name,p in probabilities.items():
        metrics=_score_model(dev,p);model_metrics[name]={"metrics":metrics,"kind":"blend" if name in blend_members else "model"}
        if name in blend_members:model_metrics[name]["tag"]="EXPLORATORY_FIXED_EQUAL_WEIGHT_NOT_M6";model_metrics[name]["members"]=blend_members[name];model_metrics[name]["weights"]=[1/3]*3
        comparison_rows.append({"model":name,"kind":model_metrics[name]["kind"],"tag":model_metrics[name].get("tag",""),
            **{k:metrics[k] for k in ("pooled_balanced_accuracy","fold_balanced_accuracy_mean","fold_balanced_accuracy_std","macro_f1","multi_class_log_loss","brier_score","ece_15_bins")}})
        for label,recall in metrics["per_class_recall"].items():recall_rows.append({"model":name,"label":label,"recall":recall})
    pairs=[("A1_TB_byte","A1_T_byte"),("F2_a1_tb","F0_r04_ref"),("A2_SC_modernbert","A2_CE_modernbert"),("F3_a2_sc","F_CE_a2_ce"),
        ("A1_TB_byte","R04_M5b_byte"),("A1_TB_char","A1_T_char"),("F1_a1_t","F0_r04_ref"),("A2_CE_modernbert","R04_M3"),
        ("F4_a1tb_a2sc","F0_r04_ref"),("A3_hier_family_b03_lr","R04_B03")]
    bootstrap={}
    for a,b in pairs:
        key=f"{a}__vs__{b}"
        if a not in probabilities or b not in probabilities:bootstrap[key]={"status":"SKIPPED_MISSING_MODEL"};continue
        bootstrap[key]=paired_prompt_bootstrap_delta(dev,probabilities[a],probabilities[b],n_resamples=n_resamples,seed=seed)
    def _complementarity(pa:np.ndarray,pb:np.ndarray)->dict[str,Any]:
        truth_idx=np.asarray([CANONICAL_LABELS.index(str(x)) for x in dev.model],dtype=np.int64)
        ya=pa.argmax(axis=1);yb=pb.argmax(axis=1);ca=ya==truth_idx;cb=yb==truth_idx;union=ca|cb
        rec={label:float(np.mean(union[truth_idx==i])) for i,label in enumerate(CANONICAL_LABELS)}
        return {"disagreement_rate":float(np.mean(ya!=yb)),"oracle_union_balanced_accuracy":float(np.mean(list(rec.values()))),
                "correct_a_only":int(np.sum(ca&~cb)),"correct_b_only":int(np.sum(cb&~ca)),
                "both_correct":int(np.sum(ca&cb)),"both_wrong":int(np.sum(~ca&~cb))}
    complementarity={}
    for a,b in [("A2_SC_modernbert","A2_CE_modernbert"),("A2_SC_modernbert","R04_B03"),("A1_TB_byte","R04_B03"),
                ("A1_TB_byte","A2_SC_modernbert"),("A3_hier_family_b03_lr","R04_B03")]:
        if a in probabilities and b in probabilities:
            complementarity[f"{a}__vs__{b}"]=_complementarity(probabilities[a],probabilities[b])
    summary={"protocol_sha256":protocol_config()[1],"n_dev_rows":len(dev),"n_dev_prompts":int(dev.prompt_id.nunique()),
        "models_and_blends":model_metrics,"complementarity":complementarity,"a2_representation_diagnostics":_load_a2_representation_diagnostics(),
        "blend_policy":"fixed equal-weight probability averages; EXPLORATORY_FIXED_EQUAL_WEIGHT_NOT_M6; no weight tuning"}
    ARTIFACTS_R05A.mkdir(parents=True,exist_ok=True)
    (ARTIFACTS_R05A/"r05a_summary.json").write_text(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (ARTIFACTS_R05A/"r05a_bootstrap_pairs.json").write_text(json.dumps(bootstrap,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(ARTIFACTS_R05A/"r05a_model_comparison.csv",index=False)
    pd.DataFrame(recall_rows).to_csv(ARTIFACTS_R05A/"r05a_per_class_recall.csv",index=False)
    return summary


def main()->int:
    result=analyze_r05a();print(json.dumps({"models":len(result["models_and_blends"]),"summary":"research/NTL-R05A/artifacts/r05a_summary.json"},sort_keys=True));return 0


if __name__=="__main__":raise SystemExit(main())
