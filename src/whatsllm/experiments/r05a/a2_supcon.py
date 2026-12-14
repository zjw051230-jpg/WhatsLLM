"""Prompt-aware CE and supervised-contrastive ModernBERT experiments (R05A A2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax

from ...baselines.common import fold_id_digests, load_authenticated_dev_with_folds
from ...baselines.infer import _validate_input
from ...baselines.m3_encoder import BASE_DIR, set_deterministic_seed, verify_base_model_manifest
from ...metrics import evaluate_predictions, validate_probability_matrix
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ...split import PROJECT_ROOT
from .common import ARTIFACTS_R05A, RUNS_R05A, build_and_save_r05a_oof, protocol_config

RUN_ROOT = PROJECT_ROOT / "runs/NTL-R05A"
EXPERIMENTS = ("A2_CE_modernbert", "A2_SC_modernbert")


def _class_indices(values: Sequence[str]) -> np.ndarray:
    try:
        return np.asarray([CANONICAL_LABELS.index(str(x)) for x in values], dtype=np.int64)
    except ValueError as exc:
        raise ValueError("unmapped class label") from exc


class PromptAwareBatchSampler:
    """Deterministic prompt/class-aware sampler for arbitrary incomplete tables."""

    def __init__(self, df: pd.DataFrame, *, prompts_per_batch: int = 4,
                 classes_per_batch: int = 4, batches_per_epoch: int = 108,
                 seed: int = 20261207, epoch: int = 0):
        required = {"prompt_id", "model"}
        if not required.issubset(df.columns):
            raise ValueError(f"sampler frame missing columns: {sorted(required-set(df.columns))}")
        if prompts_per_batch < 1 or classes_per_batch < 2 or batches_per_epoch < 1:
            raise ValueError("batch sampler sizes must be positive (at least two classes)")
        if df.empty or df[["prompt_id", "model"]].isna().any().any():
            raise ValueError("sampler requires non-empty non-null prompt/class rows")
        self.df = df.reset_index(drop=True)
        self.ppb, self.cpb, self.n_batches = int(prompts_per_batch), int(classes_per_batch), int(batches_per_epoch)
        self.seed, self.epoch = int(seed), int(epoch)
        self.batches, self.stats = self._build()

    def _build(self) -> tuple[list[list[int]], dict[str, Any]]:
        frame = self.df
        prompts = sorted(frame.prompt_id.astype(str).unique())
        classes = sorted(frame.model.astype(str).unique())
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        cells: dict[tuple[str, str], list[int]] = {}
        for i, row in frame.iterrows(): cells.setdefault((str(row.prompt_id), str(row.model)), []).append(int(i))
        class_prompt_counts = {c: sum((p, c) in cells for p in prompts) for c in classes}
        prompt_visits, class_visits, row_visits = Counter(), Counter(), Counter()
        batches: list[list[int]] = []
        for _ in range(self.n_batches):
            selected_classes: list[str] = []
            for _slot in range(min(self.cpb,len(classes))):
                c=min((x for x in classes if x not in selected_classes),key=lambda x:(class_visits[x],float(rng.random())))
                selected_classes.append(c);class_visits[c]+=1
            selected_prompts: list[str] = []
            chosen_rows: list[int] = []
            # Select globally under-covered classes first, then prompts with the most
            # available selected classes. Missing prompt/class cells are simply skipped.
            while len(selected_prompts) < min(self.ppb,len(prompts)):
                candidate_prompts = [p for p in prompts if p not in selected_prompts]
                def prompt_score(p: str) -> tuple[float, float, float, float]:
                    available = sum((p, cc) in cells for cc in selected_classes)
                    unvisited = sum(
                        1 for cc in selected_classes
                        if (p, cc) in cells and any(row_visits[idx] == 0 for idx in cells[(p, cc)])
                    )
                    cross = sum(class_prompt_counts[cc] - int((p, cc) in cells) for cc in selected_classes)
                    return (float(available), float(unvisited), float(cross), -float(prompt_visits[p]) + float(rng.random())*1e-6)
                p = max(candidate_prompts, key=prompt_score)
                selected_prompts.append(p); prompt_visits[p] += 1
                for cc in selected_classes:
                    key=(p,cc)
                    if key in cells:
                        choices=cells[key]
                        row=min(choices,key=lambda idx:(row_visits[idx],float(rng.random())))
                        if row not in chosen_rows: chosen_rows.append(row); row_visits[row]+=1
            # If only one class materialized, add rows from another class where possible.
            if len(chosen_rows) == 0:
                p=selected_prompts[0]
                available=[c for c in classes if (p,c) in cells]
                for c in available[:self.cpb]:
                    idx=cells[(p,c)][0]; chosen_rows.append(idx); row_visits[idx]+=1
            batches.append(chosen_rows)
        batch_sizes=np.asarray([len(x) for x in batches],dtype=float)
        valid_anchors=0; anchor_count=0; cross_pos=[]; same_prompt_neg=[]; same_family_neg=[]; zero_batches=0
        for batch in batches:
            if not batch: zero_batches+=1; continue
            labels=frame.iloc[batch].model.astype(str).tolist(); pids=frame.iloc[batch].prompt_id.astype(str).tolist()
            fam=[LABEL_TO_FAMILY.get(x,"unknown") for x in labels]
            for i in range(len(batch)):
                pos=sum(labels[i]==labels[j] and pids[i]!=pids[j] for j in range(len(batch)) if j!=i)
                spn=sum(labels[i]!=labels[j] and pids[i]==pids[j] for j in range(len(batch)) if j!=i)
                sfn=sum(labels[i]!=labels[j] and fam[i]==fam[j] for j in range(len(batch)) if j!=i)
                cross_neg=sum(labels[i]!=labels[j] and pids[i]!=pids[j] for j in range(len(batch)) if j!=i)
                valid_anchors += int(pos>0 and spn>0 and cross_neg>0); anchor_count+=1; cross_pos.append(pos);same_prompt_neg.append(spn);same_family_neg.append(sfn)
        total=sum(map(len,batches)); unique=len(row_visits)
        stats={"n_batches":len(batches),"total_samples_drawn":int(total),"unique_rows_visited":int(unique),
            "unique_row_coverage_rate":float(unique/len(frame)),"mean_row_repeats":float(total/max(unique,1)),
            "mean_microbatch_size":float(batch_sizes.mean()) if len(batch_sizes) else 0.0,
            "actual_contrastive_batch_size":int(max((len(x) for x in batches),default=0)),
            "valid_anchor_rate":float(valid_anchors/max(anchor_count,1)),
            "mean_cross_prompt_positives_per_anchor":float(np.mean(cross_pos)) if cross_pos else 0.0,
            "mean_same_prompt_negatives_per_anchor":float(np.mean(same_prompt_neg)) if same_prompt_neg else 0.0,
            "mean_same_family_negatives_per_anchor":float(np.mean(same_family_neg)) if same_family_neg else 0.0,
            "zero_valid_anchor_batches":int(sum(not any(
                any(frame.iloc[i].model==frame.iloc[j].model and frame.iloc[i].prompt_id!=frame.iloc[j].prompt_id for j in b if j!=i)
                and any(frame.iloc[i].model!=frame.iloc[j].model and frame.iloc[i].prompt_id==frame.iloc[j].prompt_id for j in b if j!=i)
                and any(frame.iloc[i].model!=frame.iloc[j].model and frame.iloc[i].prompt_id!=frame.iloc[j].prompt_id for j in b if j!=i)
                for i in b) for b in batches))}
        return batches,stats

    def __iter__(self): return iter([list(batch) for batch in self.batches])
    def __len__(self): return len(self.batches)


def build_prompt_aware_epoch_batches(df: pd.DataFrame, *, prompts_per_batch: int = 4,
                                    classes_per_batch: int = 4, batches_per_epoch: int = 108,
                                    seed: int = 20261207, epoch: int = 0) -> tuple[list[list[int]], dict[str, Any]]:
    sampler=PromptAwareBatchSampler(df,prompts_per_batch=prompts_per_batch,classes_per_batch=classes_per_batch,
                                    batches_per_epoch=batches_per_epoch,seed=seed,epoch=epoch)
    return sampler.batches,sampler.stats


def prompt_disentangled_supcon_loss(embeddings: torch.Tensor, labels: Any, prompt_ids: Any,
                                    *, temperature: float = 0.10) -> tuple[torch.Tensor, dict[str, Any]]:
    if embeddings.ndim!=2 or embeddings.shape[0]<1: raise ValueError("embeddings must be a non-empty B x D tensor")
    if not np.isfinite(float(temperature)) or temperature<=0: raise ValueError("temperature must be finite and positive")
    device=embeddings.device; z=F.normalize(embeddings,dim=-1,eps=1e-8)
    def categorical_tensor(values: Any) -> torch.Tensor:
        if isinstance(values,torch.Tensor):return values.to(device=device).reshape(-1)
        array=np.asarray(values)
        if array.dtype.kind in "biuf":return torch.as_tensor(array,device=device).reshape(-1)
        sequence=[str(value) for value in array.reshape(-1).tolist()]
        mapping={value:index for index,value in enumerate(dict.fromkeys(sequence))}
        return torch.tensor([mapping[value] for value in sequence],device=device,dtype=torch.long)
    y=categorical_tensor(labels);p=categorical_tensor(prompt_ids)
    b=len(z)
    if len(y)!=b or len(p)!=b: raise ValueError("embeddings, labels, and prompt_ids lengths differ")
    self_mask=torch.eye(b,dtype=torch.bool,device=device)
    same_label=y[:,None].eq(y[None,:]); same_prompt=p[:,None].eq(p[None,:])
    pos_mask=same_label & (~same_prompt) & (~self_mask)
    undefined_mask=same_label & same_prompt & (~self_mask)
    denom_mask=(~self_mask) & (~undefined_mask)
    sims=(z @ z.T)/float(temperature)
    valid=denom_mask.any(dim=1); row_max=sims.masked_fill(~denom_mask,-torch.inf).amax(dim=1)
    row_max=torch.where(valid,row_max,torch.zeros_like(row_max))
    shifted=sims-row_max[:,None]
    safe_shifted=shifted.masked_fill(~denom_mask,0.0)
    exp_sims=torch.exp(safe_shifted)*denom_mask.to(sims.dtype)
    log_denom=torch.log(exp_sims.sum(dim=1).clamp_min(torch.finfo(exp_sims.dtype).tiny))+row_max
    log_prob=sims-log_denom[:,None]
    n_pos=pos_mask.sum(dim=1); anchors=n_pos>0
    per_anchor=-(log_prob.masked_fill(~pos_mask,0.0).sum(dim=1)/n_pos.clamp_min(1))
    loss=per_anchor[anchors].mean() if bool(anchors.any()) else z.sum()*0.0
    stats={"valid_anchor_count":int(anchors.sum().detach().cpu()),"anchor_count":b,
           "valid_anchor_rate":float(anchors.float().mean().detach().cpu()),
           "positive_pairs":int(pos_mask.sum().detach().cpu()),"undefined_pairs_masked":int(undefined_mask.sum().detach().cpu()),
           "denominator_pairs":int(denom_mask.sum().detach().cpu()),"zero_positive_batch":not bool(anchors.any())}
    return loss,stats


class ProjectionHead(nn.Module):
    def __init__(self, hidden_size: int, hidden_dim: int=256, output_dim: int=128):
        super().__init__();self.layers=nn.Sequential(nn.Linear(hidden_size,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,output_dim))
    def forward(self,x): return self.layers(x)


def _load_pretrained_classifier():
    from transformers import AutoModelForSequenceClassification
    verify_base_model_manifest()
    return AutoModelForSequenceClassification.from_pretrained(str(BASE_DIR),num_labels=18,local_files_only=True,ignore_mismatched_sizes=True)


def initialize_a2_model(seed: int, experiment_id: str, device: torch.device | str="cpu", *,
                        base_model_factory=None) -> tuple[nn.Module, ProjectionHead | None]:
    """Initialize identical base/head weights before optional SupCon projection."""
    if experiment_id not in EXPERIMENTS: raise ValueError(f"unknown A2 experiment: {experiment_id}")
    verify_base_model_manifest()
    set_deterministic_seed(int(seed))
    model=(base_model_factory or _load_pretrained_classifier)()
    model.to(device=device,dtype=torch.float32)
    projection=None
    if experiment_id=="A2_SC_modernbert":
        hidden=int(model.config.hidden_size);cfg,_=protocol_config()
        a2=cfg["a2_m4_supcon"]
        projection=ProjectionHead(hidden,int(a2["proj_hidden_dim"]),int(a2["proj_output_dim"])).to(device=device,dtype=torch.float32)
    return model,projection


def _representation_and_logits(model: nn.Module, batch: dict[str,torch.Tensor]) -> tuple[torch.Tensor,torch.Tensor]:
    out=model.model(input_ids=batch["input_ids"],attention_mask=batch.get("attention_mask"),output_hidden_states=False,return_dict=True)
    hidden=out.last_hidden_state
    pooling=getattr(model.config,"classifier_pooling","cls")
    if pooling=="cls": pooled=hidden[:,0]
    elif pooling=="mean":
        mask=batch.get("attention_mask",torch.ones(hidden.shape[:2],device=hidden.device,dtype=torch.bool)).to(hidden.dtype)
        pooled=(hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
    else: raise ValueError(f"unsupported ModernBERT classifier_pooling: {pooling}")
    headed=model.head(pooled); dropped=model.drop(headed); logits=model.classifier(dropped)
    return headed,logits


def _class_weights(labels: Sequence[str],device:torch.device)->torch.Tensor:
    y=_class_indices(labels);counts=np.bincount(y,minlength=18).astype(np.float64);w=np.zeros(18,dtype=np.float32)
    present=counts>0;w[present]=len(y)/(18*counts[present])
    return torch.tensor(w,dtype=torch.float32,device=device)


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def _write_a2_manifest(fold_dir:Path,experiment_id:str,*,protocol_sha256:str,base_model_revision:str,
                       base_model_safetensors_sha256:str,train_ids_sha256:str,val_ids_sha256:str,
                       required_files:tuple[str,...],device:str,device_name:str,
                       checkpoint_dtype:str="float32")->dict[str,Any]:
    files={name:{"sha256":_sha256(fold_dir/name),"size_bytes":int((fold_dir/name).stat().st_size)} for name in required_files}
    manifest={"format_version":"r05a_a2_safe_artifact_v1","kind":"a2_modernbert","experiment_id":experiment_id,
        "label_order":list(CANONICAL_LABELS),"protocol_sha256":protocol_sha256,"base_model_revision":base_model_revision,
        "base_model_safetensors_sha256":base_model_safetensors_sha256,"train_ids_sha256":train_ids_sha256,
        "val_ids_sha256":val_ids_sha256,"required_files":list(required_files),"files":files,
        "device":str(device),"device_name":str(device_name),"checkpoint_dtype":str(checkpoint_dtype)}
    (fold_dir/"artifact_manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return manifest


def verify_a2_manifest(fold_dir:str|Path,experiment_id:str,*,required_files:tuple[str,...]=( "checkpoint.pt",))->dict[str,Any]:
    path=Path(fold_dir);mp=path/"artifact_manifest.json"
    if not mp.is_file():raise FileNotFoundError(f"missing A2 artifact manifest: {mp}")
    manifest=json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("format_version")!="r05a_a2_safe_artifact_v1" or manifest.get("kind")!="a2_modernbert" or manifest.get("experiment_id")!=experiment_id:
        raise ValueError("A2 artifact manifest identity mismatch")
    if manifest.get("label_order")!=list(CANONICAL_LABELS):raise ValueError("A2 label order mismatch")
    files=manifest.get("files")
    required=set(required_files)
    declared=manifest.get("required_files")
    if not isinstance(files,dict) or not required.issubset(files) or not isinstance(declared,list) or not required.issubset(declared):
        raise ValueError("A2 manifest missing required file entries")
    for name in required_files:
        if "/" in name or "\\" in name:raise ValueError("invalid A2 artifact filename")
        target=path/name;meta=files[name]
        if not target.is_file() or target.stat().st_size!=int(meta["size_bytes"]) or _sha256(target)!=meta["sha256"]:
            raise ValueError(f"A2 artifact SHA-256 verification failed: {name}")
    for key in ("protocol_sha256","base_model_revision","base_model_safetensors_sha256","train_ids_sha256","val_ids_sha256"):
        if not isinstance(manifest.get(key),str) or not manifest[key]:raise ValueError(f"A2 artifact missing binding: {key}")
    for key in ("device","device_name","checkpoint_dtype"):
        if not isinstance(manifest.get(key),str) or not manifest[key]:raise ValueError(f"A2 artifact missing hardware/dtype binding: {key}")
    if manifest["device"] not in {"cpu","mps","cuda"} or manifest["checkpoint_dtype"]!="float32":
        raise ValueError("A2 artifact device or checkpoint dtype is unsupported")
    return manifest


def _validate_a2_resume_provenance(manifest:dict[str,Any],fold_report:dict[str,Any],checkpoint:dict[str,Any],*,
                                   device:str,device_name:str,checkpoint_dtype:str="float32")->None:
    expected={"device":str(device),"device_name":str(device_name),"checkpoint_dtype":str(checkpoint_dtype)}
    for key,value in expected.items():
        if manifest.get(key)!=value:
            raise ValueError(f"A2 resume manifest {key} mismatch: expected {value!r}, got {manifest.get(key)!r}")
    # Reports bind runtime hardware and the checkpoint's declared storage dtype.
    for key in ("device","device_name","checkpoint_dtype"):
        if fold_report.get(key)!=expected[key]:
            raise ValueError(f"A2 resume fold_report {key} mismatch: expected {expected[key]!r}, got {fold_report.get(key)!r}")
    observed=[]
    def visit(value:Any,path:str)->None:
        if isinstance(value,torch.Tensor) and value.is_floating_point():
            observed.append((path,str(value.dtype).removeprefix("torch.")))
        elif isinstance(value,dict):
            for key,nested in value.items():visit(nested,f"{path}.{key}")
        elif isinstance(value,(list,tuple)):
            for index,nested in enumerate(value):visit(nested,f"{path}[{index}]")
    visit(checkpoint,"checkpoint")
    if not observed:raise ValueError("A2 resume checkpoint has no floating tensors")
    mismatches=[(path,dtype) for path,dtype in observed if dtype!=checkpoint_dtype]
    if mismatches:raise ValueError(f"A2 resume checkpoint tensor dtype mismatch: {mismatches[:3]}")


def _device_name(device:torch.device)->str:
    if device.type=="cuda":return str(torch.cuda.get_device_name(device))
    if device.type=="mps":return "Apple_MPS"
    return "CPU"


def _predict_logits(model,tokenizer,texts:Sequence[str],*,device:torch.device,max_length:int,batch_size:int=16)->np.ndarray:
    output=[];model.eval()
    with torch.inference_mode():
        for start in range(0,len(texts),batch_size):
            encoded=tokenizer(list(texts[start:start+batch_size]),truncation=True,padding=True,max_length=max_length,return_tensors="pt")
            batch={k:v.to(device) for k,v in encoded.items()};_,logits=_representation_and_logits(model,batch);output.append(logits.float().cpu().numpy())
    return np.concatenate(output) if output else np.empty((0,18),dtype=np.float32)


def _train_fold(model,projection,tokenizer,train_df:pd.DataFrame,*,device:torch.device,cfg:dict[str,Any],
                experiment_id:str,seed:int,epochs:int|None=None,max_batches_per_epoch:int|None=None)->list[dict[str,Any]]:
    epochs=int(epochs or cfg["epochs"]);labels=train_df.model.astype(str).tolist();y=_class_indices(labels)
    weights=_class_weights(labels,device);ce_fn=nn.CrossEntropyLoss(weight=weights)
    params=list(model.parameters())+(list(projection.parameters()) if projection is not None else [])
    optimizer=torch.optim.AdamW(params,lr=float(cfg["learning_rate"]),weight_decay=float(cfg["weight_decay"]))
    # Fixed paired step schedule. Both experiment arms consume the same batches and optimizer steps.
    batch_count=min(int(cfg["batches_per_epoch"]),max_batches_per_epoch or int(cfg["batches_per_epoch"]))
    optimizer_steps=math.ceil(batch_count/int(cfg["grad_accum_steps"]));total_steps=epochs*optimizer_steps
    warmup=math.ceil(total_steps*float(cfg["warmup_ratio"]))
    def lr_scale(step):
        if warmup and step<warmup:return (step+1)/warmup
        progress=min(1.0,max(0.0,(step-warmup)/max(1,total_steps-warmup)))
        return 0.5*(1+math.cos(math.pi*progress))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    history=[]
    for epoch in range(epochs):
        batches,stats=build_prompt_aware_epoch_batches(train_df,prompts_per_batch=int(cfg["prompts_per_batch"]),
            classes_per_batch=int(cfg["classes_per_batch"]),batches_per_epoch=int(cfg["batches_per_epoch"]),seed=seed,epoch=epoch)
        if max_batches_per_epoch is not None:batches=batches[:max_batches_per_epoch]
        if len(batches)!=batch_count:batch_count=len(batches)
        model.train();projection.train() if projection is not None else None;optimizer.zero_grad(set_to_none=True)
        ce_values=[];sc_values=[];total_values=[];step_count=0
        for bi,rows in enumerate(batches):
            sub=train_df.iloc[rows];texts=sub.text.astype(str).tolist()
            encoded=tokenizer(texts,truncation=True,padding=True,max_length=int(cfg["max_length"]),return_tensors="pt")
            batch={k:v.to(device) for k,v in encoded.items()};yb=torch.as_tensor(y[rows],device=device,dtype=torch.long)
            representation,logits=_representation_and_logits(model,batch)
            ce=ce_fn(logits.float(),yb)
            if projection is not None:
                projected=projection(representation)
                sc,scstats=prompt_disentangled_supcon_loss(projected,yb,sub.prompt_id.astype(str).tolist(),temperature=float(cfg["supcon_temperature"]))
                total=ce+float(cfg["supcon_lambda"])*sc
            else:
                sc=torch.zeros((),device=device);total=ce
            if not torch.isfinite(total):raise FloatingPointError("A2 training produced non-finite loss")
            (total/int(cfg["grad_accum_steps"])).backward()
            ce_values.append(float(ce.detach().cpu()));sc_values.append(float(sc.detach().cpu()));total_values.append(float(total.detach().cpu()))
            if (bi+1)%int(cfg["grad_accum_steps"])==0 or bi+1==len(batches):
                torch.nn.utils.clip_grad_norm_(params,float(cfg["max_grad_norm"]));optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);step_count+=1
        record={"epoch":epoch+1,"mean_ce_loss":float(np.mean(ce_values)),"mean_supcon_loss":float(np.mean(sc_values)),
            "mean_total_loss":float(np.mean(total_values)),"lr":float(optimizer.param_groups[0]["lr"]),"optimizer_steps":step_count,
            "sampler_stats":stats}
        history.append(record);print(f"{experiment_id}: epoch {epoch+1}/{epochs} CE={record['mean_ce_loss']:.5f} SC={record['mean_supcon_loss']:.5f} lr={record['lr']:.2e}",flush=True)
    return history


def _representation_diagnostics(model,tokenizer,val_df:pd.DataFrame,*,device:torch.device,cfg:dict[str,Any])->dict[str,float|int|None]:
    vectors=[];model.eval()
    with torch.inference_mode():
        for start in range(0,len(val_df),16):
            texts=val_df.iloc[start:start+16].text.astype(str).tolist()
            enc=tokenizer(texts,truncation=True,padding=True,max_length=int(cfg["max_length"]),return_tensors="pt")
            rep,_=_representation_and_logits(model,{k:v.to(device) for k,v in enc.items()});vectors.append(F.normalize(rep.float(),dim=-1).cpu().numpy())
    z=np.concatenate(vectors);sim=z@z.T;labels=val_df.model.astype(str).to_numpy();prompts=val_df.prompt_id.astype(str).to_numpy()
    fam=np.asarray([LABEL_TO_FAMILY.get(x,"unknown") for x in labels]);eye=np.eye(len(labels),dtype=bool)
    masks={"same_model_different_prompt":(labels[:,None]==labels[None,:])&(prompts[:,None]!=prompts[None,:]),
       "same_prompt_different_model":(prompts[:,None]==prompts[None,:])&(labels[:,None]!=labels[None,:]),
       "different_model_different_prompt":(labels[:,None]!=labels[None,:])&(prompts[:,None]!=prompts[None,:]),
       "same_family_different_model":(fam[:,None]==fam[None,:])&(labels[:,None]!=labels[None,:])}
    result={}
    for key,mask in masks.items():
        mask &= ~eye;result[key]={"mean_cosine_similarity":float(sim[mask].mean()) if mask.any() else None,"n_pairs":int(mask.sum())}
    return result


def _select_device(prefer_accel: bool = True) -> torch.device:
    if prefer_accel and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_accel and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_full(experiment_id:str,*,folds:Sequence[int]=(0,1,2,3,4),resume:bool=False,prefer_mps:bool=True)->dict[str,Any]:
    if experiment_id not in EXPERIMENTS:raise ValueError(f"unknown A2 experiment: {experiment_id}")
    from ...baselines.common import authenticate_dev_frame
    config,protocol_hash=protocol_config();cfg=config["a2_m4_supcon"];exp_cfg=cfg["experiments"][experiment_id]
    base_manifest=verify_base_model_manifest();base_revision=str(base_manifest["revision"]);base_sha=str(base_manifest["files"]["model.safetensors"]["sha256"])
    dev=load_authenticated_dev_with_folds();device=_select_device(prefer_mps);active_device_name=_device_name(device)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(BASE_DIR),local_files_only=True)
    all_probs=np.zeros((len(dev),18));all_logits=np.zeros_like(all_probs);folds_meta={};run_dir=RUN_ROOT/experiment_id;run_dir.mkdir(parents=True,exist_ok=True)
    if resume:
        for prev_fold in range(5):
            fd=run_dir/f"fold_{prev_fold}"
            if not (fd/"checkpoint.pt").is_file() or not (fd/"predictions.npz").is_file():
                continue
            val=dev[dev.dev_fold==prev_fold].reset_index(drop=True)
            digests=fold_id_digests(dev,prev_fold)
            manifest=verify_a2_manifest(fd,experiment_id,required_files=("checkpoint.pt","predictions.npz"))
            if any(manifest.get(k)!=v for k,v in {"protocol_sha256":protocol_hash,"base_model_revision":base_revision,"base_model_safetensors_sha256":base_sha,**digests}.items()):
                raise ValueError(f"A2 resume provenance mismatch for fold {prev_fold}")
            report=json.loads((fd/"fold_report.json").read_text(encoding="utf-8"))
            checkpoint=torch.load(fd/"checkpoint.pt",map_location="cpu",weights_only=True)
            _validate_a2_resume_provenance(manifest,report,checkpoint,device=device.type,device_name=active_device_name,checkpoint_dtype="float32")
            with np.load(fd/"predictions.npz",allow_pickle=False) as stored:
                if stored["ids"].astype(str).tolist()!=val.id.astype(str).tolist():
                    raise ValueError(f"A2 resume IDs mismatch for fold {prev_fold}")
                ix=dev.index[dev.dev_fold==prev_fold];all_logits[ix]=stored["logits"];all_probs[ix]=stored["probabilities"]
            folds_meta[str(prev_fold)]=report
    for fold in sorted(set(map(int,folds))):
        if fold not in range(5):raise ValueError("folds must be 0..4")
        if resume and str(fold) in folds_meta:
            continue
        verify_base_model_manifest();train=dev[dev.dev_fold!=fold].reset_index(drop=True);val=dev[dev.dev_fold==fold].reset_index(drop=True)
        digests=fold_id_digests(dev,fold);fd=run_dir/f"fold_{fold}";fd.mkdir(parents=True,exist_ok=True)
        seed=int(cfg["seed_base"])+fold;model,projection=initialize_a2_model(seed,experiment_id,device)
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter();history=_train_fold(model,projection,tokenizer,train,device=device,cfg=cfg,experiment_id=experiment_id,seed=seed)
        elapsed=time.perf_counter()-started;logits=_predict_logits(model,tokenizer,val.text.astype(str).tolist(),device=device,max_length=int(cfg["max_length"]));probs=softmax(logits,axis=1)
        ix=dev.index[dev.dev_fold==fold];all_logits[ix]=logits;all_probs[ix]=probs
        torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"label_order":list(CANONICAL_LABELS),
            "max_length":int(cfg["max_length"]),"seed":seed,"fold":fold,"experiment_id":experiment_id,
            "protocol_sha256":protocol_hash,"base_model_revision":base_revision,
            "base_model_safetensors_sha256":base_sha,**digests},fd/"checkpoint.pt")
        np.savez_compressed(fd/"predictions.npz",ids=np.asarray(val.id.astype(str).tolist(),dtype=str),logits=logits,probabilities=probs,
            train_ids_sha256=digests["train_ids_sha256"],val_ids_sha256=digests["val_ids_sha256"])
        manifest=_write_a2_manifest(fd,experiment_id,protocol_sha256=protocol_hash,base_model_revision=base_revision,
            base_model_safetensors_sha256=base_sha,train_ids_sha256=digests["train_ids_sha256"],val_ids_sha256=digests["val_ids_sha256"],
            required_files=("checkpoint.pt","predictions.npz"),device=device.type,device_name=active_device_name,checkpoint_dtype="float32")
        peak_mps = int(torch.mps.driver_allocated_memory()) if device.type=="mps" and hasattr(torch,"mps") else None
        peak_cuda = int(torch.cuda.max_memory_allocated(device)) if device.type=="cuda" else None
        gpu_name = active_device_name
        report={"fit_scope":"train_fold_only","fold":fold,"experiment_id":experiment_id,"protocol_sha256":protocol_hash,
            "base_model_revision":base_revision,"base_model_safetensors_sha256":base_sha,**digests,"wall_seconds":elapsed,
            "device":device.type,"device_name":gpu_name,"checkpoint_dtype":"float32","peak_mps_allocated_bytes":peak_mps,"peak_cuda_allocated_bytes":peak_cuda,
            "learning_curve":history,"representation_diagnostics":_representation_diagnostics(model,tokenizer,val,device=device,cfg=cfg),
            "checkpoint_sha256":manifest["files"]["checkpoint.pt"]["sha256"],"checkpoint_selection":cfg["checkpoint_selection"],
            "contrastive_batch_size":int(cfg["contrastive_batch_size"]),"effective_ce_batch_size":int(cfg["effective_ce_batch_size"]),
            "grad_accum_steps":int(cfg["grad_accum_steps"]),"peak_rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=="darwin" else 1024)}
        (fd/"fold_report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n");folds_meta[str(fold)]=report
        peak_gb = ((peak_cuda or peak_mps or 0)/1024**3)
        print(f"{experiment_id}: completed outer fold {fold} on {gpu_name} in {elapsed:.1f}s (vram_peak={peak_gb:.2f}GiB)", flush=True)
        del model,projection
        if device.type=="mps" and hasattr(torch.mps,"empty_cache"):torch.mps.empty_cache()
        if device.type=="cuda":torch.cuda.empty_cache()
    if set(folds_meta)!={str(i) for i in range(5)}:return {"completed_folds":sorted(map(int,folds_meta)),"assembled_oof":False}
    provenance={"model_name":experiment_id,"protocol_sha256":protocol_hash,"folds":folds_meta}
    _,metrics=build_and_save_r05a_oof(dev,all_probs,all_logits,provenance,exp_id=experiment_id,save=True)
    return {"completed_folds":[0,1,2,3,4],"assembled_oof":True,"metrics":metrics}


def run_smoke(*,prefer_mps:bool=True)->dict[str,Any]:
    config,protocol_hash=protocol_config();cfg=config["a2_m4_supcon"];dev=load_authenticated_dev_with_folds()
    train=dev[(dev.dev_fold!=0)].sort_values("id",kind="mergesort").head(128).reset_index(drop=True)
    if len(train)!=128:raise AssertionError("A2 smoke requires 128 fold-0-training rows")
    from transformers import AutoTokenizer
    verify_base_model_manifest();tokenizer=AutoTokenizer.from_pretrained(str(BASE_DIR),local_files_only=True)
    device=_select_device(prefer_mps);reports={}
    for exp in EXPERIMENTS:
        seed=int(cfg["seed_base"]);model,proj=initialize_a2_model(seed,exp,device)
        before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};start=time.perf_counter()
        hist=_train_fold(model,proj,tokenizer,train,device=device,cfg=cfg,experiment_id=exp,seed=seed,epochs=2,max_batches_per_epoch=2)
        delta=math.sqrt(sum(float(((model.state_dict()[k].detach().cpu()-v)**2).sum()) for k,v in before.items()))
        if delta<=0 or not all(np.isfinite(h["mean_total_loss"]) and np.isfinite(h["mean_supcon_loss"]) for h in hist):raise AssertionError("A2 smoke failed loss/update checks")
        sample=train.text.astype(str).head(2).tolist();logits_before=_predict_logits(model,tokenizer,sample,device=device,max_length=128)
        cp={"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},"label_order":list(CANONICAL_LABELS)}
        reloaded,_=initialize_a2_model(seed,exp,device);reloaded.load_state_dict(cp["state_dict"],strict=True)
        logits_after=_predict_logits(reloaded,tokenizer,sample,device=device,max_length=128)
        if not np.array_equal(logits_before,logits_after):raise AssertionError("A2 smoke reload logits differ")
        reports[exp]={"weight_delta_norm":delta,"learning_curve":hist,"reload_max_abs_diff":float(np.max(np.abs(logits_before-logits_after))),
            "wall_seconds":time.perf_counter()-start,"steps_per_second":float(2/max(time.perf_counter()-start,1e-9)),
            "peak_mps_allocated_bytes":int(torch.mps.driver_allocated_memory()) if device.type=="mps" else None,
            "outer_validation_scored":False,"training_scope":"fold_0_train_only_128_row_slice"}
        del model,proj,reloaded
    report={"mode":"smoke","protocol_sha256":protocol_hash,"device":device.type,"experiments":reports}
    run_dir=RUN_ROOT/"A2_smoke";run_dir.mkdir(parents=True,exist_ok=True);(run_dir/"smoke_report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    return report


def run_dryrun_repeat(experiment_id:str)->dict[str,Any]:
    if experiment_id not in EXPERIMENTS:raise ValueError("unknown A2 experiment")
    dev=load_authenticated_dev_with_folds();sample=dev[dev.dev_fold==0].head(32);path=RUN_ROOT/experiment_id/"fold_0"
    manifest=verify_a2_manifest(path,experiment_id);verify_base_model_manifest();cp=torch.load(path/"checkpoint.pt",map_location="cpu",weights_only=True)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(BASE_DIR),local_files_only=True);model,_=initialize_a2_model(int(cp["seed"]),experiment_id,"cpu");model.load_state_dict(cp["state_dict"],strict=True)
    a=_predict_logits(model,tokenizer,sample.text.astype(str).tolist(),device=torch.device("cpu"),max_length=int(cp.get("max_length",384)))
    b=_predict_logits(model,tokenizer,sample.text.astype(str).tolist(),device=torch.device("cpu"),max_length=int(cp.get("max_length",384)))
    diff=float(np.max(np.abs(a-b)))
    if diff>=1e-5:raise AssertionError(f"A2 repeated inference differs by {diff}")
    rep={"experiment_id":experiment_id,"max_abs_diff":diff,"tolerance":1e-5,"n_rows":len(sample)}
    (RUN_ROOT/experiment_id/"dryrun_repeat_report.json").write_text(json.dumps(rep,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return rep


def predict_a2_single_model(artifact_dir:str|Path,input_df:pd.DataFrame)->pd.DataFrame:
    _validate_input(input_df)
    path=Path(artifact_dir).expanduser().resolve()
    try:relative=path.relative_to(RUN_ROOT.resolve())
    except ValueError as exc:raise ValueError("A2 inference artifacts must be under runs/NTL-R05A") from exc
    if len(relative.parts)<2:raise ValueError("A2 fold artifact directory is required")
    experiment_id=relative.parts[0]
    if experiment_id not in EXPERIMENTS:raise ValueError("unsupported A2 inference experiment")
    manifest=verify_a2_manifest(path,experiment_id,required_files=("checkpoint.pt",))
    base=verify_base_model_manifest()
    if manifest["base_model_revision"]!=base["revision"] or manifest["base_model_safetensors_sha256"]!=base["files"]["model.safetensors"]["sha256"]:
        raise ValueError("A2 artifact is bound to a different base model")
    checkpoint=torch.load(path/"checkpoint.pt",map_location="cpu",weights_only=True)
    if checkpoint.get("experiment_id")!=experiment_id or checkpoint.get("label_order")!=list(CANONICAL_LABELS):raise ValueError("A2 checkpoint metadata mismatch")
    for key in ("protocol_sha256","base_model_revision","base_model_safetensors_sha256","train_ids_sha256","val_ids_sha256"):
        if checkpoint.get(key)!=manifest.get(key):raise ValueError(f"A2 checkpoint/manifest binding mismatch: {key}")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(BASE_DIR),local_files_only=True);model,_=initialize_a2_model(int(checkpoint["seed"]),experiment_id,"cpu")
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    logits=_predict_logits(model,tokenizer,input_df.text.tolist(),device=torch.device("cpu"),max_length=int(checkpoint.get("max_length",384)),batch_size=1)
    probs=softmax(logits,axis=1).astype(np.float64)
    ids=input_df.id.astype(str).tolist()
    validate_probability_matrix(probs,ids,ids,CANONICAL_LABELS)
    out=pd.DataFrame(probs,columns=[f"prob_{x}" for x in CANONICAL_LABELS]);out.insert(0,"model",np.asarray(CANONICAL_LABELS)[probs.argmax(1)]);out.insert(0,"id",ids)
    return out


def main(argv:Sequence[str]|None=None)->int:
    parser=argparse.ArgumentParser();parser.add_argument("--mode",choices=("smoke","full","dryrun_repeat"),default="smoke")
    parser.add_argument("--experiment",choices=EXPERIMENTS,default="A2_SC_modernbert");parser.add_argument("--folds",nargs="*",type=int,default=[0,1,2,3,4])
    parser.add_argument("--resume",action="store_true");parser.add_argument("--cpu",action="store_true");args=parser.parse_args(argv)
    if args.mode=="smoke":result=run_smoke(prefer_mps=not args.cpu)
    elif args.mode=="full":result=run_full(args.experiment,folds=args.folds,resume=args.resume,prefer_mps=not args.cpu)
    else:result=run_dryrun_repeat(args.experiment)
    print(json.dumps(result,sort_keys=True,allow_nan=False));return 0


if __name__=="__main__":raise SystemExit(main())
