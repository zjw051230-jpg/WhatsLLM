"""Leakage-safe prompt-grouped five-fold OOF evaluation of N09's SVC member."""
import gc, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
DATA = Path(__file__).resolve().parents[4] / "data"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "claude-fable-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FUNCTION_WORDS = set("a an the and or but if while although because as so than that which who whom whose this these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with without for of by over under between through into about is are was were be been being have has had do does did can could will would shall should may might must not no nor all any some each every both either neither other another such only also just very too more most less least here there when where why how what whether then now still yet even much many few little".split())
VIEWS = [("char",3,5,250000,1.0),("word",1,3,180000,0.7),("shape",2,6,60000,0.5),("function",1,3,50000,0.5)]

def shape_text(t):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)

def function_text(t):
    return " ".join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT"
                    for w in re.findall(r"\w+|[^\w\s]", t))

train = pd.read_csv(DATA / "official/train.csv")
pool = pd.read_parquet(DATA / "dahal/pool_v1.parquet")
y = train.model.map({name:i for i,name in enumerate(LABELS)}).to_numpy()
pool_y = pool.model.map({name:i for i,name in enumerate(LABELS)}).to_numpy()
assert not pd.isna(y).any() and not pd.isna(pool_y).any()

# Same deterministic prompt-grouped fold assignment used by the linked LoRA24 OOF source.
prompts = np.array(sorted(train.prompt_id.unique()))
rng = np.random.RandomState(0); rng.shuffle(prompts)
fold_ids = train.prompt_id.map({prompt:i%5 for i,prompt in enumerate(prompts)}).to_numpy()
pred = np.full(len(train), -1, dtype=np.int64); fold_rows=[]; t0=time.time()
for fold in range(5):
    valid_idx=np.flatnonzero(fold_ids==fold); fit_idx=np.flatnonzero(fold_ids!=fold)
    fit_texts=train.text.iloc[fit_idx].fillna("").astype(str).tolist()+pool.text.fillna("").astype(str).tolist()
    fit_y=np.r_[y[fit_idx],pool_y]
    valid_texts=train.text.iloc[valid_idx].fillna("").astype(str).tolist()
    A=[]; B=[]
    for view,lo,hi,max_features,weight in VIEWS:
        prep=shape_text if view=="shape" else function_text if view=="function" else (lambda s:s)
        analyzer="char" if view=="shape" else "word" if view=="function" else view
        opts=dict(analyzer=analyzer,ngram_range=(lo,hi),lowercase=False,sublinear_tf=True,
                  min_df=2,max_features=max_features,dtype=np.float32)
        if analyzer=="word": opts["token_pattern"]=r"(?u)\b\w+\b|[^\w\s]"
        vec=TfidfVectorizer(**opts)
        A.append(vec.fit_transform([prep(t) for t in fit_texts])*weight)
        B.append(vec.transform([prep(t) for t in valid_texts])*weight)
    clf=LinearSVC(C=0.5,random_state=42,max_iter=5000,class_weight="balanced")
    clf.fit(hstack(A,format="csr"),fit_y)
    p=clf.predict(hstack(B,format="csr")); pred[valid_idx]=p
    row={"fold":fold,"n_train":len(fit_idx),"n_valid":len(valid_idx),
         "accuracy":float(accuracy_score(y[valid_idx],p)),
         "balanced_accuracy":float(balanced_accuracy_score(y[valid_idx],p))}
    fold_rows.append(row); print(json.dumps(row),flush=True)
    del A,B,clf; gc.collect()

assert (pred>=0).all()
summary={"method":"N09 SVC member only; five-fold grouped by prompt","fold_seed":0,
         "folds":fold_rows,"overall_accuracy":float(accuracy_score(y,pred)),
         "overall_balanced_accuracy":float(balanced_accuracy_score(y,pred)),
         "n_rows":int(len(train)),"n_unique_prompts":int(len(prompts)),
         "n_pool_rows":int(len(pool)),"elapsed_seconds":round(time.time()-t0,3)}
outdir=HERE/"outputs"; outdir.mkdir(exist_ok=True)
(outdir/"svc_oof_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
pd.DataFrame({"row_index":np.arange(len(train)),"id":train.id.astype(str),"prompt_id":train.prompt_id,
              "true_model":train.model,"pred_model":np.array(LABELS)[pred],"fold":fold_ids}).to_csv(
                  outdir/"svc_oof_predictions.csv",index=False)
print(json.dumps(summary,indent=2),flush=True)
