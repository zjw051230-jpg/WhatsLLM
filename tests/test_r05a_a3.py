from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from whatsllm.baselines.common import load_authenticated_dev_with_folds
from whatsllm.baselines.features import CrossTokenizerExtractor, FoldSparseFeaturePipeline
from whatsllm.metrics import evaluate_predictions
from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from whatsllm.experiments.r05a import a3_hierarchical as a3
from whatsllm.experiments.r05a.analysis import per_row_log_loss


class A3HierarchicalTests(unittest.TestCase):
    def test_soft_combination_normalized_singletons_and_no_hard_gating(self):
        n=3;family=np.full((n,len(a3.FAMILY_ORDER)),1/len(a3.FAMILY_ORDER));conditional={}
        for f,members in a3.FAMILY_MEMBERS.items():
            if len(members)>1:
                raw=np.arange(1,len(members)+1,dtype=float);raw=raw/raw.sum();conditional[f]=np.tile(raw,(n,1))
        probs=a3.combine_hierarchical_probabilities(family,conditional)
        np.testing.assert_allclose(probs.sum(1),np.ones(n),atol=1e-12)
        for singleton in ("kimi-k3","qwen3.8-max"):
            fam=LABEL_TO_FAMILY[singleton];col=CANONICAL_LABELS.index(singleton);fi=a3.FAMILY_ORDER.index(fam)
            np.testing.assert_allclose(probs[:,col],family[:,fi]) # exact conditional probability 1
        self.assertTrue(np.all(probs>0)) # non-winning families are never hard-zeroed

    def test_missing_family_or_member_class_fails_explicitly(self):
        labels=list(CANONICAL_LABELS)
        with self.assertRaisesRegex(ValueError,"missing family classes"):
            a3.validate_hierarchical_training_labels([x for x in labels if LABEL_TO_FAMILY[x]!="qwen"])
        with self.assertRaisesRegex(ValueError,"missing member classes"):
            a3.validate_hierarchical_training_labels([x for x in labels if x!="claude-fable-5"])

    def _temporary_artifact(self, root:Path)->Path:
        texts=[f"token{x} shared words" for x in range(36)]
        labels=list(CANONICAL_LABELS)*2
        pipeline=FoldSparseFeaturePipeline(include_char=False,include_word=True,include_raw_length=False,
            include_normalized_style=False,include_cross_tokenizer=False,word_ngram_range=(1,1),word_min_df=1,word_max_features=100)
        matrix=pipeline.fit_transform(texts)
        family_y=np.asarray([LABEL_TO_FAMILY[x] for x in labels],dtype=object)
        fm=LogisticRegression(C=1.5,max_iter=100,class_weight="balanced",solver="lbfgs",random_state=20261207).fit(matrix,family_y)
        arrays={};family_state=a3._model_arrays(fm,"family",arrays);conditional={}
        for i,f in enumerate(a3.FAMILY_ORDER):
            members=a3.FAMILY_MEMBERS[f]
            if len(members)>1:
                mask=family_y==f;model=LogisticRegression(C=1.5,max_iter=100,class_weight="balanced",solver="lbfgs",random_state=20261207).fit(matrix[mask],np.asarray(labels,dtype=object)[mask])
                conditional[f]=a3._model_arrays(model,f"within_{i}",arrays)
        pstate,parrays=a3._pipeline_payload(pipeline);arrays.update(parrays)
        state={"kind":"a3_hierarchical","experiment_id":a3.EXPERIMENT_ID,"label_order":list(CANONICAL_LABELS),
            "family_order":list(a3.FAMILY_ORDER),"family_members":{k:list(v) for k,v in a3.FAMILY_MEMBERS.items()},
            "family_model":family_state,"conditional_models":conditional,"pipeline":pstate,
            "protocol_sha256":"p"*64,"train_ids_sha256":"t"*64,"val_ids_sha256":"v"*64,"fold":0}
        path=root/a3.EXPERIMENT_ID/"fold_0";a3._save_a3_artifact(path,state,arrays);return path

    def test_non_executable_artifact_roundtrip_tamper_omission_and_row_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=self._temporary_artifact(root)
            with mock.patch.object(a3,"RUN_ROOT",root):
                rows=pd.DataFrame({"id":["r1","r2"],"text":["token0 shared","unseen prompt text"]})
                pred=a3.predict_a3_single_model(path,rows);one=a3.predict_a3_single_model(path,rows.iloc[[0]].reset_index(drop=True))
                np.testing.assert_allclose(pred.iloc[0,2:].to_numpy(float),one.iloc[0,2:].to_numpy(float),atol=1e-12)
                self.assertEqual(list(pred.columns),["id","model"]+[f"prob_{x}" for x in CANONICAL_LABELS])
                with self.assertRaises(Exception):a3.predict_a3_single_model(path,pd.DataFrame({"id":["x"],"text":["x"],"prompt_id":["must-not-pass"]}))
                (path/"model_state.json").write_text((path/"model_state.json").read_text()+" ")
                with self.assertRaises(ValueError):a3.predict_a3_single_model(path,rows)
                self._temporary_artifact(root)
                manifest=json.loads((path/"artifact_manifest.json").read_text());manifest["files"].pop("model_arrays.npz")
                (path/"artifact_manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):a3.predict_a3_single_model(path,rows)
            source=Path(a3.__file__).read_text()
            self.assertNotIn("import pickle",source);self.assertNotIn("import joblib",source)

    def test_run_a3_authenticates_supplied_dev_before_fit(self):
        dev=load_authenticated_dev_with_folds();tampered=dev.copy();tampered.loc[0,"text"]+=" changed"
        with self.assertRaises(ValueError):a3.run_a3(tampered,save=False)
        fractional=dev.copy();fractional["dev_fold"]=fractional.dev_fold.astype(float);fractional.loc[0,"dev_fold"]+=0.5
        with self.assertRaises(ValueError):a3.run_a3(fractional,save=False)

    def test_foreign_tokenizer_path_resolves_by_exact_name_and_sha(self):
        pipeline=FoldSparseFeaturePipeline(include_char=False,include_word=False,include_raw_length=False,
            include_normalized_style=False,include_cross_tokenizer=True)
        state,_=a3._pipeline_payload(pipeline)
        modern=next(x for x in state["tokenizer_specs"] if x["name"]=="modernbert_base")
        self.assertFalse(Path(modern["path"]).is_absolute())
        foreign={**modern,"path":"/foreign/machine/modernbert-base/tokenizer.json"}
        state["tokenizer_specs"]=[foreign if x["name"]=="modernbert_base" else x for x in state["tokenizer_specs"]]
        restored=a3._restore_pipeline(state,{})
        local=next(x for x in a3.DEFAULT_TOKENIZER_SPECS if x.name=="modernbert_base")
        resolved=next(x for x in restored.tokenizer_specs if x.name=="modernbert_base")
        self.assertEqual(resolved.sha256,local.sha256);self.assertEqual(Path(resolved.path).resolve(),Path(local.path).resolve())
        # Construction hashes the local file, proving this is the exact expected tokenizer.
        CrossTokenizerExtractor(restored.tokenizer_specs)
        bad={**foreign,"sha256":"0"*64}
        state["tokenizer_specs"]=[bad if x["name"]=="modernbert_base" else x for x in state["tokenizer_specs"]]
        with self.assertRaisesRegex(ValueError,"no exact local tokenizer"):
            a3._restore_pipeline(state,{})

    def test_bootstrap_row_log_loss_matches_shared_pooled_scorer(self):
        n=len(CANONICAL_LABELS);truth_labels=list(CANONICAL_LABELS);probs=np.zeros((n,n),dtype=np.float64)
        for i in range(n):
            probs[i,:]=1.0/(n-1);probs[i,i]=0.0;probs[i,(i+1)%n]=1e-20
            remaining=[j for j in range(n) if j not in {i,(i+1)%n}]
            probs[i,remaining]=(1.0-1e-20)/len(remaining)
        truth=pd.DataFrame({"id":[f"id-{i}" for i in range(n)],"prompt_id":[f"p-{i}" for i in range(n)],
            "dev_fold":[i%5 for i in range(n)],"model":truth_labels})
        pred=pd.DataFrame({"id":truth.id,"model":np.asarray(CANONICAL_LABELS)[probs.argmax(axis=1)]})
        pdf=pd.DataFrame(probs,columns=list(CANONICAL_LABELS));pdf.insert(0,"id",truth.id)
        pooled=evaluate_predictions(truth,pred,pdf)["multi_class_log_loss"]
        row_mean=float(np.mean(per_row_log_loss(truth_labels,probs)))
        self.assertTrue(np.any(probs==0.0));self.assertTrue(np.any((probs>0)&(probs<1e-15)))
        self.assertLess(abs(row_mean-pooled),1e-14)


if __name__=="__main__":unittest.main()
