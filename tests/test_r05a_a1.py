from __future__ import annotations

import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.special import softmax

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.baselines.artifacts import save_ngram_artifact
from whatsllm.baselines.common import authenticate_dev_frame, load_authenticated_dev_with_folds
from whatsllm.baselines.m5b_ngram_lm import SourceConditionedNgramLM
from whatsllm.experiments.r05a import a1_calibration as a1


class A1CalibrationTests(unittest.TestCase):
    def test_nested_prompt_and_id_disjointness(self):
        def frame(fold, prefix):
            return pd.DataFrame({"id":[prefix+str(i) for i in range(2)],"prompt_id":[prefix+"p0",prefix+"p1"],"dev_fold":fold})
        train=pd.concat([frame(0,"a"),frame(1,"b")],ignore_index=True); val=frame(2,"c")
        a1.assert_nested_disjointness(train,val,frame(1,"b"),frame(0,"a"))
        with self.assertRaises(AssertionError): a1.assert_nested_disjointness(train,val,frame(1,"b"),frame(0,"c"))

    def test_temperature_bias_constraints_offsets_and_extremes(self):
        rng=np.random.default_rng(4); labels=np.repeat(CANONICAL_LABELS,5); y=np.repeat(np.arange(18),5)
        scores=rng.normal(0,0.2,(len(y),18)); scores[np.arange(len(y)),y]+=1.5
        offset=np.linspace(-3,3,18); shifted=scores+offset
        t,b,details=a1.fit_temperature_and_bias(shifted,labels,fit_bias=True,l2_reg=0.001)
        self.assertGreater(t,0); self.assertEqual(float(np.sum(b,dtype=np.float64)),0.0)
        self.assertEqual(sum(float(x) for x in b.tolist()),0.0);self.assertLessEqual(np.max(abs(b)),5)
        bias_json=json.dumps(b.tolist(),allow_nan=False);reloaded=json.loads(bias_json)
        self.assertEqual(sum(reloaded),0.0);self.assertEqual(float(np.sum(np.asarray(reloaded,dtype=np.float64))),0.0)
        self.assertLessEqual(max(abs(x) for x in reloaded),5.0)
        self.assertLess(np.linalg.norm(b+offset-offset.mean()),np.linalg.norm(offset-offset.mean()))
        no_bias_t,_,no_bias_details=a1.fit_temperature_and_bias(shifted,labels,fit_bias=False)
        self.assertLess(details["inner_nll_after"],no_bias_details["inner_nll_after"])
        self.assertGreater(np.mean(softmax(scores,axis=1).argmax(axis=1)==y),
                           np.mean(softmax(shifted/no_bias_t,axis=1).argmax(axis=1)==y))
        self.assertGreater(np.mean(softmax(shifted/t+b,axis=1).argmax(axis=1)==y),
                           np.mean(softmax(shifted/no_bias_t,axis=1).argmax(axis=1)==y))
        extreme=np.clip(scores*1e4,-1e4,1e4)
        self.assertTrue(np.isfinite(a1.fit_temperature_and_bias(extreme,labels)[2]["inner_nll_after"]))
        for bad in (np.full((90,18),np.nan),np.full((90,18),np.inf),np.zeros((90,17))):
            with self.assertRaises(ValueError): a1.fit_temperature_and_bias(bad,labels)
        with self.assertRaises(ValueError): a1.fit_temperature_and_bias(scores,["unknown"]*len(labels))

    def test_authenticate_dev_rejects_tampered_text_and_fractional_fold(self):
        dev=load_authenticated_dev_with_folds(); changed=dev.copy();changed.loc[0,"text"]+=" tampered"
        with self.assertRaises(ValueError): authenticate_dev_frame(changed)
        changed=dev.copy();changed["dev_fold"]=changed.dev_fold.astype(float);changed.loc[0,"dev_fold"]+=0.25
        with self.assertRaises(ValueError): authenticate_dev_frame(changed)

    def test_calibrator_json_manifest_roundtrip_tamper_and_omission(self):
        state={"kind":"a1_calibrator","experiment_id":"A1_TB_byte","protocol_sha256":"1"*64,"source_model":"M5b_byte_ngram5_interp",
            "source_fold_manifest_sha256":"2"*64,"train_ids_sha256":"3"*64,"val_ids_sha256":"4"*64,"temperature":1.3,
            "bias":dict.fromkeys(CANONICAL_LABELS,0.0),"label_order":list(CANONICAL_LABELS),"fit_objective":0.4}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"A1_TB_byte"/"fold_0";a1._save_calibrator(path,state)
            self.assertEqual(a1._load_calibrator(path,"A1_TB_byte"),state)
            saved=json.loads((path/"calibrator_state.json").read_text());bias=[saved["bias"][label] for label in CANONICAL_LABELS]
            self.assertEqual(sum(bias),0.0);self.assertEqual(float(np.sum(np.asarray(bias,dtype=np.float64))),0.0)
            (path/"calibrator_state.json").write_text(json.dumps({**state,"temperature":2.0}))
            with self.assertRaises(ValueError): a1._load_calibrator(path,"A1_TB_byte")
            a1._save_calibrator(path,state); manifest=json.loads((path/"artifact_manifest.json").read_text());manifest["files"]={}
            (path/"artifact_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): a1._load_calibrator(path,"A1_TB_byte")
        src=Path(a1.__file__).read_text()+Path(a1.__file__).read_text()
        self.assertNotIn("import pickle",src);self.assertNotIn("import joblib",src)

    def test_predict_contract_and_row_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/"r04"/"M5b_byte_ngram5_interp"/"fold_0"
            model=SourceConditionedNgramLM(unit="utf8_byte",order=1,alpha=0.2,interp_weights=[1]).fit(
                ["alpha", "beta"], [CANONICAL_LABELS[0], CANONICAL_LABELS[1]])
            save_ngram_artifact(src,"M5b_byte_ngram5_interp",model,1.0)
            state={"kind":"a1_calibrator","experiment_id":"A1_TB_byte","protocol_sha256":"1"*64,"source_model":"M5b_byte_ngram5_interp",
                "source_fold_manifest_sha256":hashlib.sha256((src/"artifact_manifest.json").read_bytes()).hexdigest(),"train_ids_sha256":"3"*64,
                "val_ids_sha256":"4"*64,"temperature":1.2,"bias":dict.fromkeys(CANONICAL_LABELS,0.0),"label_order":list(CANONICAL_LABELS),"fit_objective":0.2}
            cal=root/"A1_TB_byte"/"fold_0";a1._save_calibrator(cal,state)
            with self.assertRaisesRegex(ValueError, "runs/NTL-R05A"):
                a1.predict_a1_single_model(cal, pd.DataFrame({"id": ["one"], "text": ["alpha"]}))
            with mock.patch.object(a1,"RUNS_R04",root/"r04"), mock.patch.object(a1,"RUNS_R05A",root):
                with self.assertRaises(Exception): a1.predict_a1_single_model(cal,pd.DataFrame({"text":["x"],"id":["1"]}))
                rows=pd.DataFrame({"id":["one","two"],"text":["alpha","beta"]})
                pred=a1.predict_a1_single_model(cal,rows)
                one=a1.predict_a1_single_model(cal,rows.iloc[[0]].reset_index(drop=True))
                np.testing.assert_allclose(pred.iloc[0,2:].to_numpy(float),one.iloc[0,2:].to_numpy(float))
                self.assertEqual(list(pred.columns),["id","model"]+[f"prob_{x}" for x in CANONICAL_LABELS])


if __name__ == "__main__": unittest.main()
