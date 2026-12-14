from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch import nn

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r05a import a2_supcon as a2


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__();self.config=type("Config",(),{"hidden_size":12})();self.encoder=nn.Linear(12,12);self.classifier=nn.Linear(12,18)


def frame(rows):
    return pd.DataFrame(rows,columns=["prompt_id","model"])


class A2SupConTests(unittest.TestCase):
    def test_supcon_masks_and_cross_prompt_positive(self):
        e=torch.tensor([[1.,0.],[.9,.1],[.8,.2],[0.,1.],[.1,.9]],requires_grad=True)
        labels=["a","a","a","b","b"];prompts=["p1","p2","p1","p1","p2"]
        loss,stats=a2.prompt_disentangled_supcon_loss(e,labels,prompts)
        self.assertTrue(torch.isfinite(loss));self.assertGreater(stats["valid_anchor_count"],0)
        self.assertEqual(stats["positive_pairs"],6)
        self.assertEqual(stats["undefined_pairs_masked"],2) # same label + same prompt is excluded
        self.assertEqual(stats["denominator_pairs"],18) # includes same-prompt different-label negatives
        loss.backward();self.assertTrue(torch.isfinite(e.grad).all())

    def test_partial_and_all_no_positive_anchors_are_finite(self):
        e=torch.randn(4,5,requires_grad=True)
        loss,stats=a2.prompt_disentangled_supcon_loss(e,[0,0,1,0],["x","x","y","y"])
        self.assertEqual(stats["valid_anchor_count"],3);self.assertTrue(torch.isfinite(loss))
        no_pos,empty=a2.prompt_disentangled_supcon_loss(e[:3],[0,0,1],["x","x","y"])
        self.assertEqual(float(no_pos.detach()),0.0);self.assertTrue(torch.isfinite(no_pos));self.assertEqual(empty["valid_anchor_count"],0)
        no_pos.backward();self.assertTrue(torch.isfinite(e.grad).all())

    def test_extreme_embeddings_finite_forward_and_backward(self):
        e=torch.tensor([[1e4,0.],[-1e4,1.],[0.,1e4],[1.,1e4]],requires_grad=True)
        loss,_=a2.prompt_disentangled_supcon_loss(e,[0,0,1,1],["a","b","a","b"],temperature=.1)
        self.assertTrue(torch.isfinite(loss));loss.backward();self.assertTrue(torch.isfinite(e.grad).all())

    def test_sampler_handles_incomplete_data_and_is_deterministic(self):
        df=frame([(p,c) for p,cs in {"p1":["a","b"],"p2":["a","b"],"p3":["b","c"],"p4":["a","c"],"p5":["a"],"p6":["c"]}.items() for c in cs])
        first,s1=a2.build_prompt_aware_epoch_batches(df,prompts_per_batch=4,classes_per_batch=3,batches_per_epoch=20,seed=12,epoch=3)
        paired,s2=a2.build_prompt_aware_epoch_batches(df,prompts_per_batch=4,classes_per_batch=3,batches_per_epoch=20,seed=12,epoch=3)
        self.assertEqual(first,paired);self.assertEqual(s1,s2);self.assertEqual(s1["n_batches"],20)
        self.assertGreater(s1["unique_row_coverage_rate"],0);self.assertLessEqual(s1["actual_contrastive_batch_size"],12)
        spn=[];valid=[]
        for batch in first:
            self.assertLessEqual(len(batch),12)
            self.assertEqual(len(batch),len(set(batch)))
            values=df.iloc[batch]
            for i in range(len(values)):
                spn.append(sum(values.iloc[i].prompt_id==values.iloc[j].prompt_id and values.iloc[i].model!=values.iloc[j].model for j in range(len(values)) if j!=i))
                pos=any(values.iloc[i].model==values.iloc[j].model and values.iloc[i].prompt_id!=values.iloc[j].prompt_id for j in range(len(values)) if j!=i)
                same_neg=any(values.iloc[i].model!=values.iloc[j].model and values.iloc[i].prompt_id==values.iloc[j].prompt_id for j in range(len(values)) if j!=i)
                cross_neg=any(values.iloc[i].model!=values.iloc[j].model and values.iloc[i].prompt_id!=values.iloc[j].prompt_id for j in range(len(values)) if j!=i)
                valid.append(pos and same_neg and cross_neg)
        self.assertAlmostEqual(s1["mean_same_prompt_negatives_per_anchor"],float(np.mean(spn)))
        self.assertAlmostEqual(s1["valid_anchor_rate"],float(np.mean(valid)))

    def test_paired_initialization_has_identical_base_weights(self):
        with mock.patch.object(a2,"verify_base_model_manifest",return_value={}),mock.patch.object(a2,"protocol_config",return_value=({"a2_m4_supcon":{"proj_hidden_dim":256,"proj_output_dim":128}},"x")):
            ce,_=a2.initialize_a2_model(77,"A2_CE_modernbert",base_model_factory=TinyClassifier)
            sc,projection=a2.initialize_a2_model(77,"A2_SC_modernbert",base_model_factory=TinyClassifier)
        self.assertIsNotNone(projection)
        for key,value in ce.state_dict().items():torch.testing.assert_close(value,sc.state_dict()[key],rtol=0,atol=0)

    def test_weights_only_manifest_roundtrip_tamper_omission_and_inference_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            fold=Path(tmp)/"fold_0";fold.mkdir();checkpoint={"state_dict":{"x":torch.tensor([1.0])},"label_order":list(CANONICAL_LABELS),"seed":1,"experiment_id":"A2_SC_modernbert"}
            torch.save(checkpoint,fold/"checkpoint.pt");(fold/"predictions.npz").write_bytes(b"preds")
            a2._write_a2_manifest(fold,"A2_SC_modernbert",protocol_sha256="p",base_model_revision="r",base_model_safetensors_sha256="b",train_ids_sha256="t",val_ids_sha256="v",required_files=("checkpoint.pt","predictions.npz"),device="cpu",device_name="CPU",checkpoint_dtype="float32")
            manifest=a2.verify_a2_manifest(fold,"A2_SC_modernbert",required_files=("checkpoint.pt","predictions.npz"))
            loaded=torch.load(fold/"checkpoint.pt",map_location="cpu",weights_only=True);self.assertEqual(loaded["seed"],1)
            self.assertEqual(manifest["required_files"],["checkpoint.pt","predictions.npz"])
            (fold/"checkpoint.pt").write_bytes((fold/"checkpoint.pt").read_bytes()+b"tamper")
            with self.assertRaises(ValueError):a2.verify_a2_manifest(fold,"A2_SC_modernbert")
            (fold/"checkpoint.pt").write_bytes(b"new");manifest["files"].pop("checkpoint.pt");(fold/"artifact_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):a2.verify_a2_manifest(fold,"A2_SC_modernbert")
        source=Path(a2.__file__).read_text()
        self.assertNotIn("import pickle",source);self.assertNotIn("import joblib",source)
        with self.assertRaises(Exception):a2._validate_input(pd.DataFrame({"id":["x"],"text":["text"],"prompt_id":["private"]}))
        with self.assertRaises(Exception):a2._validate_input(pd.DataFrame({"text":["x"],"id":["y"]}))

    def test_resume_rejects_hardware_dtype_mismatch_and_missing_bindings(self):
        expected={"device":"cuda","device_name":"NVIDIA L40","checkpoint_dtype":"float32"}
        manifest={**expected};report={**expected};checkpoint={"state_dict":{"w":torch.ones(2,dtype=torch.float32)}}
        a2._validate_a2_resume_provenance(manifest,report,checkpoint,**expected)
        for key,value in (("device","mps"),("device_name","Different GPU"),("checkpoint_dtype","float16")):
            bad={**manifest,key:value}
            with self.subTest(key=key),self.assertRaises(ValueError):
                a2._validate_a2_resume_provenance(bad,report,checkpoint,**expected)
        with self.assertRaisesRegex(ValueError,"tensor dtype mismatch"):
            a2._validate_a2_resume_provenance(manifest,report,{"state_dict":{"w":torch.ones(2,dtype=torch.float64)}},**expected)
        with tempfile.TemporaryDirectory() as tmp:
            fold=Path(tmp);torch.save(checkpoint,fold/"checkpoint.pt");(fold/"predictions.npz").write_bytes(b"preds")
            a2._write_a2_manifest(fold,"A2_SC_modernbert",protocol_sha256="p",base_model_revision="r",base_model_safetensors_sha256="b",
                train_ids_sha256="t",val_ids_sha256="v",required_files=("checkpoint.pt","predictions.npz"),**expected)
            for key in expected:
                saved=json.loads((fold/"artifact_manifest.json").read_text());saved.pop(key);(fold/"artifact_manifest.json").write_text(json.dumps(saved))
                with self.subTest(missing=key),self.assertRaisesRegex(ValueError,"hardware/dtype binding"):
                    a2.verify_a2_manifest(fold,"A2_SC_modernbert",required_files=("checkpoint.pt","predictions.npz"))
                a2._write_a2_manifest(fold,"A2_SC_modernbert",protocol_sha256="p",base_model_revision="r",base_model_safetensors_sha256="b",
                    train_ids_sha256="t",val_ids_sha256="v",required_files=("checkpoint.pt","predictions.npz"),**expected)

    def test_resume_rejects_missing_or_mismatched_report_checkpoint_dtype(self):
        expected={"device":"cuda","device_name":"NVIDIA L40","checkpoint_dtype":"float32"}
        manifest={**expected};checkpoint={"state_dict":{"w":torch.ones(2,dtype=torch.float32)}}
        for report_dtype in (None,"float16"):
            report={"device":"cuda","device_name":"NVIDIA L40"}
            if report_dtype is not None:report["checkpoint_dtype"]=report_dtype
            with self.subTest(report_checkpoint_dtype=report_dtype),self.assertRaisesRegex(ValueError,"fold_report checkpoint_dtype mismatch"):
                a2._validate_a2_resume_provenance(manifest,report,checkpoint,**expected)


if __name__=="__main__":unittest.main()
