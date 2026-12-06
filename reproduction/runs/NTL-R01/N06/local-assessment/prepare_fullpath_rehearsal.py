"""Build a private N06 full-path rehearsal on 400 training texts, without scoring."""
from __future__ import annotations
import hashlib,json,shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent; N06=HERE.parent
SOURCE=N06/'deploy-compat'; DEST=N06/'deploy-rehearsal-400'
NOTEBOOK_NAME='name-that-llm-0-702-all-public-what-failed.ipynb'; CELL=7

def sha256(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 if DEST.exists(): raise FileExistsError(DEST)
 src_path=SOURCE/NOTEBOOK_NAME; nb=json.loads(src_path.read_text()); out=json.loads(src_path.read_text())
 s=''.join(nb['cells'][CELL]['source'])
 marker="FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None and len(pd.read_csv(DATA + '/test.csv')) < 50"
 if s.count(marker)!=1: raise AssertionError('N06 FAST_COMMIT input gate changed')
 rehearsal="""# Private runtime rehearsal; train-text outputs are NO_SCORE.
REHEARSAL_N = 400
if REHEARSAL_N > 0 and os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None:
    _rdata = '/kaggle/temp/ntl-n06-rehearsal-data'
    os.makedirs(_rdata, exist_ok=True)
    for _name in os.listdir(DATA):
        if _name != 'test.csv' and not os.path.exists(os.path.join(_rdata, _name)):
            os.symlink(os.path.join(DATA, _name), os.path.join(_rdata, _name))
    _rtrain = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    _rtrain.sample(n=min(REHEARSAL_N, len(_rtrain)), random_state=0)[['id', 'text']].to_csv(os.path.join(_rdata, 'test.csv'), index=False)
    DATA = _rdata
    print('N06 PRIVATE REHEARSAL:', REHEARSAL_N, 'training texts; NO_SCORE', flush=True)
"""
 patched=s.replace(marker,rehearsal+'\n'+marker)
 out['cells'][CELL]['source']=patched.splitlines(keepends=True)
 changed=[i for i,(a,b) in enumerate(zip(nb['cells'],out['cells'])) if a.get('source')!=b.get('source')]
 if changed!=[CELL] or patched.replace(rehearsal+'\n','',1)!=s: raise AssertionError(changed)
 shutil.copytree(SOURCE,DEST); out_path=DEST/NOTEBOOK_NAME; out_path.write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
 mpath=DEST/'kernel-metadata.json'; meta=json.loads(mpath.read_text()); meta['id']='zhangjiaweii/ntl-r01-n06-fullpath-rehearsal-400'; meta['title']='NTL R01 N06 Fullpath Rehearsal 400'; meta['is_private']=True; mpath.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
 audit={'purpose':'Private full inference runtime rehearsal; no score','source_notebook_sha256':sha256(src_path),'rehearsal_notebook_sha256':sha256(out_path),'changed_cells':changed,'only_source_change':'cell 7 adds deterministic 400-row train-text query input before original FAST_COMMIT gate','model_weights_parameters_and_prediction_logic_changed':False,'input':'400 official train texts, no labels in test.csv','v1_thresholds':{'minimum_selected_texts':50,'max_cover':0.15,'capacity_at_400':60},'scoring_status':'NO_SCORE; assets may have seen train rows','private_kernel_slug':meta['id'],'private':True,'pushed':False}
 (HERE/'fullpath-rehearsal-400-package-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
