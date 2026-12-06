"""Dry-run path-root normalization on the N07 compatibility Notebook.

No Notebook is edited. Uses Kaggle's current public Dataset manifests captured in
manifest-path-verification.json and checks that normalizing path roots only can
make the deployed code identical to the original code.
"""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
N07=ROOT/'reproduction/runs/NTL-R01/N07'
original=json.loads(next((N07/'original').glob('*.ipynb')).read_text())
deploy=json.loads(next((N07/'deploy-compat').glob('*.ipynb')).read_text())
meta=json.loads((N07/'deploy-compat/kernel-metadata.json').read_text())
manifest=json.loads((N07/'kaggle-v1/manifest-path-verification.json').read_text())
source_by_slug={s.rsplit('/',1)[-1]:s for s in meta['dataset_sources'] if '/' in s}
paths={}
for slug,source in source_by_slug.items():
    owner=source.rsplit('/',1)[0]
    flat=f'/kaggle/input/{slug}'
    namespaced=f'/kaggle/input/datasets/{owner}/{slug}'
    if any(row.get('slug')==slug for row in json.loads((N07/'kaggle-v1/input-path-audit.json').read_text())['missing_paths_by_flat_root']):
        paths[flat]=namespaced
# Longer prefixes first prevent colliding names such as nlm-l24-adapters and -v5.
ordered=sorted(paths,key=len,reverse=True)
changed_cells=[]; hits={k:0 for k in ordered}
for i,(src,dst) in enumerate(zip(original['cells'],deploy['cells'])):
    a=''.join(src.get('source',[])); b=''.join(dst.get('source',[]))
    normalized=b
    before=normalized
    for old in ordered:
        count=normalized.count(old)
        hits[old]+=count
        normalized=normalized.replace(old,paths[old])
    reversed_code=normalized
    for old in ordered:
        reversed_code=reversed_code.replace(paths[old],old)
    if normalized!=before:
        changed_cells.append({'cell':i,'source_equals_current_deploy':a==b,'source_sha256':hashlib.sha256(a.encode()).hexdigest(),'current_deploy_sha256':hashlib.sha256(b.encode()).hexdigest(),'candidate_rewrite_reverts_to_source':reversed_code==a,'candidate_root_replacements':sum(before.count(p) for p in ordered)})
result={'scope':'Dry-run only; no Notebook modified','dataset_path_roots':paths,'current_kaggle_manifest_results':manifest['status_counts'],'manifest_paths_checked':manifest['paths_checked'],'rewritten_occurrences_in_deploy':hits,'candidate_patch_changed_cells':changed_cells,'all_changed_cells_equal_original_after_proposed_path_rewrite':all(x['candidate_rewrite_reverts_to_source'] for x in changed_cells),'candidate_patch_summary':'Replace declared flat Dataset path roots with /kaggle/input/datasets/<owner>/<slug> in code cells, longest roots first. The resulting cell code is compared with the original after reversing only this path change. Leave all predictions, model parameters, weights, model and competition mounts untouched. Apply to a copy only after review.','limitations':['Kaggle file manifests list current public files, not byte hashes or the precise snapshot mounted in N07 v1.','The failed run does not expose the actual namespaced mount tree. N08 run plus file manifests support it but do not prove the mount of each path in the failed N07 execution.','This only resolves the current preflight failure. Full N07 inference still has to pass model runner checks and fit Kaggle time/device limits.']}
out=N07/'kaggle-v1/path-only-patch-dry-run.json'
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('dataset_path_roots','candidate_patch_changed_cells')},ensure_ascii=False,indent=2))
