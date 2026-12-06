"""Check N07's literal input paths against current declared Kaggle Dataset file lists.

Read-only. This verifies remote file manifests and path resolution assumptions; it does
not prove those files were mounted during the failed run or validate file contents.
"""
from __future__ import annotations
import ast, json, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
RUNS = ROOT / 'reproduction/runs/NTL-R01'
N07 = RUNS / 'N07'
log = json.loads((N07 / 'kaggle-v1/output/ntl-r01-n07-compat.log').read_text())
entry = next(e['data'] for e in log if 'input roots checked:' in e['data'])
missing = ast.literal_eval(entry.split('missing:',1)[1].strip())
meta = json.loads((N07 / 'deploy-compat/kernel-metadata.json').read_text())
by_slug = {}
for source in meta['dataset_sources']:
    if '/' in source:
        by_slug.setdefault(source.rsplit('/',1)[-1],[]).append(source)

def list_files(source):
    token = None; files=[]; pages=0
    while True:
        cmd=['kaggle','datasets','files',source,'--page-size','200','--format','json']
        if token: cmd += ['--page-token',token]
        p=subprocess.run(cmd,text=True,capture_output=True,check=True)
        out=p.stdout
        m=re.search(r'^Next Page Token = (.+)$',out,re.M)
        token=m.group(1).strip() if m else None
        start=out.find('[\n')
        if start < 0: raise RuntimeError(f'No JSON list for {source}: {out[:500]} {p.stderr[:500]}')
        files.extend(json.loads(out[start:]))
        pages += 1
        if not token: break
    return files,pages

rows=[]; manifests={}
for flatpath in missing:
    parts=flatpath.split('/')
    slug=parts[3]
    sources=by_slug.get(slug,[])
    if len(sources)!=1:
        rows.append({'expected':flatpath,'slug':slug,'status':'AMBIGUOUS_OR_UNDECLARED','sources':sources}); continue
    source=sources[0]
    if source not in manifests:
        manifests[source]=list_files(source)
    files,pages=manifests[source]
    suffix='/'.join(parts[4:])
    names={f['name'] for f in files}
    exact=suffix in names if suffix else False
    prefix=any(n.startswith(suffix.rstrip('/')+'/') for n in names) if suffix else True
    # Root assertions accept either an exact file or a dataset folder; Kaggle datasets expose files only.
    status='FILE_EXACT' if exact else ('DIR_PREFIX' if prefix else 'NO_MATCH')
    rows.append({'expected':flatpath,'source':source,'relative':suffix,'status':status})

summary={}
for r in rows: summary[r['status']]=summary.get(r['status'],0)+1
result={'scope':'Current Kaggle dataset file manifests; read-only','paths_checked':len(rows),'unique_sources':len(manifests),'source_file_counts':{s:{'files':len(x[0]),'pages':x[1]} for s,x in manifests.items()},'status_counts':summary,'rows':rows,'limits':['Dataset file names do not prove file content/hash equivalence.','A public Dataset manifest does not prove its mount appeared in a specific Kaggle kernel run.','This checks dataset-backed paths only; separate Kernel/model/competition roots are not part of the 82 missing paths.']}
out=N07/'kaggle-v1'/'manifest-path-verification.json'
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))
