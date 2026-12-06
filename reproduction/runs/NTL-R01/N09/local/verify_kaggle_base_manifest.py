"""Compare local Qwen base shards with the exact Kaggle model-source /1 listings."""
import json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

HERE = Path(__file__).resolve().parent
DATA = Path(__file__).resolve().parents[4] / "data/model-cache"
SOURCES = {
    "qwen3-8b-base-trunk": "qwen-lm/qwen-3/Transformers/8b-base/1",
    "qwen3-14b-base-trunk": "qwen-lm/qwen-3/Transformers/14b-base/1",
}
api = KaggleApi()
api.authenticate()
results = []
for folder, ref in SOURCES.items():
    local = DATA / folder
    source = json.loads((local / "source.json").read_text())
    response = api.model_instance_version_files(ref, page_size=200)
    remote = {f.name: int(f.size) for f in response.files}
    for name, record in source["selected_shards"].items():
        local_bytes = (local / name).stat().st_size
        remote_bytes = remote.get(name)
        results.append({"model_source": ref, "file": name, "local_bytes": local_bytes,
                        "kaggle_bytes": remote_bytes, "matches": local_bytes == remote_bytes})
    missing = sorted(set(source["selected_shards"]) - set(remote))
    print(folder, "missing files", missing, "matching selected shards",
          sum(r["matches"] for r in results if r["model_source"] == ref),
          "/", len(source["selected_shards"]))
out = HERE / "outputs/kaggle_base_manifest_comparison.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(results, indent=2) + "\n")
if not all(r["matches"] for r in results):
    raise SystemExit("One or more shard names/sizes differ from Kaggle's model source listing")
print("wrote", out)
