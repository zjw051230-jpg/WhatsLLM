"""Compare local N09 checkpoint/pool filenames and sizes with Kaggle's current dataset listing."""
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

HERE = Path(__file__).resolve().parent
LOCAL = Path(__file__).resolve().parents[4] / "data/dahal"
DATASET = "nishantdahal/ntl-two-stage-lora"

api = KaggleApi()
api.authenticate()
response = api.dataset_list_files(DATASET, page_size=200)
remote = {file.name: int(file.total_bytes) for file in response.files}
records = []
for name in sorted(remote):
    path = LOCAL / name
    local_bytes = path.stat().st_size if path.is_file() else None
    records.append({
        "dataset": DATASET,
        "file": name,
        "local_bytes": local_bytes,
        "kaggle_listed_bytes": remote[name],
        "matches": local_bytes == remote[name],
    })

out = HERE / "outputs/kaggle_lora_dataset_manifest_comparison.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(records, indent=2) + "\n")
matched = sum(row["matches"] for row in records)
print(f"matching local files: {matched}/{len(records)}")
print("wrote", out)
if matched != len(records):
    raise SystemExit("One or more local files differ in presence or size from Kaggle's current listing")
