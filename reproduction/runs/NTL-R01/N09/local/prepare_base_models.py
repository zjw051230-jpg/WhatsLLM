"""Download the exact Qwen base repos used by N09 and retain only its trunk layers.

The original notebook truncates each Qwen model before calling from_pretrained.
This helper mirrors that: it keeps embeddings, final norm, and layers [0, keep),
and rewrites the local shard index so Transformers loads only those tensors.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parents[4] / "data" / "model-cache"
MODELS = {
    "Qwen/Qwen3-8B-Base": ("qwen3-8b-base-trunk", 24),
    "Qwen/Qwen3-14B-Base": ("qwen3-14b-base-trunk", 27),
}
TOKENIZER_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


def needed(name: str, keep: int) -> bool:
    match = re.match(r"model\.layers\.(\d+)\.", name)
    if match:
        return int(match.group(1)) < keep
    return name.startswith("model.embed_tokens.") or name.startswith("model.norm.")


def prepare(repo: str, folder: str, keep: int) -> None:
    dest = ROOT / folder
    dest.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(repo, files_metadata=True)
    revision = info.sha
    print(f"{repo} revision={revision}, retaining {keep} decoder layers", flush=True)

    for name in TOKENIZER_FILES:
        try:
            path = hf_hub_download(repo, name, revision=revision, local_dir=dest)
        except Exception as exc:
            if name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
                print(f"optional file {name}: {exc}", flush=True)
                continue
            raise
        if name != "model.safetensors.index.json":
            print(f"fetched {Path(path).name}", flush=True)

    index_path = dest / "model.safetensors.index.json"
    full_index = json.loads(index_path.read_text())
    weight_map = full_index["weight_map"]
    selected = {name: shard for name, shard in weight_map.items() if needed(name, keep)}
    shards = sorted(set(selected.values()))
    print(f"selected {len(selected)} tensors in {len(shards)} shards", flush=True)
    sizes = {s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(".safetensors")}
    hashes = {s.rfilename: s.lfs.sha256 for s in info.siblings
              if s.rfilename.endswith(".safetensors") and s.lfs is not None}
    print(f"selected shard bytes={sum(sizes.get(name, 0) for name in shards)}", flush=True)

    for shard in shards:
        path = hf_hub_download(repo, shard, revision=revision, local_dir=dest)
        print(f"downloaded {shard}: {Path(path).stat().st_size} bytes", flush=True)

    index = {
        "metadata": {"total_size": sum(sizes.get(s, 0) for s in shards)},
        "weight_map": selected,
    }
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    (dest / "source.json").write_text(
        json.dumps(
            {"repo_id": repo, "revision": revision, "license": "apache-2.0",
             "kept_decoder_layers": keep,
             "selection": "model.embed_tokens.*, model.norm.*, and model.layers.0..keep-1",
             "selected_shards": {name: {"size": sizes.get(name), "sha256": hashes.get(name)}
                                 for name in shards}},
            indent=2,
        ) + "\n"
    )
    print(f"prepared {dest}", flush=True)


if __name__ == "__main__":
    for model, (folder, layers) in MODELS.items():
        prepare(model, folder, layers)
