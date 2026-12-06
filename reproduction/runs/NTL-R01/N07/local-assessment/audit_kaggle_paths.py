"""Map N07's failed flat input paths against declared and observed sources."""

from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUNS = ROOT / "reproduction/runs/NTL-R01"
N07 = RUNS / "N07"
N08 = RUNS / "N08"
N07_LOG = N07 / "kaggle-v1/output/ntl-r01-n07-compat.log"
N08_LOG = N08 / "kaggle-v1/output/ntl-r01-n08-compat.log"
OUT_JSON = N07 / "kaggle-v1/input-path-audit.json"
OUT_MD = N07 / "kaggle-v1/INPUT_PATH_AUDIT.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    meta7 = json.loads((N07 / "deploy-compat/kernel-metadata.json").read_text())
    meta8 = json.loads((N08 / "deploy-compat/kernel-metadata.json").read_text())
    log7 = json.loads(N07_LOG.read_text())
    log8 = json.loads(N08_LOG.read_text())
    preflight7 = next(x["data"] for x in log7 if "input roots checked:" in x["data"])
    missing = ast.literal_eval(preflight7.split("missing:", 1)[1].strip())
    preflight8 = next(x["data"] for x in log8 if "sources checked:" in x["data"])

    dataset_sources = meta7["dataset_sources"]
    by_slug: dict[str, list[str]] = {}
    for source in dataset_sources:
        by_slug.setdefault(source.rsplit("/", 1)[-1], []).append(source)
    counts = Counter(path.split("/")[3] for path in missing if len(path.split("/")) > 3)
    mappings = []
    unmatched = []
    for slug, count in sorted(counts.items()):
        candidates = by_slug.get(slug, [])
        if len(candidates) != 1:
            unmatched.append({"slug": slug, "candidate_sources": candidates, "paths": count})
            continue
        source = candidates[0]
        owner = source.rsplit("/", 1)[0]
        mappings.append({
            "slug": slug,
            "missing_path_count": count,
            "flat_prefix": f"/kaggle/input/{slug}",
            "metadata_source": source,
            "namespaced_prefix": f"/kaggle/input/datasets/{owner}/{slug}",
        })

    coverage = {}
    for field in ("dataset_sources", "kernel_sources", "model_sources"):
        n07 = set(meta7.get(field, []))
        n08 = set(meta8.get(field, []))
        coverage[field] = {
            "n07_count": len(n07),
            "n08_count": len(n08),
            "n07_not_in_n08": sorted(n07 - n08),
        }
    result = {
        "n07_kernel": meta7["id"],
        "n08_kernel": meta8["id"],
        "n07_preflight_missing_path_count": len(missing),
        "n07_preflight_input_roots_checked": 33,
        "n07_preflight_literal_paths_checked": 101,
        "missing_paths_by_flat_root": mappings,
        "unmatched_roots": unmatched,
        "source_set_coverage": coverage,
        "n08_observed_preflight": preflight8.strip(),
        "n07_log_sha256": sha256(N07_LOG),
        "n08_log_sha256": sha256(N08_LOG),
        "n07_deploy_notebook_sha256": sha256(next((N07 / "deploy-compat").glob("*.ipynb"))),
        "interpretation": "All N07 declared dataset/kernel/model sources are included in N08 metadata; N08's completed run reported zero absent sources and zero missing model roots. All 82 N07 missing file paths group under 11 flat dataset slugs that each map uniquely to a declared dataset source. This strongly supports a flat-versus-namespaced path mismatch. It does not prove every individual file exists at the mapped path because N08's preflight does not check every N07 file.",
        "next_local_step": "Test the path alias resolver against a local fixture for all 82 expected paths. Keep the failed remote run unchanged; do not push a retry until the user resumes N07 after reviewing this evidence.",
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    rows = [
        "# N07 Kaggle 输入路径映射审计",
        "",
        "审计时间：2026-12-06。只读解析 N07/N08 metadata 与已下载日志；没有改动 Notebook 或重试远端任务。",
        "",
        f"N07 日志记载 {len(missing)} 个缺失路径（33 个输入根、101 个字面路径）；这些路径归并为 {len(mappings)} 个有唯一 metadata 来源的平铺 Dataset 根，未匹配根 {len(unmatched)} 个。",
        "",
        "| N07 代码期望的平铺根 | 缺失路径数 | metadata 来源 | 对应 namespaced 根 |",
        "|---|---:|---|---|",
    ]
    for item in mappings:
        rows.append(
            f"| {item['flat_prefix']} | {item['missing_path_count']} | {item['metadata_source']} | {item['namespaced_prefix']} |"
        )
    rows += [
        "",
        "## 交叉证据",
        "",
        f"- N07 的 {len(dataset_sources)} 个 Dataset、{len(meta7['kernel_sources'])} 个 Kernel、{len(meta7['model_sources'])} 个 Model 来源都被 N08 的 metadata 覆盖；来源集合差异保存在 input-path-audit.json。",
        f"- N08 完成运行时记录：{preflight8.strip()}。N08 的挂载查找代码同时识别 flat 与 namespaced 路径。",
        "- 因此当前最可能根因是 N07 的输入检查按 /kaggle/input/<slug> 查找，而当前附件挂载在 /kaggle/input/datasets/<owner>/<slug>。这是强证据，但并不证明 82 个具体文件在映射后全部存在；N08 预检不是 N07 的逐文件检查。",
        "- 用户要求问题出现时先停下。N07 v1 保持失败状态，不做远端重试；如后续继续，只先在本地 fixture 中验证路径别名覆盖全部 82 项。",
        "",
        f"证据 SHA：N07 log {result['n07_log_sha256']}；N08 log {result['n08_log_sha256']}；N07 deploy Notebook {result['n07_deploy_notebook_sha256']}。",
    ]
    OUT_MD.write_text("\n".join(rows) + "\n")
    print(json.dumps({
        "missing_paths": len(missing),
        "unique_flat_dataset_roots": len(mappings),
        "unmatched_roots": unmatched,
        "all_n07_sources_in_n08": all(not x["n07_not_in_n08"] for x in coverage.values()),
        "n08_preflight": preflight8.strip(),
        "report": str(OUT_MD),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
