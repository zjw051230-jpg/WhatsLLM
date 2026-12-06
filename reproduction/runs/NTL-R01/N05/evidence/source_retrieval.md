# Source retrieval evidence — N05

Successful canonical latest pull completed at UTC: 2026-12-05T20:16:07Z (matching the downloaded notebook and metadata filesystem mtime). Working directory: `/Users/zhangjiawei/Documents/项目文档/WhatsLLM`. Kaggle CLI: 2.2.4.

Attempt record:

- `kaggle kernels pull alexchilton/name-that-llm-0-711-what-moved-the-board/12 -p reproduction/runs/NTL-R01/N05/original -m` → exit 1, HTTP 403 (`KernelsApiService/GetKernel`). This is the requested V12 and was skipped.
- `kaggle kernels pull alexchilton/name-that-llm-0-711-what-moved-the-board -p reproduction/runs/NTL-R01/N05/original -m` → exit 1, HTTP 404.
- The Kaggle page for the old URL redirected to `alexchilton/name-that-llm-0-730-what-moved-the-board?scriptVersionId=374858717`; pulling that canonical latest slug succeeded. The pulled metadata has no numeric version label. Do not treat this latest file as V12.

Raw notebook SHA-256: `c96bc8755c8e96d3bb6d77b9e5db1dac085e22496805f3f01745ed2a1373c3b3`  
Raw metadata SHA-256: `a9ba7f3035ba32bcd21a604991f1694f148b3820f0ff384576209a39124106a9`  
Raw Kaggle `id_no`: `146151518` (kept in original metadata for provenance).

The deploy copy removes `id_no`, sets a private owner/slug/title, and otherwise retains source metadata and notebook code. Notebook bytes are identical. No private remote clone was attempted because the specified V12 was unavailable and current latest is only a fallback. No competition submission was made.
