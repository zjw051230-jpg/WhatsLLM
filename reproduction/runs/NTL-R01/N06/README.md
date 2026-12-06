# N06 目录说明

- `original/`：Kaggle CLI 下载的原始 Notebook 和 `kernel-metadata.json`，保留原样。
- `deploy/`：私有副本准备件。仅改 owner/slug/title/private 设置并删除副本 metadata 的 `id_no`；Notebook 文件逐字节复制。
- `evidence/`：下载、版本和远程操作记录及 SHA-256。
- `SOURCE_MANIFEST.csv`：源码版本边界、成绩来源与文件哈希。
- `ANALYSIS.md`：分类和浅层解读。

N06 的 Kaggle push 遇到 GPU 会话上限；私有副本运行未获得确认的远程版本或运行 ID。

- `LOCAL_REPRO_ANALYSIS.md`：原件/兼容版/200/400 行 rehearsal 的差异、V1 阈值、模型流水线、现有本机证据与全路径验收建议。
