# N06 目录说明

- `original/`：Kaggle CLI 下载的原始 Notebook 和 `kernel-metadata.json`，保留原样。
- `deploy/`：私有副本准备件。仅改 owner/slug/title/private 设置并删除副本 metadata 的 `id_no`；Notebook 文件逐字节复制。
- `evidence/`：下载、版本和远程操作记录及 SHA-256。
- `SOURCE_MANIFEST.csv`：源码版本边界、成绩来源与文件哈希。
- `ANALYSIS.md`：分类和浅层解读。

N06 的 Kaggle push 遇到 GPU 会话上限；私有副本运行未获得确认的远程版本或运行 ID。

- `LOCAL_REPRO_ANALYSIS.md`：原件/兼容版/200/400 行 rehearsal 的差异、V1 阈值、模型流水线、现有本机证据与全路径验收建议。


## Guarded 400-row rehearsal

当前候选位于 `deploy-rehearsal-400-guarded/`。它在加载重型附件前断言仅运行私有 rehearsal、使用 400 个唯一 query IDs 且 `FAST_COMMIT=False`。`max-cover=0.15` 下最多处理 60/400 行，最低门槛 50；完整验收需以远端 `report.json` 和 25 个分段的 timing 工件为准。推送前风险见 [审计](local-assessment/PREPUSH_AUDIT.md)。它仍是训练文本 `NO_SCORE` 运行验证，等待 N10/N03 释放 Kaggle 槽后再启动。


本机还执行了 [400 行原 readout 组件 smoke](local-assessment/prefit_core_train_400_manifest.json)：仅读 `id,text`、输出三路有限的 `400×18` 矩阵、不读标签、不算分。NTL666 cache 见过官方 train，所以结果继续标 `NO_SCORE`，也不能替代 N06 全模型链路。
