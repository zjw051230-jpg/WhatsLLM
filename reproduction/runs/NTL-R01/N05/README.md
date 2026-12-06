# N05 目录说明

- `original/`：Kaggle CLI 下载的原始 Notebook 和 `kernel-metadata.json`，保留原样。
- `deploy/`：私有副本准备件。仅改 owner/slug/title/private 设置并删除副本 metadata 的 `id_no`；Notebook 文件逐字节复制。
- `evidence/`：下载、版本和远程操作记录及 SHA-256。
- `SOURCE_MANIFEST.csv`：源码版本边界、成绩来源与文件哈希。
- `ANALYSIS.md`：分类和浅层解读。

N05 指定的 V12 返回 403，`deploy/` 只代表可取得的 latest fallback，不用于冒充 V12，也未推送。

- 本机 cell15 LR54/LR115 诊断与完整性边界见 [本机报告](local-assessment/REPORT.md)；增加的五组 prompt 分组切分敏感性见 [LR54/LR115 敏感性报告](local-assessment/LR_FEATURE_GROUP_SENSITIVITY.md)。这些是局部校准头结果，不是 N05 全模型评分。
