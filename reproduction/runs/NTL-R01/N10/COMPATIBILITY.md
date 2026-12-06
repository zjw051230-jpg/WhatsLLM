# N10 兼容部署包

此包已提交 Kaggle v1（私有），当前状态 `COMPLETE`。原作者原件位于 `original/`，部署文件位于 `deploy-compat/`。

- 原 Notebook SHA-256：`4548fd995a2344f59b5c77a0012bc9d76f018898e238a25ec2361943177f2402`
- 部署 Notebook SHA-256：`f47433285119d8fb0b1e1987ce63c96405e1a1dbd3174f0fbf81c65684f2a53b`
- 变更源码单元格：[2, 21, 33]
- 私有 slug：`zhangjiaweii/ntl-r01-n10-compat`
- 调整内容：metadata 中补入三个可访问 GLM 数据源并移除空项；兼容单元映射旧镜像路径到已列出的 `jinghengwu` 分片目录，并显式解析其他附件路径，不改预测与后处理公式。
- 对 38 个单元格逐一比较后，仅单元格 `[2, 21, 33]` 有差异；把原始三个镜像 owner/slug 替换成 deployed `jinghengwu` owner/slug 后，所有单元格源码完全相同。因此部署包的代码改动限于附件路径/来源映射，模型权重、训练参数、融合和 Stage3 逻辑均未变。 对应的可复跑审计与 source/deploy hash 见 [compat-code-equivalence.json](local-assessment/compat-code-equivalence.json) 和 `local-assessment/audit_compat_code_diff.py`.
- 19 个 GLM-5.3 分片及 6 个 Flash 分片当前 API 文件名与源码预期匹配。旧镜像已无文件，内容和模型版本等价尚未证明。实际运行时源码会再检查文件精确字节数。
- 2026-12-06 08:14 CST：本人账号 slug 的 status 查询为 `QUEUED`，日志暂时为空；等待 Kaggle 会话槽位。
- 2026-12-06 08:29 CST：N10 相较 N08 唯一新增的 PB115 数据集 `lumibee/ntl-prefixb-full-115` 文件列表可访问，metadata license 为 CC0-1.0；4 个预期文件均列出，压缩包已下载到本地。具体形状、ID 对齐和 hash 见 `local-assessment/PB115_ASSET_VALIDATION.md`。远端 kernel 09:30 CST 查询仍为 `QUEUED`。本机 PB115 OOF 与同折对照已完成，见 `local-assessment/REPORT.md`。

- 2026-12-06 09:35 CST：只读刷新仍为 `QUEUED`；`kaggle kernels logs` 与 output 查询没有返回运行日志或产物。未重推、取消或改写当前 v1。
- 2026-12-06 09:40 CST：N10 仍为 `QUEUED`。另一个私有 N08 完整路径 rehearsal v1 也已入队；没有 N10 日志或输出。第三个 GPU kernel push 达到 Kaggle `Maximum batch GPU session count of 2 reached`，因此 N07 path-fix 候选仅保存在本地，未产生远端任务。
- 2026-12-06 09:46 CST：N10 完整路径 rehearsal 候选已在 `deploy-rehearsal/` 准备好，SHA `a4024427e90df944f62450c9f940f1973fc302d5a066829165ac9c569d82d51d`。只在 cell 3 插入 deterministic 200 条 train-text 查询，其它模型和预测单元不变；V1 最多覆盖 80 行，足以达到 50 行阈值。它会产生 NO_SCORE 运行证据。因 N10 v1 与 N08 rehearsal 已占满 Kaggle 两个 batch GPU session 槽，该包尚未推送。构建脚本和审计见 `local-assessment/prepare_fullpath_rehearsal.py`、`fullpath-rehearsal-package-audit.json`。
- 2026-12-06 09:56 CST：v1 仍 `QUEUED`、日志/输出仍为空；没有新的运行证据。full-path rehearsal 候选继续待 session slot，状态总表在 `../FULLPATH_REHEARSAL_QUEUE.csv`。

- 2026-12-06 10:43 CST：v1 转为 `COMPLETE`，日志与 Parquet 已下载。`FAST_COMMIT True` 产出 3 行固定 `gpt-5.5` 占位；单段 Flash GPU smoke 和 PB115 合成 smoke 完成。日志虽打印 Stage 3 smoke marker，源码审计确认该 fast 分支只测 Residual 有限值与 `fable_return` 长度，不覆盖 Stage 3 不变量；详见 [Kaggle v1 验收](kaggle-v1/VALIDATION.md) 与 [Stage 3 审计](POSTPROCESSING-AUDIT.md)。没有完整 N10 预测或评分。
