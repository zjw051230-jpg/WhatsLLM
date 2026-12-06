# NTL-R01 全路径 rehearsal 候选就绪核对

核对时间：2026-12-06 11:10 CST。读取本地 Notebook、metadata、package audit 和 `FULLPATH_REHEARSAL_QUEUE.csv`，确认下一批 Kaggle 私有运行可以直接使用哪些候选。未修改原 Notebook 或官方数据。

## 逐项启动门槛

对 N02/N03/N05/N06/N07/N08/N10 七个候选，逐项确认 metadata slug 与队列一致、Notebook SHA 与记录一致、设置为 private + GPU、V1 可选行数能达到 50 行最低门槛。七个候选的本地契约全部通过。完整 SHA 和远端状态见 [`FULLPATH_REHEARSAL_QUEUE.csv`](FULLPATH_REHEARSAL_QUEUE.csv)。

| 目标 | 候选规模 | V1 最大覆盖 | 理论最大选中数 | 当前状态 | 限制 |
|---|---:|---:|---:|---|---|
| N02 | 200 | 40% | 80 | 待推送 | 仅运行链路演练，NO_SCORE |
| N03 | 200 | 40% | 80 | 待推送 | 仅运行链路演练，NO_SCORE |
| N05 | 200 | 40% | 80 | 待推送 | 目标历史 V12 是 403；此候选只能代表 latest fallback，NO_SCORE |
| N06 | 400 | 15% | 60 | 待推送 | 200 行旧稿最多 30 行，低于 50 行门槛；必须用 400 行版本，NO_SCORE |
| N07 | 200 | 30% | 60 | `QUEUED` | 同时做 namespaced 路径修复；远端源码回拉 403，但本地 SHA 已留存，NO_SCORE |
| N08 | 200 | 30% | 60 | `RUNNING`（11:54 首次确认；12:08 仍运行） | 源码回拉确认 cell 10=200、其余单元一致；普通日志尚空；NO_SCORE |
| N10 | 200 | 40% | 80 | 候选就绪，待空位 | 兼容 v1 只跑 FAST_COMMIT；完整路径仍未启动，NO_SCORE |

N09 的 `deploy-eos-audit/` 不是全路径 rehearsal：它只在三行无标签公开样例上新增 EOS 诊断，SHA `c469b6333c4894167be35b8caff92f1f924719cd4b1baa23ed0a2bd10e2fc38e`。N01 的目标 V22 与 N04 的目标 V52 不能当作 latest fallback；均没有可推送的已审计完整路径候选，分别受历史附件/版本 403 和模型输入可用性限制。

## 入队与验收顺序

目前 N08 正在运行、N07 仍排队，两者占用提交批次位。保留已有任务，不取消、不用新版本覆盖。任一任务终止并释放一个位后，优先提交 N10 的已准备候选，再依据 N07/N08 结果决定 N02/N03/N05/N06 的先后；每次只提交一个新版本，然后核验远端版本和源码/日志。

表中的 60/80 是 `max-cover × query_rows` 的上限，不是 V1 的实际入选承诺。运行时还会根据 token 长度和预算再过滤；必须从运行日志和 `v1/report.json` 核验 `status=applied` 且实际选中至少 50 行，才能说似然阶段确实跑过。若实际不足 50 行，Notebook 会回退 Stage 1，不能通过 full-path gate。

所有 200/400 行查询都来自官方训练文本，预拟合资产也可能见过这些行。它们只用来确认 Stage 1/2/3 控制流、资源挂载、输出结构和运行时间；即使流程跑完也标为 `NO_SCORE`。可评分结论仍要依赖泄漏安全 OOF/独立留出集或 Kaggle 正式隐藏评分。
