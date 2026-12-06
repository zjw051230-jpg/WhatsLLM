# N02 / N03 Kaggle GPU 任务排队调查

调查时间：2026-12-06 04:29（Asia/Shanghai，约 2026-12-05 20:29 UTC）。只读检查；未取消、重推、重启或修改任何远端任务。

## 任务身份与平台返回

| 目标 | Kaggle kernel | 本地记录的版本 | `kernels list` 的 `lastRunTime` (UTC) | 约排队时长* | 最近状态 |
|---|---|---:|---|---:|---|
| N02 | `zhangjiaweii/ntl-r01-n02-repro` | v1，kernel id `149869539` | 2026-12-05 20:06:14.340 | 22 分 53 秒 | `QUEUED` |
| N03 | `zhangjiaweii/ntl-r01-n03-repro` | v1，kernel id `149870257` | 2026-12-05 20:10:42.370 | 18 分 25 秒 | `QUEUED` |

\* 时长按 `lastRunTime` 到最近一次查询时刻 20:29:07 UTC 估算；Kaggle API 没有向本次调用返回独立的 `queued_at`，所以这是近似值，不是平台确认的精确排队计时。

- 在 20:27:55 和 20:29:07 UTC 两次查询中，两个 kernel 均为 `KernelWorkerStatus.QUEUED`，状态未变。
- Python Kaggle API 返回 `status=QUEUED`、`failureMessage=null`，没有队列位置、区域、调度器原因或预计启动时间。
- `kaggle kernels logs` 对两个 kernel 均退出码 0，但日志正文为空。`kaggle kernels files` 对两者都返回空列表 `[]`；尚无 session 输出文件证据。
- `kaggle quota --format json` 显示 GPU `used=0.00h`、`remaining=30.00h`、刷新时间 `2026-12-12T00:00:00`；TPU 也未使用。当前证据不支持 GPU 小时配额耗尽。
- Kaggle CLI 为 2.2.4，并提示有更新版本；状态、日志、输出和配额读取均成功。没有证据表明本次 CLI 过时警告导致排队。

## 可能原因与证据强度

1. **GPU 资源或调度队列拥堵：中等可能。** 两个任务都请求 `NvidiaTeslaT4`，当前状态仅为 `QUEUED`。Kaggle Notebook 文档说明免费 GPU 供给有限，繁忙时会进入队列（[Kaggle Notebooks 文档](https://www.kaggle.com/docs/notebooks)）。Kaggle Staff 在此前一则公开讨论中也提到当时的用户 session 多于机器、队列增长，并报告了一个区域的数据集服务故障（[Kaggle 讨论](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/discussion/743927)）。那是历史事件，只能说明这些故障类型确实出现过，不能证明本次属于同一事件。
2. **账号并发限制或分配策略：可能但无直接证据。** 两个同账号、同 GPU 型号的任务同时排队；API 没有暴露并发限制、配额槽位或队列位置，无法区分账号限制与全局机器不足。
3. **输入挂载/资源准备拥堵：可能但无本次日志证据。** N02 metadata 引用 29 个 dataset、10 个上游 Notebook 和 9 个模型；N03 引用 27 个 dataset、10 个上游 Notebook 和 9 个模型。大量依赖在任务启动后可能需要准备，但目前没有 mount 日志或错误，不能把 `QUEUED` 归因于附件问题。
4. **GPU 小时额度耗尽：当前不支持。** 剩余 30.00 小时且已用 0.00 小时；但这项统计不能证明并发会话容量或调度资源可用。
5. **代码或 kernel 配置错误：暂无证据。** 远端 kernel 已存在并可查，状态接口没有 `failureMessage`，但没有开始日志或输出。只有任务进入运行并返回错误后，才可判断输入配置/代码问题。

Kaggle MCP 的 session-status 文档只列出状态枚举（包括 `QUEUED`、`RUNNING`、`COMPLETE`、`ERROR` 等），本次接口也未给出排队原因或 ETA（[Kaggle MCP 文档](https://www.kaggle.com/docs/mcp)）。因此目前只能确认“排队中”，无法从平台回执确认根因。

## 下一步建议

保持两个任务不变；间隔 30–60 分钟只读查询一次 status、logs 和输出文件。如果状态转为 `RUNNING`，记录首条日志；若转为 `ERROR`，保存平台错误/日志后再做失败分析。持续排队超过约 1 小时仍没有日志或状态变化时，可考虑通过 Kaggle 支持渠道询问队列情况。不要因慢队列重复推送或取消后重跑。

## 后续监控记录

- 2026-12-06 04:52（Asia/Shanghai）再次查询，N02 与 N03 仍为 `KernelWorkerStatus.QUEUED`。
- 两份 Kernel 的输出文件列表仍为空。CLI GPU 配额显示本周已用 0 小时、余 30 小时，额度充足但没有得到调度。
- 本轮未取消、重推、重启或更改远端 Notebook。

- 2026-12-06 05:00（Asia/Shanghai，2026-12-05 21:00 UTC）再查：N02、N03 仍为 `QUEUED`；CLI GPU 配额仍为已用 `0.00h`、剩余 `30.00h`，两个任务的日志与输出文件仍为空。两份部署元数据均确认 `enable_gpu=true`、`enable_internet=false`，所以这确实是 GPU Notebook 排队，并非 CPU 任务；但平台尚未分配 GPU，也没有产生 GPU 小时消耗。远端任务保持原样。

- 2026-12-06 05:02（Asia/Shanghai，2026-12-05 21:02 UTC）再查：两个 kernel 仍为 `QUEUED`，GPU 用量仍为 `0.00h`、余量 `30.00h`，输出列表为空。未对远端任务做重推或取消。

- 2026-12-06 05:05（Asia/Shanghai，2026-12-05 21:05 UTC）再查：N02/N03 状态仍为 `QUEUED`；两边日志和文件列表无内容；GPU 已用 `0.00h`、余量 `30.00h`。目前没有可证明已释放的 GPU 槽位，不推送第三个 GPU Notebook，以免重复触发平台的并发拒绝。

- 2026-12-06 06:09（Asia/Shanghai，2026-12-05 22:09 UTC）再查：N02/N03 仍为 `QUEUED`，GPU 用量 `0.00h`、剩余 `30.00h`。这期间已在 M3 Max MPS 上独立推进 N09，并完成两套 LoRA 公开样例融合与 SVC 五折 OOF；远端排队任务未取消或改动。

- 2026-12-06 06:21（Asia/Shanghai，2026-12-05 22:21 UTC）再次检查：N02 与 N03 均为 `QUEUED`；CLI GPU 配额为已用 `0.00h`、剩余 `30.00h`；两边文件列表和日志仍为空。队列状态说明 GPU 尚未分配，当前没有 GPU 小时消耗。未取消、重推或修改任务。
- 2026-12-06 06:28（Asia/Shanghai，2026-12-05 22:28 UTC）再查：N02/N03 继续 `QUEUED`，GPU 已用 `0.00h`、余 `30.00h`；日志和文件列表仍为空。两个任务尚未开始 GPU 推理，未对它们做更改。
- 2026-12-06 06:33（Asia/Shanghai，2026-12-05 22:33 UTC）再查：N02/N03 仍为 `QUEUED`，GPU 已用 `0.00h`、余 `30.00h`；日志和文件列表仍为空。未取消、重推或更改任务。
- 2026-12-06 06:58（Asia/Shanghai）再查：N02/N03 仍为 `QUEUED`，GPU 已用 `0.00h`、剩余 `30.00h`。重新读取两份 Kernel 输出均无可下载文件；队列任务没有启动。此间完成 N02 NTL666 cache 本机重组与 `core_votes` 组件验证；未改动、取消或重推远端任务。
- 2026-12-06 07:14（Asia/Shanghai）再查：`kaggle kernels status` 返回 N02 与 N03 均为 `QUEUED`。分别读取输出列表均无文件，GPU 配额仍已用 `0.00h`、剩余 `30.00h`（12 月 12 日刷新）。CLI 仅提示本地版本 2.2.4 比最新 2.2.5 旧；状态与输出查询成功，这个提示不能解释排队。没有取消、重推或修改远端任务。
- 2026-12-06 07:20（Asia/Shanghai）再次查询：N02/N03 仍为 `QUEUED`，两份输出读取均无新增文件，GPU 配额仍 `0.00h/30.00h`、TPU `0.00h/20.00h`。没有远端运行日志或推理产物；未取消、重推或修改任何 Kaggle 任务。
- 2026-12-06 07:32（Asia/Shanghai）再查：N02 与 N03 都仍为 `QUEUED`；两份输出列表无文件、GPU 用量仍为 `0.00h`，余 `30.00h`。仍没有远端开始日志或预测文件；只读监控，没有取消、重推或修改任务。
- 2026-12-06 07:33（Asia/Shanghai）状态 sweep：N02/N03 仍 `QUEUED`。N01/N04 有本地未推送记录；N05/N06/N07/N08/N10 的 status 接口返回 `kernels.get` permission denied，当前 `kernels list --mine` 仅显示 N02/N03 两个本批次近期任务。这些权限回执不能判定其余 slug 的远端状态，故不据此标为失败或已运行。
- 2026-12-06 07:37（Asia/Shanghai）再查：N02/N03 仍 `QUEUED`；输出列表无文件；GPU 已用 `0.00h`、余 `30.00h`，TPU 已用 `0.00h`、余 `20.00h`。没有新日志或预测产物。
- 2026-12-06 07:39（Asia/Shanghai）检查 status、logs、输出与本账号 kernel 列表：N02/N03 仍 `QUEUED`，logs 正文为空、输出无文件；账号列表仅见这两份本批次新任务。以各自 `lastRunTime` 粗估约排队 3.5 小时；Kaggle 未提供 queued_at，因此不能把它当平台精确排队时长。GPU/TPU 用量仍为 0.00h。
- 2026-12-06 07:47（Asia/Shanghai）再次检查 `status`、`logs`、`files` 和 quota：N02/N03 仍为 `QUEUED`；两者 logs 正文及输出列表为空；GPU 为 `0.00/30.00h`、TPU 为 `0.00/20.00h`。没有观察到任务开始或新产物，未取消、重推、重启或修改远端 Notebook。
- 2026-12-06 07:53（Asia/Shanghai）状态有变化：N02 转为 `RUNNING`，N03 仍 `QUEUED`；GPU 已用 `0.04/30.00h`，TPU `0.00/20.00h`。本次 status/logs/files 查询时两边日志正文与输出列表仍为空；继续等 N02 首条运行日志或输出，不作重推/取消/修改。
- 2026-12-06 07:54（Asia/Shanghai）N03 也转为 `RUNNING`，N02 仍 `RUNNING`；GPU 已用 `0.07/30.00h`。分别查询日志和输出时均未见正文/文件；继续只读跟踪两条任务。
- 2026-12-06 07:55（Asia/Shanghai）N03 转为 `COMPLETE`。下载其 v1 输出后核验 `variant-proof.json` 为 3 行 `visible_preview=true`；47 个挂载和 25 个 GLM 分片名称可见，但输出仍为 FAST_COMMIT 预览。提交 parquet 与本机预览的 `id/model` 逐行相同。N02 仍运行中。
- 2026-12-06 07:58（Asia/Shanghai）N02 仍 `RUNNING`，GPU 累计用量 `0.12/30.00h`；本次 logs/files 仍无正文或输出。N03 已完成的预览产物、证明文件和日志已保存在 `N03/kaggle-v1/output/`，完整 N03 仍未执行 GLM likelihood。
- 2026-12-06 07:59（Asia/Shanghai）N02 转为 `COMPLETE`。日志到 407.97 秒，确认 FAST_COMMIT、双 T4 单个 Flash 段 smoke、PB115 synthetic-likelihood 和 Stage3 合成 smoke；最终 `submission.parquet` 三行均为 `gpt-5.5`，与本机占位值逐行一致。输出与诊断已保存在 `N02/kaggle-v1/output/`；完整 25 段推理及评分未发生。GPU 总用量 `0.12/30.00h`。
