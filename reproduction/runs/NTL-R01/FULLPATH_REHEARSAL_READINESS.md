# NTL-R01 全路径 rehearsal 候选就绪核对

核对时间：2026-12-06 11:10 CST。读取本地 Notebook、metadata、package audit 和 `FULLPATH_REHEARSAL_QUEUE.csv`，确认下一批 Kaggle 私有运行可以直接使用哪些候选。未修改原 Notebook 或官方数据。

状态快照最后更新：2026-12-06 18:02 CST。N07 与 N08 compfix 已 `COMPLETE / PASS / NO_SCORE`；N10 仍 `RUNNING`；N02 full-path v1 从 `QUEUED` 转为 `RUNNING`，首次确认 18:02。当前两项占用两个批次 GPU 槽。N02 与 N10 的 18:02 logs/output 快照均为空；最近可核验 GPU 配额仍是 15:05 的 `4.88/30.00h`，CLI 当前无可用 quota 查询。

## 逐项启动门槛

对 N02/N03/N05/N06/N07/N08/N10 七个初始候选，逐项确认 metadata slug 与队列一致、Notebook SHA 与记录一致、设置为 private + GPU、V1 可选行数能达到 50 行最低门槛。之后补充的 N08 compfix 也单独通过源码与 metadata 检查并已启动。完整 SHA 和远端状态见 [`FULLPATH_REHEARSAL_QUEUE.csv`](FULLPATH_REHEARSAL_QUEUE.csv)。

| 目标 | 候选规模 | V1 最大覆盖 | 理论最大选中数 | 当前状态 | 限制 |
|---|---:|---:|---:|---|---|
| N02 | 200 | 40% | 80 | `RUNNING`（18:02 首次确认） | v1 已推；日志/输出快照暂空；仅运行链路演练，NO_SCORE |
| N03 | 200 | 40% | 80 | 待推送 | 仅运行链路演练，NO_SCORE |
| N05 | 200 | 40% | 80 | 待推送 | 目标历史 V12 是 403；此候选只能代表 latest fallback，NO_SCORE |
| N06 | 400 | 15% | 60 | 待推送 | 200 行旧稿最多 30 行，低于 50 行门槛；必须用 400 行版本，NO_SCORE |
| N07 | 200 | 30% | 60 | `COMPLETE`（15:32 CST） | S10/V1/output/parity 全通过；V1 实际 60/200，NO_SCORE，详见 N07 验收报告 |
| N08 | 200 | 30% | 60 | `COMPLETE`（13:33 CST） | 原运行 comp_stack 权重 0.15 因 config-only 路径失败并跳过；NO_SCORE |
| N08 compfix | 200 | 30% | 60 | `COMPLETE / PASS / NO_SCORE`（17:49 CST；7,989 秒） | `comp_stack` 退出 0、有限 200×18 logits；远端源码与本地候选一致；完整证据见 N08 compfix 验收报告 |
| N10 | 200 | 40% | 80 | `RUNNING`（13:36 首次确认；18:02 刷新） | 私有 full-path v1；18:02 logs/output 快照为空，等待终态 |

N09 的 `deploy-eos-audit/` 不是全路径 rehearsal：它只在三行无标签公开样例上新增 EOS 诊断，SHA `c469b6333c4894167be35b8caff92f1f924719cd4b1baa23ed0a2bd10e2fc38e`。N01 的目标 V22 与 N04 的目标 V52 不能当作 latest fallback；均没有可推送的已审计完整路径候选，分别受历史附件/版本 403 和模型输入可用性限制。

## 入队与验收顺序

N07 与 N08 compfix 已完成验收。N02 与 N10 当前均 `RUNNING`，两个批次 GPU 槽已满；不再推送候选，等任一终态释放槽位后再继续。

表中的 60/80 是 `max-cover × query_rows` 的上限，不是 V1 的实际入选承诺。运行时还会根据 token 长度和预算再过滤；必须从运行日志和 `v1/report.json` 核验 `status=applied` 且实际选中至少 50 行，才能说似然阶段确实跑过。若实际不足 50 行，Notebook 会回退 Stage 1，不能通过 full-path gate。

所有 200/400 行查询都来自官方训练文本，预拟合资产也可能见过这些行。它们只用来确认 Stage 1/2/3 控制流、资源挂载、输出结构和运行时间；即使流程跑完也标为 `NO_SCORE`。可评分结论仍要依赖泄漏安全 OOF/独立留出集或 Kaggle 正式隐藏评分。

## 2026-12-06 13:50 CST 本地候选复核

- Kaggle 只读状态：N07、N10 均仍 `RUNNING`；两份普通日志查询为空，暂无阶段遥测。
- 重新核对 N02/N03/N05/N06 未提交候选的 notebook SHA、metadata slug 与 `private=true`/`GPU=true`：均与各自 package audit 一致。N02/N03/N05 为 200 行、V1 `max-cover=0.40`（容量上限 80）；N06 只有 400 行版能通过 50 行门槛（`max-cover=0.15`，容量 60）。N05 仍只代表 latest fallback，目标历史 V12 受 403 阻塞。
- N08 checkpoint 修复副本已本地通过 Python 语法、预期 cell diff、config-only decoy 跳过、带权重目录选择、显式 B8 选择和 `comp_w=0.15` 保留检查；SHA 与审计文件一致。当前 N07/N10 占满两个 batch 会话位，尚未推送。
- 14:05 CST 补充：N08 compfix 包已保留原 checkpoint glob 排序，并仅增加 weight-file 筛选和 B8 路径固定；最终本地候选 SHA `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`。
- 14:15 CST 补充：N07/N10 状态和空日志已复核；N08 工件验收、compfix 路径模拟均在 M3 Max 的 N09 MPS Python 环境复跑通过。该工作区本机没有 CUDA，完整 CUDA rehearsal 仍由 Kaggle T4 承担；N09 另有已经完成的 MPS 全融合记录。N10 活跃候选执行参数的 `comp_w=0.0` 与说明中的 `0.15` 不一致，详见 N10 README。
- 14:20 CST 补充：N02/N03/N05 与 N06 的 400 行 rehearsal 候选 SHA 均匹配各自 package audit，metadata 全为 Private + NvidiaTeslaT4 且 `pushed=false`；N06 200 行旧草案不满足最小 V1 覆盖数，不会误推。N07/N10 的 `kernels output` 尚未开放运行中工件。
- 14:23 CST 补充：配额接口首次显示 GPU `3.48/30.00h` 已用、`26.52h` 剩余；这能确认账户 GPU 时长已开始计入，但不能拆分至 N07/N10 单项。两者仍无 logs/output 文件。
- 14:29 CST 补充：配额升至 GPU `3.67/30.00h` 已用；N07/N10 仍运行、无日志/输出文件。未推断模型阶段或单项 GPU 用量。
- 14:40 CST 补充：N07/N10 运行约 59/64 分钟仍无 logs/output，配额 `4.04/30.00h`。N07 路径 82 项 manifest dry-run 全命中；N10 路径标准化后所有 cell source 与本地目标代码一致。
- 14:51 CST 补充：N07/N10 仍为 `RUNNING`，从首次观察约已运行 70/75 分钟；两份 `kernels logs` 查询没有正文。账户配额 `4.43/30h` 已用、`25.57h` 剩余；配额为账户汇总，不能分摊到这两个 kernel。两槽仍被占用，N08 compfix 未推送。
- 14:55 CST 补充：N07/N10 状态仍为 `RUNNING`，约运行 74/79 分钟；账户配额 `4.53/30h` 已用、`25.47h` 剩余。没有阶段日志或状态变化；N08 compfix 继续等槽位。
- 15:05 CST 补充：N07/N10 仍 `RUNNING`（约 84/89 分钟），15:03 的 logs 和 output 查询没有正文/文件；账户 GPU 配额 `4.88/30.00h` 已用、`25.12h` 剩余。当前耗时接近 N08 已完成运行的 5,693 秒；到达该时长仍只作为对照，不据此推断卡死或成功。两个运行槽仍占用。
- 15:17 CST 补充：N07/N10 仍 `RUNNING`（约 96/101 分钟），15:15 的普通 logs 查询仍无正文。最近一次可核验 GPU 配额是 15:05 的 `4.88/30.00h`；当前 Kaggle CLI 没有 quota 子命令，未将 usage error 当成配额数据。无阶段证据，不重推或取消候选。
- 15:20 CST 补充：15:19 再查 N07/N10 仍为 `RUNNING`（约 98/103 分钟），普通 logs 仍无正文；未观察到终态或可验收工件。最近一次可核验账户 GPU 配额仍是 15:05 的 `4.88/30.00h`。保持运行并等待，不从静默日志推断卡死。
- 15:24 CST 补充：15:22 查询 N07/N10 仍为 `RUNNING`（约 101/106 分钟），logs 与 output 查询仍无文件；N07、N10 rehearsal 继续占用两个 GPU 槽。配额最新可核验读数不变；不据此推断执行阶段或单项 GPU 小时。
- 15:34 CST 补充：N07 full-path v1 已完成验收，总运行约 6,778 秒；V1 `applied` 60/200，Flash/GLM 各处理 60，输出契约及 Q8V5/LL8V5 双/单卡 parity 通过，标 `PASS / NO_SCORE`。N08 compfix v1 于 15:34 推送并首次显示 `RUNNING`，N10 仍 `RUNNING`；两个槽位占满。
- 15:40 CST 补充：15:39 复查 N08 compfix 与 N10 均仍 `RUNNING`，普通 logs 和 output 查询均无文件；N10 从首次观察起约 124 分钟，N08 compfix 约 6 分钟。未发现失败信号或可验收阶段产物，继续保留两个运行。
- 15:50 CST 补充：15:49 复查 N08 compfix 与 N10 状态仍为 `RUNNING`，logs 仍空。N10 已运行约 133 分钟；N08 compfix 约 15 分钟。没有终态、失败信号或新输出，继续等待并保留两个任务。
- 16:00 CST 补充：15:59 复查 N08 compfix 与 N10 仍为 `RUNNING`，普通 logs 无正文；15:57 的 output 查询无文件。运行时约 26/144 分钟，未发现失败信号或阶段工件。
- 16:11 CST 补充：16:11 状态查询 N08 compfix 与 N10 仍为 `RUNNING`；16:08 普通 logs 无正文，16:05 output 快照目录为空。距首次观测约 37/155 分钟；没有可用阶段遥测，不能从运行时或空日志推断卡住，继续等待终态。
- 16:20 CST 补充：16:20 状态查询二者仍 `RUNNING`；16:16 logs 和 output 均为空，距首次观测约 46/164 分钟。新增 N08 compfix 专用验收脚本，严格要求实际 comp_stack 成功产出有限 200×18 logits、未被主推理跳过，并通过 V1/最终输出门槛；脚本已语法编译通过，终态后再运行。
- 16:25 CST 补充：16:25 状态查询 N08 compfix 与 N10 仍 `RUNNING`；16:22 logs 和 output 均无内容。验收器针对本地 compfix 候选复核到 SHA `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`，源码实际保留 `--comp_w 0.15`；暂无远端文件验证该权重已执行。
- 16:30 CST 补充：16:30 状态查询两项仍 `RUNNING`；16:28 logs 无正文、output 目录无文件，运行约 56/174 分钟。暂无可读阶段信息或失败信号，不重推、不取消，继续保留现有会话。
- 16:36 CST 补充：16:36 状态仍 `RUNNING`；16:33 logs/output 无正文和文件，运行约 62/180 分钟。N10 源码阅读确认其实际 Stage 1 为五个 LoRA backbone + DeBERTa + Native Q8 + GSQ，Stage 2 使用 GLM V1；活跃命令的 complementary stack 权重为 0.0，此边界已记在 N10 README。
- 16:40 CST 补充：16:40 查询 N08 compfix、N10 仍 `RUNNING`，普通 logs 无正文；16:38 output 无文件，运行约 66/184 分钟。已有 N07/N08 full-path 成功运行约 113/95 分钟可作耗时参考，但不据此判断当前任务失败；继续等终态。
- 16:50 CST 补充：16:50 查询 N08 compfix、N10 仍 `RUNNING`；同一时点 logs 无正文、output 无文件，运行约 76/194 分钟。暂无阶段遥测或可判定的失败信号，保持任务运行并继续等待。
- 17:00 CST 补充：17:00 状态仍为 `RUNNING`；16:59 logs 和 output 均空，距首次观测约 86/204 分钟。现有接口仍不给阶段遥测，尚无明确失败信号，继续保留两个运行。
- 17:10 CST 补充：17:10 状态查询 N08 compfix、N10 仍 `RUNNING`；17:09 logs 和 output 仍无内容，已运行约 96/214 分钟。无阶段证据或明确失败状态，继续等待。
- 17:20 CST 补充：17:20 状态查询仍为 `RUNNING`；logs 无正文、output 无文件；距首次观测约 106/224 分钟。未获阶段遥测或失败信号，继续等待终态。
- 17:30 CST 补充：17:30 状态查询两项仍 `RUNNING`；logs/output 均无内容，运行约 116/234 分钟。暂无新证据，保留会话继续等待。
- 17:40 CST 补充：17:40 查询仍为 `RUNNING`；logs 和 output 无正文/文件，运行约 126/244 分钟。平台暂未给可用阶段遥测，继续保留两个任务。
- 17:55 CST 补充：N08 compfix 于 17:49 首次观测 `COMPLETE`，全 Notebook 7,989 秒；验收器所有门槛通过，`comp_stack` 成功生成有限 200×18 logits，V1 60/60、Stage3 与最终输出均完成；远端 Notebook cell source 与 SHA 审计候选相符。和原失败版本在同一 200 ID 上比较，Stage1/V1/final Parquet SHA 均完全相同，硬标签变化均为 0，不据此判定准确率或概率无变化。N02 full-path 候选于 17:54 推送 v1，状态 `QUEUED`；N10 于 17:53 仍 `RUNNING`，17:49 logs/output 空。结果与复核位置见 N08 compfix 验收报告、`compfix-validation.json`、`compfix-vs-baseline.json`。
- 18:02 CST 补充：N02 full-path v1 已从 `QUEUED` 转为 `RUNNING`；N10 仍为 `RUNNING`。N02/N10 于 18:02 查询的普通日志与 output 快照均无内容，当前只能确认状态转变，不能判断具体模型阶段。两个批次 GPU 槽已占满，等待终态后继续。
