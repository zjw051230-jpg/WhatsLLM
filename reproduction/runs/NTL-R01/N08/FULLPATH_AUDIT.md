# N08 完整路径触发与评分边界

审计时间：2026-12-06（Asia/Shanghai）。依据原始 Notebook、私有 Kaggle v1 日志/输出及本地 Kaggle 竞赛代码约定做静态核查；没有改部署包、推送或正式提交。

## 已确认的入口

- 原件 `original/name-that-llm-sibling-odds.ipynb` 的 cell 10 设定 `FAST_COMMIT = (KAGGLE_IS_COMPETITION_RERUN is None) and (test 行数 < 50)`。在 Kaggle 评分重跑环境，该变量存在，因而走完整 Stage 1；作者显式注释“scoring rerun never takes the fast path”。
- 同一 cell 提供提交期 rehearsal：把 `V1_REHEARSAL_N` 设为正数后，它把官方 `train.csv` 的固定随机样本写作临时 `test.csv`，指向这个临时目录并强制 `FAST_COMMIT=False`。默认值为 0。此开关不重训或修改预测模型，只替换推理输入，用于排演耗时/输出路径。
- Stage 1 在 cell 39 调用 `infer.py`，以六个读者、适配器、Native Q8、GSQ 和 Sinkhorn 生成预测、全行 logits。Stage 2 在 cell 48 调用 `v1_stage.py`；Stage 3 在 cell 52 对 logits 和预测应用 sibling residual / typography 规则。Stage 2 自带最少 50 行门槛，且默认最多覆盖测试集 30%；所以 rehearsal 至少要 167 行（`ceil(50/0.30)`）才可能选中 50 行。只设 50 行会因最多选 15 行而 `fallback_s10`。实际仍会受 8.8 小时截止与前序 Stage 1 耗时影响。
- 完整路径可以覆盖输入的每个 ID；GLM/Flash 似然只处理按优先级和时间预算可完成的子集。作者给 Stage 1 7 小时、V1 总截止 8.8 小时，并将环境描述为双 T4。实际耗时需看真实完整运行日志。

## Kaggle v1 已经验证的部分

- N08 私有 v1 为 `COMPLETE`，运行约 467 秒。35 个数据/Kernel 来源、9 个模型均通过挂载检查；25 个 GLM 分段及 runner/runtime 的存在和 SHA 检查通过。
- 远端只对 Flash 的 `[0,8)` 段、3 条可见测试文本做了双 CUDA 设备 smoke（加载 177 秒、计算 3.3 秒）。最终三条 `gpt-5.5` 输出来自 FAST_COMMIT 占位，PB115、完整 Stage 1、全 25 段似然和 Stage 3 均未执行。结果文件与验收细节见 [Kaggle v1 验收](kaggle-v1/VALIDATION.md)。
- 因此远端输入和首段 GPU 可运行已证实；全量读者及分段推理尚未证实。现有挂载清单没有指出 N08 继续前必须修附件。

## 可做的两类私有验证

1. **跑完整路径 rehearsal。** 在单独的部署副本中只把 `V1_REHEARSAL_N` 从 0 改为至少 167（建议 200，给运行时间预算留余量），再推送一个新的私有版本。这样保留模型、权重和融合逻辑，触发 Stage 1、Stage 2 与 Stage 3，能够收集真实阶段日志、V1 报告和运行时间。由于 rehearsal 样本直接来自官方训练集，且预拟合权重/外部语料可能见过相同行，不能用 rehearsal 预测计算验证分数，也不能与原测试集预测混为一谈。167 行只是 30% 覆盖上限与 50 行门槛的数学下界，不保证剩余时限内一定会运行 50 行似然。
2. **跑真实可见测试的 Stage 1/Stage 3。** 在另一个部署副本中显式走非 FAST_COMMIT 分支并让数据仍指向官方 `test.csv`，可以为这 3 条真实可见 ID 生成原始读者预测。`v1_stage.py` 的默认 `--min-texts=50` 会使三行不足以做完整 GLM 融合，通常只能保留 Stage 1 输出；且 3 行没有标签，无法评分。为测试人造重复行达到 50 不会产生可信 GLM 评分，还会改变测试集合与行级平衡上下文，不建议这样做。

两类私有运行都会消耗 GPU 时间；任何新版本都应保留独立 slug/version 与本地部署副本，不覆盖 `original/` 和已验收 v1 证据。首选先用至少 167 行 rehearsal 证明完整控制流与阶段日志，再决定是否为正式竞赛评分重跑投入更长时段。

## 可信评分边界

- Notebook 的作者说明：隐藏测试约 4,000 条、prompt 与训练集不重叠，评估应按 `prompt_id` 分组。可见测试只有 3 行且无标签，所以本地或 private kernel 本身不能提供可信分数。
- rehearsal 直接抽取 2,699 条官方训练文本作为查询；用它报告准确率会产生训练重叠偏差。即使把 50 行随机切出来，独立 SVC/LR 等头或预拟合 NTL666 缓存仍可能含这些样本，除非做逐项数据谱系审计与 fold-specific 重训，否则不能称为泄漏安全 OOF。
- 可信的完整 N08 分数需对未参与各基础权重/预拟合缓存训练的有标签 prompt 组执行折外推理，并逐折排除同组提示；当前附件是固定预拟合权重，没有证据表明其能按这些折重新生成。更现实的官方完整分数只能由 Kaggle scoring rerun 评估真实隐藏标签，但这属于正式竞赛提交流程，与私有 kernel 自测不同。

## 建议的下一步门槛

- 若目标是先让十份 Notebook 的推理代码真实跑通：给 N08 建立一个独立 rehearsal 版本，建议 `V1_REHEARSAL_N=200`，继续使用私有 Kaggle；验收要求 Stage 1 真实结束、`v1/report.json` 状态及 processed row 数可解释、Stage 3 写回完整 ID/标签有效的 Parquet，并保存 SHA、运行时和 GPU 证据。若 Stage 1 超时、GSQ/Native 子阶段退出或 V1 回退，按阶段定位后做受控修复。
- 只有以上 full-path 运行 PASS 后，才把 N08 标为“推理复现通过”；该 rehearsal 本身仍标记 `NO_SCORE`。公开 test score 另列为不可得；正式隐藏集分数需单独记录 Kaggle scorer 返回值，不能把 rehearsal 或公开三行预览当作分数。
- 在跑完整 rehearsal 前，不要再以 FAST_COMMIT 成功推断模型主路径可运行；也不建议通过重复行或改 V1 的 50 行阈值伪造 GLM 评分覆盖。

## 2026-12-06 09:40 CST 执行更新

- 已在 `deploy-rehearsal/` 构建独立私有包；只修改 cell 10 的 `V1_REHEARSAL_N = 0` 为 `200`，其余 55 个 cell 源码相同。代码和元数据 hash、变更审计在 [fullpath-rehearsal-package-audit.json](local-assessment/fullpath-rehearsal-package-audit.json)，构建脚本为 [prepare_fullpath_rehearsal.py](local-assessment/prepare_fullpath_rehearsal.py)。
- 已按用户授权推送 Kaggle 私有 kernel `zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200` v1。推送成功后从 Kaggle pull 回源 Notebook，确认除 cell 10 外其余所有 cell 源码与本地候选逐项相同，cell 10 为 200 行设置；pull 文件位于 `kaggle-v1/rehearsal-v1-remote/`。
- 最新只读状态为 `QUEUED`，尚无远端日志或推理产物。当前 `N08` rehearsal 与 `N10` v1 同时占据两个批次 GPU 会话位，因此 N07 path-fix 的第三次推送收到平台 `Maximum batch GPU session count of 2 reached`，没有创建远端任务。队列释放后再继续 N07 私有验证。
- N08 rehearsal 使用官方训练文本，验收只看 Stage 1/2/3 是否真实运行、输出 ID/标签与 `v1/report.json`；绝不从这些行计算可信分数。完整运行尚未开始，N08 仍未达到“完整推理通过”。

2026-12-06 09:56 CST 只读刷新：rehearsal v1 仍 `QUEUED`，logs/output 为空，没有新的阶段或 GPU 执行证据。

## 2026-12-06 11:54 CST 运行状态更新

`zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200` 首次确认状态为 `RUNNING`。普通 logs 查询仍为空，暂时没有来源预检、Stage 1、V1 实际处理行数、Stage 3 或 Parquet 产物证据；继续只读轮询。该 200 行 rehearsal 使用官方训练文本，仍标记 `NO_SCORE`。

## 2026-12-06 12:08 CST 状态复查

普通 `status` 查询仍显示 `RUNNING`；从 11:54 首次确认运行到本次复查约 14 分钟。`kaggle kernels logs` 仍未返回普通日志，因此目前没有挂载检查、Stage 1/2/3、预测文件或实际 GPU telemetry 证据。N07 full-path rehearsal 仍 `QUEUED`。未取消、重推或修改现有任务；收到终态后再下载输出并按 `v1/report.json` 的实际覆盖数验收。

## 2026-12-06 12:20 CST 状态复查

N08 已持续显示 `RUNNING` 约 26 分钟，普通日志仍为空。N07 从 10:43 推送后排队约 97 分钟，状态仍 `QUEUED`。目前没有实际 GPU 利用率、阶段日志或文件产物证据；维持两个已有任务，不重推/取消。N10 rehearsal 仍候选待槽位。

## 2026-12-06 12:30 CST 状态复查

N08 从 11:54 首次观察到 `RUNNING` 后已约 36 分钟，普通日志继续为空；N07 仍 `QUEUED`。没有实际 GPU 遥测，不能判断 N08 正在初始化还是跑模型阶段。保留原任务，待状态或日志变化后继续验收。

## 2026-12-06 12:40 CST 状态复查

N08 已连续约 46 分钟显示 `RUNNING`，普通日志仍未返回；N07 自 10:43 推送后排队约 117 分钟。标记为“进度不可观测”，不据此判失败或重启。没有阶段日志、输出工件或实际 GPU 利用率证据；等终态后下载并验收。

## 2026-12-06 12:50 CST 状态复查

N08 已连续约 56 分钟 `RUNNING`，普通日志仍为空；N07 排队约 127 分钟。两者没有终态失败信号，进度仍不可观测。终态后会立即下载并检查 `v1/report.json`、预测 Parquet 和各阶段日志；当前仍不把运行状态记为推理通过。

## 2026-12-06 13:00 CST 状态复查

N08 仍为 `RUNNING`，从首次观察算约 66 分钟，普通日志没有新记录；N07 仍为 `QUEUED`，等待约 137 分钟。没有可见阶段、错误或输出变化。维持已提交版本，等任务终态释放槽位后继续。

## 2026-12-06 13:10 CST 状态复查

N08 已 `RUNNING` 约 76 分钟，普通日志仍空；N07 排队约 147 分钟。没有实际 GPU 利用率或阶段遥测。保留任务，等终态后读取完整日志、报告和 Parquet；当前运行证据仍不足以判定通过或失败。

## 2026-12-06 13:20 CST 状态复查

N08 仍 `RUNNING`，约 86 分钟；普通日志仍未返回。N07 仍 `QUEUED`，约 157 分钟。当前只能确认 Kaggle worker 状态，没有错误、阶段日志或产物用于定位；继续保留原任务。

## 2026-12-06 13:34 CST：完整路径 rehearsal 终态

N08 rehearsal v1 已 `COMPLETE`。日志运行时 5,693 秒；35 个来源和 9 个模型均通过预检，主 Stage 1 200 行输出、V1 60/60 行 GLM likelihood、Stage 3 和最终 200 行 Parquet 均通过结构核验。V1 实际改变 5/60 入选行（全体 2.5%），Flash 与 GLM-5.3 用时 336.67/1,000.42 秒。样本是训练文本，仅为 `NO_SCORE`。

需要保留的完整性风险：可选 `comp_stack` 以权重 0.15 启动，却因递归选择了不含权重的 Qwen3 `base_config` 目录而失败；主推理跳过它并正常退出。因此主控制流 PASS、输出契约 PASS，但所有成员与完整原模型复现仍 `INCONCLUSIVE`。完整数据、SHA 和修复建议见 [rehearsal v1 验收](kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md)。N08 kernel 已终态并释放一个 Kaggle batch GPU 槽位，下一项应启动 N10 full-path rehearsal；N07 继续只读监控。
