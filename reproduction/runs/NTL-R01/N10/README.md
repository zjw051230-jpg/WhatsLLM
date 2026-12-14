# N10 Dual-SVC 残差修正

## 来源与版本

- 来源 https://www.kaggle.com/code/ozertuu/0-689-dual-svc-residual-refinement-apex
- 本次取得 latest，历史计分版本尚未锁定。作者声称的分数待核实。
- 原始文件 `0-689-dual-svc-residual-refinement-apex.ipynb`，SHA-256 `4548fd995a2344f59b5c77a0012bc9d76f018898e238a25ec2361943177f2402`。

## 浅层解读

作者描述多模型集成、PB115 的逻辑回归与 LightGBM 和 SVC 混合，再应用同系列及排版后处理。

## 状态与待核查

元数据有 3 个空数据集引用，源码引用的旧 GLM 镜像文件列表仅剩 README。

源码阅读为初步静态分析，依赖的确切版本、许可证和完整运行尚待核实。

源码位置索引（单元格编号从 0 开始）：2 建立挂载路径映射，3 设置预览开关，18 构造读出集成，31–34 计算 GLM 特征与 PB115 混合，36 完成后处理。代码明确引用旧镜像，缺失分片会阻断路径，实际启用情况需要运行日志验证。

## 当前状态

- 本人账号下的兼容 kernel zhangjiaweii/ntl-r01-n10-compat v1 已 `COMPLETE`；运行走 FAST_COMMIT，快速占位输出和单组件 smoke 已验收。完整路径状态见 [Kaggle v1 验收](kaggle-v1/VALIDATION.md)。
- Stage 3 的 FAST_COMMIT smoke 仅覆盖 Residual 有限值和 guard helper 形状，不运行真实后处理边界；合成逻辑审计见 [N10 Stage 3 审计](POSTPROCESSING-AUDIT.md)。
- PB115 数据附件已下载并完成数据契约验收；N10 原 LR+3-seed LightGBM+RBF-SVC PB115 头已完成 3 次五折 prompt-group OOF。相同折分下，N10 与 N03 旧 LR+LightGBM 头的 18 类 accuracy 几乎持平；GLM 二分类排序指标略好，但不足以说明完整 N10 增益。
- 本地 OOF、同折对比、数据 hash 与验证结果见 [N10 本机报告](local-assessment/REPORT.md)。
- 活跃 rehearsal 的代码参数审阅发现一处“说明与执行不一致”：Markdown 声称 complementary stack 以 `--comp_w 0.15` 融合，但当前 Stage1 实际命令传入 `--comp_w 0.0`；`infer.py` 仅在 `a.comp_w > 0` 时加载并融合 `comp_logit.npy`，Notebook 也没有启动 `comp_stack.py` 的子进程。因此本次 N10 rehearsal 的有效 Stage1 不包含这 16 个 complementary experts。该结论依据本地 `deploy-rehearsal` cell 18、21–23 的源码控制流；待远端日志回来后再核实执行路径。复核时间 2026-12-06 14:14 CST。
- 同一候选执行配置为五个 LoRA backbone、DeBERTa、Native Q8 share `0.40`、GSQ-27B share `0.0325`、Sinkhorn `0.30/0.35`；GLM V1 开启，200 行 rehearsal 的 `max-cover=0.40` 使第二阶段最多覆盖 80 行，并需实际报告确认至少 50 行完成。所有 rehearsal 预测仍为 NO_SCORE。
- 13:35 CST：已推送独立私有 full-path rehearsal v1 `zhangjiaweii/ntl-r01-n10-fullpath-rehearsal-200`，首次状态为 `RUNNING`。它基于已审计的 `deploy-compat`，仅新增 200 行官方训练文本 rehearsal 输入；训练样本不计分。远端阶段证据待运行结束后补录。


## 2026-12-06 19:35 live rehearsal update

N10 full-path kernel remains `RUNNING`. The streamed log confirms `FAST_COMMIT=False`, 200 query rows, all input mounts, 24,443 matched external rows, and NTL666 core votes loaded. Setup took 273 seconds. The optional Qwen semantic grouping subprocess failed its `torch.cuda.device_count() >= 1` assertion; the parent catches this and explicitly retains TF-IDF groups, so Stage1 continued into `q14v5`. The configured Qwen3-14B crop keeps 27 layers; the log shows the base checkpoint's higher layers as unused while loading the cropped config. No Stage1 completion marker or output artifacts had appeared at this check. This is a known optional-path deviation, not yet a failed run. The live log and snapshot are in [`live-snapshots/2026-12-06-1928/`](kaggle-v1/live-snapshots/2026-12-06-1928/).

## 2026-12-06 19:55 monitoring update

Read-only status remains `RUNNING`; N03 guarded rehearsal remains `QUEUED`. A fresh output query at 19:52 returned no files. The first local `kernels logs --follow` client ended after five reconnect failures with no new data; a second read-only stream replayed the existing log through the same q14v5 checkpoint-load report and showed no newer inference marker by 19:55. The remote status did not change, so this is a local telemetry gap rather than evidence of a kernel failure. Snapshot: [`progress-1955.json`](kaggle-v1/live-snapshots/2026-12-06-1928/progress-1955.json).

The job had been active for about 6 h 20 min at this check. Source review correction: cell 3 sets RUN_LIMIT_S=7h, then cell 23 passes it as --native_deadline and (minus 9,000 seconds) as --gsq_deadline; cell 22's outer runner streams Popen output and calls proc.wait() without a timeout. This is not a hard Stage1 cutoff. The run has no new observable telemetry and remains at risk from the overall Kaggle kernel limit. Do not restart or duplicate it. Also retain the known code deviation: --comp_w 0.0 means this candidate does not run the complementary stack described in the Markdown. The rehearsal remains NO_SCORE.

At 20:02 CST, status was still RUNNING; the read-only log client was reconnecting with no new inference marker, and the last output query (19:52) was empty. About 387 minutes had elapsed. The earlier interpretation compared this with 420 minutes as if it were a Stage1 budget; the source review correction above and progress-2002.json clarify that it is not a hard Stage1 timeout.

## 2026-12-06 20:12 monitoring and source correction

Read-only checks at 20:11 show N10 RUNNING, N03 QUEUED; ordinary N10 logs returned no text, the latest output query at 20:08 returned no files, and the last inference marker remains the 19:35 q14v5 checkpoint load (299/299 entries). About 397 minutes have elapsed since the 13:35 push. This is a long, telemetry-silent run with overall runtime risk; the 420-minute RUN_LIMIT_S is not an outer Stage1 timeout. The source sets it as a reference deadline for Native/GSQ paths, while the core subprocess runner has no timeout. The candidate also passes --comp_w 0.0, so the complementary stack is not active. Keep the remote run read-only; no duplicate has been submitted. See progress-2012.json.


## 2026-12-06 20:25 monitoring update

Fresh read-only Kaggle queries still show N10 RUNNING and N03 QUEUED. N10 ordinary logs returned no text, output retrieval completed with no files, and no new inference marker has appeared since q14v5 reached 299/299 entries at 19:35. About 410 minutes have elapsed since the 13:35 push. The 420-minute RUN_LIMIT_S is not a hard outer timeout for Stage1; overall Kaggle runtime remains the relevant upper bound. No restart or duplicate was issued. See progress-2025.json.


## 2026-12-06 20:27 source-level progress interpretation

A review of the pulled infer.py shows coarse L24 logging: the member start is logged before inference, but each adapter completion is logged only after that adapter's full featurize pass; there is no per-batch marker in this loop. The q14v5 configuration has six adapters and each pass processes the 200 rehearsal rows. Therefore the silence after the 19:35 q14v5 checkpoint load is compatible with a long adapter pass, but does not prove either ongoing healthy progress or a stall. Keep the status as RUNNING based on Kaggle's API and wait for a new marker or terminal status. See progress-2027.json.


## 2026-12-06 20:30 monitoring update

Fresh read-only queries show N10 RUNNING and N03 QUEUED. Ordinary logs are empty; output retrieval completed with no files. Last inference marker remains 19:35. About 415 minutes have elapsed since push. Source review found that q14v5 has six adapters and the L24 loop logs completion only after each full 200-row featurize pass, with no per-batch progress messages. Silence can therefore be consistent with a long pass, but does not prove progress or a stall. The 420-minute RUN_LIMIT_S is not a hard outer timeout. Snapshot: progress-2030.json.


## 2026-12-06 20:31 source-level workload review

The q14v5 member is first in the model list, uses six adapters, and enables the Gaussian head. The L24 routine runs all 200 rehearsal queries for each adapter; on the sixth adapter it also computes features for all 2,699 official training texts for that Gaussian head. Adapter logs appear only after each full pass. This source path can explain a long quiet interval, but is not evidence that the remote process has reached or completed a specific adapter. Kaggle still reports RUNNING; logs remain empty. See progress-2031.json.


## Stage1 成员顺序与重复推理量

cell 23 按以下顺序执行成员；对 L24 模型，每个 adapter 都要对本次 200 行 query 跑一次整段特征提取：

| 顺序 | 成员 | adapter 数 | 权重与附加计算 |
|---|---|---:|---|
| 1 | q14v5 | 6（5 个 fold + full） | 权重 3.0；Gaussian head 0.70；最后一个 adapter 另算 2,699 行 train 特征 |
| 2 | q8v5 | 6（5 个 fold + full） | 权重 2.0；Gaussian head 0.44；双 GPU copy 路径可用时尝试并行 |
| 3 | ll8v5 | 6（5 个 fold + full） | 权重 1.0；尝试双 GPU copy |
| 4 | n14b_clean | 2 个 adapter | 权重 2.5；按 0.72/0.28 混合 |
| 5 | q25_14 | 1 | 权重 1.0 |
| 6 | DeBERTa | 1 个 encoder | 权重 1.0 |

此外，代码载入 NTL666 的预拟合 core votes；运行时另训的 TF-IDF、distort 和 SVC 权重都设为 0。Native Q8 share 为 0.40，GSQ-27B share 为 0.0325，adaptive centering 开启，Sinkhorn weight 为 0.30。互补栈传入权重 0.0。q14v5 是第一个成员，单这一项就有六轮 200 行 query 特征提取和一轮 2,699 行训练文本特征提取；所以 N10 的 Stage1 不能拿 34 秒级的三行快速 smoke 作时长参照。此工作量解释仅来自源码，不是远端实际进度或完成证据。


## 2026-12-06 20:35 checkpoint

Elapsed time since push has reached about 420 minutes. Kaggle still reports RUNNING; logs are empty and the 20:34 output retrieval returned no files. Source review shows the 420-minute reference is not a hard outer timeout for core Stage1. This is an extended, telemetry-silent run with overall runtime risk; there is no completion or failure evidence. N03 remains QUEUED. Do not infer a terminal result from the elapsed time alone. See progress-2035.json.


## Stage2 deadline and fallback boundary

Cell 26 sets V1_DEADLINE_H=8.8 hours from NB_T0. Cell 34 passes that deadline to v1_stage.py. The Stage2 implementation estimates how many prioritized rows fit and requires at least 50; if fewer fit, it records fallback_s10 and returns without applying GLM likelihood features. The outer cell checks the child exit code but does not require report status=applied. Thus a successful kernel exit alone is insufficient: the post-run gate must read the V1 report, selected/completed row counts, and final logits. The 7-hour RUN_LIMIT_S was intended to reserve time for Native/GSQ and Stage2, but it does not forcibly stop Stage1. At the 20:35 observation, approximately 106 minutes remained to the 8.8-hour reference by push elapsed time; NB_T0 begins inside the running notebook, so that estimate is approximate. See progress-2037.json.


## Name That LLM 竞赛运行时限

Name That LLM 的 Code Requirements 明确 GPU Notebook 必须在 9 小时内完成。Kaggle 通用 Notebook 文档列出的 GPU session 12 小时是平台通用上限，不能代替本竞赛的 9 小时提交条件。源码把 V1 deadline 设为 NB_T0+8.8h，并要求至少 50 行才能应用 GLM likelihood；Stage1 没有硬 timeout，所以它可能挤占这段 Stage2 预算。即使私有 rehearsal 后来在更长的普通 session 中完成，也必须单独判断它是否能在竞赛 9 小时约束内完成且 V1 report=applied。来源：[Name That LLM Code Requirements](https://www.kaggle.com/competitions/name-that-llm/overview/description)、[Kaggle 通用 Notebook 技术规格](https://www.kaggle.com/docs/notebooks)。
