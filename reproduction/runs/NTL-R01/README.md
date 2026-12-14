# Notebook 复现与阅读

每个目标使用 `Nxx/` 文件夹保存独立的原始源码、浅层解读、部署文件与运行结果。`original/`、`source/` 下的源码按获取状态保留，运行与分析另行保存。

| 编号 | 方案 | 当前重点 |
|---|---|---|
| N01 | Lightningv08 Qwen + PB115 + GLM Vote | latest FAST_COMMIT 原 cell34 CPU SVC 预览及 prompt-group OOF 已通过；历史 V22 访问受限，latest 不能冒称 V22；完整 reader/CUDA/GLM 路径未运行，见 `N01/LOCAL_REPRO_ANALYSIS.md` |
| N02 | Ozertuu Residual Sibling Gating | FAST_COMMIT v1 的 3 行占位预览通过；另一个 200 行 full-path v1 已 `COMPLETE` 并通过验收：Stage1 2,399 秒，V1 80/200，Flash 6/6 与 GLM 19/19 段均完整，Stage3/输出契约通过，NO_SCORE；公开 v79 的短 smoke 与 285.8 秒保存运行解释见 `N02/kaggle-v1/PUBLIC_RUN_TIMING_AUDIT.md` |
| N03 | Areebbb The Model Lineup | Kaggle v1 的 3 行 SVC 预览通过；旧 full-path 草案发现最终 ID 校验会错比 3 行 test，未推送；guarded 200 行候选 `a8f11e1f…cb63` 已同步 ID 路径、加早停断言并于 19:12 推送 v1，当前 `QUEUED`；完整推理仍未验证 |
| N04 | Lightningv08 GLM PB115 | 原 54 特征 member_logp 组件通过训练集 in-sample 数值检查；历史 V52 与 GLM 镜像请求受限；公开替代分片名称/字节数符合但内容等价未证，见 `N04/LOCAL_REPRO_ANALYSIS.md` |
| N05 | Alex Chilton What Moved the Board | 本机有简化 SVC、PB115 局部 OOF 与合成组件 smoke；V12 不可访问，latest fallback 的来源资料对目标分数有 0.727/0.729 冲突；guarded 200 行候选 SHA `61f8f3f8…7828df` 已准备、未推送，旧候选因 DATA/ID 不一致被废弃，见 `N05/local-assessment/PREPUSH_AUDIT.md` |
| N06 | Alex Chilton All Public What Failed | guarded 400 行候选 SHA `b1384bb3…caad4b` 已加早期行数/ID/模式断言，未推送；原 readout 现已在确定性 400 条 train 文本上本机输出三组有限 400×18 分数矩阵；因 prefit cache 见过 train 仍 NO_SCORE；无完整主模型推理，见 `N06/local-assessment/REPORT.md` |
| N07 | Real GLM-5.3 likelihood | pathfix rehearsal v1 完成：S10 + 两个 GLM member 全路径、60/200 入选、双/单卡 parity 全零差异，输出契约通过；NO_SCORE，详见 `N07/kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md` |
| N08 | Sibling Odds | compfix v1 已通过完整成员链路和输出验收，`PASS / NO_SCORE`；远端源码与本地候选逐 cell 一致；修复前后 200 行硬标签完全一致；见 `N08/kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md` |
| N09 | Two-stage LoRA | M3 Max MPS 完整推理 `PASS / NO_SCORE`；SVC prompt-group OOF accuracy 0.43646；完整 LoRA 集成 OOF 未完成。原始 34,940 行 pool 的 8B Stage A 已按用户要求停止：最后日志 update 30，唯一可恢复 checkpoint 为 update 1；无正式 Stage A 权重、无集成分数。当前没有本机训练进程；见 `N09/local/STATUS_REPORT_2026-12-07.md` |
| N10 | Dual-SVC Residual Refinement Apex | full-path rehearsal v1 于 13:36 首次观测为 `RUNNING`，19:35 仍运行；实时日志确认 200 行 full path，Qwen semantic groups 可选步骤因子进程 GPU-count 检查失败而退回 TF-IDF，q14v5 已开始；主栈后续状态待验收；日志存于 `N10/kaggle-v1/live-snapshots/2026-12-06-1928/n10-live.log` |

除 N09 新增的 2026-12-07 状态外，本表中的远端队列和 full-path rehearsal 状态是 2026-12-06 的历史记录；用户之后要求停止 Kaggle 验证、只使用 Apple 芯片。公开作者分数、预览运行和正式提交得分分别记录。N10 为用户增加至原 NTL-R01 九项外的第十项。

交叉审计发现 N01 cell34、N03 cell31、N05 cell40 使用完全相同的 FAST_COMMIT SVC 源码，且对公开样例给出逐行相同的 `id/model` 预测；这类预览只能算一个共享回退基线，不能算三套完整方案复现。

[十份方案的谱系、运行链路与证据边界](07_CROSS_NOTEBOOK_MAP.md) 汇总共同架构、当前证据强度和剩余验证缺口。

[N01–N10 访问失败与替代来源分诊](HTTP_403_TRIAGE.md) 区分 403、404、权限错误、GPU 会话限制和可访问但缺文件等情况；不把单次 403 直接等同于 private。

## 源码阅读报告

- [N01 浅层分析](N01/REPORT.md)
- [N02 浅层分析](N02/REPORT.md)
- [N03 浅层分析](N03/REPORT.md)
- [N04 浅层分析](N04/REPORT.md)
- [N05 浅层分析](N05/ANALYSIS.md)
- [N06 浅层分析](N06/ANALYSIS.md)
- [N07 浅层分析](N07/README.md)
- [N08 浅层分析](N08/REPORT.md)
- [N09 浅层分析](N09/REPORT.md)
- [N10 浅层分析](N10/REPORT.md)

## 本机可行性与运行证据

- [N01 本机与远端可行性](N01/LOCAL-REMOTE-READINESS.md)
- [N01 版本、资产与本机复现边界](N01/LOCAL_REPRO_ANALYSIS.md)
- [N02 GPU 排队监控](N02/QUEUED-RUN-INVESTIGATION.md)
- [N02 本机组件与数据诊断](N02/local-assessment/REPORT.md)
- [N03 本机预览与远端预检](N03/local-assessment/REPORT.md)
- [N03 full-path 候选推送前审计与专用验收器](N03/local-assessment/PREPUSH_AUDIT.md)
- [N03 Stage3 后处理审计](N03/POSTPROCESSING-AUDIT.md)
- [N04 本机与远端可行性](N04/LOCAL-REMOTE-READINESS.md)
- [N04 版本、替代附件与本机复现边界](N04/LOCAL_REPRO_ANALYSIS.md)
- [N05 本机预览与局部评分](N05/local-assessment/REPORT.md)
- [N05 版本冲突、全路径候选与验收边界](N05/LOCAL_REPRO_ANALYSIS.md)
- [N05 固定 C 的 paired-token 特征消融](N05/local-assessment/FIXED_C_FEATURE_ABLATION.md)
- [N06 本机阻塞与评分边界](N06/local-assessment/REPORT.md)
- [N06 400 行候选与验收边界](N06/LOCAL_REPRO_ANALYSIS.md)
- [N07 本机可行性](N07/LOCAL_FEASIBILITY.md)
- [N08 本机可行性](N08/LOCAL_FEASIBILITY.md)
- [N08 完整路径与评分边界](N08/FULLPATH_AUDIT.md)
- [N09 MPS 推理、OOF 与数据核验](N09/local/README.md)
- [N09 可评分复现路径](N09/local/REPRODUCTION_PATH_AUDIT.md)
- [N10 本机可行性](N10/LOCAL_FEASIBILITY.md)

部署前的私有 slug、空附件项与源码差异核查见 [DEPLOYMENT_READINESS.csv](DEPLOYMENT_READINESS.csv)。


全路径 rehearsal 候选的行数门槛、源码 hash 和 Kaggle 队列状态见 [FULLPATH_REHEARSAL_QUEUE.csv](FULLPATH_REHEARSAL_QUEUE.csv)。候选全部是私有运行准备，训练文本 rehearsal 标记 NO_SCORE。
