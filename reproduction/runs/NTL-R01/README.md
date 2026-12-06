# Notebook 复现与阅读

每个目标使用 `Nxx/` 文件夹保存独立的原始源码、浅层解读、部署文件与运行结果。`original/`、`source/` 下的源码按获取状态保留，运行与分析另行保存。

| 编号 | 方案 | 当前重点 |
|---|---|---|
| N01 | Lightningv08 Qwen + PB115 + GLM Vote | latest FAST_COMMIT 原 cell34 CPU SVC 预览通过；V22 受限；完整 reader/CUDA/GLM 路径未运行，V1 小样本达不到覆盖门槛 |
| N02 | Ozertuu Residual Sibling Gating | 既有 Kaggle FAST_COMMIT v1 COMPLETE（3 行占位输出与本机一致，含单段 GPU smoke）；新 200 行 full-path v1 于 17:54 CST 推送、18:02 转为 `RUNNING`，18:17 仍运行且无日志/输出；公开最佳版本 v79 的 30 秒量级日志只覆盖 3 行 smoke 的单个 GLM 层段，双 T4 保存运行总计 285.8 秒，见 `N02/kaggle-v1/PUBLIC_RUN_TIMING_AUDIT.md` |
| N03 | Areebbb The Model Lineup | Kaggle v1 COMPLETE；3 行 SVC 预览与本机一致；47 个来源、25 个分片挂载检查通过但未运行 GLM；完整推理仍未验证；200 行 full-path 候选已构建、待 Kaggle GPU slot，见 `N03/local-assessment/fullpath-rehearsal-package-audit.json` |
| N04 | Lightningv08 GLM PB115 | 原 54 特征 member_logp 组件通过训练集 in-sample 数值检查；V52 受限；无测试行 likelihood，完整路径未运行 |
| N05 | Alex Chilton What Moved the Board | 原 FAST_COMMIT 简化 SVC 预览本机通过；LR54/LR115 有标签五折诊断；200 行 full-path rehearsal 包已构建、待 Kaggle session slot；当前完整集成仍因本机 CUDA/附件缺失阻塞 |
| N06 | Alex Chilton All Public What Failed | 输入契约已核实；400 行 full-path rehearsal 包可达 V1 的 50 行门槛，待 Kaggle session slot；没有本机预测或评分 |
| N07 | Real GLM-5.3 likelihood | pathfix rehearsal v1 完成：S10 + 两个 GLM member 全路径、60/200 入选、双/单卡 parity 全零差异，输出契约通过；NO_SCORE，详见 `N07/kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md` |
| N08 | Sibling Odds | compfix v1 已通过完整成员链路和输出验收，`PASS / NO_SCORE`；远端源码与本地候选逐 cell 一致；修复前后 200 行硬标签完全一致；见 `N08/kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md` |
| N09 | Two-stage LoRA | M3 Max MPS 完整融合可重复；clean 外部集 5 prompt / 90 行探索性 accuracy 0.533，new2 高风格风险集 8 prompt / 144 行 0.472；类别平衡降低 clean 集 log loss 但轻微降低 accuracy；SVC OOF 0.43646；可信评分需折内重训 LoRA，见两个外部评估报告与 `N09/local/REPRODUCTION_PATH_AUDIT.md` |
| N10 | Dual-SVC Residual Refinement Apex | full-path rehearsal v1 正在 Kaggle `RUNNING`；本机 PB115 五组 split OOF 已完成，SVC 对 log-loss/GLM 排序稳定小幅改善，硬分类增益不稳定；结果待远端验收，见 N10/local-assessment/REPORT.md |

状态以各目录最新记录及 Kaggle 平台为准。公开作者分数、预览运行和本人正式提交得分分别记录。GPU 会话数上限由平台报告为 2。N10 为用户增加至原 NTL-R01 九项外的第十项。

交叉审计发现 N01 cell34、N03 cell31、N05 cell40 使用完全相同的 FAST_COMMIT SVC 源码，且对公开样例给出逐行相同的 `id/model` 预测；这类预览只能算一个共享回退基线，不能算三套完整方案复现。

[十份方案的谱系、运行链路与证据边界](07_CROSS_NOTEBOOK_MAP.md) 汇总共同架构、当前证据强度和剩余验证缺口。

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
- [N02 GPU 排队监控](N02/QUEUED-RUN-INVESTIGATION.md)
- [N02 本机组件与数据诊断](N02/local-assessment/REPORT.md)
- [N03 本机预览与远端预检](N03/local-assessment/REPORT.md)
- [N03 Stage3 后处理审计](N03/POSTPROCESSING-AUDIT.md)
- [N04 本机与远端可行性](N04/LOCAL-REMOTE-READINESS.md)
- [N05 本机预览与局部评分](N05/local-assessment/REPORT.md)
- [N06 本机阻塞与评分边界](N06/local-assessment/REPORT.md)
- [N07 本机可行性](N07/LOCAL_FEASIBILITY.md)
- [N08 本机可行性](N08/LOCAL_FEASIBILITY.md)
- [N08 完整路径与评分边界](N08/FULLPATH_AUDIT.md)
- [N09 MPS 推理、OOF 与数据核验](N09/local/README.md)
- [N09 可评分复现路径](N09/local/REPRODUCTION_PATH_AUDIT.md)
- [N10 本机可行性](N10/LOCAL_FEASIBILITY.md)

部署前的私有 slug、空附件项与源码差异核查见 [DEPLOYMENT_READINESS.csv](DEPLOYMENT_READINESS.csv)。


全路径 rehearsal 候选的行数门槛、源码 hash 和 Kaggle 队列状态见 [FULLPATH_REHEARSAL_QUEUE.csv](FULLPATH_REHEARSAL_QUEUE.csv)。候选全部是私有运行准备，训练文本 rehearsal 标记 NO_SCORE。
