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
