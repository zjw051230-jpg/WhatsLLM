# N08 同系列模型赔率修正

## 来源与版本

- 来源 https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds
- 本次取得 latest，历史计分版本尚未锁定。作者声称的分数待核实。
- 原始文件 `name-that-llm-sibling-odds.ipynb`，SHA-256 `cbc0e9895c52069b2fb94789dd886182239cf0d53d4b4907245766e45392a310`。

## 浅层解读

对同一模型家族的接近预测，使用似然赔率变化进行调整，并保留 Fable 保护逻辑。

## 状态与待核查

元数据有 3 个空数据集引用，需查明缺失附件。

源码阅读为初步静态分析，依赖的确切版本、许可证和完整运行尚待核实。

本地对原始 Stage 3 排版循环做了边界审计，合成复现了复合标点规则互相覆盖及概率归零仍保留硬标签的路径；它不能说明实际数据频率或分数影响。见 [Stage 3 逻辑审计](STAGE3_LOGIC_AUDIT.md)。

N08 与 N03 的 `Residual` 源码完全相同（仅末尾换行不同）；N03 已有的 prompt-group OOF 对这个组件提供了局部旁证，但不代表 N08 全模型效果。见 [Residual 组件证据](RESIDUAL_COMPONENT_EVIDENCE.md)。

原 full-path rehearsal 因 `comp_stack` 误选 Qwen3 config-only `base_config` 而跳过该成员，历史结果记为 `PASS_WITH_KNOWN_RISK / NO_SCORE`，见 [rehearsal v1 验收](kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md)。随后完成独立 compfix v1：仅修复 checkpoint resolver 并固定已有 B8 权重路径，`comp_stack`、Stage 1、V1、Stage 3 与最终输出全部通过，远端源码与本地候选逐 cell 一致。当前 latest 方案的全路径工程验收为 `PASS / NO_SCORE`；训练文本仍不能用于报分。详情见 [compfix 验收](kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md)。

源码位置索引（单元格编号从 0 开始）：7–10 配置和检查镜像输入，34 构造原融合预测，42–44 配置并运行 GLM 似然，48 写出结果，52–53 处理样例预览。可见样例 FAST_COMMIT 的输出需与隐藏测试完整路径区分。
# N08 compfix 独立复跑

2026-12-06 15:34 CST，已推送私有 kernel `zhangjiaweii/ntl-r01-n08-compfix-rehearsal-200` v1。此包针对原全路径 rehearsal 中 `comp_stack` 误选 config-only Qwen3 `base_config` 的问题，只修复 checkpoint 解析与 B8 路径固定；保留 `comp_w=0.15` 和原预测逻辑。Notebook SHA-256 为 `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`，Private + NvidiaTeslaT4，输入为 200 条训练文本、V1 最高 60 行。

2026-12-06 17:49 CST，kernel 已 `COMPLETE`，全 Notebook 运行 7,989 秒。专用验收器所有门槛通过：`comp_stack` 退出码 0 并产生有限 200×18 logits；主推理、V1 60/60 行和 Stage 3 完成；最终 200 行输出契约、Parquet hash 和 Kaggle 拉回 cell-source identity 均通过。状态为 `PASS / NO_SCORE`。完整结果见 [compfix 验收报告](kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md)。

终态验收脚本为 [`validate_compfix_rehearsal.py`](local-assessment/validate_compfix_rehearsal.py)。除三阶段 ID/schema 和 V1 行数/完整性外，明确检查 `comp_stack` 退出码为 0、完成标记、`comp_logit.npy` 为有限的 200×18 数组、主推理没有跳过该成员；不读取 rehearsal 标签计算准确率。

验收命令：`reproduction/.venvs/ntl-r01-n09-mps/bin/python reproduction/runs/NTL-R01/N08/local-assessment/validate_compfix_rehearsal.py --run-dir reproduction/runs/NTL-R01/N08/kaggle-v1/live-snapshots/2026-12-06-1749 --remote-notebook reproduction/runs/NTL-R01/N08/kaggle-v1/live-snapshots/2026-12-06-1749/source/ntl-r01-n08-compfix-rehearsal-200.ipynb`。修复前后硬标签比较命令见 [`compare_compfix_rehearsal_outputs.py`](local-assessment/compare_compfix_rehearsal_outputs.py)。
