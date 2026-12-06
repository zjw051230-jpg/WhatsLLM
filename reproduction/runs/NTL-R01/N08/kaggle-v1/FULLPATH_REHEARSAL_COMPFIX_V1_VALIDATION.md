# N08 compfix Full-Path Rehearsal v1 验收

验收时间：2026-12-06 17:55 CST。Kernel：`zhangjiaweii/ntl-r01-n08-compfix-rehearsal-200` v1；最近一次平台状态查询在 17:49 CST 为 `COMPLETE`。本次输入为官方训练集固定 200 行，结论为 `PASS / NO_SCORE`。

## 结论

N08 原全路径中的 `comp_stack` checkpoint resolver 错选 config-only `base_config`，导致权重未加载且成员被跳过。compfix 候选只修复 resolver：跳过不含模型权重的配置目录，并将已有 Qwen3-8B checkpoint 路径 `B8` 显式交给子进程。原模型成员、权重、`comp_w=0.15`、预测与融合逻辑均保留。

本次 `comp_stack` 以退出码 0 完成，产生有限的 `(200,18)` float32 logits；日志记录主推理退出码 0 且 `members failed: none`。GLM V1 在 200 行中选中并完整处理 60 行，Stage 3 和最终 200 行输出通过验收。Kaggle 回拉的 Notebook 每个 cell source 均与本地候选一致。

因此，本次修复版的声明推理链路已完整运行。它复现的是当前可获取的 latest Notebook，加一项仅针对资源定位的兼容修复；不声称复现某个未锁定的历史计分版本。官方训练文本可能被预拟合成员见过，所以没有用这些行计算准确率，仍标为 `NO_SCORE`。

## 候选身份与源码核验

- 远端 kernel：`zhangjiaweii/ntl-r01-n08-compfix-rehearsal-200` v1，metadata 标记 `private=true`、`enable_gpu=true`、`enable_internet=false`。
- 本地候选 SHA-256：`42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`。
- 远端源码：`live-snapshots/2026-12-06-1749/source/ntl-r01-n08-compfix-rehearsal-200.ipynb`；cell source 与本地候选逐项相同。
- 变更范围经 package audit 核验：只改 checkpoint 查找与 `B8` 环境传递；模型权重、推理参数、融合权重与最终预测逻辑未变。

## 阶段结果

| 验收项 | 结果 |
|---|---|
| `comp_stack` | 退出码 0；完成标记；运行 3,107.6 秒；主流程记录已加载；没有 `COMP SKIPPED` |
| `comp_logit.npy` | `(200,18)`，float32，全部有限且无零值；SHA-256 `1115502edee7aa2303d4868904b05c95014e32c9ba1dc3ac741880073c33eb7a` |
| Stage 1 主推理 | `infer exit code 0`；`members failed: none`；Stage 1 计时 5,857.2 秒 |
| GLM V1 | `status=applied`；60/200 行；Flash 与 GLM-5.3 都完成 60/60、无 shrink；总计 2,096.5 秒（1,102.8 / 993.3 秒） |
| Stage 3 | 完成；修正 0 个 invariant violation |
| 最终输出 | 200 行、`id/model`、ID 唯一且顺序正确、18 类合法；SHA-256 `c119efd244e26a77e61581d307f502f5c9d7373ef0d251862279db66990ee097` |
| 完整 Notebook | 7,989.1 秒（约 133 分钟）；运行中无 fatal error，末尾仅 nbconvert `SyntaxWarning` |

## 修复前后的同输入硬标签比较

将原 N08 rehearsal（`comp_stack` 被跳过）与 compfix v1 在同一固定 200 个 ID 上比较。Stage 1、V1、final 三阶段的 ID 与顺序均完全相同，且三个阶段的 Parquet SHA-256 两边各自完全相同；硬标签变化数均为 0。

这只能说明新增 comp logits 在该训练样本上的最终硬标签没有变化；概率和潜在样本外效果没有由该比较判定。未读取参考标签，也没有计算分数。可重跑脚本和 JSON 结果见 [`compare_compfix_rehearsal_outputs.py`](../local-assessment/compare_compfix_rehearsal_outputs.py) 与 [`compfix-vs-baseline.json`](../local-assessment/compfix-vs-baseline.json)。

## 可复核工件

- 运行工件与日志：`live-snapshots/2026-12-06-1749/`。
- 结构化验收摘要：[`compfix-validation.json`](../local-assessment/compfix-validation.json)；原始完整验收文件位于本地 `live-snapshots/2026-12-06-1749/compfix-validation.json`。
- 本机验收器：[`validate_compfix_rehearsal.py`](../local-assessment/validate_compfix_rehearsal.py)，所有输出契约、权重成员、V1、Stage 3、SHA 与远端 cell-source 检查均通过。
- 修复前后比较：[`compfix-vs-baseline.json`](../local-assessment/compfix-vs-baseline.json)。
