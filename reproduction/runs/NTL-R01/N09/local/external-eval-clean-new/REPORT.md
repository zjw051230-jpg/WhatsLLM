# N09 独立外部小样本推理记录

日期：2026-12-06。范围：本机 M3 Max / MPS，对 N09 完整本地推理分支做探索性外部检查。该记录不是官方 Kaggle 分数，也不是稳定泛化估计。

## 数据与隔离

- 来源：`rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/passages_clean.csv` 的 `new` split，源文件 SHA-256：`502653b8cc053bc1ef08920d0ddda892e8b656f14229e38e0755d8a2f079eaf9`。
- `new` 原有 4,158 条、231 个完整 18 类提示组。整组排除了任何一条规范化回答与官方训练集或 N09 公共池重合的提示组；最终剩余 n296–n300 共 5 组、90 条，每类 5 条。
- 推理只读取 ID 和文本；标签单独保存在 `truth/labels.csv`，推理脚本不加载该文件。输入 SHA-256：`abed5eb45e5515c0f1cad38a83cd83718aa00319c8ba8266aa08025209e131b3`；标签 SHA-256：`f4d3ddb17cd41632443357b66d4d9b27d002f784cdf7780a0c71f509c84e24bc`。
- 过滤只保证与已知官方训练回答及 N09 pool 没有规范化后的精确文本重合；它不能排除提示模板、语义或同源生成方式带来的残余关联。

## 完整推理结果

复用 N09 的字符/词组 SVC、Qwen3 8B 与 14B LoRA 表示、plain 与 twin-centered 读出、对数概率融合以及 100 轮全局类别平衡步骤。只将设备和输入/输出路径适配为本机 MPS 与上述外部输入。原始 Kaggle Notebook 未改动。

2026-12-06 首轮本机运行完成，日志显示 SVC 阶段 74 秒、8B 分支累计 107 秒、14B 分支及整条脚本累计 176 秒。最终 Parquet 有 90 行、90 个唯一 ID，列为 `id, model`，标签均在 18 类名单中。输出 SHA-256：`c978f8e99fa1b11404d12e95036c203eb27c6c7a76d7b91adfe62f186fd74bd8`。

| 指标 | 结果 |
|---|---:|
| Accuracy | 0.5333 |
| Balanced accuracy | 0.5333 |
| Macro-F1 | 0.5247 |

五个提示组的准确率依次为 n296 61.1%、n297 61.1%、n298 44.4%、n299 44.4%、n300 55.6%。整体均值不代表每个提示组都能达到同等水平。逐类 precision、recall、F1、支持数和预测计数见 `metrics_first_run.json`。

## 解释边界与下一步

每类只有 5 条、只有 5 个提示组，结果方差很大；候选样本也来自公开外部数据，提示生成过程与竞赛分布是否一致未知。因此 53.3% 只证明这条本机完整推理链能在这 5 组上产生可计算结果，不能据此宣称 N09 的官方分数或可靠泛化水平。它不能与 SVC OOF 的 43.6% 直接作优劣比较，因为数据划分和评估协议不同。

额外做了 20,000 次整提示组重抽样，观察到 accuracy 的描述性 95% percentile 区间为 46.7%–60.0%，macro-F1 为 43.7%–58.1%。逐个留出一组后，剩余四组 accuracy 为 51.4%–55.6%。区间以仅五个提示组估计，重抽样分布不稳定；它只量化这个小样本对提示组组成的敏感程度，不能作为官方分数的不确定区间。机器可读结果与确定性脚本在 `prompt_group_sensitivity.json`、`summarize_prompt_group_sensitivity.py`。

## 全局类别平衡消融与重复性

第二次完整 MPS 推理于同日完成，用时 180 秒，并保存了 90×18 的平衡前后概率矩阵。其平衡后 `id/model` 预测与首轮逐行一致（0/90 不同），输出 SHA-256 也一致。概率数组、机器可读指标与类别翻转明细分别在 `probability-audit/outputs/probabilities.npz`、`probability-audit/metrics_ablation.json` 和 `probability-audit/label_flips.csv`。

| 处理方式 | Accuracy | Balanced accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| 平衡前 | 0.5444 | 0.5444 | 0.5229 | 1.3949 |
| 100 轮类别平衡后 | 0.5333 | 0.5333 | 0.5247 | 1.3040 |

平衡后有 21/90 个 argmax 标签变化（23.3%）。在该均衡的 5 组样本上，log loss 降低 0.0909、macro-F1 增加 0.0018，但 accuracy 降低 1.11 个百分点；n298 组下降 2/18，n296 组上升 1/18。平衡把每类概率总质量压到约 5.000（目标为 5），但最终 argmax 硬标签数仍为每类 3–7 条，而非严格每类 5 条。平均单元概率绝对改变量 0.0155，最大 0.3309。

这 21 次翻转中，7 条从正确变错、6 条从错变对，另有 8 条仍然错；净少 1 条正确预测。未平衡时 `gpt-5.5` 和 `claude-fable-5` 分别被预测 10 次和 9 次（真值各 5 条），平衡主要压低了这些偏高类别，同时把部分概率转给 Gemini 3.7、Qwen 3.8 和 Kimi。完整逐条变化见 `probability-audit/label_flips.csv`。

这说明类别平衡确实显著改变一部分边界预测，并在这五组上改善概率对数损失，却没有带来硬分类准确率提升。由于只有 5 个提示组，不能据此决定官方测试时应开启或关闭该步骤；结论只适用于本样本和当前模型。

机械复核指标写在 `metrics_first_run.json`，可复跑入口为 `run_n09_mps_external_eval.py`。增强审计副本为 `run_n09_mps_external_eval_prob_audit.py`。
