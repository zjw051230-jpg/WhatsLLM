# N09 8B Apple GPU smoke run

时间：2026-12-06（Asia/Shanghai）。执行本地推理副本，只运行 N09 的 8B LoRA 分支；这不是完整 N09，也不是竞赛评分。

## 结果

- 设备：Apple M3 Max，PyTorch `2.15.0`，Metal/MPS 可用。
- 输入：本地官方 `train.csv` 2,699 行、`pool_v1.parquet` 34,940 条、公开 `test.csv` 3 行。
- 实际执行：Notebook cell 3 的四视图 TF-IDF + LinearSVC；随后对 3 条公开测试样本运行 Qwen3-8B-Base 前 24 层、LoRA 合并与 8 层 pooled head。
- 用时：SVC 88 秒；含加载模型及推理累计 105 秒。
- 输出：[lora8b_v1-smoke.parquet](outputs/lora8b_v1-smoke.parquet)，3 行、列为 `id, model`，ID 唯一、非空标签、ID 顺序与本地公开测试文件完全一致。
- 预测：`claude-sonnet-5`、`gpt-5.6-sol`、`gemini-3.1-pro-preview` 各 1 行。公开测试没有标签，不能由此计算准确率或验证作者的 0.592 LB 分数。

## 解释与下一步

- MPS 上完整跑通一个 LoRA 分支，证明本机可执行该模型主干与 checkpoint 的预测头。
- Transformers 报告同一 safetensors shard 中未实例化的高层权重为 `UNEXPECTED`；截断模型的预期参数均已加载，日志没有 `MISSING` 参数。模型层选择与 Notebook 的 `keep=24` 一致。
- 还需下载并运行 14B 分支，随后运行两支完整融合与类别平衡。完整可信分数需单独设计避免训练泄漏的有标签验证；这 3 条公开测试样本只用于执行与输出格式检查。
