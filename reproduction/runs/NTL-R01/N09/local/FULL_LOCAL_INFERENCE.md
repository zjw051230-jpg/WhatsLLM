# N09 本机完整融合路径复现

日期：2026-12-06（Asia/Shanghai）。来源为 N09 原始 Notebook 的保留逻辑执行副本 `run_n09_mps.py`；原始 Notebook 与 Kaggle deployment 文件未改动。

## 运行结果

- 设备：Apple M3 Max Metal/MPS；PyTorch 2.15.0、Transformers 5.26.0。
- 输入：本地比赛 `train.csv` 2,699 行、公开 pool 34,940 条、公开 `test.csv` 3 行。
- 完整执行了四视图 TF-IDF + LinearSVC、Qwen3-8B 前 24 层 LoRA 分支、Qwen3-14B 前 27 层 LoRA 分支、合并权重、8 层隐藏态池化、普通分类头、log-probability 融合和最终 argmax 写文件。
- 两个模型分支单独 smoke 均通过；两支合并完整重复运行两次，输出 parquet SHA-256 都为 `fb0ed016ca8c326a4029e5f511eff7b5fbcc6e49397b87120688e300af114209`。
- 最终文件：[submission.parquet](outputs/submission.parquet)。3 行、`id, model` 两列、ID 与公开 `test.csv` 顺序完全一致、ID 唯一、标签非空且都在 18 类范围内。
- 预测标签依次为 `claude-opus-4-8`、`gpt-5.6-sol`、`gemini-3.1-pro-preview`。

## 设备和权重核验

- Qwen 官方 base repo：`Qwen/Qwen3-8B-Base` commit `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`；`Qwen/Qwen3-14B-Base` commit `0b0bd3732e2c374d483664439ea334928b65f304`。本地基础模型元数据见 `reproduction/data/model-cache/*/source.json`。
- 8B 保留 24 层所需 4 个 safetensors 分片，14B 保留 27 层所需 6 个分片。逐文件实算 SHA-256 和字节数均匹配 Hugging Face 元数据；索引只列出实际实例化的 embeddings、层与 norm 权重。
- 用 Kaggle API 只读读取 N09 元数据指定的 8b-base/1 与 14b-base/1 模型文件清单；本机所用 4+6 个 shard 名称与字节数全部匹配 Kaggle 清单。逐项表见 `outputs/kaggle_base_manifest_comparison.json`（SHA-256 `7858393019e76bb21bb025c012bf80b8949a7ccd313e9e954f2f2c8bd68ae843`）。Kaggle 文件清单不返回 shard 内容散列，因此字节级同一性仍未证明。
- Kaggle 当前 N09 dataset 清单中的 pool、两套 adapter、heads 和 metadata 共 11 个文件均在本地存在，文件名及字节数全部匹配；逐项表见 `outputs/kaggle_lora_dataset_manifest_comparison.json`（SHA-256 `1ef20e68b0a130d74eaa333d406e6305fe17c5ae03be44b063c767c6c3a71845`）。Notebook 未固定 dataset version，Kaggle 清单不提供文件内容 hash；不能证明与 Kaggle 运行时历史附件字节相同。
- Transformers 日志只报告重叠 shard 中未实例化的高层参数及 lm_head 为 `UNEXPECTED`，没有报告预期层的缺失参数。14B 运行没有 OOM。
- 本机官方 Qwen repo commit 与 Kaggle model source `/1` 的 shard 名称/大小已匹配；checkpoint dataset 当前清单也与本机文件名/大小匹配。两类 Kaggle 清单都未提供内容 hash，LoRA dataset 版本也未锁定，因此结果证明 N09 的本机 MPS 执行路径可跑通，但不证明 Kaggle 运行时所有模型和数据字节完全相同。

## 可评分范围与限制

- 本地 `test.csv` 只有 3 条公开样例且没有标签，不能计算 accuracy，也不能验证作者声称的 0.592 public LB。小样例按原码跳过 100 轮类别平衡；3 行没有满足条件的 centered-twin 组。
- 不能把 N09 预训练 LoRA 在同一 2,699 条 `train.csv` 上的预测当作可信验证分数：这些 checkpoint 的 Stage 2 训练使用了全量官方训练集。无泄漏 OOF 分数需要按 fold 重训相应 LoRA，或取得其 fold 专用权重/预测。
- Kaggle N02/N03 GPU kernel 于 2026-12-06 06:28 仍为 `QUEUED`，GPU quota 为已用 0/30 小时；排队尚未分配 GPU，因此当前不消耗 GPU 小时。这次 MPS 本机运行也不消耗 Kaggle 配额。状态记录见 `../../N02/QUEUED-RUN-INVESTIGATION.md`。
