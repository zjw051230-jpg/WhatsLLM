# N09 双阶段 LoRA 与集成

## 来源与版本

- 来源 https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool
- 本次取得 latest，历史计分版本尚未锁定。作者声称的分数待核实。
- 原始文件 `two-stage-lora-on-the-public-pool.ipynb`，SHA-256 `12e1e65bbc48a2839842d439fd7ae3846b9bf0d9913c4cdc308ebc698974b3fb`。

## 浅层解读

当前源码展示 Qwen3 8B 和 14B 已训练 LoRA 与 n-gram SVC 融合，结合主题中心化；作者说明训练分公开语料与官方数据两个阶段。

## 本地实验结论

聚合结论见 [本地实验汇总](local/EVIDENCE_SYNTHESIS.md)：SVC prompt-group OOF accuracy 为 0.43646；排除 132/34,940 条近似 pool 答案文本后差异很小且 bootstrap 区间跨零；外部小样本的表现受 prompt 来源影响，但不能当作竞赛泛化分。完整 Qwen LoRA 融合的可信 OOF 仍需 fold 专用权重或重新训练。

## EOS 概率敏感性

本机用 `<|endoftext|>`/151643 与 Kaggle 观测到的 `<|im_end|>`/151645 分别重跑完整三行融合。3 条硬预测不变，但最大单元概率差为 0.0173；跨远端概率对照未完成：v2 概率导出在最后一次检查时仍排队，之后按用户要求停止 Kaggle 使用。详见 [EOS 概率审计](local/EOS_PROBABILITY_AUDIT.md)。

## 状态与待核查

Kaggle 私有 EOS 审计 v1 已完成：Kaggle 输出与本机默认 EOS 和 EOS 对齐复跑的 3 行预测逐行一致；详细验收见 [Kaggle v1 报告](kaggle-v1/KAGGLE_VALIDATION_V1.md)。本机 M3 Max MPS 已运行 8B、14B 分支，并对公开样本完成两支完整融合；重复运行输出一致。SVC 成员的按 prompt 五折 OOF accuracy 为 `0.43646`，接近 Notebook 报告的约 `0.435`。详见 `local/`。完整 LoRA 集成的无泄漏 OOF 与隐藏集分数仍待解决。v2 概率导出最后一次已知状态为 `QUEUED`（2026-12-06 23:54 CST）；用户随后要求停止 Kaggle，远端 kernel 未取消，之后不再查询。

源码阅读为初步静态分析，依赖的确切版本、许可证、两分支完整运行和可信有标签评分尚待核实。

本轮新增的同作者后续 Notebook 资料、旧版 pool 近似文本审计、OOF 泄漏边界和 Kaggle 运行准备记录见 [复现准备报告](REPRODUCTION_PREPARATION.md)。后续 Notebook 是不同版本，不能替代当前 N09。

源码位置索引（单元格编号从 0 开始）：1 定义 SVC、两套 Qwen LoRA 和权重，后续单元加载检查点、融合与推理，9 写出 submission.parquet。当前取得的公开 Notebook 主要是使用已训练检查点的推理，训练流程与此源码的对应关系仍需另核。
## Kaggle 私有验证（2026-12-06）

- `deploy-eos-audit` 以版本 1 推送至 `zhangjiaweii/ntl-r01-n09-eos-audit`，运行状态 `COMPLETE`。只增加 tokenizer EOS token/id 诊断输出，不改预测逻辑；没有评分提交。模型来源仅为 Qwen3 8B/14B，清单匹配的本地所需分片共 36,746,020,816 bytes（约 36.75 GB），本次未下载权重到本机。
- 推送包、精确哈希、执行命令及额度查询限制见 `deploy-eos-audit/push-packet.json`；推送回执见 `kaggle-v1/push-result.json`。
