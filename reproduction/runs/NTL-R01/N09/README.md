# N09 双阶段 LoRA 与集成

## 来源与版本

- 来源 https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool
- 本次取得 latest，历史计分版本尚未锁定。作者声称的分数待核实。
- 原始文件 `two-stage-lora-on-the-public-pool.ipynb`，SHA-256 `12e1e65bbc48a2839842d439fd7ae3846b9bf0d9913c4cdc308ebc698974b3fb`。

## 浅层解读

当前源码展示 Qwen3 8B 和 14B 已训练 LoRA 与 n-gram SVC 融合，结合主题中心化；作者说明训练分公开语料与官方数据两个阶段。

## 状态与待核查

Kaggle GPU kernel 仍在排队。本机 M3 Max MPS 已运行 8B、14B 分支，并对公开样本完成两支完整融合；重复运行输出一致。SVC 成员的按 prompt 五折 OOF accuracy 为 `0.43646`，接近 Notebook 报告的约 `0.435`。详见 `local/`。完整 LoRA 集成的无泄漏 OOF 与隐藏集分数仍待解决。

源码阅读为初步静态分析，依赖的确切版本、许可证、两分支完整运行和可信有标签评分尚待核实。

本轮新增的同作者后续 Notebook 资料、旧版 pool 近似文本审计、OOF 泄漏边界和 Kaggle 运行准备记录见 [复现准备报告](REPRODUCTION_PREPARATION.md)。后续 Notebook 是不同版本，不能替代当前 N09。

源码位置索引（单元格编号从 0 开始）：1 定义 SVC、两套 Qwen LoRA 和权重，后续单元加载检查点、融合与推理，9 写出 submission.parquet。当前取得的公开 Notebook 主要是使用已训练检查点的推理，训练流程与此源码的对应关系仍需另核。
