# N10 本地复现可行性

检查日期：2026-12-06。只读盘点、静态核验和一个合成 CPU 组件冒烟；没有启动 Notebook 或竞赛任务。

## 本机与资产盘点

- 本机为 Apple M3 Max（30 核 GPU，Metal 4），统一内存 36 GiB；数据卷可用空间约 540 GiB。
- 项目、`downloads/`、相关 Hugging Face/Kaggle 缓存与 `Downloads/` 中没有找到 GGUF 分片或 `ntl-segrun`。N01/N04 的 CSV 是远程资产清单，不是本地权重。
- N10 原件逐项要求 25 个 GGUF 分段，总计 395,698,802,464 bytes（约 368.5 GiB），另需 `ntl-glm-prefix-ab` 提供的 CUDA 13 binary/runtime。N01、N04 的远程清单与源码列出的全部 25 个文件名和字节数完全匹配；这不是文件内容或模型版本等价的证明。分段文件单独可放入当前空闲空间，但其余基础模型及临时文件空间仍需另算。
- 这 395.7 GB 是分段文件总磁盘尺寸，`run_pipeline.py` 按段顺序处理，并非全部加载进显存。所有段依然是硬依赖；基础模型权重、token/state 临时文件和其它 staging 空间没有本地峰值实测。540 GiB 可用空间足以放裸分段总量，但不足以证明完整附件和运行副本空间已满足。
- `reproduction/.venv` 可运行 CPU NumPy/SciPy/scikit-learn 组件，但没有 PyTorch/MPS。自定义 `ntl-segrun` 使用 CUDA 13；N10 的 Stage 1 又按双 T4 调度，不能在 M3 Max 的 Metal/MPS 上直接运行。

## 原逻辑路径与冒烟结果

- 完整路径先做多模型 Stage 1，再用 18 类/三类 GLM 似然混合修正最多 40% 的优先样本，最后做 GLM-out 保护、sibling residual、排版规则和重复标签解码。
- `FAST_COMMIT` 路径把全部 ID 标为 `gpt-5.5`，并另跑有限的预拟合/SVC/LightGBM 融合 smoke；它不生成有效模型预测。该路径仍要求 PB-115、binary/runtime 和 25 个分段，并会对 Flash 段做 GPU smoke。
- 似然预算不足时，V1 可在完成附件预检后保留基础栈输出；没有一个原代码路径能跳过缺失分片而仍完成真实基础栈预测。
- **CPU 组件 smoke：通过。** 从原件内存提取 `Residual` 实现，以 8 个合成标签、32 条合成训练文本和 4 条查询运行。输出有限且形状为 `(4, 8)`；四个家族的 log-mass 最大误差 `2.22e-16`。此结果仅覆盖 stylometric sibling residual，不验证模型分数或主流水线。

## 完整预测路径与评分重跑

- metadata 有 27 个 dataset 槽位（3 个为空）、10 个上游 Notebook、9 个模型来源；原件 38 个单元没有执行输出。cell 3 先解析 PB-115/预拟合缓存、Qwen 与其他基础模型、Native Q8 权重和 GSQ 资产。缺少来源会在主要预测前失败。
- `FAST_COMMIT` 条件与 N08 相同：评分环境变量不存在且测试集小于 50 行。它为全部 ID 写占位 `gpt-5.5`，只做 core-votes、合成 PB-115 融合和 Residual smoke；并不调用真实 GLM 得分，也不产生基础模型预测。源码按评分重跑时变量存在来关闭该分支；完整 Stage 1、V1 和后处理才运行。当前没有实测 Kaggle 重跑日志来确认这一运行时变量。
- cell 23/24 可能先留下占位 Parquet 或 Stage 1 的基础 Parquet，再由 cell 33 检查分片并失败；此时并未完成 V1 和最后的后处理。文件存在不等于预测流水线成功。评分重跑也会在缺少分片时失败。
- 完整 Stage 1（cell 18、23）运行五组 L24 LoRA 读者、DeBERTa、Native Q8（share 0.40）、GSQ-27B（share 0.0325）、Sinkhorn，并输出基础 logits 和全行预测。最终配置的 `comp_w=0.0`，所以不能把较早版本里的 complementary 权重视为 N10 的有效融合贡献。Stage 2（cell 26–34）用 PB-115 的 115 维 token 对齐似然特征，将 18 类与三类边际模型的结果融合；Stage 3（cell 36）再做 GLM-out 保护、sibling residual、排版与重复标签规则。
- Stage 1 的 `RUN_LIMIT_S` 是 7 小时，Native Q8 有 7 小时截止；GSQ 有 4.5 小时截止和 5,400 秒 timeout。V1 截止为 8.8 小时。它最多评分 40% 的优先样本，并启用 `--priority-order --shrink`。N10 重新标定成本常量为 Flash 固定 638.4 秒加每行 0.01172 秒，GLM-5.3 固定 1,325.7 秒加每行 0.019489 秒；V1 估时仍乘 1.1、要求至少 50 行、保留 180 秒收尾预算。预算不够会回到基础栈，不会免掉 GLM 附件预检。
- cell 33 对 25 个分段逐个校验源码固定的文件名与字节数，并要求 `ntl-segrun`、`libcublas.so.13`、`libcublasLt.so.13`、`libcudart.so.13` 存在；它没有校验 binary 哈希。普通 commit 路径会对 Flash 段做 GPU decode smoke，评分重跑仅 tokenize 三条文本。即使后续 Stage 2 因时间预算回退，分片仍是启动必需项。

## 最小 CPU 逻辑与 2080 Ti

- **合成 CPU smoke 通过。** 从原件 cell 5 的 `Residual` 直接执行，在 8 个标签、32 条合成训练文本和 4 条合成查询上，输出有限 `(4, 8)` logits；家族 log-mass 最大误差为 `2.22e-16`。这证明文本特征、家族内逻辑回归和质量守恒的后处理组件可运行，不证明 N10 主干或真实预测有效。
- `Residual` 仅依赖 NumPy/SciPy/scikit-learn，可在 M3 CPU 或 Windows 主机 CPU 上跑。当前主机没有 NVIDIA GPU，Windows 2080 Ti 未实测；用户报告显存 22 GB，而 NVIDIA 标准 RTX 2080 Ti 参考规格为 11 GB，实际卡型/显存须以 `nvidia-smi` 核验。CUDA 13 支持 Turing 仍不足以证明 N10 主干按双 T4 调度的 runner/binary 能在单卡运行，需真实设备 smoke。[CUDA 13 支持架构](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)、[RTX 2080 Ti 标准规格](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=13)。

## 结论

M3 Max 上已验证可运行的是 N10 原件的 CPU Residual 后处理组件。没有本地 GLM 段、CUDA runner 或完整模型资产，不能在此按原逻辑生成预测。FAST 占位、合成 PB-115 smoke 和 V1 时间回退均不等于完整模型复现；完整运行需要在兼容 CUDA 双 T4 环境固定分段来源/版本、核验 binary 与附件，并保存真实阶段日志、`v1/report.json` 和最终输出校验。

## PB115 附件本机补充（2026-12-06）

从 Kaggle 下载了 N10 的 lumibee/ntl-prefixb-full-115 数据集到 N10/assets/；metadata license 标为 CC0-1.0。两份 2,699 行 CSV 和一份 2,699×61 的 Parquet 已按 ID 对齐官方 train，特征有限、无空值，完整 115 维训练矩阵可在本机重建。资产 hash 与数据契约见 [PB115 验收报告](local-assessment/PB115_ASSET_VALIDATION.md)。

此更新解除 PB115 训练特征在 Mac 上的下载/文件缺失阻塞，但不提供 25 个 GLM GGUF 分段、CUDA 13 runner、基础模型 Stage 1 权重或测试文本的实际 GLM 似然。完整预测仍不能在 Mac 上完成。N10 的 115 维 PB115 头已完成 3×5 prompt-group OOF。与 N03 同折比较接近持平：18 类 accuracy 0.2452 对 0.2447，macro-F1 0.2304 对 0.2316，GLM-vs-other AUC 0.9135 对 0.9122。结果只代表局部分类头；没有 Stage 1 logits 和测试 GLM likelihood，不能推断完整 N10 分数。数据与结论见 [PB115 验收](local-assessment/PB115_ASSET_VALIDATION.md) 和 [本机 OOF 报告](local-assessment/REPORT.md)。
