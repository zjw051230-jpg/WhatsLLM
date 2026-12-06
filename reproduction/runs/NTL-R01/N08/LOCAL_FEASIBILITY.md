# N08 本地复现可行性

检查日期：2026-12-06。只读盘点、静态核验和一个合成 CPU 组件冒烟；没有启动 Notebook 或竞赛任务。

## 本机与资产盘点

- 本机为 Apple M3 Max（30 核 GPU，Metal 4），统一内存 36 GiB；数据卷可用空间约 540 GiB。
- 项目、`downloads/`、相关 Hugging Face/Kaggle 缓存与 `Downloads/` 中没有找到 GGUF 分片或 `ntl-segrun`。N01/N04 的 CSV 仅为远程文件名/尺寸清单。
- 源码需要 6 个 Flash 和 19 个 GLM-5.3 IQ3_XXS 段，合计 395,698,802,464 bytes（约 368.5 GiB）。N01/N04 的远程替代清单列出了对应文件名和字节数；内容/版本等价尚未证明，且权重不在本机。
- 这 395.7 GB 是磁盘分片总尺寸，不是单次 GPU 显存需求；`run_pipeline.py` 分段加载并传递层状态。全部分片仍是预检和运行的硬依赖，基础模型、预拟合资产、临时状态及 staging 的峰值空间未由本地日志测得。当前 540 GiB 可用空间足以放裸分段总量，但不能据此推断全套 N08 资产和临时文件都能容纳。
- `reproduction/.venv` 可运行 CPU NumPy/SciPy/scikit-learn 组件，但没有 PyTorch/MPS。N08 GLM 运行器还要求 `ntl-segrun` 和 CUDA 13 运行库，不能直接在 Metal/MPS 上执行。

## 原逻辑路径与冒烟结果

- 正常模式先跑多模型读者，再以 GLM 似然修正优先样本；虽然 GLM 阶段最多只处理部分测试行，最终 Parquet 仍要覆盖全部测试 ID。
- `FAST_COMMIT` 分支给所有 ID 写同一个 `gpt-5.5` 占位标签。它只是格式/输入 smoke，不是真实预测。该分支也不绕开 GLM 输入预检：源码会在 V1 启动前要求 binary 和全部 25 段，所以缺失段仍会中断 Notebook。
- 原代码在预检通过后允许似然阶段因预算不足而保留完整基础栈预测；这仍要求先挂载完整 GLM 附件，不能作为无 GLM 分片的完整复现路径。
- **CPU 组件 smoke：通过。** 从原件内存提取 sibling `Residual` 实现，以 8 个合成标签、32 条合成训练文本和 4 条查询运行。输出为有限值，形状 `(4, 8)`；四个模型家族的 log-mass 最大误差 `2.22e-16`。这只验证小型 CPU 后处理组件的数值形状和家族质量守恒，不验证真实数据精度或完整流水线。

## 完整预测路径与评分重跑

- metadata 有 26 个 dataset 槽位（3 个为空）、10 个上游 Notebook、9 个模型来源；原件 56 个单元均没有执行输出。cell 7–8 会先检查挂载输入，cell 10 仍解析基础模型、训练补充数据、预拟合读出和 GSQ 等路径。FAST 只跳过推理主体，不代表附件齐全。
- `FAST_COMMIT` 的条件是：`KAGGLE_IS_COMPETITION_RERUN` 不存在且测试行数少于 50。该路径将每个 ID 都写成 `gpt-5.5`，随后只对 SVC4/TF-IDF/distortion 预拟合读出做 smoke。源码的评分重跑假设是环境变量存在；届时 `FAST_COMMIT=False`，执行完整预测。`V1_REHEARSAL_N=0`，不做训练样本计时重演。
- `submission.parquet` 会在 cell 39/41 先写出；cell 46 随后才做 GLM segment 预检。因此缺分片时可能留下占位文件或仅 Stage 1 的文件，然后 Notebook 报错。该残留文件不是完整 N08 输出；评分重跑也会在同一附件缺失处中断。
- 完整 Stage 1（cell 37、39）运行 complementary stack 和五个 L24 LoRA 读者、DeBERTa、Native Q8（share 0.40）、GSQ-27B（share 0.03），加 Sinkhorn/适配器融合并保存全行 logits 与 Parquet。cell 41 检查全部测试 ID。Stage 2（cell 46、48）用 6 个 Flash 和 19 个 GLM-5.3 分段对高优先级行做似然评分，再将其与基础 logits 融合；Stage 3（cell 52）运行 sibling residual 和文字规则。完整预测仍应覆盖全部测试 ID，部分似然覆盖不会留下空预测行。
- V1 正常路径截止为 8.8 小时，Stage 1 `RUN_LIMIT_S` 为 7 小时；GSQ 另有 4.5 小时启动截止和 5,400 秒子阶段超时。V1 默认最多评分 30%，成本估计为 Flash 固定 1,350 秒加每行 0.011308 秒，GLM-5.3 固定 1,819.9 秒加每行 0.019887 秒，基于作者记录的 160,097 行测时。源码再乘 1.1 估算、要求至少 50 行，并为结束阶段预留 180 秒。它启用 `--priority-order --shrink`：预算不足时保留按基础预测排序的顶部样本；不足 50 行则记 `fallback_s10`，保留完整基础栈输出。这些是作者的预算常量，不是当前运行实测。
- 源码在 cell 46 校验 `ntl-segrun` SHA-256 `a9e071e1529b46f2c79b11a1c0466a83e897bfd01bd0d3fc28f3a859626f25b0`、CUDA 13 库和 6+19 分片。普通 commit 路径会对 Flash 第 0 段做一次 GPU decode smoke；评分重跑路径仍 tokenize 三行，但跳过这次 decode。故快路径仍会因附件预检失败，能生成占位 Parquet 也不说明评分重跑可以完成。

## 最小 CPU 逻辑与 2080 Ti

- **合成 CPU smoke 通过。** 从原件 cell 13 的 `Residual` 直接执行，在 8 个标签、32 条合成训练文本和 4 条合成查询上，得到有限 `(4, 8)` 输出；每个家族 log-mass 的最大偏差为 `2.22e-16`。这只验证了文本风格残差如何调整已有 logits，不验证真实模型分数、预测精度或 Stage 1/2。
- 这一组件依赖 NumPy/SciPy/scikit-learn，不依赖 CUDA，M3 CPU 与 Windows 主机 CPU 都可跑。Windows 2080 Ti 未在当前主机检测到；用户报告显存为 22 GB，而标准 RTX 2080 Ti 参考规格为 11 GB，实际卡型/显存应以设备 `nvidia-smi` 核实。CUDA 13 支持 Turing 不代表 N08 的特定 runner、双 T4 调度和分段解码能直接运行，仍需实机 smoke。[CUDA 13 支持架构](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)、[RTX 2080 Ti 标准规格](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=13)。

## 结论

M3 Max 上已验证可运行的是 N08 原件的 CPU Residual 后处理组件。没有本地 GLM 段、CUDA runner 或完整模型资产，无法在此按原逻辑生成预测。FAST 占位、合成 PB-115 smoke 和 `fallback_s10` 均不等于完整模型复现；完整运行需要在兼容 CUDA 双 T4 环境补齐并核验所有挂载，再保存真实阶段日志、V1 报告与预测输出校验。
