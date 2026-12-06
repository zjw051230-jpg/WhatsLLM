# N07 本地复现可行性

检查日期：2026-12-06。已静态核对原 Notebook、metadata 和依赖清单，并运行一个纯 CPU 合成组件冒烟；没有运行 Notebook 或 Kaggle 任务。原件仍保持不变。

## 资源与执行环境

- 本机是 Apple M3 Max（30 核 GPU、Metal 4、36 GiB 统一内存），当前数据卷可用空间约 540 GiB。`reproduction/.venv` 有 NumPy、SciPy、scikit-learn、pandas、PyArrow，没有 PyTorch；因此 MPS 尚未实测。当前主机未检测到 NVIDIA GPU 或 `nvidia-smi`。
- metadata 列出 23 个 dataset 槽位（3 个为空）、9 个上游 Notebook、6 个模型来源；GPU 开启、互联网关闭、machine shape 为 `NvidiaTeslaT4`。原 Notebook 63 个单元均未执行、没有保存输出或运行日志，所以其耗时和效果没有本地实测证据。
- N07 的 GLM-5.3/Flash V1 需要 19+6 个 GGUF 分段，共 395,698,802,464 bytes（约 368.5 GiB：GLM-5.3 为 278,084,054,464 bytes，Flash 为 117,614,748,000 bytes），以及 CUDA 13 `ntl-segrun`。N01/N04 的远程替代清单与这些分片的文件名和尺寸吻合；它们没有下载到本机，清单也不证明内容或模型版本相同。N07 源码还校验 `ntl-segrun` SHA-256 `9c39e3afc77c64c1930f438fef50f297a6a8a649252ab4af9f618804be84cc8c`。
- 395.7 GB 是两组分段在磁盘上的总文件尺寸，不是同时驻留显存的峰值。`ntl-segrun` 逐段处理并传递中间状态，但运行前仍需全套文件可读；基础模型、staging、状态文件和其它缓存另占磁盘，源码没有给出它们合计的实测峰值。当前 540 GiB 可用空间只说明裸分段体积可放下，不代表全套运行资产和临时副本都放得下。
- GLM 分段只是全部资源的一部分。cell 8 还硬检查基础栈的模型、adapter、训练/补充数据与预拟合资产路径；metadata 中列出 6 个模型和 9 个 kernel 来源。这些附件没有在本地形成可运行的 N07 资产树。

## 完整预测路径与评分重跑

- cell 8 对大量 `/kaggle/input` 根目录和字面文件路径执行无条件 `assert`。cell 9 只有在评分重跑环境变量缺失且测试集与内嵌的三行公开 fixture 完全匹配时，才写固定三行预览；它记录 `model_weights_loaded=False`，不是模型预测。
- 该预览并未绕过依赖检查：cell 8 的输入断言仍先执行，cell 11 仍验证 CUDA binary、6+19 个分段，并在普通 commit 路径对 Flash 第 0 段执行一次 CUDA decode smoke。评分重跑中 `KAGGLE_IS_COMPETITION_RERUN` 被源码用来关闭预览；届时执行完整基础栈。源码设 `V1_REHEARSAL_N=0`，因此不是拿训练样本做完整重跑。
- cell 9 可能先写出这三行 `submission.parquet`，随后 cell 11 因缺附件失败；文件存在不表示 Notebook 完成或包含模型预测。N07 的段预检位于基础栈运行之前，所以缺段时完整基础栈也不会启动。
- 完整基础栈先产生 CPU 读出和五个 L24 核心模型的 logits，再运行 complementary、ATLAS、双卡 GSQ-27B 和五折 Native Q8，融合成所有测试 ID 的基础输出。之后 V1 对基础预测中 GLM-5.3/Flash 概率较高的样本计算似然特征，更新选中行，未选中行保留基础模型结果。最终输出是覆盖所有测试 ID 的 Parquet。

## 运行预算

- 源码将 V1 截止时间设为 Notebook 启动后 8.7 小时，注释以 Kaggle 9 小时上限为前提；基础栈没有单独固定的总时长保证，必须先于 V1 截止完成。metadata 的 T4 形状与代码中两路 GPU 并发调度相配，M3 的 MPS 不能直接替代 CUDA runner。
- V1 最多取 30% 测试行，并按基础 GLM 预测概率排序；源码成本模型以作者一次 160,097 行测时为参照：Flash 固定 1,350 秒、每行 0.011308 秒；GLM-5.3 固定 1,819.9 秒、每行 0.019887 秒。估时另乘 1.1，至少要能处理 50 行，并为融合/写文件保留 180 秒。这些是 Notebook 中记录的估计，不是本机或本次 Kaggle 运行测得的耗时。
- N07 没有启用 N08/N10 的 `--priority-order --shrink` 超时保留策略。若估算发现少于 50 行可处理，或 GLM 子进程实际触发预算超时，V1 返回 `fallback_s10` 并保留基础栈结果；该回退发生在附件预检之后，不能解决缺失分段。

## 可运行的最小原逻辑组件

- **CPU smoke 通过。** 从原 Notebook cell 15 的 `core_math.py` 在内存执行 `finalize`，使用 18 类、36 条合成训练文本和 4 条合成查询。输出为有限 `(4, 18)` logits；softmax 行归一化最大误差为 `2.22e-16`。这个小组件完成概率再平衡和排版证据融合，不加载基础模型，也不构成真实预测或精度验证。它可在 M3 CPU 或带 2080 Ti 的主机 CPU 上运行，前提是 Python 数值依赖可用。
- Windows 2080 Ti 不在当前主机，故没有 CUDA 实测。用户报告这张卡有 22 GB；NVIDIA 标准 RTX 2080 Ti 参考规格为 11 GB，实际卡型/显存尚未核验，应以设备 `nvidia-smi` 为准。CUDA 13 官方支持 Turing 架构，但仍不能证明 N07 特定 `ntl-segrun` 构建和双 T4 调度能在该卡运行。完整 GPU 路径需确认设备、驱动、`sm_75` 代码支持和可用显存，再做段 0 decode smoke。[CUDA 13 支持架构](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)、[RTX 2080 Ti 标准规格](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=13)。

## 结论

目前可在 M3 上复用的是已通过合成 smoke 的 CPU 后处理函数；没有完整 N07 推理所需的模型资产、GLM 段或 CUDA runner。FAST 预览和 V1 `fallback_s10` 都不能作为完整原逻辑复现。完整复现需在兼容 CUDA 的双 T4 环境取得可核验的全部附件，并保存实际设备、阶段日志、V1 报告和最终输出校验。
