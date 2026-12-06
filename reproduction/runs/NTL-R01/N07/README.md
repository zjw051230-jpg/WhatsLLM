# N07 GLM 双模型似然：源码浅析与运行条件

## 来源与完整性

- Kaggle 来源：[`estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4`](https://www.kaggle.com/code/estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4)，本地和在线只读拉取均为 `latest`，Kernel ID `144386848`；没有锁定历史计分版本。
- 原始 Notebook：[`0-689-real-glm-5-3-likelihood-on-2xt4.ipynb`](original/0-689-real-glm-5-3-likelihood-on-2xt4.ipynb)，SHA-256 `78811af1627e045960c60d0c091b5d518aa379aa9f4385448d87cd63b98b1b16`。保持原件未修改。
- 独立比对：从 Kaggle 重新只读拉取的 Notebook 与本地原件 SHA 相同；线上与本地 `kernel-metadata.json` SHA 也相同（`e68cd05656cf8341ec5d1fff472c14d65d29b0f97e7b425ad6ee44ca1fa951de`）。三个空 dataset 引用不是本地下载或整理造成的。

## 三个空 `dataset_sources` 的对应关系

线上和本地 Kernel metadata 的 `dataset_sources[0]`、`[1]`、`[2]` 都是空字符串。Notebook 第 0 单元的 “Inputs added for V1” 将这三项新增输入列为 Jamesliebel 的 GLM 分段 GGUF 镜像：

| metadata 索引 | Notebook 中写出的 dataset slug | 代码实际要求 |
|---|---|---|
| 0 | `glm53-flash-iq3xxs-segs-mirror` | 6 个 `flash_iq3xxs-seg*-of-06-*.gguf` 文件 |
| 1 | `glm53-iq3xxs-segs-a-mirror` | 与索引 2 合计提供 19 个 GLM-5.3 分段文件 |
| 2 | `glm53-iq3xxs-segs-b-mirror` | 与索引 1 合计提供 19 个 GLM-5.3 分段文件 |

这是根据 Notebook 自己对 V1 新输入的列举和代码文件模式所作的映射；空字段本身没有保留 owner、dataset ID 或版本，不能据此确认这三个 Dataset 目前仍可访问、具体版本或许可。Cell 11 递归查找文件并只检查数量/文件名，不校验每个 GGUF 的哈希。重新部署前需把这三项解析成有效的显式来源，或找出包含相同预期文件的替代挂载并核对文件清单。

另一个独立的 Kernel 依赖是 metadata 中的 `estopadilla/ntl-glm-likelihood-train`。Notebook 用它提供 `ntl-segrun` 和 CUDA 13 `lib/`；这不是上述三个 Dataset。代码要求二进制 SHA-256 为 `9c39e3afc77c64c1930f438fef50f297a6a8a649252ab4af9f618804be84cc8c`，且要求 `libcublasLt.so.13` 存在。

## 流水线浅析

Notebook 分成已有分类栈和新增 GLM 似然阶段。作者说明 GLM-5.3 与 GLM-5.3-Flash 分别被切成 19 段和 6 段的 GGUF；`ntl-segrun` 一次加载一个段，逐段传递 token hidden state，最后提取 log probability、entropy、二阶 log probability 和 rank 等分数。文本最多使用前 160 个 token。

1. **基础栈**（第 6–59 单元）：包含 Qwen3 Embedding 五折分类器、稀疏文本和冻结读出、补充专家、GSQ 与 ATLAS 等。完整路径按顺序运行隔离 GPU 子进程，两个 8B 核心成员并行占用两张卡，随后融合并写出基础 logits 与 Parquet 预测。
2. **GLM 似然 V1**（第 60–61 单元）：按基础栈对 `glm-5.3` 与 `glm-5.3-flash` 的总概率排序，只取时间预算容得下的顶部样本，最多覆盖测试集的 30%。两模型似然形成 54 个特征，训练好的 Logistic Regression member 与基础 logits 混合；未选中的文本保留基础栈预测。Notebook 预期在 `/kaggle/working/v1/report.json` 记录覆盖数、预测改变量和用时。
3. **输出校验**：完整路径检查输出列为 `id, model`，ID 顺序与测试 CSV 一致，预测非空。提交工件为 `/kaggle/working/submission.parquet`；基础栈还会写 `/kaggle/working/inference-logs/` 下的阶段日志。

作者在说明中报告公开分数 0.689，对照基础栈为 0.682，并给出 OOF 增益。说明也明确限制：基础栈本身没有 OOF 预测，公开分数可能有约 ±0.009 波动，隐藏重跑没有日志，因而不知道隐藏集实际有多少文本走了似然阶段。这些是作者在 Notebook 中的陈述；此处没有独立复算或确认分数。

## 快速预览与完整运行的区别

- Cell 8 会先检查大量输入根目录和文件路径。Cell 9 只在测试 CSV 与内嵌的 3 行公开样例 ID、文本字节数和指纹完全匹配时，写入固定的格式预览及 `.mode.json`；该预览不是模型推理。`V1_REHEARSAL_N` 默认为 0。
- Cell 8 的注释说短预览“不载权重”，但 Cell 11 在 `V1_ENABLED=True` 时仍会校验 `ntl-segrun` 二进制、检查 6+19 个 GGUF 分段，并在非竞赛重跑时对 Flash 的第 0 段执行 GPU smoke test。也就是说，即使预览路径跳过完整基础栈和 GLM 队列，它仍需要可用的 GLM 分段与二进制运行时，并会加载一个 Flash 段；这和 Cell 8 的注释不完全一致。
- 完整竞赛重跑由 `KAGGLE_IS_COMPETITION_RERUN` 区分，执行基础栈和 V1。V1 在总时钟约 8.7 小时前截止；可评分样本少于 50 行时保留基础栈输出，超过时按排序部分评分，Flash 阶段超时后 GLM-5.3 只处理仍在预算内的顶部样本。

## 可运行条件与待核证项

- **挂载**：`competition_sources` 要提供 `/kaggle/input/competitions/name-that-llm/{train,test}.csv`。Cell 8 对多组 Dataset、Kernel 和 Model 路径做硬断言；仅 metadata 能列出来源不代表本次实际挂载成功。上面的三个空 Dataset 字段必须先解析。
- **GLM 依赖**：需要全部 25 个 IQ3_XXS 分段文件和精确的 `ntl-segrun` + CUDA 13 运行库。脚本离线运行，metadata 也设置 `enable_internet: false`；不能在执行时从网上补齐。
- **环境与算力**：metadata 启用 GPU，记录 `machine_shape: NvidiaTeslaT4` 和固定 BYOD Docker 镜像 `sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`。Notebook 的耗时规划和并行代码以两张 T4 为前提；运行时应从日志确认设备数及 CUDA 可用性。作者说明两模型量化权重约 278 GB 与 117 GB，需依赖分段读取而非一次装入显存。
- **时间/存储**：Notebook 以 Kaggle 约 9 小时上限安排任务，把 V1 截止设为 8.7 小时。基础推理、分段读取、解包预拟合缓存和本地 staging 均消耗大量时间与临时磁盘；应确认实际空闲磁盘、内存和运行时预算。
- **版本和证据**：获取对象是未固定版本的 `latest`；外部来源版本和许可仍未逐项核实。正式复现应保存实际挂载清单、运行日志、`v1/report.json`、预测工件和设备信息，并把作者报告分数与本次结果分开记录。

本次只做静态源码与 metadata 核查，没有运行 Notebook、改动作者原件或进行正式竞赛提交。当前 README 记录的是可运行前提和需要先解决的空依赖，不代表这些前提已满足。

## Kaggle v1 运行结论

2026-12-06 08:14 CST，本人账号 `zhangjiaweii/ntl-r01-n07-compat` v1 状态为 `ERROR`。日志显示首个输入预检单元检查了 33 个输入根和 101 个字面路径，82 项缺失，约 9 秒退出；尚未加载模型、运行 GPU smoke 或写出 submission。部署只补了 GLM 来源 metadata，没有把作者代码写死的 `/kaggle/input/<slug>` 全面映射到 namespaced 挂载。本机审计确认 82 项均可唯一映射到 11 个已声明 Dataset 根，且这些来源都在 N08 的已完成运行中通过来源/模型预检；后续只读核对 Kaggle 当前文件清单发现 82/82 路径均有精确文件或目录前缀，且做成路径改写演练后仍逐字还原原模型代码；详见 [路径映射审计](kaggle-v1/INPUT_PATH_AUDIT.md)。这进一步支持平铺/命名空间路径不匹配，但不证明失败运行的快照内容或完整推理可行。


## 后续执行准备

纯路径修复的私有包曾因 Kaggle 批处理 GPU session 上限未启动。之后另准备 `deploy-rehearsal/`：包含五个 namespaced 路径修复和 `V1_REHEARSAL_N=200`，归一化后只有这六个预期单元与原始 Notebook 不同。200 行最多覆盖 60 行，满足 V1 的 50 行最小门槛；训练集文本只验运行，结果标记 NO_SCORE。构建审计见 `local-assessment/fullpath-rehearsal-package-audit.json`。

## Kaggle full-path rehearsal v1

2026-12-06 10:43 CST，N10 compatibility v1 释放批处理位后，私有推送 `zhangjiaweii/ntl-r01-n07-fullpath-rehearsal-200` v1 成功。Notebook SHA 为 `7742796e8e9cddef6de5f05727fac15d2157f00deeea6ac65f93958d885aba62`，metadata 为 Private、NvidiaTeslaT4，共 63 个单元。首次观察运行是在 13:41；截至 14:24 仍为 `RUNNING`，普通 logs 和 `kernels output` 都没有阶段信息/文件。训练集文本只作 NO_SCORE 运行排演。候选清单见 [`FULLPATH_REHEARSAL_QUEUE.csv`](../FULLPATH_REHEARSAL_QUEUE.csv)。

### Rehearsal 尾部的 GPU 并行一致性检查

cell 62 在 GLM V1 之后还会对 64 行执行额外的 `q8v5`、`ll8v5` core parity：分别比较原来的双 GPU 路径与各自单 GPU 路径，并写 `v1/core_parity.json` 与逐项日志。它不是生成预测所需的成员，但其子进程和断言仍可能使整个 Notebook 在提交表已写出后才失败。完成验收时要分开记录主 S10/V1 输出和这段诊断。cell 中“np 未导入”的旧注释与当前源码不符，因为代码已在该块内 `import numpy as np`；应以真实异常日志为准，不把注释当作失败证据。

同一时段尝试只读回拉刚推送的 `/1` 源码，Kaggle `GetKernel` API 返回 `403 Forbidden`。不继续重试；本机 SHA 和 push 成功记录仍在。该 403 只阻断远端源文件回读核验，不改变已接受的 kernel，也不表示其挂载数据不可访问。

## Full-path rehearsal v1 结果

2026-12-06 15:32 CST，`zhangjiaweii/ntl-r01-n07-fullpath-rehearsal-200` v1 完成，实际运行约 6,778 秒。基础 S10 的 11 个配置成员、Stage 2 的 Flash 与 GLM-5.3（各 60/60 行）、最终写表和双卡/单卡 parity 均完成。`v1/report.json` 为 `status=applied`、`n_selected=60/200`，已达到 50 行验收门槛；`submission.parquet` 的 200 行 ID 顺序与固定训练集样本完全一致，schema 和 18 类标签均通过。Q8V5 与 LL8V5 的六个 adapter 双卡/单卡最大绝对差异都为 0.0。结论为 **full-path rehearsal PASS / NO_SCORE**，完整指标和工件路径见 [验收报告](kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md)。
