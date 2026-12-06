# N04 全流水线、运行门槛与轻量验证

审计日期：2026-12-06（Asia/Shanghai）  
审计对象：`source/latest/` 中未指定版本号拉取的 Notebook；SHA-256 `a5f6addedffab0d750cc2ef20fbe51af1dd6b7851343525512a3896dcea12983`。它不是受限的 V52。历史版 CLI pull 返回 403；不把 latest 说成 V52。

## 推理路径

| 阶段 | 原 Notebook 的工作 | 实际门槛和回退 |
| --- | --- | --- |
| 运行模式 | cell 1 用 `FAST_COMMIT = (KAGGLE_IS_COMPETITION_RERUN 未设置) 且 (test 行数 < 50)` 选择路径；完整初始化和主推理单元受 `not FAST_COMMIT` 保护。 | 本地 3 行样例、普通私有 Kernel push 都走占位预览；竞赛评分重跑若设置该环境变量会走完整路径。`V1_REHEARSAL_N=0`。cell 22 中的 FAST smoke 写在外层 `if not FAST_COMMIT` 之下，因而在 FAST 模式不可达；V1 cell 33 的内层 FAST 分支也同样不可达。 |
| 依赖和磁盘准备 | 完整路径定位官方数据、数据集和模型挂载；在 `/kaggle/temp` 重建约 190,588 行 prefit SVC/TF-IDF/distortion 资源；把 Llama 3.1 8B 复制至 `/tmp`；检查 PB115、DeBERTa、Qwen adapter、native/GSQ 和离线 wheel。 | 所需挂载要完整；可访问 GLM 替代数据只证明文件名、字节数对得上，未验证文件哈希或模型版本等价性。 |
| S10 主预测 | 主结构和 N01 相近：Qwen3 14B/8B reader、Llama 3.1 8B、Qwen2.5 14B、DeBERTa/adapter heads；序列长度最多 384，reader batch 8/16。聚合 prefit、cluster/embedding 辅助证据。Notebook 生成 comp stack 代码，但主调用的 `--comp_w 0.0` 不用其权重。 | 需要 CUDA/T4、Triton、自定义 3-bit 解包核和 CUDA 13 `ntl-segrun`；reader 前向后需留至少 1 GiB 显存。 |
| Native 和 GSQ 补充 | native Q8 Qwen reader 汇合 5 fold，share `0.40`、最低一致度 `0.35`；文本邻组以 Qwen embedding 计算。Qwen3.8-27B GSQ3 reader share `0.03`、最低一致度 `0.30`。 | GSQ worker 断言单张可见 CUDA GPU、SM 7.5+。主阶段截止 7h、最迟 4.5h 不再启动 GSQ；与 N01 不同，N04 命令未传 `gsq_timeout`，因此 deadline 只阻止晚启动，不为已启动的 GSQ 子进程提供硬超时。 |
| V1 GLM 似然 | 完成 S10 logits 后，`ntl-segrun` 以 GLM-5.3-Flash 和 GLM-5.3 两遍 token likelihood 构造 PB115 特征。主头为 115 特征（54 行级 + 61 token 对齐）：18 类以 55% LR + 45% 三个 LightGBM 均值，3 类头 50/50；成功时输出再与 legacy 54 特征似然头按 75%/25% 混合。alpha=`0.25`，最多覆盖 30%，按优先级选行并 shrink。 | 25 个 GGUF 分片和完整 PB115 训练资源不可少；最少 50 行、保留 180 秒、整体截止 8.8h。时间不够或有效行不足就回退到 S10；改动超过总预测的 25% 会触发 sanity failure。 |
| 家族后处理 | sibling odds 在 GLM 似然之后对非 GLM 预测计算质量守恒的 family residual；配置 guarded Fable return，并按 V1 posterior 对齐 typography filter。 | `sibling_agreement` helper 有定义但未被调用，也没有 N01 的 Qwen confirmation file/通道。最终输出为 `/kaggle/working/submission.parquet`。 |

## 资产、内存与时间关键点

- **大模型附件**：metadata 有 24 个有效 dataset 引用（另有 3 个空槽）、10 个上游 Kernel 和 9 个模型来源。GLM 的 25 个 GGUF 分片按依赖清单约 395.7 GB。本机没有 GGUF、`ntl-segrun`、CUDA 13 动态库或完整目标模型组。
- **镜像风险**：source 将三组分片指向 `jamesliebel/*-mirror`。deploy 把 owner/slug 映射到 `jinghengwu` 三份附件，文件名与字节数满足代码断言；分片内容哈希、原镜像等价性、实际 Kaggle 挂载都未验证。不能把“目录能找到”当成权重等价。
- **本机缓存**：官方训练集 2,699 行、公开测试集 3 行；本地有 PB115 训练特征（Flash 25列、GLM53 25列、paired token 61列），但没有任何测试行逐 token GLM/Flash likelihood。模型缓存只有部分 N09 Qwen3 Base layers，不是 N04 模型组。MPS 可用，CUDA/Triton 不可用。
- **显存**：源代码要求 CUDA/T4，reader batch 8/16、max length 384，并在模型前向后断言至少 1 GiB 空闲；GSQ 另需一张 SM 7.5+ 可见 GPU。没有真实 N04 GPU 峰值测量，不能声称模型已适配本机或远端部署。
- **似然时间估算**：按源码成本常量对 160,097 行全量估算，Flash 为 `638.4 + 0.01172×行数` 秒（约 42 分钟）；GLM-5.3 为 `1325.7 + 0.019489×行数` 秒（约 74 分钟）。这是预算模型，不是运行测量。平台 kernel 上限 9h；源码用 `RUN_LIMIT_S=7h` 设 reader 辅助阶段 deadline 基准，V1 截止为 Notebook 启动后 8.8h；不能把这些预算值当作已实测硬运行时长。N04 GSQ 已启动后没有独立超时，可能挤压似然阶段预留。
- **3 行路径**：V1 的 `int(0.30×3)=0` 行上限，且小于 50 行门槛，必然不能验证 V1；若硬跑完整模式则回退 S10。

## FAST_COMMIT 的实际结果与验收含义

cell 1 快速分支创建全为 `gpt-5.5` 的占位预测；FAST 模式下主 reader 和 GLM/sibling 代码都跳过，不会把该表替换成模型输出。cell 22 的 smoke 测试与 cell 33 的 V1 smoke 由于外层和内层 FAST 条件相反而不可达。末尾 `variant-proof.json` 只核验 parquet 的列、ID 和标签成员关系，`variant='A'` 也不标识似然头执行成功。故普通私有 push 可完成格式验证，但不是原模型复现。

完整路径验收包括 `id/model` 列、样本量、ID 顺序/唯一性、非空标签和训练标签集合；V1 另核验输入 logits 的 ID 对齐、时预算、有效覆盖数、输出顺序及最多 25% 预测变化。它仍没有 score 或隐藏测试精度门槛。Notebook 输出为空，没有保存原作者的可复核推理结果。

## 已运行的最小原逻辑组件

运行命令（仓库根目录）：

```bash
reproduction/.venvs/ntl-r01-n09-mps/bin/python reproduction/runs/NTL-R01/N04/minimal_cpu_component.py
```

脚本从 SHA 固定的源 Notebook 读取嵌入模型 JSON 和原始 `build_54_matrix/member_logp`，用本地真实训练特征生成 2,699×18 log-probability。运行耗时 0.054 秒，所有输出有限，最大绝对 log-sum-exp 为 `4.8919e-16`；结果哈希 `e58767862e45a378c04bf5743fb33f1a5b53289156a8b1bff175dd76f5e8bec9`。完整特征/模型哈希在 [minimal-cpu-check.json](minimal-cpu-check.json)。

**组件状态：PASS_WITH_KNOWN_RISK。完整 N04/V52 或 latest 复现状态：INCONCLUSIVE。** 这是训练行的 in-sample 回退头计算；没有生成测试预测、正式分数或竞赛提交。缺少测试行逐 token 似然使 115 特征主头无法本地执行。

## 远端下一步门槛

私有部署目录已准备但未推送。最近只读平台记录（06:24 CST）中 N02/N03 仍为 `QUEUED`；父任务确认两个 Kaggle GPU 槽位满。本轮没有再查询或更改队列。完整运行之前需等待 GPU 槽位、确认全部输入挂载、验证三组 GLM 替代分片的内容身份，并准备一个可审计的私有 rehearsal harness 显式跳过 FAST_COMMIT。对当前 3 行 test 直接 `kaggle kernels push` 只会获得格式通过的占位表；不得记作似然或 sibling-odds 复现。N04 还应先解决 GSQ 子进程缺少硬 timeout 的风险。

**状态刷新（2026-12-06 07:14 CST）**：N02/N03 仍为 `QUEUED`，输出读取无日志或预测文件；GPU 已用 0.00/30h。N04 没有推送或排队。本机最新验证只覆盖本报告中的训练集 in-sample `member_logp` 组件。
