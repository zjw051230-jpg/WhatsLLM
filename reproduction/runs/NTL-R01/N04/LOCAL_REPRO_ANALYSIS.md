# N04 本地复现分析：版本、替代附件与可运行边界

审计日期：2026-12-06（Asia/Shanghai）。原始 Notebook、官方数据未改动；未推送 Kaggle。

## 目标版本与 403 处理

- 目标为 lightningv08 的 V52。按版本拉取 `/52` 返回 403；按用户要求先跳过这个历史版本，不把当前 latest 当成 V52。
- 403 表示本次请求无法访问，单独不足以判断资源一定是私有、已删除或失效；本轮不继续尝试绕过访问控制。
- 未指定版本号的 latest 可拉取，原件保存在 `source/latest/`，SHA-256 为 `a5f6addedffab0d750cc2ef20fbe51af1dd6b7851343525512a3896dcea12983`。其版本号未由平台返回值固定，作者标称的 0.724 也未独立复现。

## 可用公开替代 GLM 附件

- latest 原 metadata 有 27 个 dataset 槽位，其中 3 个为空；源码仍写入三个 `jamesliebel/*-mirror` 路径。其文件清单请求返回 403，按用户策略先不处理这些历史镜像。
- 本地 deploy 副本将三个空/旧路径映射为公开可列目录的 `jinghengwu/ntl-glm53-iq3xxs-segs-a`、`jinghengwu/ntl-glm53-iq3xxs-segs-b`、`jinghengwu/ntl-flash-iq3xxs-segs`。metadata 与少量路径查找代码做了适配，似然、分类、校准和 sibling-odds 逻辑未改。
- 替代源当前清单含 19 个 GLM-5.3 段和 6 个 Flash 段；文件名与字节数逐项符合源代码断言，合计约 395.7 GB。它们尚未下载到本机、未做内容 hash，旧源与新源的模型版本等价性未证明。文件列表可见不等于 Kaggle Notebook 实际挂载成功。

## 本机资产与可验证代码

- 本机有官方 train 2,699 行、公开 test 3 行；另有 PB115 训练侧特征，包括 Flash/GLM 行级特征和 paired-token 特征。因此可以检查特征表 schema、ID 对齐和训练行的回退头计算。
- 本机没有官方 test 的逐 token GLM/Flash likelihood、N04 所需完整 reader/adapter、GSQ3 27B 权重、25 段 GGUF、`ntl-segrun` 或 CUDA 13 动态库。当前 Qwen3 8B/14B 缓存是 N09 使用的截断前缀，不等于 N04 模型组；其余 24 个有效 dataset、10 个上游 kernel、9 个模型来源也没有完整本机缓存。
- M3 Max 支持 MPS，但 N04 主路径依赖 CUDA/Triton、CUDA 13 runner、T4 兼容的显存与子进程。Windows RTX 2080 Ti 未连接或实测，不能据报告的显存规格断定 N04 可跑。
- 已执行原 Notebook 的 54 特征 fallback `member_logp`，输入为真实 train 特征，输出 2,699×18 有限 log-probability，最大归一化误差约 `4.9e-16`，耗时 0.054 秒。这个分支是训练行 in-sample 组件检查，不是留出预测；它不能替代依赖 per-token likelihood 的 115 特征主头，也没有产生评分。
- 公开 test 仅 3 行且无标签。FAST_COMMIT 产生 `gpt-5.5` 占位输出；即使强行进入 V1，30% 覆盖上限向下取整为 0，且低于至少 50 行门槛，不能验证似然或 sibling odds。普通格式 proof 不等于模型执行成功。

## 当前可执行路线与验收边界

1. **按要求跳过：**V52 历史源，以及无法读取的 `jamesliebel` 镜像版本/内容；不再尝试绕过其 403。
2. **可继续的 fallback：**对哈希固定的 latest 使用现成公开替代分片，但先把内容等价性作为未决风险。要验证 Kaggle 环境，只能通过一次私有完整路径 rehearsal 检查挂载、CUDA runner、分片 smoke、真实 S10/似然覆盖和输出日志；不能以当前 3 行 FAST_COMMIT 作为结果。运行前还要为缺失的 test token likelihood 准备至少 50 条有标签 holdout 输入，且 holdout 标签不能用于拟合或调参。
3. **本机继续项：**115 维头 OOF 与 54/115 维配对消融均已完成、独立验收通过。相同折分和 LR/LGB 参数下，新增 61 维带来稳定的读出头增量；但特征缓存未按折重算，且高维度改变 L2 几何。没有 CUDA 运行器、25 个 GGUF 分片或逐 token likelihood 时，仍不能从本机完成 N04 主路径。GSQ 子进程缺少独立硬 timeout 的源码风险需保留在运行监控边界。
4. **当前完成范围：**源码理解、公开替代附件清单核对、54 特征训练内计算。完整 latest 预测、V52 复现和可信分数仍未完成。

证据与可复跑材料见 [源码浅析](REPORT.md)、[流水线审计](PIPELINE-AUDIT.md)、[本机/远端可行性](LOCAL-REMOTE-READINESS.md)、[组件验收](minimal-cpu-check.json)、[附件文件清单](dependency-probes/) 与 [版本/资产 manifest](manifest.json)。latest 200 行 full-path rehearsal 候选的静态审计、ID 样本 smoke 与排队门槛见 [推送前审计](local-assessment/PREPUSH_AUDIT.md)；该候选不代表历史 V52，公开镜像权重的内容等价性仍未验证。


## 新增的配对读出头实验

同折的 54/115 维特征消融与逐类 recall 复核已完成。总体读出指标稳定改善，但收益集中在少数读者类别：Gemini 3.1 Pro Preview 增幅最大；GPT-6 Astra、Claude Fable 5、Qwen 3.8 Max 在 5 组切分中均未改善。这能指导后续检查新增的 GLM token 对比特征如何影响类别边界，不能视作完整 N04 系统的类别级效果。详情见 [配对消融报告](local-assessment/pb115-head-prompt-group-oof-54-vs-115/REPORT.md)。
