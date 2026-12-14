# N01–N10 访问失败与替代来源分诊

检查日期：2026-12-06（Asia/Shanghai）。本报告综合本地 retrieval / failure 记录，并做只读 Kaggle 状态与公开替代附件清单查询；未改 Notebook、数据或远端任务。

## 判读原则

- HTTP 403、`Permission denied`、404、GPU session cap 和“返回成功但没有目标文件”是不同观测。单次 403 只说明该次请求没有获得资源，不能单独证明资源为 private、资源已删除或用户账号无权限。
- 记录保留请求目标、API 操作和后续结果。对于用户要求跳过的受限历史版本/附件，不继续尝试绕过访问限制；以可获得版本做 fallback 时单独标明来源身份。
- “公开替代”仅表示列表/文件名/字节数可见，除非另外说明，不代表文件内容、模型版本或权重等价。

## 逐项分诊

| Notebook | 不可访问 / 缺失对象与实际证据 | 能否断言是 private | 公开替代及当前证据 | 对复现的影响 | 最小下一步 |
|---|---|---|---|---|---|
| **N01** | V22（`/22`、`/375920774`）kernel pull 返回 403；SDK `version_label` 查同两值返回 404。三个 `jamesliebel/*-mirror` GLM Dataset 文件清单返回 403。详见 [blockers](06_BLOCKERS.md#n01-历史源码和依赖) 与 [manifest](N01/manifest.json)。 | **不能。** 记录只证明这些历史请求未取回；SDK 的 404 也不证明版本已删除。 | 未指定版本的 latest 已拉取，但不是 V22。N01 latest metadata 本身列出三个 `jinghengwu` GLM Dataset；本轮只读 `datasets files` 均能返回分片清单，文件名/字节数符合代码断言，约 395.7 GB，未下载/hash。 | 可将 latest 作为独立 fallback；不能复现或宣称复现 V22。完整 latest 仍缺大量 reader/adapter/GSQ 与 CUDA runner 资产。 | 不再追查受限 V22；若继续，固定 latest SHA 与公开附件版本，再由私有 full-path rehearsal 验证挂载和分片内容。 |
| **N02** | 首次 `kernels push` 在 `kernels.KernelsApiService/SaveKernel` 返回 403，输出还报 title/slug 不一致；移除原作者 `id_no` 并调整标题后再次 push 成功，v1 最终 `COMPLETE`。证据见 [blockers](06_BLOCKERS.md#n02-部署失败) 和 [N02 investigation](N02/QUEUED-RUN-INVESTIGATION.md)。 | **不能，且更像请求元数据校验问题。** 后续相同代码可成功创建 kernel，但没有独立证明第一个 403 的唯一原因。 | 原 FAST_COMMIT kernel `zhangjiaweii/ntl-r01-n02-repro` v1 `COMPLETE`；单独的 200 行 full-path rehearsal `zhangjiaweii/ntl-r01-n02-fullpath-rehearsal-200` 在 18:37 精确查询仍为 `RUNNING`。 | 初次 push 失败没有造成模型/数据访问阻塞；FAST_COMMIT v1 不能证明完整方案；当前 rehearsal 尚无可读日志/输出。 | 不重试旧 push；继续只读监控 full-path rehearsal，终态后检查真实阶段日志和最终输出。 |
| **N03** | 本地记录未发现目标 Notebook/历史版本/附件返回 403。较早 status 查询的权限回执涉及别的 slug，不应归到 N03。 | **无可判定的 403 资源。** | 依赖是已列出附件的 N02 子集；本轮只读 status 为 `COMPLETE`。 | 当前主要缺口是完整 Stage 2/Stage 3 评分，不是 403。 | 无需访问恢复动作；按 N03 自己的全路径和 OOF 验收推进。 |
| **N04** | V52 的版本 pull `/52` 返回 403。Notebook 源码写入的三个 `jamesliebel/*-mirror` Dataset 清单不可读（403），metadata 中对应三槽为空。证据见 [N04 report](N04/REPORT.md)、[manifest](N04/manifest.json)。 | **不能。** V52/旧镜像均只能标为“本次请求不可访问”；按用户要求跳过，不推断私有或已删除。 | 未指定版本的 latest 可读取，非 V52。deploy 用三个公开 `jinghengwu` Dataset 映射 GLM 分段。本轮只读文件列表查询成功，19+6 段齐全，文件名/字节数与断言吻合；内容 hash 和旧镜像等价性未知。 | 可复现 latest fallback 的候选路径；不能代表 V52。约 395.7 GB 分片、CUDA 13 `ntl-segrun` 和完整 reader 仍是完整推理门槛。 | 不再碰 V52/旧镜像；如果运行 latest，先用远端 rehearsal 检查附件实际挂载、binary 与至少一个分片 decode。 |
| **N05** | 指定 V12 kernel pull 返回 403；旧 slug 不带版本的 latest pull 返回 404。记录显示从当前页面取得的新 canonical slug 后 latest pull 成功。证据见 [source retrieval](N05/evidence/source_retrieval.md) 和 [analysis](N05/ANALYSIS.md)。 | **不能。** 403 不能判定 V12 private；旧 slug 的 404 后来由 canonical slug 变化解释一部分，但不能解释历史 V12。 | canonical latest 可访问，但不是 V12；当前 Notebook bytes 和代码身份固定为 latest fallback。没有可替代的、经证实等同 V12 的公开副本。 | 可分析/验证 latest，但目标历史分数与版本身份不能复现。主模型资产仍不齐。 | 将 V12 标记跳过；若做 fallback，始终写 latest 并固定哈希，不复制 V12 标签。 |
| **N06** | private clone 的预检查先返回 `kernels.get permission denied`；后续 status 返回 `GetKernelSessionStatus` 404、source pull 返回 `GetKernel` 403，且无 run ID。push 记录显示的是“Maximum batch GPU session count of 2 reached”，不是 403。证据见 [private push attempt](N06/evidence/private_push_attempt.md)。 | **不能。** 状态、回拉失败不能证明 kernel private 或已创建；session-cap 错误说明当时推送额度满，不说明附件权限。 | 原始 latest 源可以读取；没有已核验的远端私有副本可作为运行替代。若后续重新授权部署，附件清单需逐项核实。 | 当前只能信任本地 synthetic/core 组件；不能把未确认的私有 kernel 当作跑过。 | 不反复 pull；先通过 `kernels list --mine` 和一次 status 确认是否存在。无记录则等 GPU slot 后再用当前合规元数据创建一次。 |
| **N07** | pathfix rehearsal push 成功后，尝试只读回拉本人 `/1` Notebook 时 `GetKernel` 返回 403；当时 status/logs 另有排队和日志接口错误。证据见 [N07 README](N07/README.md)。 | **不能。** 403 只阻断源回读；不能推断数据挂载不可访问。当前 rehearsal 已有本地 SHA 与远端运行记录。 | 原 GLM 镜像路径经兼容包映射到公开 `jinghengwu` 分段；其余输入路径已修复 namespaced mount。公开清单可查；本轮只读 status 显示 N07 full-path rehearsal `COMPLETE`。 | 来源回读无法做远端源码差分核对；但 N07 的路径预检问题与 403 无关，完整输出应以 rehearsal 日志和 artifact 验收为准。Rehearsal 使用训练文本，仍为 NO_SCORE。 | 不重试 `GetKernel`；使用本地候选 SHA、已保存日志和 outputs 做完整验收。 |
| **N08** | 早期 `kernels.get permission denied` 出现在对 N05/N06/N07/N08/N10 等旧/错 slug 的状态 sweep；后续按本人正确 slug 查询有明确状态。未见 N08 目标附件本身的 403 证据。 | **不能。** 旧权限回执不定位到 N08 附件；正确 slug 后运行状态可查询。 | GLM 分段源映射到公开 `jinghengwu` Dataset。N08 full-path rehearsal 的本轮只读 status 是 `COMPLETE`；这证明任务终态可读，不自动证明每个模型成员都成功。 | 旧错误不再阻断状态查看。全路径 rehearsal 有阶段缺项风险，按现有 README 需要看 `comp_stack` 修正版及逐成员输出；训练样本 rehearsal 不是评分。 | 对照远端 logs/output 验收各成员、GLM 覆盖和 Stage3；不重复查询旧 slug。 |
| **N09** | `lightningv08/ntl-lora24-fivefold-training` 仍有历史 `GetKernel` 403；N09 自有 slug 的旧 404 发生在 kernel 创建之前。后续创建的私有 `ntl-r01-n09-eos-audit` v1 已 `COMPLETE`，v2 正排队。旧模型文件列表 CLI 请求 404 是调用格式问题；Python SDK 版本文件清单读取成功，且远端运行日志已实测 EOS `<|im_end|>`/151645。 | **不能。** 上游训练源 403 不足以断言为 private；自有 slug 旧 404 已由创建后实际运行消除。 | 本机 Lucas Boesen 8B 单阶段五折源码不是目标两阶段 8B/14B 配方；缺少可核验目标 Stage A/训练源，仍阻断完整无泄漏集成 OOF。Kaggle 与本地 tokenizer 默认 EOS 不同，三行本机对齐复跑硬标签不变；远端概率差异待 v2。Qwen 权重清单文件名/大小匹配但无内容 hash。 | 403 仍是目标训练源访问边界，不是 N09 推理路径阻塞；旧的模型列表 404 不再是 blocker。公开三行无标签运行只能做推理兼容验收，不能给分。 | 不重试拒绝的上游训练 Kernel；完成 v2 概率对照后记录 tokenizer 影响。详细运行见 `N09/kaggle-v1/KAGGLE_VALIDATION_V1.md`、`N09/local/EOS_PROBABILITY_AUDIT.md`。 |
| **N10** | 当前原 Notebook 所指的三个 `jamesliebel` mirror 可读取到的文件列表只有 98-byte README，没有 25 个预期 GGUF；这是“可访问但目标文件缺失”，不是 403。早期对错误 owner/slug 的 `kernels.get permission denied` 不等于 N10 资源私有。 | **不能，也无 403 证明这些镜像 private。** 现有证据是缺目标文件，而非拒绝访问。 | compatibility 包改用三个公开 `jinghengwu` 分段 Dataset，文件名/大小符合断言。当前只读 status：N10 compatibility v1 `COMPLETE`，N10 200-row full-path rehearsal `RUNNING`；是否真实挂载、分段 runner/阶段完整性需日志和输出判定。 | 原始镜像不能满足当前 Notebook；replacement 可作为候选，但哈希/版本等价性仍未验证。FAST_COMMIT v1 完成不证明完整 GLM 推理；rehearsal 用训练文本，NO_SCORE。 | 等当前 rehearsal 到终态，再核日志中的 25 段、CUDA runner、Stage 1/2/3 和输出；保持源数据 hash 未核验这一限制。 |

## 本轮只读刷新

2026-12-06 18:37 CST 通过 Kaggle CLI 查询本人 kernel status：N02 的原 FAST_COMMIT v1、N03、N07、N08 为 `COMPLETE`；N02 与 N10 的 200 行 full-path rehearsal 均为 `RUNNING`；N10 的 compatibility v1 为 `COMPLETE`。这些状态只说明任务终态/运行态，不推断附件公开性或精度。对三项 `jinghengwu` 替代 Dataset 的 `kaggle datasets files` 查询均成功返回文件清单；没有重试任何历史 403 endpoint。

## 总体结论

- 已有可证的 403 主要是历史版本访问、旧 mirror 清单、Notebook 读取/创建请求；**没有一项仅凭 403 足以判定资源为 private**。
- 能绕开的情况分三类：用可获取的 latest 做明确 fallback（N01/N04/N05）；用公开 `jinghengwu` GLM 分片替代旧 mirror（N01/N04/N07/N08/N10）；修正本地 Kaggle kernel metadata 后重新创建成功（N02）。替代均不自动继承历史版本身份。
- 仍不可用或未证实的内容：N01 V22、N04 V52、N05 V12、N09 被拒绝的上游 LoRA24 训练源；N06 私有 clone 是否创建；N09 目标上游 LoRA24 训练源（403）；Kaggle EOS 概率对照仍等 v2。旧 GLM mirror 与公开替代内容是否等价。
- 最新 private full-path rehearsal 状态为 N07/N08 `COMPLETE`、N02/N10 `RUNNING`，均使用训练文本，只能作为执行排练（NO_SCORE）。完成运行与可信评分仍要分别验收。
## N09 更新（2026-12-06 22:12 CST）

- N09 私有 EOS audit v1 已完成；Kaggle tokenizer 输出 `<|im_end|>`/151645。本机默认 `<|endoftext|>`/151643；对齐后的三行硬预测与默认本机、Kaggle v1 相同，但本机概率最大单元差为 0.01729。v1 没有导出远端概率。
- N09 私有 kernel v2 已推送以导出 3×18 logits/probability 工件，当前 `QUEUED`；普通状态查询成功，日志 follow 接口曾返回 500，未重推。运行不挂载 GLM 模型。
- Kaggle Python SDK 已成功列出 Qwen3 模型版本文件清单（tokenizer_config 9,675 bytes）；本机文件 9,678 bytes。没有下载完整模型档案；确切 token config 内容仍未获取，权重 shard 内容 hash 仍不可见。
