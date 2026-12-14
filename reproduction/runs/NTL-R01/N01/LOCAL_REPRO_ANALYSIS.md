# N01 本地复现分析：版本、资产与可运行边界

审计日期：2026-12-06（Asia/Shanghai）。原始 Notebook、官方数据未改动；未推送 Kaggle。

## 目标版本与 403 处理

- 目标是 lightningv08 声称的 0.730 V22（scriptVersionId `375920774`）。按版本拉取 `/22`、`/375920774` 返回 403；SDK 版本查询分别返回 404。按用户要求，V22 的受限历史资源先跳过。
- 403 只能证明本次请求未获访问，不能独立确定是私有数据、权限或平台原因，也不能据此断言版本已删除。
- 未指定版本号的 latest 可以下载，原件保存在 `source/latest/`，SHA-256 为 `79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999`。Notebook 自述 V22 以后新增 GPT sibling neighbor vote，所以不能把 latest 代称为 V22，也不能验证其声称的 0.730 V22 分数。

## 公开替代资产

- N01 latest metadata 和 Notebook 已直接引用公开可列目录的 `jinghengwu/ntl-flash-iq3xxs-segs`、`jinghengwu/ntl-glm53-iq3xxs-segs-a`、`jinghengwu/ntl-glm53-iq3xxs-segs-b`；不需要为 latest 再映射旧镜像。
- 清单为 Flash 6 段、GLM-5.3 19 段，文件名和字节数符合 Notebook 断言，总大小约 395.7 GB。只验证了 Kaggle 文件清单，未把分片下载到本机、未核验内容 hash 或模型版本。
- 本机有官方 train 2,699 行、公开 test 3 行和部分 PB115 特征/其他小型缓存；现有 Qwen3 8B/14B Base 缓存是为 N09 截断的前缀，不是 N01 完整推理资产。没有 N01 所需完整 reader/adapter、GSQ 27B reader、全部上游 kernel 输出、25 个 GGUF 分片、`ntl-segrun` 和 CUDA 13 动态库。N01 metadata 仍引用 27 个数据集、10 个上游 kernel、9 个模型来源；已有小型本机缓存不能替代整套附件。
- N01 使用 3 个公开 `jinghengwu` 源只能作为 latest 的候选附件。它们不是受限 V22 的已核实附件，也没有证据证明与历史 `jamesliebel` 镜像内容等价。

## 可在本机复核的内容

- M3 Max 的 PyTorch MPS 探针通过，但 CUDA、Triton、CUDA 13 runner 均不可用，故不能原样执行主读模型 / GLM 路径。Windows RTX 2080 Ti 当前未连接、未核验实际显存和 CUDA 环境。
- 已校验 Notebook SHA 后，从原始 cell 34 执行 CPU 字符 n-gram TF-IDF + LinearSVC，对 2,699 行 train 拟合并预测 3 行公开 test；3.881 秒，输出 ID/标签契约通过。该分支属于 FAST_COMMIT 预览，不含 S10、GSQ、GLM 似然或完整后处理；3 行没有标签，不能评分。
- 另对该字符 SVC 做 prompt_id 分组五折 OOF：accuracy / balanced accuracy 均值约 0.2939，macro-F1 约 0.2839。可作为本地轻量基线和误差分析参考，不是 N01 集成分数，也不代表 V22。
- FAST_COMMIT 普通私有 Notebook 运行会走预览；本地 3 行输入即使强行进入 V1 分支，最多覆盖 1 行，低于 50 行阈值，似然阶段仍回退。不能将格式 proof 或占位结果记为完整复现。

## 目前可以得出的结论

1. **按要求跳过：**精确 V22 源码（版本拉取 403）及其历史资产身份核实；不冒充 latest 为 V22。
2. **可继续的 fallback：**以哈希固定的 latest 作为独立目标，并使用其自身 metadata 已列出的公开 `jinghengwu` 分片；须先在 Kaggle 检查实际挂载、分片内容与 runner，再启动主路径。只凭名称和大小不能宣称附件等价或完整推理成功。
3. **当前完成范围：**源码阅读、资源清单、CPU 预览与 SVC OOF。完整 latest 本机预测不可执行，V22 复现与分数验证均未完成。

已有细节和可复跑产物见 [源码浅析](REPORT.md)、[流水线审计](PIPELINE-AUDIT.md)、[本机/远端可行性](LOCAL-REMOTE-READINESS.md)、[组件验收](minimal-cpu-check.json)、[分组 OOF 报告](local-assessment/CHAR_SVC_GROUP_CV.md) 与 [版本/资产 manifest](manifest.json)。latest 200 行 full-path rehearsal 候选的静态审计、ID 样本 smoke 与排队门槛见 [推送前审计](local-assessment/PREPUSH_AUDIT.md)；该候选不代表历史 V22，且仍未推送。
