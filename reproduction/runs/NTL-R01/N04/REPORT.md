# N04 源码浅析与启动状态

记录日期：2026-12-06（Asia/Shanghai）

## 目标与源码身份

- 计划目标：lightningv08 的 V52。
- `kaggle kernels pull lightningv08/0-724-glm-pb115-sibling-odds-qwen3-8-27b/52` 返回 403；按任务要求跳过该历史版，不将 latest 冒充为 V52。
- 未指定版本号的 pull 成功。该次 **latest** 源码已保存；CLI 未给出可核验的当前 `scriptVersionId`，所以这里仅按 retrieval date 和文件哈希标识。
- latest Notebook 的说明称它将 GLM-5.3 / GLM-5.3-Flash 成对 token-likelihood 特征与 sibling odds 结合，在 Claude、GPT、Gemini 家族内部用似然变化修正近似预测；保留 B/160 prefix、两个 GPU pass 和 30% 覆盖上限，并使用 Qwen3.8-27B GSQ3 reader。作者标称 0.724，未经本地或官方独立复现验证。
- raw Notebook SHA-256：`a5f6addedffab0d750cc2ef20fbe51af1dd6b7851343525512a3896dcea12983`。

## 发现的实际依赖错位

- 原始 N04 metadata 有 27 个 dataset 槽位，其中 3 个为空；有效列出的 dataset 为 24 个，另有 10 个上游 kernel、9 个模型和 1 个比赛。
- Notebook 仍把三组 GLM 分片定位到 `jamesliebel/*-mirror`；这些旧 dataset 的文件列表请求曾返回 403，原始 metadata 也没有填入这三项依赖。
- 可访问的 `jinghengwu` 替代数据源已列出 6 + 10 + 9 个 GGUF 文件。文件名和字节数逐项符合 Notebook 源码的 25 个分片断言；查询输出保存在 `dependency-probes/`。未下载这些大文件，内容哈希、与 jamesliebel 镜像的数据等价性和模型版本等价性均未核验。
- 为使最新源码具备可启动条件，`deploy/` 副本仅在 3 个代码单元里将 GLM 数据集 owner/slug 路径映射到可用的 `jinghengwu` 附件（每项 6 处）；未改似然模型、校准、分类或 sibling odds 逻辑。部署 metadata 清理 3 个空引用并添加这 3 个附件。原始 source 文件未改动。

## 运行要求与状态

- Nvidia T4、关闭互联网；作者的 GLM 似然阶段设置了 8.8 小时 deadline。该运行会占用 GPU 配额，不能把轻量 preview 当成完整推理。
- 检查时 Kaggle GPU 剩余配额为 30.00h（2026-12-12 刷新）；原作者 kernel latest status 为 COMPLETE。N02/N03 两个 GPU 复现当时已占用/排队，之后均完成可见预览；N04 仍因历史 V52 与替代分片内容身份未核实而未推送。
- `source/latest/` 保存未修改的 latest Notebook 和 metadata。`deploy/` 已准备私有副本配置 `zhangjiaweii/ntl-r01-n04-repro`。文件身份和哈希见 `manifest.json`。
- **尚未推送或运行**。N02/N03 预览后来已完成；N04 仍因 V52 受限、替代分片 hash/版本未核实而没有启动副本。

由于 V52 不可拉取、latest 的精确版本 ID 未固定，且替换分片的字节身份及私有运行尚未验证，本记录不能称为 V52 复现或分数复现。没有发起正式竞赛提交。

## 流水线审计与本机组件验证

完整阶段顺序、时间/显存预算、FAST_COMMIT 与竞赛重跑差异、格式门槛和附件等价性风险见 [PIPELINE-AUDIT.md](PIPELINE-AUDIT.md)。另已调用 Notebook 原始 54 特征 `member_logp`，对本地 2,699 条真实训练特征生成 18 类 in-sample log-probability，数值归一化通过；这不是测试预测，也未运行主 115 特征 LR/LGB 头或输出分数。详细哈希见 [minimal-cpu-check.json](minimal-cpu-check.json)，当前完整模型复现仍为 INCONCLUSIVE。

## PB115 115 维读出头的 prompt-group OOF

新增五组独立的五折 prompt-group OOF，并由单独验收器复核：2,699 行完整 OOF、150 个 prompt 组无跨折重叠、概率归一化有效、指标从保存的概率重新计算一致。18 类 balanced accuracy 为 0.2441 ± 0.0037，macro-F1 为 0.2302 ± 0.0038，log loss 为 2.2890 ± 0.0097；GLM-vs-other AUC 为 0.9159 ± 0.0026。完整方法、逐折设置、复跑命令和限制见 [PB115 OOF 报告](local-assessment/PB115_HEAD_PROMPT_GROUP_OOF.md)。这是固定预计算特征条件下的读出头结果，非 N04 完整分数。


## PB115 配对特征消融：54 维对 115 维

相同五组 prompt-group 切分、同一读出头和正则参数下，115 维相对 54 维在五组切分的 18 类 balanced accuracy 平均提高 2.95 个百分点，macro-F1 提高 3.04 个百分点，log loss 降低 0.130；GLM 二分类 AUC 提高 0.0245。150 个 prompt 的配对 bootstrap 区间对上述差值均未跨零。两份 OOF 和 CI 均由独立验收器重算通过。详细结果、逐折差值、复跑脚本和风险说明见 [54/115 维消融报告](local-assessment/pb115-head-prompt-group-oof-54-vs-115/REPORT.md) 与 [独立验证 JSON](local-assessment/pb115-head-prompt-group-oof-54-vs-115/validation.json)。结论只针对固定缓存下的 PB115 分类头；特征缓存未按折重算，维数变化也改变 L2 正则几何，不代表完整 N04 或竞赛分数。
