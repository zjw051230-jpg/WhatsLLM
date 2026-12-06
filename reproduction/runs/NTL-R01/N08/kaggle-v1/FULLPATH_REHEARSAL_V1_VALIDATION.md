# N08 完整路径 rehearsal v1 验收

验收时间：2026-12-06 13:34 CST。私有 kernel `zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200` v1 已为 `COMPLETE`。日志运行时约 5,693 秒（94 分 53 秒）。自动核验脚本为 [`validate_fullpath_rehearsal.py`](../local-assessment/validate_fullpath_rehearsal.py)，结构化结果为 [`fullpath-rehearsal-validation.json`](../local-assessment/fullpath-rehearsal-validation.json)。

## 输入与资源

- 输入是官方 `train.csv` 中 `sample(n=200, random_state=0)` 的固定 200 行。三个阶段 Parquet 的 ID 和顺序都与这份样本逐项一致；只检查输出格式、标签集合和流水线行为，没有用标签计算分数。
- Kaggle 预检通过：35/35 个数据或 Notebook 来源、9/9 个模型来源均挂载；`/kaggle/input` 下 1,783 个文件。日志检测到 2 个 GPU，但它不提供全程 GPU 利用率遥测。
- rehearsal 分支被触发，`FAST_COMMIT=False`；Stage 1 主推理退出码为 0，日志记录 `members failed: none`。这条记录不包含失败后被跳过的可选 `comp_stack`，见下文。
- Kaggle pull 回来的运行 Notebook 与本地 rehearsal 候选共 56 个 cell，cell source 全部逐项一致；本机候选文件 SHA `315e812e6c902e48665b8b8e59d35503a2b4e231301488e2feba67b1f6742bf0`，pull 回文件 SHA `bb3a883a86bc030ce28da360719252d0d94f9b3669f59292cc082550ab66774d`（Kaggle 会保存执行输出，因此整文件 hash 不同）。自动核验结果包含这项 identity 检查。

## 阶段证据

| 阶段 | 结果 | 实测 |
|---|---|---|
| Stage 1 | 通过输出契约 | 200 行，`id/model` 两列、ID 唯一且顺序正确，类别均在官方 18 类中 |
| V1 似然融合 | 已应用 | 60/200 行入选（达到 50 行最低门槛，覆盖率 30%）；Flash 与 GLM-5.3 各处理 60 行，均无缩短段；分别 336.67 秒与 1,000.42 秒，总计 1,337.45 秒 |
| V1 变化 | 有限 | 5/60 入选行改变（8.33%），全体 200 行中 5 行改变（2.5%） |
| Stage 3 | 已运行 | 完成标记显示修正 0 个 typo invariant；另有 1 行相对 V1 输出被 sibling 规则改写 |
| 最终文件 | 通过 | 200 行、列为 `id/model`、唯一 ID、合法类别；proof 与 final verification 的 SHA 一致 |

Stage 1 stack、V1 和 final Parquet SHA-256 依次为：`dbbaec99e368303983c0a2da928e5ea70235fb44d984eded4cc373a935c767a8`、`1a392059ec48358423dd169c4c9ad2bf654841f7b1b126e3cfd056e64527a109`、`c119efd244e26a77e61581d307f502f5c9d7373ef0d251862279db66990ee097`。运行日志 SHA-256：`2e2a5d4f29b5cdecdf887b128d50554f12c482a21389546c9b72d002e03c4b97`。

另按源码中三条排版限制检查了这 200 行的输入文本和各阶段硬标签（不读取参考标签）：spaced em-dash 触发 7 行、curly apostrophe 44 行、em-dash 79 行；Stage 1、V1、final 三份预测在这些触发条件下都没有观测到违规标签。因而本次 Stage 3 的 0 次 invariant 修正与样本统计一致；这只能说明这 200 行没有触发实际改写，不排除此前合成审计发现的规则交互边界。

## 运行耗时与模型间迹象

- 整个 Notebook wall time 为 5,693 秒；作者设置的 Stage 1 总计日志为 4,089 秒，V1 自报 1,337 秒。不能把“发现两张 T4”理解为 200 行任务几十秒即可完成：这次完整 rehearsal 实测约 95 分钟，而且 `comp_stack` 的 1,713 秒失败尝试也计入其中。
- 主六读者（q14v5、q8v5、ll8v5、n14b_clean、q25_14、DeBERTa）、GSQ-27B 与 Native Q8 五折都返回。GSQ 在 200 行上的 hard-label 与已有 blend 一致率为 0.750；Native Q8 五折各 200 行、每折约 38–39 秒，和 blend 一致率为 0.850/0.885/0.890/0.840/0.845；按 0.40 share 融合后有 3/200 个 hard label 改变。这些是同一 rehearsal 上的内部一致性/运行迹象，不是准确率，也不代表样本外增益。
- V1 开始前的运行估计为 Flash 1,449 秒、GLM-5.3 1,994 秒；实测为 337/1,000 秒。此差异说明 60 行样本上的预算估算偏保守，但样本数量和文本长度改变后不应按这个比值直接外推。
- token 工作量估计则很接近：估计 8,777 token rows，Flash 与 GLM-5.3 各实际计 8,690（约 −0.99%）；V1 每个选中文本约 145 token rows。这个样本可用来校验选择/长度估算，不足以证明更长查询集上的耗时会线性缩放。
- 运行中访问到 SVC pool 245,586 行、外部与 matched-clean 各 24,443 行，额外 passage 45,602 行 / 3,167 个 prompt。来源都通过挂载检查；这些数据资产是否与 200 个 rehearsal 文本隔离没有逐样本做谱系认证，因此仍不对标签计分。

## 未复现完的原始成员

`comp_stack.py` 子进程以 `--comp_w 0.15` 启动，但退出码为 1。它递归扫描 `/kaggle/input/**/config.json`，先找到 `/kaggle/input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets/notebook-inputs/notebook-inputs/ntl-lora24-fivefold-training/lora24/final/base_config`，并把此配置目录当作 Qwen3 checkpoint；该目录没有可加载的基础模型权重，Transformers 因找不到 `model.safetensors` 或 `pytorch_model.bin` 报错。主 `infer.py` 将这个可选成员记为 `COMP SKIPPED: no stack output`，随后以其他成员完成 Stage 1 并退出 0。即使整体输出结构有效，也不能把这次运行称为所有原始成员均成功的复现；`comp_stack` 原计划的 0.15 融合权重没有贡献。

同一 Notebook 的说明单元写着 `--comp_w 0.0`，但实际推理命令明确传入 `--comp_w 0.15`。本次以实际执行单元和运行日志为准，按 0.15 记账；该文档/代码不一致也一并保留为源码发现。

下一步保留原 Notebook 和预测/融合算法，在独立修复副本中让 checkpoint 定位器跳过无权重目录，并优先选用主 Notebook 已验证的 Qwen3 8B base 挂载。该候选已在本机准备并通过 AST/源码 diff 与合成路径行为检查：只改 `comp_stack.py` checkpoint resolver 和传给子进程的 `B8` 路径，原 `--comp_w 0.15` 与推理 cell 不变；SHA `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`。准备脚本和审计见 [`prepare_compfix_rehearsal.py`](../local-assessment/prepare_compfix_rehearsal.py) 与 [`compfix-rehearsal-package-audit.json`](../local-assessment/compfix-rehearsal-package-audit.json)。N07 与 N10 当前占满 Kaggle batch GPU 会话位，故该候选尚未推送；空位释放后再私有复跑同一 200 行样本。必须检查 comp 子进程成功、stack logits 有限且行列/标签顺序一致，并确认其与原目标权重相同后，才能把该成员改记为通过。若模型来源中没有可用权重，应把它作为外部资产阻塞单独记录，不能静默删除 0.15 权重。

本机复核记录（2026-12-06 14:13 CST）：使用 `reproduction/.venvs/ntl-r01-n09-mps/bin/python` 重新执行工件验收，Stage1/V1/Stage3 控制流、最终 Parquet 结构和远端拉回的单元源码一致性均通过；这只是对 Kaggle 已生成结果的本地复核，不是本机重新跑模型。compfix 准备脚本再次通过配置陷阱跳过、带权重目录选择、固定 B8 和原 glob 顺序检查。

## 验收结论

- 完整主控制流（Stage 1、V1、Stage 3）：`PASS`。
- 输出契约：`PASS`。
- 所有声明成员 / 完整原始模型复现：`INCONCLUSIVE`，因 `comp_stack` 缺失。
- 总体 rehearsal：`PASS_WITH_KNOWN_RISK`；评分：`NO_SCORE`。样本来自官方训练集且预拟合资产可能见过这些样本，未使用标签核对准确率。
