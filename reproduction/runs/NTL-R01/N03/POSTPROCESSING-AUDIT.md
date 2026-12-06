# N03 Stage 3 与 sibling residual 审计

检查日期：2026-12-06。只读比较 N03/N02 原始 Notebook、生成脚本和已有本机报告；没有运行 Notebook、没有执行 Stage 3、没有修改原件或既有报告。

## 审计对象与脚本来源

- N03 原件：[`0-730-the-model-lineup.ipynb`](../source/N03/latest/0-730-the-model-lineup.ipynb)，SHA-256 `4b247371be3b59a575689118b319c61d0243a917967ad264f78d306bd19e6a2c`。Stage 3 编排在 cell 30，残差脚本模板是 cell 7 的 `%%writefile pngy_residual.py`，决策 helper 是 cell 29 的 `%%writefile prefix_decisions.py`。
- N03 的 `local-assessment/embedded-stage/` 保存的是解包/覆盖后的 Stage 2 文件；没有已生成的 `pngy_residual.py` 或 `prefix_decisions.py` 文件。本报告对 cell 7/29 的写文件内容做了哈希和 AST 静态比较，不在本地生成或执行它们。cell 30 编排块去掉缩进后的 SHA-256 为 `00c3648d40fbce99261919e6777902add312f105c92848a236836b44624aeffb`。
- N02 对照原件：[`0-730-residual-sibling-gating-pb115-hybrid.ipynb`](../source/N02/latest/0-730-residual-sibling-gating-pb115-hybrid.ipynb)，SHA-256 `97baf80863ce62160f4e81b37df7f1ee02f13828657b78d9e6287fa7f4e573a9`。N02 Stage 3 在 cell 36；残差模板在 cell 5，已有抽取文件为 [`pngy_residual.py`](../N02/local-assessment/pngy_residual.py)。
- 去掉 `%%writefile` 头后，N03 cell 7 残差源码 SHA-256 为 `4f4c943dcd098ab4e833a4108388697b932b12b2878dcb4c50c6911956d1d3a0`，N02 cell 5/已抽取文件均为 `352e81d972308d30e0484ff81482efb26775e5da7e557f8284d50f90e04de22f`。去掉模块 docstring 后两者 AST 完全相同（规范 AST SHA-256 `807cc29c14c8edbec45b1ee67745d4454a82a26959ae27b438eff7066b200855`）；残差算法本身没有实质差异。

## 何时执行：完整路径与 FAST_COMMIT

| 单元 | 条件与行为 | Stage 3 覆盖情况 |
|---|---|---|
| N03 cell 2 | `KAGGLE_IS_COMPETITION_RERUN` 不存在且测试集少于 50 行时设 `FAST_COMMIT=True`，先写全为 `gpt-5.5` 的占位文件。 | 这只是稍后会被 SVC 覆盖的中间产物。 |
| N03 cell 3 | 不受 `FAST_COMMIT` 控制；要求 47 个挂载来源、PB-115 四个文件及 54+61 特征规格、6+19 个 GLM 分段文件名/数量全部可见。 | 快路径也会被此预检阻断；预检通过不代表执行了推理。 |
| N03 cells 4–6 | 主体挂载盘点、权重解包和预拟合缓存准备位于 `if not FAST_COMMIT` 下。 | 快路径跳过。 |
| N03 cells 7、29 | `%%writefile` helper 定义不在 `FAST_COMMIT` 条件内。 | 快路径会写 helper 源码，但不会调用 Stage 3 算法。 |
| N03 cell 30 | 外层 `if not FAST_COMMIT`，内层还要求 `OUT` 存在；完整 Stage 3 在 try 块内，异常会 `raise`。 | FAST_COMMIT 不跑 residual、GLM guard、sibling odds 或 typo masks，也没有 Stage 3 smoke。完整模式若 `OUT` 不存在则 cell 30 静默跳过，后续校验才会暴露问题。 |
| N03 cells 31–32 | 仅 `FAST_COMMIT` 时，cell 31 在训练集上拟合字符 TF-IDF + LinearSVC 并覆盖占位文件；cell 32 校验列、唯一 ID、测试顺序和标签并写 proof。 | SVC 预览不是 Stage 1/2/3，也不测试后处理。 |

因此，N03 的 FAST_COMMIT 最终产物是三行可见测试的字符 SVC 预测，而非开头写入的全 `gpt-5.5` 占位；Stage 3 完全没有被 fast 分支触达。源 Notebook 文件没有保存过执行输出；私有 v1 副本已于 2026-12-06 完成一次可见预览，日志和 proof 见 [`N03 Kaggle v1 验收`](kaggle-v1/VALIDATION.md)。当前没有竞赛评分环境重跑证据，也未验证完整路径中的环境变量行为。

N02 的控制方式不同：cell 36 在 `not FAST_COMMIT and OUT exists` 时跑真实后处理，否则执行 Residual/fable-return/GPTTrio 的零分数 smoke。N02 FAST 分支还在 Stage 1 跑 QwenTrio 数据面板/语料 smoke、Stage 2 跑合成 PB-115 头；这些都不修改占位预测。N03 没有对应的 Stage 3 smoke 分支。更详细的 N02 本机产物见 [`N02 local assessment`](../N02/local-assessment/REPORT.md)。

## N03 Stage 3 每步的数据流与约束

| 变换 | 实际条件 | 输入 → 输出 | 约束与守恒 |
|---|---|---|---|
| 家族 residual（N03 cell 7、30） | 仅完整路径且 `OUT` 存在；不要求 V1 `report.json` 状态为 `applied`。 | 以官方 train 的文本/标签拟合 `Residual`；输入 `FINAL_LOGITS`（优先键 `logits`，再 `logp`，再第一个数组）和测试文本，输出 `refined_lp` 与每行 `refined_preds`。若 `FINAL_LOGITS` 不存在，代码改用均匀的 18 类 log-probabilities。 | 52 维手工文本向量：10 个长度/字符形态量、22 个标点 marker 频次、20 个功能词频次。对 Claude/GPT/Gemini/GLM 四个多类家族分别拟合 `StandardScaler + LogisticRegression(C=0.03, max_iter=500, class_weight=balanced, random_state=166)`。家族内取 top-2 概率差 `gap`，style head 的混合权重为 `0.10 * clip((0.65-gap)/0.65,0,1)`，因此最多 10%。`refine` 将 `(1-gate)*p + gate*q` 写回该家族，且其和为 1，精确保持每行每家族的 `logsumexp`；若基础 logits 已归一化，四个家族外加 singleton 类的总概率质量也保持。此守恒只适用于 residual 输出，后续硬标签和 typo mask 不继承它。 |
| GLM 留出与 fable-return（N03 cells 29–30） | `_report.status == 'applied'` 才读取 `prefix-votes.npz`；否则只保护当前输出标签已经是 GLM 的行。 | `_v1_glm_mask` 初值是 Stage 2 当前标签 `glm-5.3`/`glm-5.3-flash`；`fable_return(base_lp, _post)` 另标记“基础 argmax 为 GLM、V1 后验 argmax 已离开 GLM”的行。两种掩码行都不接收下方 residual 硬标签替换。 | helper 只基于 argmax 迁移作布尔保护，不改概率质量。V1 applied 时先断言 `prefix-votes` IDs 与测试/OUT 顺序相同、标签集合相同、`_post` argmax 等于当前提交。 |
| Stage2 sibling odds（N03 cell 30） | 仅 `_report.status == 'applied'`。 | `delta = _post - base_lp`；对 Claude/GPT/Gemini 各家族逐行减去家族均值、截断到 `[-3,3]`，乘 `0.55` 加到临时 `adjusted` logits。GLM 不进入此项。若 residual 的原赢家与调整后的赢家仍属同一家族，且 residual 原 top-1/top-2 logit 差 `<0.8`，则以调整后赢家覆盖 `refined_preds`。之后仅非 `_v1_glm_mask` 行把 `refined_preds` 写入 `current_preds`。 | 这是同家族的硬标签 rerank，不更新 `refined_lp`、`P_final` 或 `FINAL_LOGITS`；临时 `adjusted` 也没有重新归一化/质量守恒约束。cell 29 虽定义 `sibling_agreement(..., style_winners)`，但全 N03 Notebook 只有定义，没有调用；Stage 3 只导入 `fable_return`。实际代码没有该 helper 所写的 style-winner 共识条件。 |
| 供 typo 过滤的概率（N03 cell 30） | 总会在完整 Stage 3 计算。 | 先令 `P_final=softmax(refined_lp)`；V1 applied 时，选中行用 `prefix-votes` 的 `_post` softmax 替换。首选 `sel_mask`，缺失时用 `not allclose(_post, base_lp, atol=1e-5)` 推断。 | 每行重新归一化；如果用 Stage2 posterior 覆盖，则选中行临时不再是 residual 分布。`sel_mask` 缺失时是近似推断，不是显式选中记录。 |
| Canonical typography masks（N03 cell 30） | 每个测试文本若当前硬预测违反至少一个 marker 规则才触发。 | `' — '` 限制到 Claude Opus 4.6/5 或 GLM；弯引号 `’‘“”` 排除 Claude/GLM；单独 em dash `—` 排除 Gemini。对所有触发条件联合清零 `P_final` 中的禁止类，再归一化并取 argmax；若联合剩余质量为零，则 fallback 只应用第一个满足的规则。 | 正常分支保持全类概率和为 1，但会重分配跨家族质量，不保持 residual 的家族质量。无交集 fallback 不保证同时满足所有规则。 |
| 最终 Parquet（N03 cell 30，32） | 完整 Stage 3 成功后写 `OUT`；cell 30 先检查行数/标签，cell 32 后续检查 id/model 列、ID 唯一与测试行顺序，并写 `variant-proof.json`。 | `current_preds` 替换 `current_sub.model`，写回 `submission.parquet`。 | Stage 3 不把硬标签改动回写 logits；cell 32 是滞后的 ID 顺序检查，不是 Stage 3 开始前的对齐。完整 try 块异常会中止 Notebook，不会回退到原 parquet。 |

## 与 N02 sibling gating 的实质差别

| 项目 | N03（cell 30） | N02（cell 36） |
|---|---|---|
| Residual 源码 | 与 N02 残差 AST 一致。 | 同一套 52 维家族 residual。 |
| V1 GLM 保护 | 当前 GLM 标签掩码 + V1 applied 时的 `fable_return`。 | 同样的保护逻辑。 |
| Sibling rerank | `0.55 × clip(centered delta, -3, 3)`；同家族且原 residual margin `<0.8` 时应用。声明的 `sibling_agreement` helper 未调用。 | `0.55 × clip(centered delta, -2.5, 2.5)`；同家族 margin `<1.12`（调整后赢家等于 V1 posterior argmax）或 `<0.55`（否则）时应用。它不是 style-winner gate，但使用不同置信门槛。 |
| Typo 过滤 | 三类同样规则；联合 mask 无剩余质量时依序 fallback 到第一条规则。 | 同一三类规则；联合 mask 无剩余质量时不更新，原预测可继续违反规则。 |
| GPT-5.6 专家 | Stage 3 无 QwenTrio，也无 holdout approval gate。 | 过滤后读取 QwenTrio reader logits；只考虑当前 GPT Trio 标签与 reader top-1 相同的行。需要 `trio-qwen.npz`，其中 54 条锁定 panel 的 gate 要求总净修正为正且至少 2/6 个 prompt 有净改善；通过后按 `0.75*reader + 0.25*expert` 更新硬标签并保存 `trio-audit.json`。 |
| FAST_COMMIT | Stage 3 整块跳过，无后处理 smoke。 | Stage 3 的 else 分支会用零 logits 做 Residual、guard 和 GPTTrio mix smoke；不修改占位输出。 |

## 隐含风险与边界

1. **“All-GLM-Out Guard”不覆盖所有后续写入。** `_v1_glm_mask` 只挡住 residual/sibling 硬标签替换。Residual 同时训练 GLM 家族；对当前非 GLM 行，`refined_preds` 仍可能成为 GLM，更新循环没有禁止该方向。更晚的 typography mask 也不检查 `_v1_glm_mask`，可以再次改写受保护行。因此这不是全程禁止非 GLM→GLM 或保证 V1 离开 GLM 的最终标签锁。
2. **复合 typo 条件没有可行交集。** 同时含 `' — '` 和弯引号时，前者只允许 Claude/GLM 子集，后者又禁止全部 Claude/GLM，联合允许集为空。N03 的 fallback 只应用第一条匹配的 spaced-dash mask，可能选回带弯引号规则的 Claude/GLM；N02 则在无剩余质量时不改预测。源码末尾没有重新验证三个 typo 不变量。
3. **Sibling 硬标签与概率不同步。** N03/N02 的 sibling odds 只写 `refined_preds/current_preds`，不调整 `refined_lp`/`P_final`。随后 typo filter 和 N02 GPTTrio 仍从旧的 residual 或 V1 概率中取值；硬标签可能不是该概率 argmax。N02 的 GPTTrio `select` 会挡住一部分不一致行，但这也可能让预期专家分支无声地失去候选。
4. **N03 命名与实际 gate 不一致。** `prefix_decisions.py` 的 `sibling_agreement` 需要 `style_winners`、同家族 runner-up 和 `ln(2)` 距离，但 Stage 3 完全没有调用它。阅读 helper 定义或说明文档会高估运行时使用的证据门槛。
5. **缺 logits 时会静默降级。** `FINAL_LOGITS` 不存在时用均匀 18 类分布继续训练/应用 Residual，而不是失败关闭。此时未保护的硬标签会主要由轻量 stylometry 决定，可能覆盖本应作为 Stage 1 基础的结果。
6. **行对齐校验偏晚。** `current_sub` 在 residual 计算后才加载；仅 V1 applied 分支较早断言 IDs。非 applied 分支缺少 base logits ID manifest/形状校验，直到 Stage 3 写出后 cell 32 才验提交顺序，不能在误用错位 logits 前阻止变换。
7. **标点特征存在重叠。** 52 维中的 marker 列含空字符串 `""`，Python `text.count("")` 会计数为 `len(text)+1`，与 `chars/token` 信息高度重复；`"*"` 与 `"**"` 也重叠。这不是质量守恒问题，但会让手工特征重复强调长度/格式信号。对很短或空文本没有额外长度阈值，仍会应用最高 10% 家族内混合。
8. **后处理失败会使完整 Notebook 失败。** N03 cell 30 捕获异常后立即重抛；Stage 2 parquet 可能仍在磁盘，但不代表 Stage 3 完成。反过来，Stage 3 写文件后若更晚的完整性检查失败，也可能留下一个新 parquet，需结合退出码和 proof，而不能只看文件是否存在。

本轮没有重新计算任何模型预测或分数。结论来自上述原件源码、N02 已存抽取文件及已有本机报告；不证明 Kaggle 评分重跑实际进入该路径或这些启发式规则改善了隐藏集表现。

## 后续合成边界检查

为确认静态审计里的三个关键风险，在本地读取 N03 原 Notebook 的 cell 30 与官方 train 类别名，针对选定控制流写了可复跑的合成小检查；没有执行 Notebook cell 30、完整模型或后处理预测。三个案例均复现：

- 同时带 ` — ` 与弯引号的合成文本会令所有联合 mask 归零；源代码 fallback 只用第一个 spaced-dash 规则，合成概率下最终选回 `glm-5.3`，仍违反弯引号限制。
- 当前预测为 `gpt-5.5` 且 Residual 候选为 `glm-5.3` 时，`_v1_glm_mask` 与 `fable_return` 均为 false，控制流会写入 GLM 标签，确认该 guard 没有阻止非 GLM→GLM。
- 同家族 sibling odds 可把硬标签改成 `gpt-5.6-luna`，而之后用于 typo filter 的 `P_final` 仍以 `gpt-5.5` 为 argmax。

可复跑脚本和输出：[`run_stage3_synthetic_smoke.py`](local-assessment/run_stage3_synthetic_smoke.py)、[`stage3_synthetic_smoke.json`](local-assessment/stage3_synthetic_smoke.json)。这是逻辑边界证明，不是这三种情况在真实 test 的频率、准确率或隐藏集影响。
