# N10 Stage 3 后处理边界审计

检查日期：2026-12-06。静态阅读 N10 原 Notebook cell 36，并用选定片段逻辑在本机合成值上复现边界。没有执行完整 cell 36、没有修改原 Notebook、没有运行真实 test 预测或计算分数。

## Kaggle 日志中的 smoke 实际覆盖

N10 v1 走 `FAST_COMMIT`，因此 cell 36 的完整分支 `if not FAST_COMMIT and os.path.exists(OUT)` 没有执行。实际进入 `else`，在训练集上拟合 Residual，以零 logits 对 3 行公开 test 检查输出有限；再以两个零矩阵调用 `fable_return`，只断言返回长度是 3。日志的 `Residual, All-GLM-Out Guard & Typographic Invariants commit smoke ok: 3` 因而只是这段轻量 helper smoke 的标记；它没有运行 sibling odds、实际 GLM guard 转换、排版 mask、收缩词调整或语义/词面冲突去重。

## cell 36 静态发现

1. **Guard 不是全流程标签锁。** `_v1_glm_mask` 阻止 residual/sibling 硬标签更新覆盖部分 GLM 行；但后续排版修正循环不检查该 mask。构造一个被 mask 保护的 `glm-5.3` 行并输入弯引号后，排版规则可以把标签改为 `gpt-5.5`。反方向上，非 GLM 行的 Residual 候选为 `glm-5.3` 时，硬标签更新也允许切入 GLM。
2. **复合标点 fallback 可以违反另一条规则。** 同时出现带空格 em dash ` — ` 与弯引号时，spaced-dash 规则只保留 Claude Opus/GLM 子集，而 curly-quote 规则禁掉全部 Claude/GLM，联合允许概率为零。fallback 是 `if/elif`，只重新应用第一条规则；合成概率下最终回到 `glm-5.3`，违反 curly-quote 限制。
3. **Sibling 硬标签与概率不一致。** sibling odds 更新 `refined_preds`，后续生成 `P_final` 时仍从未修改的 `refined_lp` 归一化。合成输入里 hard label 可成为 `gpt-5.6-luna`，而概率 argmax 仍为 `gpt-5.5`。之后的 typo 和去重决策可能继续读取旧概率。
4. **缺少 `FINAL_LOGITS` 会用均匀先验继续。** cell 36 生成均匀 18 类 `base_lp` 后仍拟合并运行 Residual；这可能在缺少 Stage 1 logits 时把 stylometry 结果写成完整输出，而不是停止并报告输入缺失。

复跑脚本 `local-assessment/run_postprocessing_synthetic_audit.py` 校验了源代码片段并重现前三类控制流边界，机器可读结果为 `local-assessment/postprocessing_synthetic_audit.json`。这证明逻辑上存在这些边界，不说明它们在隐藏 test 的出现率或分数影响。

2026-12-06 14:14 CST 使用 N09 MPS 环境再次运行同一合成审计，四项输出保持一致：复合排版禁用集无交集时 fallback 标签可能违反另一排版规则；晚于 GLM guard 的排版逻辑可能改变受保护标签；Residual 可以让非 GLM 行转入 GLM；sibling hard label 可与当前概率 argmax 不一致。复跑没有使用真实查询标签、没有计算分数或频率。

## 对复现验收的影响

- N10 兼容 v1 的单段 GLM GPU smoke 和 PB115 合成头 smoke 仍是有效的局部运行证据。
- Kaggle FAST_COMMIT 的 Stage 3 日志不能作为真实 Stage 3 不变量验收。即使后续 N10 rehearsal 走到 cell 36，也要核实其输出、错误路径和上述边界；rehearsal 使用官方训练文本，仍然是 NO_SCORE。
- 当前没有改原预测逻辑。要报告 N10 完整复现，仍需完整 Stage 1/GLM 输入、端到端输出和独立有标签 OOF/留出评估；这份审计本身不是模型分数。
