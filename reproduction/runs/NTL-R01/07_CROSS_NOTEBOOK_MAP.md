# NTL-R01 十份方案的谱系、运行链路与证据边界

整理时间：2026-12-06。用途是帮助决定下一步复现优先级；作者声称分数、公开三行预览、局部 OOF 和完整方案分数分开记录。

## 一、先把它们按主方法分开

| Notebook | 主要新增点 | 当前已验证到哪一层 | 完整复现的关键缺口 |
|---|---|---|---|
| N01 | Qwen 读者、PB115/GLM 投票，并在较新源码里加 GPT sibling 邻居修正 | 本机 FAST_COMMIT 的轻量字符 SVC 可对 3 行公开样例出格式正确的预测 | 目标 V22 返回 403；本地拿到的只是未锁版本的 latest；Qwen/GLM 完整链路未跑 |
| N02 | 多读者集成、PB115 GLM 似然混合、sibling residual 和 QwenTrio 专家 | Kaggle v1 完成；3 行占位和局部 GPU/synthetic smoke 通过；本机已有 PB115/Residual/readout 诊断 | 最终文件不是模型预测；200 行全路径 rehearsal 候选已准备、待 session slot；完整 25 段和 OOF 未完成 |
| N03 | 多模型 lineup + 最多覆盖部分高优先级文本的 GLM queue + 后处理 | Kaggle v1 预览通过；本机字符 SVC prompt-group OOF `0.2988`，PB115 头 OOF accuracy `0.2447` | 200 行全路径 rehearsal 候选待 session slot；远端尚未做 GLM decode、Stage 2/3；`POSTPROCESSING-AUDIT.md` 列出风险 |
| N04 | 成对 GLM token likelihood、PB115 sibling odds、Qwen3.8-27B GSQ reader | 本机只验证 54 特征 `member_logp` 的训练集 in-sample 数值输出 | 目标 V52 返回 403；没有 test likelihood，in-sample 输出不能算分 |
| N05 | Apex 多模型栈、“What moved the board” 实验历史、部分 GLM 似然与残差规则 | 本机 SVC 预览通过；LR54/LR115 prompt-group 诊断 balanced accuracy `0.1997/0.2319` | 目标 V12 返回 403；latest fallback 的 200 行全路径 rehearsal 候选待 session slot；没有 held-out 完整分数 |
| N06 | “All Public / What Failed” 的多模型公开基线与失败归因 | 输入契约、NTL666 cache、readout/Residual synthetic smoke 已核；sklearn 两版本 smoke 一致 | V1 max-cover 仅 `.15`；400 行 full-path 候选已准备、待 session slot；没有 N06 预测或评分 |
| N07 | 对最弱的 `glm-5.3` / `glm-5.3-flash` 类直接做双向 token likelihood | v1 挂载路径失败后，82/82 当前文件清单路径已核；pathfix + full rehearsal 候选完成源码等价审计 | 私有 200 行候选尚未推送；Kaggle 两个 batch session 满，第三次 push 被拒 |
| N08 | Sibling Odds：完整基础栈 + GLM 似然和家族内 residual | v1 预检/局部 smoke 通过；另一个 200 行完整 Stage1/2/3 rehearsal 私有 v1 已推且 `QUEUED` | 尚无完整运行日志或 Stage1/2/3 输出；训练 rehearsal `NO_SCORE` |
| N09 | 官方 train + 公共 pool 上的 n-gram SVC，加两套 Qwen3-8B/14B LoRA 推理 | M3 Max MPS 的 3 行完整预测可重复；SVC prompt-group OOF accuracy `0.43646` | OOF 只评 SVC。LoRA 主干没有按 prompt fold 重训的完整 OOF；Kaggle 未运行，作者 0.592 未独立验证 |
| N10 | Apex 主栈 + GLM likelihood + PB115 的 LR/LGB/SVC 头 + residual refinement | PB115 头完成 5 组 prompt-group OOF；log-loss/GLM AUC 上升较稳定，accuracy/macro-F1 增量随 split 变化；compat v1 `QUEUED` | 200 行 full-path 候选已准备；完整 hybrid/Stage3 未跑，分片内容 hash 未核验 |

每份来源、哈希、代码单元和附件细节以对应 `Nxx/REPORT.md`、`ANALYSIS.md`、`PIPELINE-AUDIT.md` 与 `LOCAL_FEASIBILITY.md` 为准。[运行矩阵](04_REPRODUCTION_MATRIX.csv)保存当前状态和阻塞项。

## 二、共同的重型推理链路

N01–N08、N10 的完整路径大体可拆成三段：

1. **Stage 1：基础分类证据。** 多组预训练 reader、LoRA、encoder、预拟合 sparse head 等输出模型类别 logits。不同 Notebook 选用的专家和权重不完全相同；不能把某一份的结果当作别份完整推理。
2. **Stage 2：GLM 续写似然。** 对选中的文本用 GLM-5.3 与 Flash 的分段权重计算 token likelihood，再由 PB115 的 LR/LightGBM/SVC 头校准，与基础 logits 合并。为了满足时限，代码只处理优先级较高的一部分测试行；这不表示最终提交只含那部分行。
3. **Stage 3：决策修正。** 对 GLM 保护、同家族 sibling/residual、标点/排版和少量重复标签规则做整表修正。

N09 是不同路线：两套已经训练好的 Qwen LoRA 加运行时训练的 n-gram SVC；本 Notebook 没有 LoRA 训练循环。把 N09 的权重或 OOF 当作其它九份的验证会造成错配。

## 三、为什么几十 GB 显存并不等于必须容纳 395 GB 权重

GLM 的 25 个 GGUF 分段（6 个 Flash + 19 个 GLM-5.3）总文件尺寸约 **395.7 GB**，这是磁盘附件总量。源码按 segment 顺序处理，并借助 `ntl-segrun` 在双 T4 上执行分段计算，不会同时把全部磁盘文件装入 GPU 显存。因此“395 GB 文件”与“约两张 T4 显存”不是同一单位的容量冲突。

部署段清单合计 395,698,802,464 bytes，最大单段是 Flash `[8,16)` 的 22,864,262,976 bytes（22.86 GB / 21.3 GiB）。N02 实际日志报告两张 T4 共 29,823 MiB VRAM（每张 14,911 MiB），并在双卡 split-mid 下成功加载/执行 Flash `[0,8)` smoke。最大单段可能大于一张卡的可用显存，需要双卡切分和运行时缓冲；这些数字能解释为什么总附件不必同时放进显存，但不保证每个完整阶段都能跑通。

当前只有局部实测：N02 单个 Flash `[0,8)` smoke 在双 T4 上加载 103.7 秒、计算 3.1 秒；N08 相同范围加载 177 秒、计算 3.3 秒。两次都只处理 3 条 smoke 文本，N08 最终仍写占位标签。它们不能证明 25 段完整推理耗时，也不能支持“整个完整方案 34 秒完成”的结论。完整吞吐必须以真实阶段日志、处理行数和最终 `report.json` 为准。

## 四、验证证据的强弱

- **静态源码/依赖审计**：能知道代码打算做什么、缺哪些文件；不能证明挂载成功或能运行。
- **合成 smoke**：能验证 shape、数值稳定性、概率质量守恒或单个 GPU kernel；不能证明真实文本预测效果。
- **3 行公开 FAST_COMMIT**：能检查真实输入读取、行序、ID、schema，有时也能做一个轻量 SVC 或 GPU smoke；test 没有标签，而且占位结果不是分数。
- **prompt-group OOF**：能为明确列出的组件给有标签的 held-out 指标。N03/N05/N09/N10 的局部结果不能替代组合模型的 OOF；随机行 CV 也不是 prompt-held-out 结果。
- **注意训练集泄漏**：本地 NTL666 cache provenance 显示预拟合 reader 使用过官方 2,699 条 train；N09 作者配方也说明 LoRA 最后用官方 train 微调。因此不能把这些固定产物对同一 train 的预测当作 held-out 分数。要给完整 ensemble 做可信 OOF，需要为每个 prompt fold 提供只用训练折拟合/微调的 reader 或 checkpoints。PB115 头的 OOF 只验证了其分类头，不能补上上游泄漏。
- **完整方案 OOF/评分**：需要按 prompt fold 构造完整训练状态、对应 fold 的特征与 Stage 1 logits，再做真实 GLM likelihood 和 Stage 3。当前十份方案都还没有完成这一层。

## 五、已有局部有标签结果（不可直接横向排名）

| 组件实验 | 本地结果 | 可以支持的判断 | 不能支持的判断 |
|---|---|---|---|
| N03 字符 n-gram SVC | prompt-group OOF accuracy `0.2988 ± 0.0034`；普通行分层 CV `0.1665 ± 0.0022` | 划分方式会明显改变估计；若目标是新 prompt 泛化，应优先看按 `prompt_id` 留出的结果 | 不能把两种 CV 当作同一个竞赛分数，也不能当作 N03 完整 ensemble 分数 |
| N03 PB115 LR+3-seed LGB | prompt-group 18 类 accuracy `0.2447 ± 0.0052`；GLM vs non-GLM AUC `0.9122` | 训练 likelihood 特征能提供区分 GLM 类的排序信号 | 没有 test likelihood/Stage1，不能推断 GLM queue 对完整预测的提升 |
| N05 PB115 头诊断 | LR54 balanced accuracy `0.1997`；LR115 `0.2319` | 加入 paired-token 特征时，这个局部头更有用 | 不是 N05 主集成或排行榜成绩 |
| N09 n-gram SVC | prompt-group OOF accuracy `0.43646` | 轻量文本读者是 N09 的强组件，值得单独保留 | 两套 LoRA 未做 fold-specific OOF；不能将其当作完整 N09 得分 |
| N10 PB115 LR+LGB+SVC | prompt-group 18 类 accuracy `0.24515 ± 0.00616`；同折 prompt bootstrap 显示 log loss/AUC 区间改善，accuracy 区间跨 0 | SVC 增量更可能改善 PB115 概率质量和 GLM 排序，而非稳定提高 18 类分类率 | 不能推出 Stage1 + hybrid + Stage3 的完整 N10 增益 |

这些 OOF 使用不同特征、组件和训练来源，只能用于各自局部判断。尤其预拟合读者若已使用全部官方 train，必须做 fold-specific 缓存/检查点后才能进入完整方案 OOF。

## 六、当前执行重点

1. Kaggle 在 2026-12-06 09:56 CST 的状态仍为 N10 compat v1、N08 full-path rehearsal v1 均 `QUEUED`，日志与输出为空。平台拒绝第三个 GPU batch push，返回 `Maximum batch GPU session count of 2 reached`；此时没有证据表明 GPU 已开始计算。
2. 按用户最新要求继续尝试。N02/N03/N05/N06/N07/N08/N10 均有独立私有 full-path rehearsal 候选；行数门槛、代码 hash 与状态汇总于 [FULLPATH_REHEARSAL_QUEUE.csv](FULLPATH_REHEARSAL_QUEUE.csv)。N08 已入队，其余候选等待 session slot 释放。
3. 所有 rehearsal 都使用训练文本，仅验 Stage1/GLM/Stage3 控制流、附件、设备与时长，标记 `NO_SCORE`。N06 `max-cover=.15`，至少需 334 行才能达到 `min-texts=50`，当前候选用 400 行，最多可选 60 行。
4. N10 新增两组 split 后，PB115 SVC 对 log loss/GLM AUC 两折同向改善，18 类 accuracy 和 macro-F1 增量则会翻转；不能宣称稳定 hard-classification 增益。局部 OOF 不能替代整套 Notebook。
5. N01/N04 的历史 V22/V52 与私有附件仍按用户此前要求跳过；N09 MPS 的三行完整预测已跑通，但可信完整 OOF 需 fold-specific LoRA。尚未进行正式竞赛提交。
