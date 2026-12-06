# NTL-R01 十份方案的谱系、运行链路与证据边界

整理时间：2026-12-06。用途是帮助决定下一步复现优先级；作者声称分数、公开三行预览、局部 OOF 和完整方案分数分开记录。

## 一、先把它们按主方法分开

| Notebook | 主要新增点 | 当前已验证到哪一层 | 完整复现的关键缺口 |
|---|---|---|---|
| N01 | Qwen 读者、PB115/GLM 投票，并在较新源码里加 GPT sibling 邻居修正 | latest 的轻量 SVC 预览和 prompt-group OOF 已本机复核 | 精确 V22 请求受限，403 本身不能证明 private；latest 不是 V22；Qwen/GLM 完整链路未跑，见 `N01/LOCAL_REPRO_ANALYSIS.md` |
| N02 | 多读者集成、PB115 GLM 似然混合、sibling residual 和 QwenTrio 专家 | FAST_COMMIT v1 完成；本机已有 PB115/Residual/readout 诊断；200 行 full-path v1 于 18:02 开始，18:37 仍 `RUNNING` 且日志/输出为空 | 最终 FAST_COMMIT 文件不是模型预测；完整 25 段、全量推理和可信 OOF 未完成 |
| N03 | 多模型 lineup + 最多覆盖部分高优先级文本的 GLM queue + 后处理 | Kaggle v1 预览通过；本机字符 SVC prompt-group OOF `0.2988`，PB115 头 OOF accuracy `0.2447` | 200 行全路径候选 SHA 已核，等待 GPU slot；远端尚未做 GLM decode、Stage 2/3；`POSTPROCESSING-AUDIT.md` 列出风险 |
| N04 | 成对 GLM token likelihood、PB115 sibling odds、Qwen3.8-27B GSQ reader | 本机 54 特征 `member_logp` 有限数值检查通过 | V52 和原 GLM 镜像请求受限；公开替代分片只核了名称/大小，没有 test likelihood，in-sample 输出不能算分 |
| N05 | Apex 多模型栈、“What moved the board” 实验历史、部分 GLM 似然与残差规则 | 本机 SVC 预览、PB115 LR54/LR115 prompt-group 诊断和合成 smoke | V12 请求受限；latest fallback 作者资料里的 V12 声称分数有 0.727/0.729 冲突；200 行 rehearsal 待 slot，没有完整分数 |
| N06 | “All Public / What Failed” 的多模型公开基线与失败归因 | 输入契约、NTL666 cache、readout/Residual synthetic smoke 已核；sklearn 两版本 smoke 一致 | V1 max-cover `.15`，至少需 334 行；400 行候选已准备、待 slot；没有 N06 完整预测或评分 |
| N07 | 对最弱的 `glm-5.3` / `glm-5.3-flash` 类直接做双向 token likelihood | pathfix v1 的 200 行全路径 rehearsal 完成，Stage1、两个 GLM member、60 行 V1、双/单卡 parity 与输出契约通过 | 训练文本 rehearsal 仍为 `NO_SCORE`；尚无完整方案的无泄漏 OOF |
| N08 | Sibling Odds：完整基础栈 + GLM 似然和家族内 residual | compfix v1 的 200 行完整 Stage1/2/3 rehearsal 已 `COMPLETE` 且 `PASS / NO_SCORE`；comp stack 也实际运行成功 | 硬标签在修复前后相同；不能据此验证历史公开分数，也没有完整方案无泄漏 OOF |
| N09 | 官方 train + 公共 pool 上的 n-gram SVC，加两套 Qwen3-8B/14B LoRA 推理 | M3 Max MPS 的 3 行完整预测可重复；SVC prompt-group OOF accuracy `0.43646` | OOF 只评 SVC。LoRA 主干没有按 prompt fold 重训的完整 OOF；Kaggle 未运行，作者 0.592 未独立验证 |
| N10 | Apex 主栈 + GLM likelihood + PB115 的 LR/LGB/SVC 头 + residual refinement | PB115 头完成 5 组 prompt-group OOF；log-loss/GLM AUC 小幅改善较稳定，accuracy/macro-F1 增量随 split 变化；200 行 full-path v1 于 18:37 仍 `RUNNING`，日志/输出为空 | 完整 hybrid/Stage3 尚无远端验收，分片内容 hash 未核验；无完整方案无泄漏 OOF |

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

当前的实测都只是局部运行：N02 历史 smoke 变体曾报告 Flash `[0,8)` 加载 103.7 秒、计算 3.1 秒；N08 的相同范围为加载 177 秒、计算 3.3 秒；N02 公共 v79 保存输出另记录一个层段 load 26.3 秒、compute 3.3 秒。它们均只处理 3 条 smoke 文本，不证明 25 段全路径的耗时，也不支持“完整方案 34 秒完成”。完整吞吐必须以真实阶段日志、处理行数和最终 `report.json` 为准。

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
| N05 PB115 头诊断 | 固定 `C=.025/.05` 的配对 prompt-group OOF 中，LR115 相对 LR54 的 balanced accuracy 分别 +`0.02784/+0.02747`，两项均 5/5 split 同向；log-loss 和 GLM 二分类 balanced accuracy 也同向改善 | 新增 61 维 paired-token 特征在现有 PB115 LR 头中有额外信息，且该结果不依赖两种头使用不同 C | 上游特征未按折重算；不是 N05 主集成、完整无泄漏 OOF 或排行榜成绩，详见 `N05/local-assessment/FIXED_C_FEATURE_ABLATION.md` |
| N09 n-gram SVC | prompt-group OOF accuracy `0.43646` | 轻量文本读者是 N09 的强组件，值得单独保留 | 两套 LoRA 未做 fold-specific OOF；不能将其当作完整 N09 得分 |
| N10 PB115 LR+LGB+SVC | prompt-group 18 类 accuracy `0.24515 ± 0.00616`；同折 prompt bootstrap 显示 log loss/AUC 区间改善，accuracy 区间跨 0 | SVC 增量更可能改善 PB115 概率质量和 GLM 排序，而非稳定提高 18 类分类率 | 不能推出 Stage1 + hybrid + Stage3 的完整 N10 增益 |

这些 OOF 使用不同特征、组件和训练来源，只能用于各自局部判断。尤其预拟合读者若已使用全部官方 train，必须做 fold-specific 缓存/检查点后才能进入完整方案 OOF。

## 六、当前执行重点

1. 2026-12-06 18:37 CST，N02 full-path v1 与 N10 full-path v1 均 `RUNNING`；最近 logs 与 output 查询仍为空。N02 于 18:02 首次运行，N10 于 13:36 首次观测运行；两个 batch GPU 槽仍占满，不启动第三项。
2. N08 compfix v1 完成并通过 200 行全路径工程验收，释放的槽位已用于 N02 v1；N07 pathfix v1 也已完整通过运行验收。两项均为 `NO_SCORE`。
3. N02 公开 v79 的约 30 秒 GPU 记录只覆盖 3 行 smoke 的单个 GLM 层段；该 Notebook 说明完整 Dual-T4 路径只在 competition rerun 执行。细节见 [N02 公开运行时长核对](N02/kaggle-v1/PUBLIC_RUN_TIMING_AUDIT.md)。
4. 所有当前私有 rehearsal 都用官方训练文本，只验控制流、附件、设备与时长，继续标记 `NO_SCORE`。完整候选行数门槛、源码 hash 与队列见 [FULLPATH_REHEARSAL_QUEUE.csv](FULLPATH_REHEARSAL_QUEUE.csv)。
5. N10 的 PB115 头 OOF 仍支持 SVC 小幅改善 log loss/GLM 排序，但不支持稳定 accuracy 或 macro-F1 增益；完整方案还需要 fold-specific checkpoints 才能得到可信 OOF。N01/V22、N04/V52、N05/V12 历史目标目前取不到；403 只记录为请求受限，不据此断定 private，也不把 latest 冒充历史目标。各自 latest/fallback 仍按独立版本分析，见 N01/N04/N05 `LOCAL_REPRO_ANALYSIS.md`。
6. N03 的 200 行 full-path 包已核 SHA `849f6666…de4a`，Private + T4 + offline metadata 完整；等一个 GPU slot 释放后按队列启动。N05 的 200 行候选和 N06 的 400 行候选也已准备，其中 N06 至少需要 334 行才能让 15% 覆盖达到 50 行门槛。
