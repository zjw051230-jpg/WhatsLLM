# NTL-R02-01｜公开方案有效策略、方法谱系与证据边界汇总

日期：2026-12-07（Asia/Shanghai）  
研究范围：NTL-R01 已审阅的 10 份 Kaggle Notebook（N01–N10）、本机已下载的 6 个独立 GitHub 仓库（`pika919`、`rohanexploit`、`dcw06`、`jerrythomas`、`ssanjay0614`、`min414`）、在线补查的 2 个独立研究仓库（`stewari1210/name-that-llm`、`zayd8890/Name_That_LLM`），以及第三方排行榜/日志快照（`alexchilton.github.io`、`autoresearch-arena.github.io`）。

> **研究原则声明**：本文归纳的是公开策略的方法论与证据边界，**不作为我们的比赛代码底座**。后续 R04–R06 全部竞赛任务相关特征、训练、验证、推理与融合将从零独立设计与实现。

---

## 1. 证据分级体系与谱系去重（防伪独立证明）

在分析公开方法前，必须先划清五类证据边界（沿用 R01 [`VALIDATION_EVIDENCE_MAP.md`](../../reproduction/runs/NTL-R01/VALIDATION_EVIDENCE_MAP.md)）：

| 证据等级 | 标识 | 含义与可支持结论 | 不可支持结论 |
|---|---|---|---|
| **E1 正式隐藏测试成绩** | `OFFICIAL_SCORE` | 本账号绑定的 Kaggle Code Competition 正式提交分数（40% Public / 60% Private）。目前本团队为 **0 条**。 | 不可仅凭 Public 40% 推断 Private 60%（类别比例不同）。 |
| **E2 独立/无泄漏组件 OOF** | `CLEAN_COMP_OOF` | 本机在固定 `prompt_id` 分组下重算且已核验无训练标签泄漏的组件 OOF（如 N09 SVC、v1-local、N03/N04/N05/N10 PB115 读出头）。 | 不可外推至含预拟合成员的完整集成；条件缓存（如未按折重算的 PB115 特征）需降级标注。 |
| **E3 全路径工程演练** | `REHEARSAL_NO_SCORE` | N02/N07/N08 compfix 在 200 行官方训练文本上的 Kaggle 全路径运行（`PASS / NO_SCORE`），及 N09 在 M3 Max MPS 上的 3 行完整推理。 | **严禁计算或声称分数**（样本无标签或已被预拟合成员见过）。 |
| **E4 第三方自报/静态快照** | `AUTHOR_CLAIM` | Notebook 标题、作者 Markdown 消融、GitHub README 日志、第三方榜单抓取（如 `alexchilton` 2026-12-06 05:33 UTC 抓取：榜首 `NguyenThanhNhan` 0.82500，金线 0.77300，银线/最佳公开 Notebook 0.73000，共 8,281 队）。 | 不等于本机已复现；公开 LB 单次提交噪声达 **±0.006（同码跨度高达 0.012）**。 |
| **E5 静态审计/合成烟雾** | `STATIC_OR_SMOKE` | 源码 AST 核查、合成输入形状/守恒检查、3 行 `FAST_COMMIT` 预览。 | 不代表真实数据表现或完整 25 段推理耗时。 |

### 关键共享谱系追踪（禁止将同源重复计数）

1. **共享回退基线谱系**：N01 cell34、N03 cell31、N05 cell40 的 `FAST_COMMIT` 简化 char-SVC 源码 SHA 完全相同，对 3 条公开样例给出逐行一致的 `id/model` 预测，实为**单一共享基线**而非三套独立方案（R01 `07_CROSS_NOTEBOOK_MAP.md`）。
2. **共享 Apex + NTL666 + GLM-PB115 主干谱系**：N01、N02、N03、N04、N05、N06、N07、N08、N10 九份高分 Notebook 高度同源，共用同一套演进链路：
   - **Stage 1 基础读者池**：共享预拟合 NTL666 稀疏读出缓存（provenance 证实见过全部 2,699 条官方 train）、5–6 组 L24 LoRA 适配器（Qwen3-14B/8B、Llama-3.1-8B、Qwen2.5-14B 等）、DeBERTa/ModernBERT 编码器、`concyclics` 5-fold Qwen3-Embedding-8B 多层读出、Qwen3.8-27B GSQ/LoRA 读者、ATLAS 辅助分支。
   - **Stage 2 GLM 似然链路**：均源自 `estopadilla` 的 `ntl-segrun`（llama.cpp/ggml 分段运行器）+ `jamesliebel`/`jinghengwu` 25 段 3-bit IQ3_XXS GGUF（总计 395.7 GB，Flash 6 段 + GLM-5.3 19 段）+ `lumibee` PB115 特征头（115 维成对 token 似然特征）。
   - **Stage 3 后处理谱系**：均围绕 `lumibee` v44 家族内残差修正、`ranjeet258` Sibling Odds、`dennis6886` Guarded Fable Return 及标点/排版规则微调。
   - **结论**：N01–N08 与 N10 的公开 0.689–0.730 分数代表**同一技术谱系上的渐进增量**，不可当作 9 份独立证据。
3. **相对独立谱系**：N09（`nishantdahal` Two-Stage LoRA + 4-View SVC + Centred-Twin）、`stewari1210`（纯自建 TF-IDF + 冻结 LM 相对统计 + 3 组漏斗分类器）、`dcw06`（受控 CPU + 外部数据消融）、`jerrythomas`（`04_v1_control` 三路 n-gram + 中心化）与 `pika919`（v1–v22 系统化负结果与诚实 OOF 权重拟合）。

---

## 2. 按方法归类的公开有效策略分析

### 策略 1：字符/词 N-gram、功能词、标点与表层 Stylometry

- **核心原理**：通过多视图稀疏特征（字符 2–6 gram、词 1–2 gram、词形/大小写/标点 shape 视图、高频功能词视图）捕捉词表偏好、标点习惯与微句法指纹，配合 L2 正则化 `LinearSVC` 或 `LogisticRegression` 输出高维稀疏判别边界。
- **主要解决的错误类型**：跨厂商/跨家族粗分类（例如官方训练集只读统计显示：5 个 Claude 与 2 个 GLM 弯引号出现率为 **0.000**，而 5 个 OpenAI 为 **0.467–0.580**；4 个 Gemini 破折号 `—` 出现率仅 **0.000–0.007**，而 Claude/GLM 高达 **0.627–0.832**；空格破折号 ` — ` 在官方 train 仅集中于 `claude-opus-4-6` 26.7% 与 `claude-opus-5` 25.3%，其余 Claude 子版为 0%）。
- **来源及版本**：N09 cell3（4-View TF-IDF + class-weighted `LinearSVC`）、`jerrythomas` `04_v1_control.ipynb`（三路 n-gram + 中心化）、`stewari1210` E001、`pika919` `svc4`/`svc4c` + `cross_tokenizer_forensics`（66 维子词切分与句法特征）。
- **已知证据与限制**：
  - `CLEAN_COMP_OOF`：N03 简化 char-SVC prompt-group OOF accuracy **0.2988 ± 0.0034**；N01 cell34 简化 SVC BA **0.2939**；`jerrythomas` `v1-local`（无外部池）5-fold prompt-group BA **0.4694**（GLM-5.3 召回 21.3%、GLM-5.3-Flash 16.0%，互判 72 条；Gemini 3.8→3.7 误判 41 条）；N09 4-View SVC（train + 34,940 `pool_v1`）5-fold prompt-group OOF BA **0.43638**（accuracy 0.43646，但 `pool_v1` 语义 prompt 重合未完全排除）。
  - `AUTHOR_CLAIM`：`stewari1210` E001 在 30-prompt Lockbox 上 BA 0.302；`pika919` 报告 `svc4c`（prompt-centred 4-View SVC）在分组 CV 上从 0.4401 升至 0.5001。
  - **核心局限**：对同家族相近版本（如 Gemini 3.6/3.7/3.8 Flash、GLM-5.3 vs Flash、GPT-5.6 三兄弟）分辨力极弱；若把标点规律硬编码为确定性零概率掩码（hard mask），极易在未见 prompt 或采样变化下误杀。
- **实现代价**：极低（CPU 1–3 分钟，内存 <2.5 GB 若特征封顶 ≤185k；`pika919` 证实 540k 特征 + 186k 池会在 Kaggle 30 GB Host RAM OOM）。
- **适用假设**：表层标点与词汇分布漂移相对温和；适合作为独立低方差基线及大集成中与神经表征互补的正则化成员。

### 策略 2：Encoder/Decoder 分类器、多层 Hidden State、截断主干与 LoRA

- **核心原理**：相比仅取顶层 `[CLS]` 或末 token，公开高分架构普遍采用（1）**截断 Decoder 主干**（如 N09 保留 Qwen3-8B 前 24 层、Qwen3-14B 前 27 层，去掉末层语言建模专用投射与 `model.norm` 设为 `Identity`），（2）**多深度隐藏状态池化**（如 N09 抽取 8 个深度层、`concyclics` Qwen3-Embedding-8B 多深度融合），（3）**LoRA 低秩微调**（rank 16, alpha 32），（4）跨架构主干多样性（Qwen3-8B/14B、Qwen3.8-27B、Llama-3.1-8B、Qwen2.5-14B、DeBERTa-v3-large、ModernBERT）。
- **主要解决的错误类型**：捕捉超越表面词表的深层句法韵律、论证节奏、转折结构与语义细微风格，是跨越 0.45–0.65 分水岭的主力。
- **来源及版本**：N09（Qwen3-8B/14B 截断 + 8 层池化 LoRA）、N01–N08/N10 Stage 1（`concyclics` 5-fold Qwen3-Embedding-8B、`dhruvtibarewal` L24 adapters v5、`nuridudak` Q14 v4、`lightningv08` Qwen3.8-27B GSQ/LoRA、`lucasboesen` DeBERTa/ModernBERT）。
- **已知证据与限制**：
  - `REHEARSAL_NO_SCORE`：N09 完整 8B+14B LoRA 推理已在 M3 Max MPS 上跑通且重复哈希一致；R01 期间发现并验证了 Qwen 最终 `model.norm=Identity` 的表示契约（不关闭 final norm 会导致最后选取层特征失配）。
  - `AUTHOR_CLAIM`：`pika919` 日志记录加入首个 Qwen3-8B LoRA 后 Public LB 从 0.355 跳至 0.539（+0.184），双 LoRA（8B+14B）跳至 0.600，六主干 LoRA24 达 0.654；`alexchilton` N06 指出调整 `concyclics` Qwen3-Embedding-8B 权重（0.40→0.30）导致 LB 掉 0.006（0.680→0.674），侧面印证多深度 Embedding 主干的高贡献。
  - **关键缺口与限制**：本团队尚无任何无泄漏 LoRA 完整 5-fold OOF（N09 8B fold0 的 0.77037 因从见过全量 train 的 Stage2 权重初始化而无效隔离；N09 全量 Stage A 训练已按用户要求停于 update 30）。此外，`alexchilton` N06 实测在强集成上再堆第 6/7 个同质 LoRA 成员收益 ≤0.004，甚至为负。
- **实现代价**：中至高（单折 8B LoRA 在单卡 L40 上约 0.5–1.5 小时量级；推理阶段在双 T4 上 6 个主干需 40–65 分钟，受 9 小时总预算约束）。
- **适用假设**：截断中高层表征比顶层 next-token 预测层更保留风格与句法信息；跨预训练族（Qwen / Llama / DeBERTa-ModernBERT）提供真实归纳偏置多样性。

### 策略 3：公开/真实外部数据预训练 → 官方数据微调（两阶段训练）

- **核心原理**：官方 `train.csv` 仅 2,699 条（每类 150 条），直接微调 8B–27B 模型极易过拟合 150 个训练 prompt。主流解法是 **Stage A 在外部多源 18 类池预训练（学习跨主题通用模型指纹）→ Stage B 在官方训练集上低学习率微调（对齐竞赛单段散文分布与长度协议）**；在稀疏线性模型中则通过显式 `POOL_SHARE`（如 35% 池 + 65% 官方 train）控制外部权重占比。
- **主要解决的错误类型**：缓解 150-prompt 小样本过拟合，大幅扩充同模型跨主题/跨句式的正样本覆盖。
- **来源及版本**：N09（`pool_v1` 34,940 行 → 官方 train 2 epochs）、`pika919` v14/v20/v22（`POOL_SHARE=0.35` 类平衡权重归一化）、`zayd8890`（8B/14B two-stage QLoRA）、`dcw06`（外部增强受控实验）。
- **已知证据与限制**：
  - `CLEAN_COMP_OOF`（反面警示）：`dcw06` 在受控 CPU 实验中加入外部 OpenRouter/OpenAI 样本后，prompt-group BA **反而从 0.4701 降至 0.4593**（−1.07pp，每折皆降，95% CI [−2.19, +0.08]）；说明**分布不匹配或未控权的外部数据会直接伤分**。
  - `AUTHOR_CLAIM`：`pika919` v13 将外部池从 34.9k 扩至 81.2k 但未降权（固定 `sample_weight=0.25`），导致外部池占 LinearSVC 总损失 **88.27%**，Public LB 暴跌 −0.014；改为按类归一化 `POOL_SHARE=0.35` 后 v14 恢复并净涨 +0.004。
  - **数据泄漏与合规风险**：R01 `EXTERNAL_EVALUATION_AUDIT.md` 查明 `dahal/pool_v1` 与 `rohan/passages_clean(new)` 重合高达 **3,759/4,158 条**，与 Claude 额外集重合 **4,826/4,998 条**；且 `dcw06` 记录主办方（Discussion 752084）禁止用 Kaggle Benchmarks 配额生成训练集（导致 `maniceet` v2 撤回 1,120 条）。
- **实现代价**：数据清洗与去泄漏审计代价高；Stage A 训练时间随池规模线性增长（需在 L40 执行，本机 M3 Max 跑 34.9k 全量 8B 约需数十小时）。
- **适用假设**：外部池必须与官方单段散文（无 markdown/无换行、40–250 词、真实精确模型版本、默认推理/思考设置接近）分布对齐，且必须先做跨源去重与语义 prompt 审计。

### 策略 4：Native Likelihood（开放目标模型 Token 似然与 PB54/PB115 特征思想）

- **核心原理**：18 个目标模型中有 2 个关键难类（`glm-5.3`、`glm-5.3-flash`）开放了权重。由于纯文本分类器对这两类召回极低（`v1-local` 仅 21.3% / 16.0%），公开高分路线直接用量化分段权重（3-bit IQ3_XXS，共 25 段约 395.7 GB）在双 T4 上经 `ntl-segrun` 计算待测文本在 GLM-5.3 与 GLM-5.3-Flash 下的**自回归 token log-prob、熵、二阶概率、词秩、前缀条件化（user-turn prefix）及两模型逐 token 成对差值**，汇总为 54 维（PB54）或 115 维（PB115）特征，再用 LR + LightGBM (+ RBF-SVC) 校准头输出 18 类及 3 家族（GLM-5.3 / Flash / Other）边缘似然，与 Stage 1 logits 融合。
- **主要解决的错误类型**：直接攻克 GLM-5.3 与 GLM-5.3-Flash 两类低召回及二者互判，同时通过相对似然提供 Claude Fable vs GLM 的反向证据。
- **来源及版本**：N07（`estopadilla` 首创双 T4 分段跑通 54 维）、N04/N03/N02/N05/N10（`lumibee` PB115 特征集、`dennis6886` user-prefix 与 queue ramp）。
- **已知证据与限制**：
  - `CLEAN_COMP_OOF`（条件于预计算缓存）：
    - `reproduction/runs/pb115` 复现：PB54 单独 18 类 BA 仅 0.1997，但 GLM-5.3 / Flash 召回达 **72.7% / 68.7%**；PB115 升至 **72.7% / 75.3%**。
    - N04 独立验收的同折固定参数消融（5 组 5-fold prompt-group）：PB115 相对 PB54 的 18 类 BA **+2.95pp**（0.2146→0.2441），macro-F1 +3.04pp，log loss −0.130，GLM 二分类 AUC **0.9159**（+0.0245），150-prompt bootstrap 95% CI 均不跨零。
    - N05 固定 C（0.025/0.05）消融：LR115 相对 LR54 在 5/5 split 同向提升 +2.78pp/+2.75pp。
    - N10 对比 N03（在 LR+LGB 基础上加 20% RBF-SVC）：18 类 accuracy 差仅 +0.00049（prompt bootstrap 95% CI [−0.00222, +0.00321] 跨零），仅改善 log loss（−0.01324）与 GLM AUC（+0.00134）。
  - `REHEARSAL_NO_SCORE`（实测工程瓶颈）：N02/N07/N08 compfix 200 行全路径日志证实，仅对 **60–80 行**（30%–40% 队列上限）跑完 6+19 段 GGUF 就耗时 **1,337–1,812 秒**（22–30 分钟）。推算至 4,000 行隐藏集：即使只覆盖 30%–40%（1,200–1,600 行），磁盘分段加载 + 推理已逼近双 T4 的 8.8 小时上限，极易触发超时回退（shrink / fallback）。
  - **关键限制**：（1）当前项目明确禁止本机下载 GLM 权重；（2）原 prompt 不可见，只能用合成 user-turn prefix 近似，导致前缀与真实生成条件失配；（3）3-bit IQ3_XXS 量化损失与 160-token 截断损失；（4）18 个目标中另外 15 个闭源模型及 2.78T 参数的 Kimi-K3 均无法采用同法。
- **实现代价**：极高（395.7 GB 磁盘挂载、自定义 CUDA 13 分段运行器、极重推理 I/O 耗时）。
- **适用假设**：Native likelihood 的核心信息论思想（**跨模型相对似然与 token 级 surprisal 分布**）极强，但直接搬运 395 GB GLM 巨型分片并非唯一路径；值得在 R02/R05 中探索**轻量参考模型相对似然（Binoculars/Ghostbuster 思想）与条件生成似然（ATLAS 思想）**作为可扩展替代或补充。

### 策略 5：家族专家、相近版本识别（Sibling Odds）、残差修正与概率校准

- **核心原理**：
  - **质量守恒的家族内残差修正（Mass-Preserving Residual）**：在保持家族总概率不变的前提下（R01 N03 实测家族 log-mass 守恒误差 `4.44e-16`），用专门的风格/标点/词表小模型微调家族内部各兄弟版本（Claude 5 兄弟、GPT 5 兄弟、Gemini 4 兄弟）的相对 log-odds。
  - **定向路由与保护机制**：如 `Guarded Fable Return`（防止后处理误将 GLM 似然已拉出的样本推回原错误类）、QwenTrio GPT 局部专家投票、软标点惩罚（取代硬 0 掩码）。
- **主要解决的错误类型**：大集成已经能较高精度定出厂商家族，剩余主要误差集中在**家族内兄弟混淆**（如 Gemini 3.7 vs 3.8 Flash、Claude Opus 4.6/4.8/5、GPT-5.6 Luna/Sol/Terra）。
- **来源及版本**：N02/N03/N08/N10 Stage 3（`lumibee` v44 Residual、`ranjeet258` Sibling Odds、`dennis6886` Guarded Fable Return）、`stewari1210` E004 3-group funnel。
- **已知证据与限制**：
  - `CLEAN_COMP_OOF`：R01 N03 配对消融显示，52 维 Residual 叠加在弱 char-SVC 上使 accuracy **0.2988→0.3173（+1.85pp）**、macro-F1 +1.60pp，18 类中 13 类 F1 上升，但两类 GLM 召回各降 2.7–2.9pp。
  - `AUTHOR_CLAIM`：`stewari1210` E004 对比 flat 18-way 与 3-group hierarchical funnel，Lockbox BA 从 **0.447 升至 0.486（+3.9pp）**；`alexchilton` N05 报告在 0.71–0.73 区间引入 Sibling Odds + 残差后公开 LB 稳定抬升（但单步增量常落在 ±0.005 噪声带内）。
  - `STATIC_OR_SMOKE`（工程缺陷警示）：R01 `N03/POSTPROCESSING-AUDIT.md` 与 `N08` 合成审计复现了三类典型脆弱点——（1）复合标点规则交集为空时 fallback 违反弯引号约束；（2）"All-GLM-Out" 保护未阻止非 GLM→GLM 漂移；（3）sibling 重排改写硬标签却未同步概率矩阵，造成 argmax 与概率分离。
- **实现代价**：极低（CPU 秒级）。
- **适用假设**：必须采用**概率域软修正 + 统一校准后 argmax**，禁止手写相互打架的硬规则补丁；必须在强神经基线 OOF 上重新验证是否仍有增益（弱 SVC 上有效不等于强 LoRA 上有效）。

### 策略 6：Prompt 去相关、同题中心化、同题关系与推断风险

- **核心原理**：同一 prompt 下的不同模型文本共享主题词与背景信息 $p_g$；将隐状态或特征减去盲聚类得到的同题均值 $Z_i - \bar{Z}_S$（Centred-Twin），或使用同题 1-to-1 互斥指派（Hungarian assignment），试图消除主题干扰。
- **主要解决的错误类型**：减少模型依赖主题词猜测作者的伪相关（topic shortcut），突出同题内不同模型的风格差。
- **来源及版本**：N09 cell7（TF-IDF 层次聚类 + Centred-Twin head）、`stewari1210`（盲聚类 ARI 0.96 + 相对特征）、`pika919`（v20 `svc4c` + Section 6 数学证伪）、`alexchilton` N06（失败记录）。
- **已知证据与限制（极为关键的反面发现）**：
  1. **匈牙利指派陷阱（Hungarian Assignment Trap）**：`alexchilton` N06 实测在多条公开基线上加 Hungarian 指派在 Public LB **每次必掉 −0.009 至 −0.017**；`pika919` Section 6.1–6.2 给出定量规律（**Prompt Grouping Saturation Law**）：当基线 BA=0.25 时指派涨 +0.092，但当 BA≥0.66 时增益归零，BA=0.70/0.80 时反跌 **−0.022 / −0.035**，原因在于隐藏测试每题仅含少量模型子集（且类别比例不均），强行互斥制造连锁错判。
  2. **有限样本原型偏差（Finite-Sample Prototype Bias）**：`pika919` Section 6.3 证明，当测试聚类仅含 $n \in \{2,3,4,5\}$ 条样本（尤其同厂商兄弟）时，减去组均值 $\bar{Z}_S$ 会连带减去厂商原型均值 $\mu_{\text{lab}}$，破坏家族区分力！R01 N02 TF-IDF 诊断中 prompt-centering 在 5-fold 上亦出现 0.4844→0.4500 的退化；`pika919` v12/v13 过重赋权 centred-twin 直接导致 LB 暴跌 −0.014 至 −0.022。
  3. **有限适用边界**：仅当盲聚类高纯度（ARI>0.95）、且对小簇进行**收缩加权（shrinkage / 低权重如 ≤0.20–0.25）**或仅用于辅助特征时，才可能带来温和收益（`stewari1210` 在弱基线上 +6–8pp，并坦承测试簇若仅 ~5 条则收益大幅衰减）。
- **实现代价**：低（TF-IDF/embedding 层次聚类秒级）。
- **适用假设**：**严禁在 CV 中使用真 `prompt_id` 构造测试时特征**；所有同题机制必须在**盲聚类 + 模拟子采样小簇（$n=1,2,4,8$）**压力测试下验证。

### 策略 7：多模型融合、定向专家路由与预算感知推理

- **核心原理**：（1）在 log-probability 空间整合异构家族（稀疏 n-gram + 编码器 + 多主干 Decoder LoRA + 似然特征头）；（2）按 Stage 1 不确定度或目标类质量做**定向路由**（只对 GLM/Fable 高概率前 30%–40% 样本启动昂贵似然计算，或如 `pika919` v17 按 margin<0.25 做 margin-gated ATLAS 融合）；（3）**预算感知推理**（运行时动态测量吞吐，逼近 8.8h 截止时按优先级截断/回退）。
- **主要解决的错误类型**：降低单主干方差，并在 Kaggle 9 小时 / 30 GB Host RAM 硬约束下把算力集中到最高边际收益样本。
- **来源及版本**：N02/N07/N08/N10（Stage 1→Priority Queue Stage 2→Stage 3）、`pika919` v22（诚实 OOF L-BFGS 权重拟合与 RAM OOM 修复）。
- **已知证据与限制**：
  - `AUTHOR_CLAIM`：`pika919` v22 在诚实 OOF 池上用 L-BFGS 拟合融合权重，发现公开手调权重存在高达 **15× 的错配**（如 `n14b` 2.5→0.169、`ll8v5` 1.0→1.839），拟合后在自然分布上 BA 提升 +0.0342（0.6106→0.6448）。
  - `REHEARSAL_NO_SCORE`：R01 实测暴露了公开拼接流水线的脆弱性——N08 v1 `comp_stack` 因 checkpoint resolver 误选 config-only 目录被静默跳过；N10 文档写 `--comp_w 0.15` 实际命令传 `--comp_w 0.0`；N10 200 行 rehearsal 跑满 412 分钟遥测停滞；`pika919` v22 初版因 186k 池 + 540k 特征触发 30 GB Host RAM OOM。
- **实现代价**：融合本身极低，但需要**全套成员严格对齐的无泄漏 OOF 矩阵**（这是公开拼接 Notebook 最普遍缺失的环节）。
- **适用假设**：只有架构/信号真正正交的成员（稀疏表层 + 判别式神经表征 + 生成式似然）在诚实 OOF 上优化融合权重，才能稳定提分；盲目叠加强相关 LoRA 或硬抄公开权重极易过拟合。

### 策略 8：已证实的无效实验、过拟合、数据泄漏与隐蔽陷阱汇总

| 风险类别 | 具体案例与来源 | 可核验证据 | 我们的硬规避措施 |
|---|---|---|---|
| **权重初始化泄漏** | R01 N09 8B fold0 | 用见过全量 train 的 Stage2 权重初始化，虚高报 `0.77037`（已隔离无效）。 | 严格从官方基础权重或纯 pool-only Stage A 权重初始化；脚本强制校验 provenance 哈希。 |
| **预拟合缓存泄漏** | N01–N08/N10 共享 NTL666 cache | Provenance 证实包含全部 2,699 条官方 train，不可在官方 train 上评估。 | 拒绝使用第三方预拟合缓存；自建组件一律在每个 prompt fold 内从头拟合。 |
| **外部验证集重合泄漏** | R01 `EXTERNAL_EVALUATION_AUDIT.md` | `dahal/pool_v1` 与 `rohan(new)` 重合 3,759/4,158 条；筛整组后仅剩 5 组/90 条。 | 外部验证集必须先做跨池归一化文本重合 + 语义 prompt 相似度审计，且绝不触碰训练/标准化/调参。 |
| **等类 Sinkhorn 误设** | N09 cell9 / `pika919` v6 / 规则说明 | 竞赛明确公开榜与私有榜类别比例不同；R01 N09 在 5 组 clean-new 上 Sinkhorn 使 log loss 改善但 accuracy 降 1.1pp（0.5444→0.5333）；`pika919` v6 降 −0.007。 | **禁用强等类边际 Sinkhorn**；改用不依赖等类假设的温度缩放/先验无关校准。 |
| **随机行 CV vs 分组 CV** | R01 N03 SVC & `stewari1210` | N03 char-SVC 随机行 CV `0.1665` vs prompt-group CV `0.2988`（两种不同任务）；而神经模型在随机行 CV 会靠背诵 prompt 严重虚高（如 `alexchilton` 离线 0.6865 vs LB 0.560）。 | 冻结 **Topic-Stratified Prompt-Group CV + 封存 Lockbox** 为唯一开发准绳。 |
| **公开 LB 追噪与单次过拟合** | `alexchilton` N06 噪声表 | 同一份 N07 代码 6 次提交 LB 跨度 **0.682–0.694（0.012）**；`nlm-v27` 四次提交 0.643–0.651（0.008）。 | 拒绝以 <0.01 的单次 LB 波动指导改参；仅以本地 prompt-group CV + prompt-cluster bootstrap CI 决策。 |
| **无控权/不匹配外部数据** | `dcw06` 外部实验、`pika919` v13、`ntl_18model_corpus` | `dcw06` 加外部数据后 BA 0.4701→0.4593；`ntl_18model_corpus` 长度极窄（p10=97, p90=110 词）且严重偏向 Claude（3.3k vs 300）。 | 外部源按来源逐一消融，严格执行长度/格式过滤与类平衡 `POOL_SHARE` 归一化。 |
| **实现契约静默偏差** | R01 N09 final norm & EOS 审计 | 漏设 `model.norm=Identity` 导致末层失配；本机与 Kaggle 14B 默认 EOS ID 不同（151643 vs 151645）。 | 自研代码显式锁定 tokenizer EOS/BOS、层索引、dtype 与确定性单测。 |

---

## 3. 对自主科研路线的核心启示

1. **公开 0.730 谱系的结构性局限与增量空间**：R01 证实当前公开 0.730 谱系高度同源、缺乏完整无泄漏 OOF，且依赖 395.7 GB GLM 分段在双 T4 9 小时上限边缘脆弱运行。第三方榜单快照（2026-12-06 05:33 UTC）显示榜首达 0.825，而公开最佳停留在 0.730——**二者只表明公开拼接路线之外仍存在显著提升空间，并不能据此反推出公开方案各模块的因果得分拆解，也不能预设公开路线的绝对分数天花板**。从科学性与工程可控性出发，我们不靠拼接旧 Notebook 追逐微弱波动，而是以自主可控基线为参照，依靠无泄漏数据治理、更强独立表征、可扩展似然/生成信号与诚实 OOF 融合衡量每一项净边际增益。
2. **最高杠杆的误差靶点**（基于 R01 `v1-local` 与 N09 SVC OOF 误差拆解）：
   - **靶点 A（GLM 两类低召回与互判）**：纯文本分类器中 `glm-5.3` / `glm-5.3-flash` 是最弱短板，必须用似然特征或强跨模型相对表征突破。
   - **靶点 B（同家族近邻兄弟混淆）**：Gemini 3.6/3.7/3.8 Flash、Claude Opus 4.6/4.8/5 vs Sonnet/Fable、GPT-5.6 Luna/Sol/Terra vs 5.5/6-Astra 占据家族正确后的绝大多数剩余错误，适合**同题难负样本对比学习 + 家族层级解耦分类**。
   - **靶点 C（跨 Prompt 泛化与分布偏移）**：必须消除主题捷径（content/style disentanglement），并杜绝假设隐藏测试为完整 18 题簇或等类先验。
