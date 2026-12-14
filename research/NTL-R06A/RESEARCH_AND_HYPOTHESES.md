# NTL-R06A — 文献核研、既有基线边界与可证伪科研假设（`RESEARCH_AND_HYPOTHESES.md`）

> **日期**：2026-12-09（北京时间）  
> **当前状态**：**`R06A_BLOCKED`**（前置主任务 `NTL-R06_100Prompt_Holdout_and_Independent_Training_Goal.md` 尚未在本机执行，R06 的 `50/100` 冻结 split、新 Dev-only loader 及 R06 P1/P2 准入清单尚未存在；严格遵守第 3 节铁律——**零自造 split、零在旧 120 组上拟合、零打开 Lockbox、零触碰全占用的 8 张远端 L40**。本文档为可独立完成的文献核研与实验预设计笔记，待 R06 就位后立即可执行。）

---

## 1. 一手文献核研摘要（非漫长综述）

### 1.1 人为水印 vs 自然概率指纹（理论区分）
- **SynthID-Text（Google DeepMind, Nature 2024）**、**Anthropic 水印（2026-08-14）**与 **OpenAI textGrain（2026-10-05 / 2026-12-08）**均依赖生成端密钥/采样配置与专用检测器（且 OpenAI API 为 opt-in、Google AI 论坛确认无公开自助文本检测器、短文本 40–250 词且轻度清洗，即便存在水印也主要对应厂商级而非 18 个细粒度版本）。
- **核心立意**：本轮不破解、不猜测密钥、不宣称检测到 SynthID/textGrain，而是研究**各 LLM 条件生成分布留下的自然概率指纹**及其与判别式分类器的互补性。

### 1.2 ATLAS（Ko et al., `arXiv:2610.19583v1`, 2026-10-14）
直接核读 `arXiv:2610.19583v1` §3.1–§3.2 与 Appendix B.1：
- **核心架构（Asymmetric LoRA + Source Prefix Embedding）**：冻结共享通用预训练因果 LM，仅学习跨来源共享的低秩下投影矩阵 $A$ 与各来源专属的 $c_k = (e_k, B_k)$，使 $\Delta W_k = B_k A$ 作用于所有层的 $(q, k, v, o)$ 投影（论文 7B 骨干：$r=16, \alpha=32, \text{dropout}=0.05$，共 `24.79M` 可训练参数 = 0.33%，含共享 $A$ `6.42M`、每个 $B_k$ `3.67M`、每个控制嵌入 `3,584`）。
- **训练目标**：纯生成式条件 next-token NLL（$\mathcal{L}$，标签仅用于选择条件 $c_k$，不直接用判别式 CE 分头），AdamW（`lr=1e-4`, `wd=0.01`, 5% warmup + cosine decay, grad clip `1.0`, effective batch `128`, 5 epochs on MAABench, `4×H100-80GB`）。
- **推理评分（Clipped Relative Likelihood，Appendix B.1）**：
  对位置 $t$ 的对数似然 $\ell_{k,t} = \log p_\theta(y_t \mid y_{<t}, c_k)$ 与温度 $T \in \{1, 2, 4, 8\}$：
  $$r_{k,t}^{(T)} = \exp\!\left(-\frac{1}{T}\sum_{j \neq k} [\ell_{j,t} - \ell_{k,t}]_{+}\right) = \prod_{j \neq k} \min\!\left(\frac{p_\theta(y_t \mid y_{<t}, c_k)}{p_\theta(y_t \mid y_{<t}, c_j)},\; 1\right)^{1/T}$$
  其中 $[z]_+ = \max(z, 0)$，按 token 位置与多温度聚合。其数学直觉是**截断单 token 极端离群似然比**，避免少数专有名词/主题词主导整段文本归因。
- **迁移至本任务的三个关键差异（不可盲目外推）**：
  1. 原论文主实验为 **5 个模型家族**、**~15 万条 MAABench 文本**、**7B / 4×H100**；本项目是 **18 个同家族细粒度兄弟版本**、**~4,100 条样本（R06 50 官方题 + P1/P2）**、算力受限（当前远端 8×L40 全占）。
  2. $\sum_{j \neq k} [\ell_{j,t} - \ell_{k,t}]_+$ 在 $K=5$ 时求和项为 $4$，在 $K=18$ 时求和项扩大 **$4.25\times$**（$K-1=17$），相同 $T$ 下 $\exp(-\cdot/T)$ 会更早饱和；因此在 18 类迁移时必须把**原始未归一化求和**与**自研 $(K-1)$ 归一化尺度变体**明确区分并预声明少量温度尺度。
  3. 推理成本随 $K$ 线性增长（18 次前向评分），必须实测每样本耗时与显存，评估 Kaggle 9 小时离线提交可行性。

### 1.3 GPT-who（Venkatraman et al., NAACL 2024 Findings）与辅助文献
- **GPT-who**：基于心理语言学均匀信息密度（UID）假设，通过冻结参考 LM 计算逐 token surprisal（$-\log p(x_t \mid x_{<t})$）的统计与局部波动特征（均值、方差、局部信息密度起伏、相邻差、分位数与尾部特征），以轻量分类器区分作者分布，计算代价远低于训练 $K$ 个条件生成模型。
- **Idiosyncrasies in LLMs（ICML 2025）** 与 **OpenTuringBench（EMNLP 2025）**：强调跨领域/跨分布下自然词法、语篇与信息密度特征的稳健性检验。

---

## 2. 本项目既有实现盘点与“真正的新变量”

| 路线 | 本项目已有工作（R04 / R05A / DATA02） | 真正的新变量（R06A 增量） |
|---|---|---|
| **M7A（原始字符/分词指纹）** | `src/whatsllm/baselines/features.py` 已实现 char 3–5 / word 1–2 TF-IDF、基础标点率（`_PUNCT`）、句长与词长统计、以及 4 分词器 `CrossTokenizerExtractor`（B03）。 | 仅在审计排除已有特征后，检验新增 Unicode 类别/空白/行尾细节及区分“渠道清洗伪特征 vs 真实模型稳定指纹”；**优先级低于 M7C-0 与 M7B**，避免重复造轮子。 |
| **M7B（冻结参考 LM 概率/UID 指纹）** | R05A 曾规划 M5a 但**尚未实现**；远端 `~/文档/WLLM/models/` 已预缓存 `Qwen3-1.7B-Base`（3.22 GiB）与 `SmolLM2-1.7B`（3.19 GiB）（均 Apache-2.0，独立于竞赛）。 | **全新第 4 信号家族**：冻结参考 LM teacher-forcing 逐 token NLL、log-rank、entropy、UID 局部波动（相邻 surprisal 差、片段方差）及双参考 LM 相对似然差（按 UTF-8 byte/字符对齐），输入低复杂度 LR 验证与 B03/R06 强模型的互补融合。 |
| **M7C-0（ATLAS 裁剪聚合的 CPU 先导）** | R04 `M5b` 已实现 source-conditioned byte 5-gram / char 4-gram LM；R05A `A1-TB` 嵌套类偏置校准将历史 120-prompt Dev BA 从 `0.2394→0.2672`（byte）、`0.2468→0.2718`（char）。 | **完全控制分布不变的纯评分消融**：在 R06 新 50-prompt 5 折 + 准入外部数据上重训相同 M5b，严格对照 `C0`（mean NLL + 嵌套 TB 校准）vs `C1`（ATLAS Clipped Relative Likelihood + 相同嵌套校准，含原始求和与自研 $1/(K-1)$ 归一化尺度），检验裁剪聚合本身是否超越均值 NLL。 |
| **M7C-1（轻量神经生成式归因）** | 尚未实现。 | 仅在有可用空闲 GPU（L40 或可行本机 MPS 预算）且 M7C-0/M7B 完成后启动：冻结 1.7B（或更小）开源因果 LM + 低秩共享 $A$ & 来源专属 $(e_k, B_k)$，验证生成式 NLL 训练 + 18 类条件推理（mean NLL vs clipped relative likelihood）及实测 Kaggle 9h 离线耗时可行性。 |

---

## 3. 可证伪实验假设与执行优先级（待 R06 解除前置阻塞后立即启动）

1. **H1（优先级 #1 — M7C-0 CPU，最快可完成完整 R06 五折）**：在相同 R06 M5b byte/char 条件分布与相同严格嵌套校准边界下，ATLAS 截断相对似然（`C1`）相比简单均值 NLL（`C0`）能降低主题离群位置干扰，在 R06 50-prompt Dev 上提升单模型 BA / LogLoss 或提高与 R06 判别式基线的固定融合增益；若在预声明少量温度尺度下无提升，即刻停止调参并如实报告负结果。
2. **H2（优先级 #2 — M7B 冻结参考 LM UID/概率指纹）**：基于冻结 `SmolLM2-1.7B` / `Qwen3-1.7B-Base` 提取的 UID surprisal / rank / entropy 统计特征（低维正则化 LR），虽系代理概率而非原厂生产概率，但在 R06 50-prompt Dev 上与 B03/R06 判别式基线具备显著错误互补性并提升固定融合表现。
3. **H3（优先级 #3 — M7C-1 轻量神经 ATLAS，条件触发）**：仅在 H1/H2 完成且具备安全空闲算力时，先在固定单折做显存/吞吐/18 类推理时长 pilot，确认具备可复现互补收益与 Kaggle 离线可行性后才扩展至完整五折，绝不以单折充当 OOF。
