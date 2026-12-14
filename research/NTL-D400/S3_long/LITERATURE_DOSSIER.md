# NTL-D400-S3 Long｜公开文献与代码库核查档案（`LITERATURE_DOSSIER.md`）

> 供 `GPT-6.3 Astra (high)` 在零 Dev50 接触前提下开展独立理论与反例研究使用；以下全部条目标题、作者、仓库与核心结论均于 `2026-12-14` 经实网检索核实，严禁将其论文分数外推至本竞赛 18 类精确版本任务。

## 1. 后处理决策、选择性拒改与 Learning-to-Defer（L2D）

1. **Narasimhan, Jitkrittum, Menon, Rawat, Kumar (NeurIPS 2022)** — *Post-hoc Estimators for Learning to Defer to an Expert*（OpenReview/NeurIPS 哈希 `bc8f76d9caadd48f77025b1c889d2e2d`）
   - **核心理论**：研究在预训练基分类器 $h_1$ 与第二决策者/专家 $h_2$ 之间的 Bayes 最优转交/改判规则。证明当改判存在非零代价或专家并非全能时，端到端代理损失常因隐式标签平滑而欠拟合；提出两类后处理估计器：① 阈值校正（threshold correction）；② 误差率-代价对照学习（评估基分类器条件错误率相对专家错误率与代价之差）。
   - **对本问题的关键启示**：令候选改判为把第一名 $i$ 换成第二名 $j$，单篇精确 0-1 期望净命中增益为 $\Delta_{\text{swap}}(x) = P(Y=j \mid x) - P(Y=i \mid x)$（若允许代价 $c \ge 0$ 或防误伤安全边际 $\tau > 0$，则需 $\Delta_{\text{swap}}(x) > \tau$）。**这与单纯低置信度 $1 - P(Y=i \mid x) > \tau$ 有本质区别**：当概率质量分散在排名第 3–18 的其余类别时，基模型置信度 $P(Y=i \mid x)$ 可以很低（如 0.22），但 $P(Y=j \mid x)$ 仍低于 $P(Y=i \mid x)$（如 0.19），此时低置信度规则会错误触发并产生负净收益（既丢真阳性又制造错换错）。
   - **相关公开代码库**：[`clinicalml/human_ai_deferral`](https://github.com/clinicalml/human_ai_deferral)（Mozannar & Sontag ICML 2020 基线）、[`dvtailor/meta-l2d`](https://github.com/dvtailor/meta-l2d)。

2. **Mozannar & Sontag (ICML 2020)** — *Consistent Estimators for Learning to Defer to an Expert*
   - **核心结论**：一致转交估计器必须同时估计基分类器与替代决策者的条件正确率差值，而非仅看基分类器熵/最大概率。若两者在难例上同时出错，转交/拒改均无法无中生有。

3. **Menon et al. (ICLR 2021)** — *Long-tail learning via logit adjustment* & **Guo et al. (ICML 2017)** — *On Calibration of Modern Neural Networks*
   - **核心结论**：单一正温度 $T>0$ 不改变 argmax，只能改善 LL；logit 截距平移在真实先验漂移且类条件分布不变时最优，但当类条件分布重叠或类别先验本来均衡（1/18）时，全局截距只修残差偏差并可能对非难类引入误伤。

4. **Cawley & Talbot (JMLR 2010)** — *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*
   - **核心结论**：在有限独立单元（本任务 Dev50 仅 50 个独立题簇）上反复选阈值或模型会产生显著选择偏差；即使严格双嵌套仍无法消除研究者跨轮次复用同一验证集带来的方向偏倚。

## 2. 分布变化（主题 / 渠道 / 长度）下的模型来源归属（区分家族级 vs 精确版本级）

5. **Ko et al. (arXiv:2610.19583, Oct 2026)** — *Who's Behind the Text? Robust Model Authorship Attribution*（**ATLAS** & **MAABench**，公开仓库 [`komseok0109/ATLAS`](https://github.com/komseok0109/ATLAS)）
   - **核心机制**：放弃直接多类分类器，改用冻结大语言模型（如 Qwen2.5-7B）上的来源条件文本建模（共享前缀/下投影 + 分来源 LoRA 上投影），计算 token 级条件似然并做 **token-level clipping**（防止极端主题词或异常 token 主导整篇打分）。
   - **家族级 vs 精确版本级的关键区分**：MAABench 明确考察**跨领域（domain shift）**与**跨版本泛化（将同家族新版本归回原家族）**——也就是说，ATLAS 旨在把「同家族不同版本」归到同一家族（family-level invariance），**其公开评测并未证明能把同一闭源厂商相邻发布版（如 Gemini 3.6/3.7/3.8 Flash、GPT-5.6 Luna/Sol/Terra、GLM 5.3 / Flash）精确区分开**！相反，若同家族版本共享模板/路由/底层权重，token 裁剪甚至可能削弱稀有的版本特异信号。

6. **Huang et al. (ACM KDD / arXiv 2024–2026)** — *Authorship Attribution in the Era of LLMs: Problems, Methodologies, and Challenges*（公开仓库 [`baixianghuang/survey-authorship`](https://github.com/baixianghuang/survey-authorship)）
   - **核心结论**：系统梳理主题偏置（topic shift）、长度偏置（length confounding）与系统提示/包装模板对归属模型的混淆作用；指出判别式编码器在闭集同分布上表现强，但跨题材、跨长度和跨封装极易退化。

7. **Bevendorff et al. (ACL 2025)** — *Authorship Attribution vs. Verification Paradigms for LLM-Generated Text*
   - **核心结论**：揭示将 LLM 来源识别硬套为闭集多类归属（attribution）与成对/单类验证（verification）的结构差异；在版本漂移、未知渠道或短文本情形下，验证范式与带弃权/拒判机制比强行 argmax 更易暴露不可分性。

8. **From Text to Source (LREC-COLING 2024)** & **Stamatatos (EACL 2017)** — *Authorship Attribution Using Text Distortion*
   - **核心结论**：LREC-COLING 2024 证明开源模型的尺寸差在同分布下可分，但同家族近邻仍是主要混淆源；Stamatatos 2017 用主题词遮蔽（text distortion）剥离主题偏置以提取标点/高频功能词风格，但若服务渠道模板恰好控制了标点或版本差异恰在实词选择上，则会失效。
