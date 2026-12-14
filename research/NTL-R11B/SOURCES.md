# R11B 可核查来源与检索范围

2026-12-13，上海时间。以下为 62 个可定位的页面、论文或配置，包含同一赛事的多个入口。数量不代表独立研究数。正文在讨论处放置对应链接。只保存定位信息和归纳，不镜像外部代码、论文、数据或凭据。

## 证据规则

论文数字仅为论文作者在其切分上的报告。作者主页、仓库和排行榜索引分开处理，未取得私榜或绑定代码版本的独立复现。Kaggle 动态页多数直接打开为空。OpenReview 部分页面返回浏览器验证，采用可见索引和可读作者稿互证。HF 论文语义检索入口未返回结果，改用公开学术检索，HF 仓库元数据及 GitHub 公开 README 另行核读。未登录竞赛账户，未执行外部代码。未将论文中的目标模型、原始文本、密钥片段或工件引入项目。

按下述顺序检索后，最后一轮以反例和等价方法为主。深读包括题给 P1–P10 的正文或定位段落、A1 图 1、A2 表 3 和 13、A3 条件期望附录、K10 分组段与结果页、M2 式 11。其余文献根据可读性核对摘要、公开索引或特定章节，未宣称通读所有论文。

1. Kaggle Code、Discussion、中文复盘与 GitHub、HF。关键词包括 Name That LLM、PB115、sibling odds、ATLAS、public pool、grouped CV、排行榜、方案复核与提示泄漏。
2. 从题给 10 篇向外追溯。围绕 LLM authorship attribution、passive fingerprints、model provenance、same family、conditional likelihood、style transfer、hidden-state calibration、token preferences、neural stylometry、跨题作者识别、生成文本归因、提示词和渠道进行交叉检索。
3. 在 ACL Anthology、OpenReview、PMLR、NeurIPS、arXiv、KDD 论文和作者稿查阅跨领域限制。包含 PLDA、ArcFace、proxy、SupCon、domain generalization、group DRO、importance weighting、label noise、learning to defer、block design、effective resistance、Fisher kernel。
4. 反向检索 conditional token embedding residual、next-token expected embedding、Fisher score + text detector、temperature nuisance projection、contextual log likelihood、patch MaxSim + prompt bank + within-block vote、cohort normalization、post-hoc disagreement deferral。发现可解释各部件的已有方法，未找到与本项目同数据、同约束且能代替主实验的完整对照证据。没有检索到等价实验证明不代表全球首创。未使用需要登录的动态内容填补证据缺口。

## 赛事和公开实现

- **K1** [Kaggle · Name That LLM，赛事](https://www.kaggle.com/competitions/name-that-llm)。官方入口。正文抓取为空，任务和约束按任务书，不据此确认线上排名。
- **K2** [Kaggle · Code](https://www.kaggle.com/competitions/name-that-llm/code)。动态列表，不能确认所有最新发布。
- **K3** [Kaggle · Discussion](https://www.kaggle.com/competitions/name-that-llm/discussion)。列表和主题索引，正文可见性有限。
- **K4** [PB115 Coverage + Sibling Odds](https://www.kaggle.com/code/mathleteutd/name-that-llm-guarded-return-for-every-model)。搜索索引显示 V12 和公榜 0.725。未获得可审查的完整源代码或私榜。
- **K5** [Name That LLM Soft Sinkhorn 0.5 T4](https://www.kaggle.com/code/peterdreamhan/name-that-llm-soft-sinkhorn-0-5-t4/notebook)。只读标题，不据此确认内部实现。
- **K6** [Does the public pool leak train prompts into grouped CV?](https://www.kaggle.com/competitions/name-that-llm/discussion/751941)。讨论索引和作者的 TF-IDF 检查，不能排除语义近重复。
- **K7** [PiKa919 · 18 类复盘](https://github.com/PiKa919/kaggle-name-that-llm)。README 版本表，GitHub 连接器与公开页核对。所有 LB 为作者自报。
- **K8** [tannxin · 公开 0.680 方案复核](https://github.com/tannxin/name-that-llm-open/blob/main/docs/leader_methods_update_2026-11-10.md)。中文二手复盘，含窗口、预览及工件边界。
- **K9** [yauwes · name-that-llm-sota-artifacts](https://huggingface.co/datasets/yauwes/name-that-llm-sota-artifacts)。HF 公开卡片描述多分支、同题中心化和同族修正。仅取机制线索，未下载或运行任何工件。
- **K10** [JDP · Extended Name That LLM 研究](https://www.dline.info/jdp/fulltext/v16n4/jdpv16n4_1.pdf)。第 4 节及第 201 页附近。作者的外部语料切分和结果，不能并入本项目。

## 任务书指定的十个入口

- **P1** [READER · Dynamic LLM Provenance](https://arxiv.org/pdf/2606.10794)。预印本。式 3、§4.5、附录 G.1。单条和多条证据分开看。
- **P2** [Who's Behind the Text? Robust Model Authorship Attribution](https://arxiv.org/pdf/2610.19583)。预印本。ATLAS §5.3、表 5 和 22。预测家族与本项目版本标签不同。
- **P3** [Every Model Leaves a Trace](https://arxiv.org/pdf/2610.28434)。预印本。图 2、任务约束、近邻 LoRA 与提示分布。
- **P4** [Contagious Fingerprints](https://arxiv.org/pdf/2611.18104)。预印本。对话交接、历史风格模仿与同历史参考。
- **P5** [HALvest-Contrastive](https://aclanthology.org/2026.emnlp-main.2660.pdf)。EMNLP 2026。局部块 MaxSim 与长度。人类作者检索。
- **P6** [Where Does Authorship Signal Emerge?](https://aclanthology.org/2026.blackboxnlp-1.47.pdf)。BlackboxNLP 2026。均值池化和晚交互的梯度及层干预。
- **P7** [When New Generators Arrive · RidgeFT](https://aclanthology.org/2026.emnlp-main.993.pdf)。EMNLP 2026。表 2，持续增加生成器时的协方差校准、随机特征和岭回归。
- **P8** [Using graphs to find the best block designs](https://arxiv.org/pdf/1111.3768)。区组并现图、Levi 图与电阻。本文直接按区组大小加权。
- **P9** [When Does Confidence-Based Cascade Deferral Suffice?](https://arxiv.org/pdf/2307.02764)。§3.2，最优转交及置信度不足条件。
- **P10** [On Learning Invariant Representations for Domain Adaptation](https://proceedings.mlr.press/v97/zhao19a.html)。ICML 2019。条件偏移反例与误差界。

## 文本归属、检测与反证

- **A1** [Idiosyncrasies in Large Language Models](https://proceedings.mlr.press/v267/sun25z.html)。ICML 2025。另查作者稿图 1 和相同模型不同采样的对照。
- **A2** [Log-Likelihood, Simpson’s Paradox, and the Detection of Machine-Generated Text](https://arxiv.org/pdf/2605.06294)。预印本。隐状态条件校准，表 3 与 13。
- **A3** [Fast-DetectGPT](https://arxiv.org/pdf/2310.05130)。ICLR 2024。条件期望、方差及计算附录。
- **A4** [Spotting LLMs With Binoculars](https://proceedings.mlr.press/v235/hans24a.html)。ICML 2024。双读出模型的相对困惑度，人机二分类。
- **A5** [SemEval 2024 Task 8](https://aclanthology.org/2024.semeval-1.279/)。任务论文。子任务 B 为多来源，含人类类。
- **A6** [From Text to Source](https://aclanthology.org/2024.lrec-main.665/)。LREC-COLING 2024。区分来源、家族和规模识别。
- **A7** [Authorship Attribution in Multilingual Machine-Generated Texts](https://aclanthology.org/2026.acl-long.2091/)。ACL 2026。多语言、7 个模型加人类。
- **A8** [What represents style in authorship attribution?](https://aclanthology.org/C18-1238/)。COLING 2018。句法和内容词遮蔽。
- **A9** [The Topic Confusion Task](https://aclanthology.org/2021.findings-emnlp.359/)。Findings EMNLP 2021。作者与题材错配。
- **A10** [Scaling Up Authorship Attribution](https://aclanthology.org/2024.naacl-industry.24/)。NAACL Industry 2024。框架语义与可扩展归属。
- **A11** [On the Generalization and Adaptation Ability of Machine-Generated Text Detectors in Academic Writing](https://yangzhangalmo.github.io/papers/KDD25.pdf)。KDD 2025。MGT-Academic，跨领域与新增类别。
- **A12** [DeTeCtive](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a117a3cd54b7affad04618c77c2fb18b-Abstract.html)。NeurIPS 2024。多层次对比检测。
- **A13** [LLM Fingerprinting via Semantically Conditioned Watermarks](https://openreview.net/pdf?id=t38nZqqi3Z)。OpenReview 的 ICLR 2026 论文索引。需模型端介入，直接打开触发验证。
- **A14** [One Token Is Enough](https://arxiv.org/abs/2607.10252)。预印本。输出分布或主动查询不等同单篇成文。
- **A15** [One-shot Style Transfer LLM log-probabilities](https://aclanthology.org/2026.findings-emnlp.14/)。Findings EMNLP 2026。风格迁移条件概率。
- **A16** [AI 生成文本检测与归因方法综述](https://developer.cloud.tencent.com/article/2791821)。中文二手综述，只用于扩展中英文检索关键词。

- **A17** [Zero-Shot Detection of LLM-Generated Text using Temperature Sensitivity](https://aclanthology.org/2026.acl-long.1748.pdf)。ACL 2026，式 2–3 和附录 A.1。局部温度敏感性是可辨信号，本提案保留其幅度。

## 统计及跨领域方法

- **M1** [Exploiting Generative Models in Discriminative Classifiers](https://proceedings.neurips.cc/paper/1998/hash/db1915052d15f7815c8b88e879465a1e-Abstract.html)。Fisher 核的生成式得分思想。
- **M2** [Nuisance hardened data compression for fast likelihood-free inference](https://arxiv.org/pdf/1903.01473)。Alsing 与 Wandelt，式 11 和局部近似限制。
- **M3** [Approximating Likelihood Ratios with Calibrated Discriminative Classifiers](https://arxiv.org/abs/1506.02169)。分类器与密度比。
- **M4** [On Contrastive Learning for Likelihood-free Inference](https://proceedings.mlr.press/v119/durkan20a.html)。ICML 2020。模拟器对比与似然无关推断。
- **M5** [Bilinear CNN Models for Fine-Grained Visual Recognition](https://openaccess.thecvf.com/content_iccv_2015/papers/Lin_Bilinear_CNN_Models_ICCV_2015_paper.pdf)。计算机视觉的局部双线性池化。
- **M6** [ArcFace](https://arxiv.org/abs/1801.07698)。加性角间隔。
- **M7** [FaceNet](https://arxiv.org/abs/1503.03832)。三元组与负样本。
- **M8** [Proxy Anchor Loss](https://arxiv.org/abs/2003.13911)。代理度量学习。
- **M9** [Supervised Contrastive Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html)。NeurIPS 2020。多正例学习。
- **M10** [Discriminative PLDA for speaker verification with X-vectors](https://www.ll.mit.edu/sites/default/files/publication/doc/discriminative-PLDA-speaker-verification-borgstrom-121037.pdf)。说话人验证的类内与类间模型。
- **M11** [Prototypical Networks for Few-shot Learning](https://arxiv.org/abs/1703.05175)。原型网络的距离和类别支持集。
- **M12** [Post-hoc estimators for learning to defer to an expert](https://proceedings.neurips.cc/paper_files/paper/2022/hash/bc8f76d9caadd48f77025b1c889d2e2d-Abstract.html)。NeurIPS 2022。后置转交。
- **M13** [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b.html)。ICML 2020。转交风险。
- **M14** [Distributionally Robust Neural Networks for Group Shifts](https://arxiv.org/abs/1911.08731)。正则和早停对 Group DRO 的重要性。
- **M15** [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434)。ICLR 2021。模型选择和强 ERM 比较。
- **M16** [Robust Importance Weighting for Covariate Shift](https://proceedings.mlr.press/v108/li20b.html)。AISTATS 2020。协变量偏移。
- **M17** [Learning with Noisy Labels](https://proceedings.neurips.cc/paper/2013/hash/3871bd64012152bfb53fdf04b401193f-Abstract.html)。类条件噪声与无偏损失。
- **M18** [Deep Variational Information Bottleneck](https://arxiv.org/abs/1612.00410)。压缩表示与任务充分性的权衡。
- **M19** [Domain Generalization using Causal Matching](https://proceedings.mlr.press/v139/mahajan21b.html)。ICML 2021。对象对应关系的假设。
- **M20** [Out-of-Distribution Generalization via Risk Extrapolation](https://proceedings.mlr.press/v139/krueger21a.html)。ICML 2021。域风险变化。
- **M21** [Fano’s inequality 课程材料](https://pages.cs.wisc.edu/~kandasamy/courses/23fall-cs861/lectures/lec12_fano.pdf)。信息论下界。本报告给出推导。
- **M22** [GeDi](https://arxiv.org/abs/2009.06367)。类别条件 LM 和贝叶斯反演。

## 模型规格

- **E1** [HuggingFaceTB SmolLM2-360M · config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/config.json)。参考模型维度，360M 基座，无权重下载。
- **E2** [Microsoft DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base)。主干规格和许可元数据。
- **E3** [DeBERTa-v3-base · config](https://huggingface.co/microsoft/deberta-v3-base/blob/main/config.json)。12 层、768 宽、词表 128,100。

## 项目内证据

仅核读既有汇总。文件摘要见 [LOCAL_EVIDENCE.json](LOCAL_EVIDENCE.json)，只标记版本，不复制旧文件。项目没有提供可在本轮核验的 R11 正式成绩。本研究没有访问其活动目录。A400、B-Public、489 个错误的三桶和 207 个 Top-3 外错误来自任务书，其中历史桶可与 R10 总量交叉核对。任务书不是公开文献。
