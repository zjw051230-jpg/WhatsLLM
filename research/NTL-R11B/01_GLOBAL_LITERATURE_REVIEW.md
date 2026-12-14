# 01　哪些外部证据真正影响这次选择

2026-12-13 · LOCAL_RESEARCH_ONLY · NOT_SUBMISSION_CLEARED

只考虑已经写好的单篇短文。无生成提示、无真实输出概率、无第二次请求、无其他测试文本。按这四项条件筛选，许多声称能认出模型的方法只能提供灵感。论文、仓库、官方索引及项目归档的边界见[来源表](SOURCES.md)。

## 1　同赛事材料

- **官方可见范围。** [比赛](https://www.kaggle.com/competitions/name-that-llm)、[Notebook 列表](https://www.kaggle.com/competitions/name-that-llm/code)与[讨论区](https://www.kaggle.com/competitions/name-that-llm/discussion)直接抓取的动态正文不完整，故无法确认截止当日全部最新方案。公开检索中 [PB115 Coverage + Sibling Odds](https://www.kaggle.com/code/mathleteutd/name-that-llm-guarded-return-for-every-model) 的缓存显示 V12、公榜 0.725。由标题或缓存不能得知到底哪个部件有效，也无法确认为当前榜首。[Soft Sinkhorn](https://www.kaggle.com/code/peterdreamhan/name-that-llm-soft-sinkhorn-0-5-t4/notebook) 只能核到标题，任何要借其他测试行校正配额的变体在本研究直接排除。
- **公开复盘。** [PiKa919 的版本记录](https://github.com/PiKa919/kaggle-name-that-llm) 自报 v20 公榜 0.661，过程包含大规模外部池、监督适配、线性 SVC 与多路融合。它同时改变数据、表征和推理方式，无法拆出边际贡献。仓库里名叫 ATLAS 的组件不据名称认作下文的论文方法。[中文 V63 复盘](https://github.com/tannxin/name-that-llm-open/blob/main/docs/leader_methods_update_2026-11-10.md) 报告 0.680，引入多深度监督 embedding 和窗口，且指出短预览走样例路径。几十秒预览与训练成本、隐藏集推理成本分别记账。HF [公开说明](https://huggingface.co/datasets/yauwes/name-that-llm-sota-artifacts) 也有多来源模型、题内处理与同族修正的描述，来自项目方自述。无权重或代码复用。
- **数据问题。** [公开讨论](https://www.kaggle.com/competitions/name-that-llm/discussion/751941) 用 TF-IDF 近邻检查题目重叠。它主要针对字面复制，无法排除改写、同一模板、同一会话历史、同一来源的生成痕迹。[针对 prvsiyan 扩展集的 2026 年 12 月研究](https://www.dline.info/jdp/fulltext/v16n4/jdpv16n4_1.pdf) 在 new 部分选择 231 个完整题，按 161/35/35 题拆分，作者报告 630 篇留出文本准确率 25.87%、前三 51.11%。这是与项目非常接近的 18 类外部任务，但与官方开发题、训练规模和强基线都不同。它为字符与词特征提供朴素下限参照，不能拿来估计 A400 的 BA。
- **竞争意义。** 公开材料主要展示大池、多模型和后处理的组合。我们最能隔离验证的差异是，同一份数据、同一个参考语言模型、同一个判别器，换一种提取词选择证据的方法能否赢。公开检索不能证明其他队伍从未尝试过它。

## 2　对十个指定入口逐一审查

| 来源 | 我核查的证据 | 对 18 个精确版本的影响 |
|---|---|---|
| [READER](https://arxiv.org/pdf/2606.10794) | 式 3 和附录 G.1 对代理模型激活做离散余弦分解。作者在 Agent500 100 个模型上报告 1 条 50.4%，100 条 96.2%。DC 均值在动态任务中贡献最大，第一 AC 单用更弱 | 保留平均激活作强对照。单条任务不能借用累计成绩，也没有充分理由先上多频谱 |
| [ATLAS](https://arxiv.org/pdf/2610.19583) | 表 5 的联合偏移，来源专用上投影配合裁剪从均值的 66.95% 上升到 72.07%，共享上投影加均值为 66.11%。表 22 从每家族 1,000 篇开始，再扩大训练量 | 有力支持保留逐词证据。作者的版本偏移要求跨版本识别家族，本项目恰恰要分清版本。440 篇每版本未覆盖该规模范围。74.27% 全配置与表 5 不混用 |
| [Every Model Leaves a Trace](https://arxiv.org/pdf/2610.28434) | 图 2 将相对基座与相对相邻 LoRA 强度分开，部分相邻比较接近随机。改写与受限任务削弱指纹 | 必须报告近版本对和低自由度文本。能分基座与变体不代表能分连续版本 |
| [Contagious Fingerprints](https://arxiv.org/pdf/2611.18104) | 作者做对话交接与历史风格控制。同厂商降级检测从 0.87 降到 0.54，历史模仿可掩盖实际作者 | 对话历史是需分层的生成条件，Codex 包装和原厂一次调用不可默认交换。其同历史多次参考方案不满足单篇条件 |
| [HALvest-Contrastive](https://aclanthology.org/2026.emnlp-main.2660.pdf) | 同学科不同作者、同作者不同论文，比较局部 MaxSim 和单向量。最合适的块长随序列长而变 | 人类论文检索的 Recall@20 不能换算为模型 BA。提供局部比较动机，R07 已做过简单 MaxSim |
| [Where Does Authorship Signal Emerge?](https://aclanthology.org/2026.blackboxnlp-1.47.pdf) | 梯度分析和层干预区分线性可读性与证据汇聚。均值池化使梯度更均匀，晚交互集中在局部 | 不再把某层可读出标点直接解释为分类器用到了标点。需要位置错配消融 |
| [RidgeFT](https://aclanthology.org/2026.emnlp-main.993.pdf) | 表 2 固定 STEM、DeBERTa-base 和新增 GPT-4o-mini。20% 增量数据时仅类均衡岭的 Full/New F1 是 0.912/0.865，完整方案 0.918/0.878 | 适合未来增类和无回放，当前是固定 18 类。强对照是固定特征岭，不能把其全部收益归给随机升维 |
| [区组设计](https://arxiv.org/pdf/1111.3768) | 并现图 Laplacian 与对比方差、电阻联系 | 为具体混淆对计算新增配对的精度价值。对强交互和异方差需要重新估计方差，不能把电阻当 BA |
| [最优转交](https://arxiv.org/pdf/2307.02764) | §3.2 以两个决策的条件正确概率之差扣除成本。低置信度不足以判断专家更强 | 专家必须对实际将替换的赢家负责。第三类和错换错必须保留 |
| [不变表示的局限](https://proceedings.mlr.press/v97/zhao19a.html) | 条件偏移反例与目标风险下界。域边缘对齐并不保证标签条件关系正确 | 若版本与渠道共线，域对抗可一并删除版本。先看设计矩阵和桥接再选择约束 |

## 3　从二分类检测迁移到精确归属

[Sun 等，ICML](https://proceedings.mlr.press/v267/sun25z.html) 的图例展示了区分五个模型可很容易，同时区分同一模型的不同采样策略可能接近随机。前者容易受到家族差异驱动。[SemEval 子任务 B](https://aclanthology.org/2024.semeval-1.279/)、[LREC-COLING](https://aclanthology.org/2024.lrec-main.665/) 和 [ACL 多语言归属](https://aclanthology.org/2026.acl-long.2091/) 将多来源和人机检测分开，提示必须逐组核对标签粒度与语言。后者是 18 种语言和 8 类，尤其不能误读为 18 个模型。

[Fast-DetectGPT](https://arxiv.org/pdf/2310.05130) 在给定已观测前缀时对候选词解析求期望和方差，证明无须每个位置都重生成全文。[Binoculars](https://proceedings.mlr.press/v235/hans24a.html) 对比两个模型的困惑度与交叉困惑度，缓解绝对难度混淆。这两条路线可以识别异常程度，若两个不同词在代理模型下概率相等，它们的标量分数可能相同。我们增加向量方向，并保留原信号。以同一 tokenizer 的代理模型计算全部量，避免直接比较两套词表的 token 平均负对数概率。

[Simpson 悖论研究](https://arxiv.org/pdf/2605.06294) 是最接近的反向检索结果。表 3 区分单纯有标签监督和局部条件校准，表 13 打乱隐状态后，作者报告所有列出的生成器 AUROC 都下降，但某些低误报率下 TPR 可能上升。它直接影响本实验的设计。**必须比较同一篇内打乱前缀与词选择对应关系的结果，且最终回到 BA。** 局部校准的二分类似然分数不同于在一个代理词表上计算多维条件得分，但新意仅在组合和约束。

[单 token 输出分布](https://arxiv.org/abs/2607.10252)、[语义水印](https://openreview.net/pdf?id=t38nZqqi3Z) 和[单样例风格迁移似然](https://aclanthology.org/2026.findings-emnlp.14/) 分别依赖探测能力、模型侧配合或昂贵的示例条件评分。前两者超出被动单篇输入能提供的信息，第三者需先超过 R09 的资源与匹配问题。中文[检测与归因综述](https://developer.cloud.tencent.com/article/2791821) 用于补充检索词，未当作模型版本准确率证据。

**最后一轮检索改变了共同对照。** [ACL 2026 温度敏感性论文](https://aclanthology.org/2026.acl-long.1748.pdf) 的式 2–3 表明，固定 logits 下，$\partial_T\log p_T(y)=(E_{p_T}l-l_y)/T^2$。在 $T=1$ 时绝对值就是本方案的 $|s_y|$。作者研究的是人机检测，不能据此判定它是否对版本有用。但把这一方向全部投掉会让负结果难以解释。因此在定稿前将其幅度均值和标准差放入两臂的共同通道，只有 32×8 的局部交互块会投影。没有照搬其完整 NTS，也没有用真实外折挑选此改动。

## 4　相邻领域的可迁移部分

- **作者与数字取证。** [主题混淆](https://aclanthology.org/2021.findings-emnlp.359/)、[句法及内容词](https://aclanthology.org/C18-1238/) 和 [NAACL 的框架语义分析](https://aclanthology.org/2024.naacl-industry.24/) 提示词汇和句法既携带题材也携带作者信息。对齐题材后仍要保留组织方式、标点、功能词和论证结构。只有经过跨域、跨路由和长度匹配检验，才能把关联当作可复用证据。KDD 的 [MGT-Academic](https://yangzhangalmo.github.io/papers/KDD25.pdf) 明确区分二分类、来源归因和新类适应，支持分别报告域内与跨域。
- **人脸、说话人与细粒度图像。** [ArcFace](https://arxiv.org/abs/1801.07698)、[FaceNet](https://arxiv.org/abs/1503.03832)、[代理损失](https://arxiv.org/abs/2003.13911) 和 [SupCon](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html) 能改变梯度方向和有效负例数量。[DeTeCtive](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a117a3cd54b7affad04618c77c2fb18b-Abstract.html) 将层级对比带入文本检测。近版本的真实类条件分布可能大量重叠，硬间隔可能放大渠道捷径。借用 [PLDA](https://www.ll.mit.edu/sites/default/files/publication/doc/discriminative-PLDA-speaker-verification-borgstrom-121037.pdf) 的类内、类间分解前要检查秩。18 类最多提供 17 个中心差方向，不能稳定支撑任意高秩类间协方差。[双线性池化](https://openaccess.thecvf.com/content_iccv_2015/papers/Lin_Bilinear_CNN_Models_ICCV_2015_paper.pdf) 更适合表达“在什么上下文选了什么”，这比给所有版本强行保持相同角间距更切题。
- **似然无关推断。** [密度比分类器](https://arxiv.org/abs/1506.02169) 和 [对比模拟推断](https://proceedings.mlr.press/v119/durkan20a.html) 说明分类与相对似然可互通，任意两个 softmax 分数相减并不自动给出独立新证据。[Fisher 核](https://proceedings.neurips.cc/paper/1998/hash/db1915052d15f7815c8b88e879465a1e-Abstract.html) 与[干扰参数投影](https://arxiv.org/pdf/1903.01473) 提供低成本一阶特征。后者式 11 的保证是局部的。本提案把它用于单个参考模型的逆温度方向，不承诺消除通道偏移。[GeDi](https://arxiv.org/abs/2009.06367) 则说明条件生成分布的反演早已有之。
- **来源稳健性。** [强 ERM 与模型选择](https://arxiv.org/abs/2007.01434)、[Group DRO](https://arxiv.org/abs/1911.08731)、[REx](https://proceedings.mlr.press/v139/krueger21a.html)、[对象匹配](https://proceedings.mlr.press/v139/mahajan21b.html) 和 [信息瓶颈](https://arxiv.org/abs/1612.00410) 共同约束了可行范围。来源必须有足够交叉覆盖，匹配对象不能凭相似措辞认定。Group DRO 需要防止把噪声组过拟合。压缩不保证恰好删掉渠道。[重要性加权](https://proceedings.mlr.press/v108/li20b.html) 依赖重叠及条件机制稳定，[标签噪声校正](https://proceedings.neurips.cc/paper/2013/hash/3871bd64012152bfb53fdf04b401193f-Abstract.html) 依赖可靠噪声结构。
- **风险最小化。** [一致转交](https://proceedings.mlr.press/v119/mozannar20b.html)、[后置估计](https://proceedings.neurips.cc/paper_files/paper/2022/hash/bc8f76d9caadd48f77025b1c889d2e2d-Abstract.html) 与 P9 均使“预测专家在哪些样本上有正净收益”成为自然问题。对项目只有 50 道曾经参与选择的开发题，用这些题直接训练路由器会导致失真。

## 5　反向查重对裁决的约束

第一候选的得分、干扰方向投影和局部双线性交互都有先例，最接近的替代解释是 A2 的局部校准、A3 的标量曲率、P2 的条件生成和 M1/M2 的得分压缩。第二候选来自 [原型网络](https://arxiv.org/abs/1703.05175)、P5 和说话人队列归一化的直觉，创新假设只在逐个完整题先作竞争再平均。第三候选是已有转交理论的低维应用。均不声称首创。后续检索没有找到满足“18 个近版本、看单篇、同 A400、同预算、按题独立”且可直接用来替代真实试验的证据。
