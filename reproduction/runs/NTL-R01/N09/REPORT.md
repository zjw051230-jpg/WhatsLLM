# N09 | Two-stage LoRA on the public pool

## 静态核查结论

本 Notebook 是**推理型计分 Notebook**，不是 LoRA 训练 Notebook。运行时会在官方训练集加公开语料上拟合一个 n-gram `LinearSVC`，并加载两套预训练 Qwen3 LoRA 检查点，对测试文本推理。LoRA 微调只在末尾 Markdown 单元中描述；Notebook 没有 LoRA 训练循环、反向传播或检查点保存代码。

来源：[Kaggle Notebook](https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool)。本地拉取时间约为 `2026-12-05T20:13:56Z`；原始文件：`original/two-stage-lora-on-the-public-pool.ipynb`（11 个单元，JSON cell index 从 0 开始；SHA-256 `12e1e65bbc48a2839842d439fd7ae3846b9bf0d9913c4cdc308ebc698974b3fb`）。原始 metadata SHA-256：`1f35b9f427504b62b5b52dbb5195e81069b4c900dd76a4ae4fc709b93b47bf0c`。原始 Notebook 未运行、未编辑。Kaggle metadata 的 `id_no` 为 `139520703`，这是 Notebook 数字 ID；metadata 没有可核实的版本号，故本地来源记为 `latest`。标题和正文写有 **0.592 public LB**，属于作者声称，本次未独立验证。

## 输入、输出与流程

| 数据或产物 | 用途 | Notebook 位置 |
|---|---|---|
| 比赛 `train.csv` | 读取 `text` 和 `model`；为 n-gram SVC 提供官方有标签文本 | cell 1，lines 38–43 |
| 比赛 `test.csv` | 读取 `id`、`text`，作为两套 LoRA 与 SVC 的推理输入 | cell 1，lines 38–43 |
| `pool_v1.parquet` | 读取公开语料的 `text`、`model`；和官方训练文本合并后拟合 SVC | cell 3，lines 18–20 |
| 两个 LoRA 检查点目录 | 提供 `meta.json`、adapter 配置和权重、分类头权重 | cell 5，lines 35–64；cell 7，lines 14–16 |
| Qwen3 8B/14B base model | 加载相应 decoder trunk 和 tokenizer | metadata 的 `model_sources`；cell 5，lines 5–31、55–60 |
| `submission.parquet` | 写出 `id`（转成字符串）和预测 `model` | cell 9，lines 7–9 |

输入查找从 `/kaggle/input` 递归进行。`find()` 对同名文件按路径排序后取第一个；找不到时抛 `FileNotFoundError`（cell 1，lines 26–30）。`train.csv`、`test.csv`、`pool_v1.parquet` 和 `lora8b_v1/meta.json`、`lora14b_v1/meta.json` 都以文件名匹配，代码不校验命中的数据集路径或附件版本。缺失的权重、标签顺序不一致或错选同名文件会使运行失败或读入错误输入。

流程为：

1. 读取官方训练/测试表，固定 18 类标签顺序，并创建测试集累计 logits 矩阵（cell 1）。
2. 在官方训练文本加公开 pool 上拟合 4 种 TF-IDF 视角（字符、词、文本形状、功能词），用 class-weighted `LinearSVC` 生成概率近似值，按固定权重累加对数概率（cell 3，lines 5–34）。
3. 对 Qwen3-8B 与 Qwen3-14B 分别加载截断后的 backbone，将 LoRA 的 `B @ A * alpha/r` 合并到权重；在 8 个深度读取隐藏状态、池化并经 checkpoint 内的 LayerNorm 和分类头推理（cell 5，lines 16–83）。`merge_lora` 与 `lora_features` 使用 `torch.no_grad()`，模型设为 `.eval()`；没有反向传播。
4. 对测试文本做内容词 TF-IDF 和层次聚类；大小为 2–18 的组减去组均值，再由训练好的 centred head 提供补充分数（cell 7，lines 4–25）。
5. 对合并 logits 做 softmax。只有当测试行数至少 50 时才执行 100 轮等类概率质量的 Sinkhorn balancing；较小的公开样例会跳过这一步（cell 9，lines 1–6）。
6. 以 argmax 输出 18 类标签到相对路径 `submission.parquet`。该单元没有额外断言输出行数、ID 唯一性、缺失值或标签合法性。

## 模型和权重

Notebook metadata 声明：

- competition source：`name-that-llm`。
- dataset source：`nishantdahal/ntl-two-stage-lora`，包含 `pool_v1.parquet` 和 `lora8b_v1`、`lora14b_v1` 检查点；kernel sources 为空。
- model sources：`qwen-lm/qwen-3/Transformers/8b-base/1` 与 `qwen-lm/qwen-3/Transformers/14b-base/1`。

每套 checkpoint 需要 `meta.json`、`adapter/adapter_config.json`、`adapter/adapter_model.safetensors` 和 `heads.safetensors`。`meta.json` 给出 `keep`、隐藏状态层位、最大 token 长度及 18 类标签；cell 5 会断言标签顺序与 Notebook 一致。项目现存的 `reproduction/data/dahal/` 缓存中可见两套同名 adapter/head 文件，但 kernel metadata 没有固定 Kaggle dataset 版本，因此不能据本地缓存证明远程最新附件字节完全相同。

作者在 cell 10 的 Markdown 中描述 LoRA 配方：rank 16、alpha 32、dropout 0.05；Qwen3-8B 使用前 24 层、Qwen3-14B 使用前 27 层；在若干中间层的 pooled features 上训练 plain 与 centred 两个分类头。作者称 Stage 1 用 34,940 条公开文本训练 1 epoch，再用约 2,699 条官方训练文本微调 2 epochs。该配方和训练耗时只是说明文字，不由此 Notebook 重跑。

## 运行要求

- metadata：`enable_gpu=true`、`enable_internet=false`、`machine_shape=NvidiaTeslaT4`；Docker image 指向固定 SHA-256 digest。Notebook 无依赖安装单元，运行依赖环境已提供 `numpy`、`pandas`、`scipy`、`scikit-learn`、`torch`、`safetensors`、`transformers`。
- 需要挂载比赛数据、含 pool 和检查点的 dataset，以及两个 Qwen3 base model。推理不需要联网。
- 两模型按 cell 7 的循环顺序处理；8B 批大小 16，14B 批大小 8。cell 5 按 GPU 能力选 bf16/fp16，并在检测到非有限隐藏状态时重做当前 batch。
- cell 5 按前向权重内存估算判断是否分到多张 GPU；估算超过 13 GiB 且发现多张卡时，`device_map="auto"` 每卡最多预留 13 GiB，否则把截断模型放到 `cuda:0`。这两套模型仍需要较大显存；单卡时有 OOM 风险。cell 0 声称完整测试集约需 **2×T4、约 1 小时**，这是作者估计，未经本次运行验证。metadata 中的 `NvidiaTeslaT4` 未注明卡数。
- n-gram 阶段还需 CPU 内存容纳数万文本的稀疏 TF-IDF 矩阵；Notebook 没给出内存峰值测量。

## 单元位置索引

下表 cell 编号为 `.ipynb` 的 0-based 索引；行号是单元内部行号。

| Cell | 内容与核查意义 |
|---|---|
| 0 | 总览称 Kaggle 运行“inference only”，报告分数和作者时间估计；不是可执行代码。 |
| 1 | 标签、融合权重、输入搜索和比赛 CSV 加载；lines 10–16 定义 SVC/LoRA/twin 权重，lines 38–43 读入训练/测试数据。 |
| 2 | 解释 n-gram 分类器与公开语料。 |
| 3 | 实际拟合 TF-IDF + `LinearSVC`；lines 18–20 拼接 train 与 pool，line 32 调 `.fit(...)`。这是 Notebook 中的在线小分类器训练。 |
| 4 | LoRA 特征推理说明；不含可执行训练代码。 |
| 5 | lines 16–31 截断/加载 backbone；lines 34–46 合并 LoRA；lines 48–83 读取 checkpoint、tokenize、抽隐藏状态并应用 heads。 |
| 6 | 解释同题文本的 centered-twin 修正。 |
| 7 | lines 4–12 聚类测试文本；lines 14–25 加载两套 checkpoint 并累加 plain/centered logits。 |
| 8 | 解释概率融合与 Sinkhorn 类平衡。 |
| 9 | lines 2–6 控制小样例跳过 balancing；lines 7–9 写出 parquet。 |
| 10 | Markdown 形式的离线 LoRA 训练说明和公开语料来源；没有训练代码。 |

## 阻塞与限制

- Kaggle 原始 Notebook 与 `original/` 均未改动；2026-12-06 私有 EOS 审计 v1 已完成，Kaggle 回拉的 11 个 cell source 与部署候选一致，完整三行输出契约通过并与本机硬标签一致。另建 `local/` 下的 MPS 执行副本，在 M3 Max 上跑通了 8B、14B 两支与 SVC 的完整融合路径，并对公开 3 行样本重复运行得出同一输出；详情见 `local/FULL_LOCAL_INFERENCE.md`。该公开样本不是完整隐藏测试集。本轮 EOS 审计运行总时长约 285 秒，报告与验收记录见 `kaggle-v1/KAGGLE_VALIDATION_V1.md`。
- LoRA dataset 的具体版本未锁定；Notebook 没有依赖版本清单。Kaggle 当前数据清单可读且 11 个本地文件名/大小匹配，但 Kaggle 运行时的历史附件快照和挂载路径仍未验证。模型 metadata 指定 base model `/1`，其所需 10 个 shard 名称/大小已匹配。
- 本机基础权重来自 Qwen 官方 Hugging Face repo 的固定 commit，并保留 N09 使用的层。只读比对 Kaggle `model_sources` `/1` 清单后，8B 和 14B 实际使用的 10 个 shard 文件名及字节数全部匹配；Kaggle 清单未提供内容 hash，因此不能证明 shard 字节完全相同。比对明细与本地文件 hash 见 `local/outputs/kaggle_base_manifest_comparison.json` 和 `local/FULL_LOCAL_INFERENCE.md`。
- Kaggle 当前 `nishantdahal/ntl-two-stage-lora` 清单中的 pool、adapter、heads 和 metadata 共 11 个文件的名称及字节数与本机副本全部匹配；逐项记录见 `local/outputs/kaggle_lora_dataset_manifest_comparison.json`。Notebook metadata 未固定 dataset version，清单未提供内容 hash，不能证明它们与 Kaggle 运行时历史附件字节一致。
- 作者在 Markdown 中说公开 pool 来自 14 个公开数据集，并列出大部分来源；不同数据集许可有例外，当前报告不替代逐源许可证核查。
- 公开 test 样例小于 50 行时会跳过 class balancing；这类小样例结果不能代表隐藏测试集路径。
- 标题中的 0.592 public LB 与 5-fold 0.593 完整集成 CV 是作者记录；本次未复现。单独复现了 SVC 成员的按 prompt 五折 OOF accuracy `0.4364579474`，与作者报告的约 `0.435` 接近；完整 LoRA 集成还没有无泄漏 OOF 分数。另发现本机 tokenizer 默认 EOS 为 `<|endoftext|>`/151643，Kaggle 为 `<|im_end|>`/151645；本机 EOS 对齐重跑在三条公开样本上硬标签不变，详见 Kaggle v1 报告。

## 本机 MPS 进展（2026-12-06）

- M3 Max 的 MPS 运算可用。独立 Python 环境位于 `reproduction/.venvs/ntl-r01-n09-mps/`，没有改动其他 Notebook 环境。
- 完整运行执行了与原 Notebook 相同的 SVC、Qwen3 前 24/27 层、LoRA 合并、分类头和两支对数概率融合，对 3 条公开 test 样本生成 `id, model` 预测；行数、ID 顺序、唯一性和标签合法性均已核对。重复运行的 parquet SHA-256 一致。
- 用 prompt 分组 5 折对 cell 3 的 SVC 组件做了完整 OOF 评分：2,699 行都恰好预测一次，overall accuracy `0.4364579474`、balanced accuracy `0.4363783246`。方法、折分和文件 hash 见 `local/SVC_OOF.md`。
- 核对官方 train 与 pool 未发现完全相同或规范化后的答案文本重合，但两者 prompt ID 命名空间不同，不能据此排除语义 prompt 重叠；评分边界已在 `local/SVC_OOF.md` 标注。
- 公开 test 没有标签，不能由它计算 accuracy。不能把现成 LoRA 权重对同一 2,699 条 train 的预测当作可信验证分数，因为这些 checkpoint 的 Stage 2 训练使用全量官方训练集。完整集成无泄漏 OOF 需按 fold 重训相应 LoRA，或取得 fold 专用权重/预测。
