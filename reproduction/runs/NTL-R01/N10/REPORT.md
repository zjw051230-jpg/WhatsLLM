# N10 源码浅析与依赖核查

检查日期：2026-12-06（Asia/Shanghai）。本报告主体为只读源码与依赖分析；原始文件未改动。随后提交的 Kaggle v1 状态另记于文末。

## 来源与核查证据

- 来源为 Kaggle Kernel `ozertuu/0-689-dual-svc-residual-refinement-apex`（ID `142928516`，latest）。本地原始 Notebook 是 [`0-689-dual-svc-residual-refinement-apex.ipynb`](original/0-689-dual-svc-residual-refinement-apex.ipynb)，SHA-256：`4548fd995a2344f59b5c77a0012bc9d76f018898e238a25ec2361943177f2402`。38 个单元格，0 个已执行代码单元格，0 个输出。
- 从 Kaggle 只读拉取的当前 `latest` Notebook 与本地原件 SHA 完全相同。线上 metadata 仍有 `dataset_sources[0:3]` 三个空字符串；与本地 metadata 相比，`model_sources` 只是排序不同，空项一致。
- 对原始 Notebook 引用的三个公开镜像 Dataset 查询 Kaggle 文件清单：每个当前只有一个 98 字节的 `README.md`，没有 Notebook 所要求的 GGUF 分片。原始 metadata 不能直接满足这些附件依赖。
- 已推送的 `deploy-compat/` 包针对这一点在 metadata 中换用 N08 同样采用的三个 `jinghengwu` 分片源，并在代码单元格 2、21、33 加入挂载路径解析；部署 Notebook SHA-256 为 `f47433285119d8fb0b1e1987ce63c96405e1a1dbd3174f0fbf81c65684f2a53b`。这些差异只处理附件和路径兼容，没有改 PB115 头权重、GLM 公式或 Stage 3 预测逻辑。单元格源码经路径替换归一化后与原 Notebook 38/38 完全相同，模型/预测逻辑未改。替代源 API 的文件名和字节数符合断言，但分片内容/版本 hash 未核验；实际能否通过远端预检仍待 Kaggle 日志。详见 [兼容部署包记录](COMPATIBILITY.md) 与其 [源码等价审计](local-assessment/compat-code-equivalence.json)。

## 缺失附件：metadata 空项对应的明确依赖

Notebook cell 2 的 `MOUNT_ALIASES` 和 cell 33 的 `GLM_SEGMENTS` 显式写出三个来源；cell 33 按每个文件的确切字节数检查并建立符号链接。三个来源的文件清单如下：

| Dataset | Notebook 预期 | Kaggle 文件清单（2026-12-06） |
|---|---:|---|
| `jamesliebel/glm53-iq3xxs-segs-a-mirror` | 10 个 GLM-5.3 分片，145,071,845,248 bytes | 仅 `README.md`（98 bytes） |
| `jamesliebel/glm53-iq3xxs-segs-b-mirror` | 9 个 GLM-5.3 分片，133,012,209,216 bytes | 仅 `README.md`（98 bytes） |
| `jamesliebel/glm53-flash-iq3xxs-segs-mirror` | 6 个 Flash 分片，117,614,748,000 bytes | 仅 `README.md`（98 bytes） |

总计要有 25 个分片，源码期望的字节数合计 `395,698,802,464`（约 395.7 GB）。原始 `jamesliebel` 镜像当前确实不含这些权重；我们的 `deploy-compat` 已将其换为文件名/大小匹配的 `jinghengwu` 来源，因此不能据原始镜像清单断言部署版必然缺分片。替代分片内容是否等价仍未知。部署版 cell 33 会逐个校验字节数并要求 CUDA 13 runner/runtime；完整路径和 FAST_COMMIT 都会执行附件检查及 Flash 段 smoke，能否通过要看本次 Kaggle 运行日志。

**另需区分二进制附件。** metadata 还列出 `estopadilla/ntl-glm-prefix-ab` 和 `estopadilla/ntl-glm-likelihood-train` 两个 Kernel。cell 33 的实际运行路径明确搜索 `ntl-glm-prefix-ab` 输出中的 `ntl-bin/ntl-segrun`，并要求 `libcublas.so.13`、`libcublasLt.so.13`、`libcudart.so.13`。源码只检查这些文件存在，没有对该二进制做哈希校验。metadata 另列 `lumibee/ntl-prefixb-full-115`；cell 3 要求其挂载包含 `paired_token_features.parquet` 和 `spec.json`，完整 Stage 2 还使用 `flash_features.csv`、`glm53_features.csv`。

## 预测流程

1. **初始化与输入解析**（cell 2–3）：固定别名解析 Notebook 预置的 Dataset、Kernel 和模型挂载；离线安装 bitsandbytes；组装 open-pool 补充数据及预拟合缓存。`FAST_COMMIT` 在没有 `KAGGLE_IS_COMPETITION_RERUN` 环境变量且 `test.csv` 少于 50 行时为真。
2. **Stage 1 基础读者**（cell 18、21–24）：正常路径配置 5 组 L24 LoRA 读者、DeBERTa、Native Q8、GSQ-27B、Sinkhorn，并生成基础预测和 logits。cell 23 的实际命令带 `--comp_w 0.0`；这与 Notebook 文档声称的 16 专家 complementary stack 以 `0.15` 权重融合不一致，需以有效运行日志和参数为准。
3. **Stage 2 GLM-5.3/Flash 似然**（cell 25–34）：通过分段 GGUF 和 `ntl-segrun` 给候选文本计算似然特征，最多处理 GLM 概率排名靠前且能在时限内完成的 40% 测试行。对 115 维 PB-115 训练特征，代码拟合 18 类 LR、3 个 LightGBM 和 RBF-SVC，按 `0.44 / 0.36 / 0.20` 混合；再把 18 类似然与三类边际似然合并。实际命令从 `hybrid-alpha=0.50` 开始，源码在队尾 30%–40% 将该 share 线性升至 `0.64`，并启用 `--priority-order --shrink`。运行报告写入 `/kaggle/working/v1/report.json`。
4. **Stage 3 后处理**（cell 36）：保护似然使预测离开 GLM 的样本；对 Claude/GPT/Gemini 近邻应用 sibling odds 与 stylometric residual；再按引号、破折号规则做模型排除；对直引号 contractions 调低 GPT-5.6 Sol/Luna；最后仅在高纯度 Qwen 与 TF-IDF 交集组内做重复标签指派，并限制最多变更 12%。
5. **输出**：正常路径写 `/kaggle/working/submission.parquet`，列为 `id, model`，并检查 ID 顺序、唯一性及标签有效性；日志和 Stage 2 报告位于 `/kaggle/working`。

## 快速预览不是完整预测

- `FAST_COMMIT=True` 时，cell 23 不调用 `infer.py`；它先把全部预览 ID 标成 `gpt-5.5` 写入 `submission.parquet`。之后的 `core_votes` 只对 SVC4、TF-IDF、distortion 三个预拟合读出做有限输入 smoke check，输出不替换这份占位预测。cell 24 检查的是文件结构和 ID，不验证预测质量。
- 快速路径下，cell 34 用合成的 token 分数跑 PB-115 融合 smoke；cell 36 对 Residual/GLM-out 等代码做合成输入检查。它们都不是对预览文本执行的完整 GLM 似然预测。
- `FAST_COMMIT` 并不绕过全部附件：cell 3 仍无条件要求 PB-115 缓存；cell 33 仍要求 binary/runtime 和 25 个 GGUF 文件，并在非竞赛重跑时 tokenize GLM 与 Flash、对 Flash 第 0 段执行 GPU decode smoke。当前三个镜像 Dataset 仅有 README，所以快速预览也会在完整单元格运行过程中被缺失分片阻断。
- 只有设置 `KAGGLE_IS_COMPETITION_RERUN` 的完整路径才运行多模型 Stage 1 和真实 GLM Stage 2；`V1_REHEARSAL_N` 默认为 0。Stage 1 给自己约 7 小时，Stage 2 截止设为 8.8 小时（作者按 9 小时 Kaggle 上限和双 T4 规划）。

## 复现限制与待核项

- **先解决分片缺失**：需找到含有源码列出 25 个正确文件且逐个字节数匹配的可用 Dataset/版本，并把 metadata 空项改成有效来源，才能越过 cell 33。当前公开镜像不能满足这一条件。
- **核对 GPU 与时间**：metadata `enable_gpu=true`、`machine_shape=NvidiaTeslaT4`、`enable_internet=false`，Docker 镜像固定为 `gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f`。作者的并行计划以两张 T4 为前提；实际设备和 CUDA 13 runtime 必须由日志确认。
- **作者分数是来源陈述**：标题/说明声称 `0.730+`，同时给出 OOF 和扰动实验数字；Notebook 未执行且没有本地预测或运行日志，无法独立验证。获取的是 `latest`，也没有锁定所称 Version 42 的历史版本。
- **其他附件尚未全量核验**：除三个空项及上述源码断言外，metadata 列出的其它挂载版本、许可、文件内容和运行兼容性都尚未逐项确认。补齐后仍需保存挂载清单、stage 日志、`v1/report.json`、设备信息和预测校验结果；本报告不代表已满足运行条件。

## Kaggle v1 后续状态

2026-12-06 08:14 CST，本人账号下的 `zhangjiaweii/ntl-r01-n10-compat` 查询为 `QUEUED`。日志接口当时为空，尚无实际挂载、预检或模型运行证据。未进行正式竞赛提交；完整验收需等待任务启动并检查日志与输出。

## PB115 附件后续核验

2026-12-06 08:29 CST，通过 Kaggle 文件列表确认 N10 唯一多于 N08 的数据源 `lumibee/ntl-prefixb-full-115` 可访问并标注 CC0-1.0；4 个预期文件已下载到 N10 独立目录。CSV 和 paired-token Parquet 都是 2,699 行并按 ID 与官方 train 对齐，115 维组合矩阵有限且无空值。清单与 SHA 见 [PB115 资产验收](local-assessment/PB115_ASSET_VALIDATION.md)。原 LR+3-seed LightGBM+RBF-SVC 头已完成 3×5 prompt-group OOF，并与 N03 在相同折分上比较；结果只代表 PB115 组件，详见 [本机报告](local-assessment/REPORT.md)。Kaggle v1 在 09:30 CST 查询仍为 `QUEUED`。
