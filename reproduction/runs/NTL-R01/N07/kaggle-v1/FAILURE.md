# N07 Kaggle v1 失败分析

检查时间：2026-12-06 08:11 CST。Kernel `zhangjiaweii/ntl-r01-n07-compat` v1 已是 `ERROR`。本次只读取了现有日志/输出；没有重推、取消、修改或正式提交。

## 观察到的失败

- `papermill` 在 Notebook cell 2 的输入路径断言失败，约在运行第 9.13 秒；整份 Kaggle log 最后一个事件在 16.15 秒。
- 预检声明检查了 33 个输入根和 101 个字面路径，缺少其中 82 项。首批缺项包括 `/kaggle/input/nlm-l24-adapters`、`/kaggle/input/ntl-olmo2-native24-final-inference-assets`、`/kaggle/input/ntl-atlas-qwen3-8b-v1`、`/kaggle/input/ntl-q14-lora`、`/kaggle/input/ntl-svc-prefit-pool-v4n`、`/kaggle/input/nlm-enc-v5` 等。
- Kaggle `kernels files` 没有列出 submission 或其他运行产物；只下载到完整日志。未进入 GLM runner、没有 GPU decode smoke，也没有生成提交文件。
- 部署包 Notebook SHA-256：`c25a842d5f8c1808c314dde3b2967e8d5ea3a9f2bd62d30b1a0d2968dac5b5be`；日志 SHA-256：`9d7d9e0bc02daca133e2b437491f5e0e04e6b223daeee0b7197a0af159056413`。

## 失败分类与判断

**最可能：Kaggle 挂载层级与原 Notebook 的硬编码输入路径不匹配（高置信）。** 部署 metadata 含已解析的 dataset/kernel/model 来源，但未修改的原代码按 `/kaggle/input/<slug>/...` 平铺路径断言。当前 Kaggle 运行记录中其他 kernel 可见的实际数据路径形式是 `/kaggle/input/datasets/<owner>/<slug>/...`。因此 cell 2 在任何模型推理前失败。

**仍保留的替代解释：** 个别依赖实际没有挂载或版本不可读。Kaggle 文件清单 API 对 25 个 GLM 分片和 `ntl-glm-likelihood-train` 返回成功，名称/尺寸匹配，但日志没有列出 Kaggle 上 82 个缺失路径对应的实际挂载目录，尚不能证明所有来源均已挂载。

## 本机路径映射审计

后续只读审计见 [INPUT_PATH_AUDIT.md](INPUT_PATH_AUDIT.md) 与 `input-path-audit.json`：

- 82 个缺失路径全部归并到 11 个平铺 Dataset slug；这 11 个 slug 都在 N07 的 `dataset_sources` 中，且每个都唯一对应一个 owner。
- N07 的 23 个 Dataset、9 个 Kernel、6 个 Model 来源全部是 N08 部署 metadata 来源的子集。N08 已完成的相邻任务报告 35 个来源缺失 0、9 个模型缺失 0。
- 因此“当前实际来源不可用”的解释弱化，最可能是 N07 对 `/kaggle/input/<slug>` 平铺路径作存在断言，而这些输入以 `/kaggle/input/datasets/<owner>/<slug>` namespaced 形式挂载。
- 该证据仍没有逐个证明 82 个文件在对应 namespaced 路径下都存在；N08 的预检只核验来源根和自己的文件清单，不能代替 N07 的精确文件检查。

## 下一步与停止条件

N07 的远端 v1 保持 `ERROR`，本次不自动重推。按用户要求，遇到问题先停下并报告。若之后继续该项，先用本机临时目录 fixture 验证 82 条路径映射，再对兼容副本做最小路径解析修复；只有本机映射覆盖和数据文件清单都通过后，才考虑一次受控 Kaggle 重跑。若发现某个源确实缺失、403 或内容不符，则停止 N07 并记录后跳到下一项，不重复推送。

N08/N10 的独立任务不受此阻塞，继续只读监控。

机器可读日志在 [`output/ntl-r01-n07-compat.log`](output/ntl-r01-n07-compat.log)；本次部署包和失败证据均保留。
