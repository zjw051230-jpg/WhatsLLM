# N07 Kaggle 输入路径映射审计

审计时间：2026-12-06。只读解析 N07/N08 metadata 与已下载日志；没有改动 Notebook 或重试远端任务。

N07 日志记载 82 个缺失路径（33 个输入根、101 个字面路径）；这些路径归并为 11 个有唯一 metadata 来源的平铺 Dataset 根，未匹配根 0 个。

| N07 代码期望的平铺根 | 缺失路径数 | metadata 来源 | 对应 namespaced 根 |
|---|---:|---|---|
| /kaggle/input/nlm-enc-v5 | 7 | dhruvtibarewal/nlm-enc-v5 | /kaggle/input/datasets/dhruvtibarewal/nlm-enc-v5 |
| /kaggle/input/nlm-l24-adapters | 2 | dhruvtibarewal/nlm-l24-adapters | /kaggle/input/datasets/dhruvtibarewal/nlm-l24-adapters |
| /kaggle/input/nlm-l24-adapters-v5 | 20 | dhruvtibarewal/nlm-l24-adapters-v5 | /kaggle/input/datasets/dhruvtibarewal/nlm-l24-adapters-v5 |
| /kaggle/input/ntl-atlas-qwen3-8b-v1 | 3 | josephadamski91/ntl-atlas-qwen3-8b-v1 | /kaggle/input/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1 |
| /kaggle/input/ntl-handwriting-blend | 5 | nishantdahal/ntl-handwriting-blend | /kaggle/input/datasets/nishantdahal/ntl-handwriting-blend |
| /kaggle/input/ntl-olmo2-native24-final-inference-assets | 40 | lightningv08/ntl-olmo2-native24-final-inference-assets | /kaggle/input/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets |
| /kaggle/input/ntl-q14-lora | 1 | nuridudak/ntl-q14-lora | /kaggle/input/datasets/nuridudak/ntl-q14-lora |
| /kaggle/input/ntl-q14-lora-v4 | 1 | nuridudak/ntl-q14-lora-v4 | /kaggle/input/datasets/nuridudak/ntl-q14-lora-v4 |
| /kaggle/input/ntl-spectral-style-heads-paired-4404 | 1 | kirilltym/ntl-spectral-style-heads-paired-4404 | /kaggle/input/datasets/kirilltym/ntl-spectral-style-heads-paired-4404 |
| /kaggle/input/ntl-svc-prefit-pool-v4n | 1 | nuridudak/ntl-svc-prefit-pool-v4n | /kaggle/input/datasets/nuridudak/ntl-svc-prefit-pool-v4n |
| /kaggle/input/ntl-two-stage-encoders | 1 | nuridudak/ntl-two-stage-encoders | /kaggle/input/datasets/nuridudak/ntl-two-stage-encoders |

## 交叉证据

- N07 的 23 个 Dataset、9 个 Kernel、6 个 Model 来源都被 N08 的 metadata 覆盖；来源集合差异保存在 input-path-audit.json。
- N08 完成运行时记录：sources checked: 35 absent: [] models checked: 9 missing: [] files under /kaggle/input: 1783。N08 的挂载查找代码同时识别 flat 与 namespaced 路径。
- 因此当前最可能根因是 N07 的输入检查按 /kaggle/input/<slug> 查找，而当前附件挂载在 /kaggle/input/datasets/<owner>/<slug>。这是强证据，但并不证明 82 个具体文件在映射后全部存在；N08 预检不是 N07 的逐文件检查。
- 用户要求问题出现时先停下。N07 v1 保持失败状态，不做远端重试；如后续继续，只先在本地 fixture 中验证路径别名覆盖全部 82 项。

证据 SHA：N07 log 9d7d9e0bc02daca133e2b437491f5e0e04e6b223daeee0b7197a0af159056413；N08 log 17cd9ab62162a5bdc52c4cf4231c8119a661fc0b99b9d78bb4cdcfcb577b9eac；N07 deploy Notebook c25a842d5f8c1808c314dde3b2967e8d5ea3a9f2bd62d30b1a0d2968dac5b5be。


## 2026-12-06 后续清单核验与修复草案

只读调用 Kaggle Dataset 文件清单 API，逐项核对 N07 失败日志里的 82 个缺失路径及其唯一 metadata Dataset 来源。当前公开清单中 32 项是精确文件名，另外 50 项是确实包含后代文件的目录前缀；82/82 均有对应路径。查询涵盖 11 个 Dataset，最大来源分页读取了完整清单。逐项结果与来源文件数保存在 [manifest-path-verification.json](manifest-path-verification.json)，可由 `local-assessment/verify_preflight_paths_against_kaggle_files.py` 复跑。

路径错误的证据因此更强：N07 声明了正确 Dataset 来源且当前文件清单含所有预检对象，但首个失败 cell 对其中 11 个来源用 `/kaggle/input/<slug>`，N08 的兼容代码和已完成日志则在 namespaced 路径下查找来源。对 N07 部署副本做了不写文件的路径改写演练：只把这些 Dataset 根目录改为 `/kaggle/input/datasets/<owner>/<slug>`，涉及原 Notebook 代码单元格 8、13、53、54、59；反向还原路径后，这五个单元格逐字节回到原始源码。演练输出见 [path-only-patch-dry-run.json](path-only-patch-dry-run.json)，脚本为 `local-assessment/audit_n07_path_only_patch.py`。

**结论：** 最可能的失败根因是输入挂载路径写法不兼容；最小修复可以局限于五个单元格的 Dataset 路径字串，并保留模型、参数和预测代码。当前 Kaggle 文件清单和 N08 证据仍不能证明 N07 v1 实际挂载的精确快照或每个文件内容哈希，也不能证明全推理可在时限内完成。因此这只是已经准备好的兼容修复草案，不代表 N07 已修好或完成复现；原部署 Notebook 和 Kaggle 运行没有改动，也没有重推。

## 2026-12-06 09:40 CST 后续尝试

- 已按最新复现要求在独立 `deploy-pathfix/` 中应用路径修复候选，并再次确认五个变更单元经路径反向归一化后与原 Notebook 逐字节相同。包 hash 和映射见 [pathfix-package-audit.json](../local-assessment/pathfix-package-audit.json)，构建脚本为 `local-assessment/prepare_pathfix.py`。
- Kaggle v1 原失败记录保持不变。新私有推送 `zhangjiaweii/ntl-r01-n07-path-fix` 被 Kaggle 拒绝，原文为 `Maximum batch GPU session count of 2 reached`；没有创建 kernel/version，也未触发 GPU 运行。当前两个会话位由 N10 v1 与 N08 全路径 rehearsal 占用/排队。待其中一个运行结束或释放后，再用同一已审计包单次重试。


## 全路径 rehearsal 候选（2026-12-06 09:46 CST）

在本地 pathfix 候选上，复用 N07 自带的 `V1_REHEARSAL_N`，构建 `deploy-rehearsal/`：cell 10 设为 200，使完整 S10 与 GLM V1 跑在 train-text 查询上。五个 pathfix cell 加 rehearsal cell 共六个变更，反向归一化后与原 Notebook 源码完全一致。stage2 最多选 60/200，覆盖其至少 50 行门槛；不代表真实隐藏测试覆盖，也不用于评分。构建和哈希见 `local-assessment/fullpath-rehearsal-package-audit.json`。推送仍被 Kaggle 两批 GPU session 上限阻止，尚未运行。
