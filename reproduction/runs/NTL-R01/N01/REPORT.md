# N01 源码浅析与启动状态

记录日期：2026-12-06（Asia/Shanghai）

## 目标与源码身份

- 计划目标：lightningv08 的 0.730 V22，`scriptVersionId=375920774`。
- `kaggle kernels pull .../22` 与 `.../375920774` 返回 403；SDK 单独传入版本标签 `22` 和 `375920774` 返回 404。不能由这些响应推断版本永久删除。
- 未指定版本号的 pull 成功。此目录保存该次 **latest** 源码和 metadata；检索时无法从 CLI 返回值确定其 `scriptVersionId`。因此这份源码明确不是可核验的 V22。
- 作者在 Notebook 开头说明：当前 latest 在 V22 0.730 ensemble 的 typography 步骤之后加入 Qwen3.8-27B 的 GPT sibling neighbor vote；作者也说明 54-feature GLM classifier 为 GLM 两类提供第二意见。公开分数只作作者陈述记录，未在本地独立验证。
- raw Notebook SHA-256：`79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999`。

## 方法概览

这是一个大型集成推理 Notebook：以竞赛训练文本和多组已训练 reader/adapter/encoder 资源产生分类证据；再用 PB115/GLM 似然特征作补充，配合 sibling、队列位置和文本标点规则调整预测。latest 增加的 GPT 修正规则只在 GPT 类之间选择，并要求 Qwen 邻居判断支持备选类。源码包含对输入挂载、最终 `id/model` 输出列、行序和标签范围的断言。该 Notebook 通过 `%%writefile` 单元在运行时生成辅助 Python 文件。

## 输入与运行要求

- 原始 metadata 声明 1 个比赛、27 个 dataset、10 个上游 kernel、9 个模型；使用 Nvidia T4，关闭互联网，需保留其资源引用和竞赛输入。
- Notebook 代码与 metadata 对 GLM 分片使用 `jinghengwu/ntl-flash-iq3xxs-segs`、`jinghengwu/ntl-glm53-iq3xxs-segs-a/b`；三项文件列表都能读取。对应 6、10、9 个 GGUF 文件，文件名和字节数与 Notebook 检查值一致，清单保存在 `dependency-probes/`。未下载这些大文件（按列表字节数合计约 395.7 GB），内容哈希未核验。
- 竞赛训练/测试数据和其他模型资源应由 Kaggle 挂载；本次没有下载或改写官方数据。审计时账户 GPU 配额为 30.00h（2026-12-12 刷新），原作者 kernel latest status 为 COMPLETE；当时 N02/N03 两个复现任务排队，所以本轮未发起新运行。它们之后已完成可见预览；N01 私有副本仍未推送，见当前复现矩阵。

## 私有副本

- `source/latest/` 保留检索到的 Notebook 与原 metadata；其 SHA-256 在 `manifest.json`。
- `deploy/` 已准备私有副本配置 `zhangjiaweii/ntl-r01-n01-repro`，只改 kernel owner/slug、title 和 `is_private=true`，Notebook 代码保持原样。部署包哈希见 `manifest.json`。
- **尚未推送或运行**。N02/N03 预览任务后来已完成；N01 的历史版本 V22 与依赖内容 hash 仍未核实，本记录没有启动 N01 副本。

## 可核验边界

latest 的依赖清单和 T4 配置已检查，三项 GLM 分片文件名/大小与代码断言吻合。由于 historical V22 不可拉取、latest 的精确版本 ID 未固定、分片字节未哈希，且私有 clone 尚未运行，本记录不能称为 V22 复现或分数复现。没有发起正式竞赛提交。

## 流水线审计与本机组件验证

完整阶段顺序、显存/时间预算、FAST_COMMIT 与竞赛重跑差异、验收边界和待解决的远端门槛见 [PIPELINE-AUDIT.md](PIPELINE-AUDIT.md)。另已运行 Notebook 原始 cell 34 的 CPU 预览分支：2,699 条训练行拟合字符 TF-IDF + LinearSVC，并对 3 条公开样例预测。组件输出通过 ID/标签格式核验；这不包含任何读模型推理或评分。详细哈希见 [minimal-cpu-check.json](minimal-cpu-check.json)，当前完整模型复现仍为 INCONCLUSIVE。
