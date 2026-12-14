# WhatsLLM 项目约定

本项目的计划、实验记录、分析和交付物都保存在本地工作区。以 `reproduction/PLAN.md` 为当前计划，将各次运行的结果和报告保存在 `reproduction/runs/`。保持下载的原始 Notebook 和官方数据原样。

## 设备安全与 Codex 上下文同步（必读）

- 所有 Codex 节点（Luna / Sol / Astra）在执行任何编码、远端操作或审阅前，必须先阅读 `research/CODEX_CONTEXT_AND_SAFETY.md` 并严格遵守其中的远端服务器零删除、`~/文档/WLLM/` 隔离存储、GPU 空闲卡保护、Lockbox 封存及无 pickle 契约。
- 每当用户向总控（Neon）新增或变更设备安全、算力、数据或协作约束时，Neon 必须同步更新 `research/CODEX_CONTEXT_AND_SAFETY.md` 并在下一次派发/恢复 Codex 线程时显式传达，确保 Codex 上下文与最新安全要求保持一致。
- 涉及共享规则或流程优化的改进建议先记录在 `research/rule_suggestions_backlog.md`，待用户审核确认后再决定是否修订正式规则。
