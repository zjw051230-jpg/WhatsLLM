# 协作规则与流程改进建议待审清单（Backlog）

> 本文件仅用于暂存总控（Neon）在实践中发现的规则/流程优化建议，**不自动生效**；待用户集中审阅并批准后，再决定是否写入正式规则。

## 待审条目

1. **Codex 上下文与设备安全同步门控（2026-12-08，已按用户要求先在本项目 `AGENTS.md` 与 `research/CODEX_CONTEXT_AND_SAFETY.md` 落地）**
   - 建议同步纳入共享 Anti-Codex 规则：每次派发或 `resume` Codex 线程时，若本轮有新增用户口头约束（尤其是远端服务器零删除、GPU 卡位安全、存储目录隔离、账号/配额边界），强制附带或引用最新的非敏感安全上下文简报，防止 Codex 节点因看不到主对话而违背设备安全要求。
2. **远端与本地混合硬件下的可复现性与序列化护栏（2026-12-08）**
   - 建议在远端 L40 并行训练规范中增加一条默认自检：不同 Python/pandas 版本（如本机 pandas 3.1 vs 远端 pandas 3.0）写出 `.npz` 字符串数组时，统一强制 `np.asarray(..., dtype=str)`，避免 `object` 数组触发 `allow_pickle=False` 失败；且配对对照实验（如 CE vs SC）全部 5 折须保持同硬件/同精度，不跨 MPS/CUDA 混拼。
3. **国内服务器模型下载源策略（2026-12-08）**
   - 建议记录默认优先级：远端服务器直连 `huggingface.co` 不可达、匿名 `hf-mirror.com` 大文件易触发 egress 限流；优先使用 `modelscope`（实测 87–111 MB/s），下载完毕后仍统一写全文件 SHA-256 `download_manifest.json` 并比对关键 tokenizer/权重哈希。
4. **双模型协同算法设计偏好（2026-12-09，用户明确提出）**
   - 后续算法架构设计与关键假设评审，建议将 **Antigravity 内置 Claude Opus 5.5** 与 **OpenAI Astra（GPT-6.2 Astra）** 并行结合使用，取长补短后再进入 Luna 实现与 Sol 独立审计。
5. **严禁本机执行训练 + Modal 云端轻装替代规则（2026-12-09，已按用户要求写入 `CODEX_CONTEXT_AND_SAFETY.md`）**
   - 严禁在本机 Mac（MPS/CPU）运行任何模型训练；优先使用远端 8×L40，远端不可达时经用户批准可使用 Modal（`L4`/`A10`，先用 CPU 函数缓存模型到 Volume，严格只上传白名单 Dev/已准入外部数据，禁止上传完整 `train.csv` 或 Holdout）。
