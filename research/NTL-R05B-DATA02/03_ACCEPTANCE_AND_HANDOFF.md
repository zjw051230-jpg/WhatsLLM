# NTL-R05B-DATA02 — 验收审计、安全边界与下一步扩数据建议（`03_ACCEPTANCE_AND_HANDOFF.md`）

> **验收日期**：2026-12-09（北京时间）  
> **最终状态**：**`DATA02_PUBLIC_BATCH_EVALUATED_READY_FOR_REVIEW`**（B03 完整 5 折 D0 / D1 `w=0.5` / `w=1.0` 已全部完成并通过独立审查；范围严格标注 `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`；`ModernBERT-base` 第二轨道因远端 8 张 L40 实时全占、本机 MPS ~2.4h 诚实延期）  
> **独立 Sol 终审结论**：**`PASS`**（`ntl-r05b-data02-sol-review-v2`，0 blockers，全量 `108 / 108` 单测通过）

---

## 1. 硬门禁与安全边界验收总表

| 验收项 | 硬要求 | 实测证据 | 结论 |
|---|---|---|---|
| **全量单元测试与失败注入** | 发现测试 `0` 失败、`0` 错误，覆盖全部双范围门禁与流式 Dev 加载 | **`108 / 108` PASS**（含历史 `96` 项 + DATA02 `12` 项：默认生产范围拒收 DATA02、精确 9 键白名单 21 项变异全拒、流式 Dev CSV 跳过非 Dev 文本/标签、引号逗号换行回归、全部 15 折新 Dev 冷启动一致性 `0.0`） | **PASS** |
| **独立 Sol 只读审计闭环** | 新线程只读独立审查，发现项由 Luna Max 修复并复核清零 | `GPT-6.2 Sol` 2 轮闭环（`v1`→`v2` 终审 **`PASS`**，0 blockers） | **PASS** |
| **Lockbox 与全量 CSV 边界** | 本轮零新增 Lockbox 明文访问；**不运行读取全量官方 `train.csv` 明文的 gate 或扫描**；诚实保留历史事件记录 | 本轮零 Lockbox 打开（`data/processed/lockbox_access_log.jsonl` 不存在，全部 755 条可用访问日志均为 `lockbox_opened=false`）；Sol `v2` 实测 `load_dev_only()` 两次加载中全部 `1,080` 条封存行 `text`/`model` 槽位均被流式直接跳过未物化；诚实延续记录历史事件：DATA01 早期版本曾误调用读取全量官方 CSV 的 R03 gate（已于 DATA01 修复，无封存数据用于拟合证据），故绝不宣称“历史从未读取” | **PASS** |
| **双范围硬隔离与非提交标记** | 不改写 R03 `admit=0` 与 DATA01 `ADMISSION_PENDING`；所有 DATA02 工件显式标 `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED` | R03 `admit=0`（`8e8b23d6...`）与 DATA01 `ADMISSION_PENDING`（`7546d634...`）哈希零改动；全部 3 份 OOF PyArrow schema metadata、15 份 `model_state.json` 及全部清单均直接写入 `LOCAL_RESEARCH_ONLY` 与 `NOT_SUBMISSION_CLEARED` | **PASS** |
| **零序列化风险与冷启动复现** | 零 `.joblib`/`.pkl`；全量 15 折安全重载冷启动误差 `0.0` | `runs/NTL-R05B-DATA02/` 下 `0` 个 pickle/joblib 文件；全部 15 折新 Dev 文本冷启动 `1v4 = 0.0`、`vs_oof = 0.0` | **PASS** |
| **零花费 / 零 API / 零远端 / 零提交** | 零 AnyRouter/OpenRouter/官方生成请求、零用户自采入训、零远端操作、零删除、零提交 | 花费 **`$0.00`**，API/AnyRouter 调用 **`0`** 次，远端 L40 操作 **`0`** 次（两次只读探查确认 8/8 卡全占后严禁触碰），文件删除 **`0`** 次（注：`claude_heavy_supplement_table.csv` 仅上移一层至 `research/NTL-R05B-DATA01/` 保留完整文件，未删除），Kaggle 提交 **`0`** 次 | **PASS** |
| **共享日志透明说明** | 如实记录测试对历史日志文件的副作用 | `ntl-r05b-data02-luna-b03` 运行历史测试期间通过既有 loader 测试向 `runs/NTL-R04/dev_only_access_log.jsonl` 追加了 42 条只读 Dev 访问记录（全部 `lockbox_opened=false`）；修复版单测已改为临时目录重定向，不再追加共享日志 | **已如实记录** |
| **安全泄漏扫描（不重开官方全量 CSV）** | 报告 ZIP 不含官方/外部文本、Prompt 全文、密钥或权重，且扫描不打开官方全量 CSV | 自动化解包扫描仅使用受控 `load_dev_only()`（2,159 Dev 文本）+ `passages_clean_new_candidate.parquet`（2,466 外部文本）+ `prompts.csv`（3,638 提示词）+ 密钥/IP 正则，全程零打开官方全量 CSV：**`0` 命中** | **PASS** |

---

## 2. Codex 实现（Luna Max）与独立 Sol 只读审计全链路记录

> 严格按规则分开记录 `output_tokens` 与 `reasoning_output_tokens`，**不相加**。

| Task ID | 模型 / 档位 / 沙箱 | Thread ID | 耗时 | Input / Cached | Output Tokens | Reasoning Tokens | 结论与要点 |
|---|---|---|---:|---:|---:|---:|---|
| `ntl-r05b-data02-luna-b03` | `gpt-6-luna` / `max` / `workspace-write` | `01a256da-053a-7db2-8099-e68485e5b2d5` | 4,623s | 18,478,661 / 18,072,320 | 76,167 | 38,696 | 完成双范围门禁与真实 5 折 B03 `D0`/`w05`/`w10`（D0=R04 差 `0.0`，`w05 +2.92pp`）；104/105 单测过（暴露 `prompt_bank/` 多余便利 CSV） |
| `ntl-r05b-data02-sol-review-v1` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a25721-8a4a-7253-ac67-4e88b01b3acb` | 353s | 2,302,792 / 2,211,584 | 13,866 | 1,878 | **FAIL（初审）**：独立复算 3 份 OOF/bootstrap/2:1权比/全部哈希通过；抓出 3 项（精确 9 键白名单、流式跳过非 Dev 行、OOF/model_state 载荷内嵌范围标记） |
| `ntl-r05b-data02-luna-sol-fixes` | `gpt-6-luna` / `max` / `workspace-write` | `01a256da-053a-7db2-8099-e68485e5b2d5` | 1,037s | 24,123,457 / 23,596,288 | 120,524 | 65,184 | OK：无重训闭环修复全部 3 项，概率零漂移，冷启动 `0.0`，**108/108 全量单测全过** |
| `ntl-r05b-data02-sol-review-v2` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a25721-8a4a-7253-ac67-4e88b01b3acb` | 134s | 3,212,498 / 3,099,136 | 19,303 | 3,152 | **`PASS`（终审）**：21/21 清单变异拦截、实测流式跳过 1,080 条封存槽位、全部 15 折新 Dev 冷启动 `0.0`，**0 blockers** |

---

## 3. 受保护源资产与本轮交付物 SHA-256 核验

- R03 `canonical_split_sha256`：`03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35`
- 官方 `reproduction/data/official/train.csv`（仅不透明字节哈希，不解析明文）：`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`
- R03 `public_data_admission_manifest.json`（`admit=0`）：`8e8b23d61d028c934cadc633cad96bca7e59e3bce9e8eceed4e823eca5d64617`
- DATA01 `admission_manifest.json`（`ADMISSION_PENDING`）：`7546d6348191108c0f733d7e4e0d7ae033b56e51a0b8e54a961fec0eb2d1d5d9`
- DATA01 `passages_clean_new_candidate.parquet`（137 组 / 2,466 行）：`e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b`
- DATA01 原始镜像 `passages_clean.csv`：`502653b8cc053bc1ef08920d0ddda892e8b656f14229e38e0755d8a2f079eaf9`
- R02 / R03 / R04 / R05A / DATA01 报告 ZIP 及协议哈希均在 `artifacts/acceptance_check.json` 中逐一核验无漂移；共享 `anti-codex` 仓工作区干净。
- 本轮新增 OOF（仅留本机，不进报告 ZIP）：
  - `runs/NTL-R05B-DATA02/D0_b03_official/oof.parquet`：`ea0595fc54337f7e143a35d09172af0313496b24dc8b60bb9eeaa43687b68818`
  - `runs/NTL-R05B-DATA02/D1_b03_pub_w05/oof.parquet`：`3672e69232f99accf977a045f1b05d9f88a37af19928bce0c77f1987362294f6`
  - `runs/NTL-R05B-DATA02/D1_b03_pub_w10/oof.parquet`：`91605abee1ebfde83018aa3a480e168100134831a2f5badfddc3ef5a02d8107d`

---

## 4. 真实未决项与下一阶段扩数据建议（交接给 Controller）

### 4.1 保持 `NOT_SUBMISSION_CLEARED` 的两项真实未决项
1. **上游 6 家模型提供方条款边界**：尽管本数据集在 Kaggle 以 `CC BY 4.0` 公开且官方 Staff（Discussion `#752084`）明确允许用于竞赛训练，但原数据卡提示各上游 API 条款对“竞品模型”存在限制；在纳入正式 Kaggle 获奖/公开提交方案前，仍需 Controller/用户对上游条款风险边界作最终法律签核。
2. **原站 V13 完整证明文件本地核对**：Kaggle V13 上的 `provenance.jsonl`（126.72 MB）与 `provenance_summary.json`（23.13 kB）尚未拉取至本机与 `rohanexploit` 镜像做逐行回执核对（当前 `passages_clean.csv` 大小 `7.52 MB` 吻合且内部遥测自洽）。

### 4.2 是否推荐后续继续扩展数据？—— **强烈推荐（按“先验证第二骨干 + 降权审慎扩池”推进）**
基于本轮 `B03` 获得的强统计显著实证（仅加 `137` 组 / `2,466` 行即实现 **`+2.92pp` BA（5/5 折全涨）**、**`-0.2599` LogLoss**、**ECE `0.1627 → 0.0347`**），下一步建议分三步有序推进（等待 Controller 审批，本轮硬停止不自动启动）：
1. **优先补齐第二骨干验证（待远端 L40 出现空闲卡时）**：在空闲 L40 上用同一批 137 组完成配对 `ModernBERT-base` 纯 CE `D0` vs `D1 (w=0.5)`（约 ~15 分钟），确认深度编码器是否获得同等或更大的数据扩容收益（以及是否同步缓解 `gpt-5.6-terra` / `kimi-k3` 词法语域偏移）。
2. **审慎测试增量池而非盲目并入**：按单变量原则独立评估（a）DATA01 保留的 `767` 行不完整清洁残余池（需验证非完全平衡带来的类/题共线风险）及（b）用户另行研究完成后的补采数据（严格分开管理、继续坚持外部降权 `w ≤ 0.5` 与渠道偏移/软标签诊断）。
3. **坚持逐类负迁移监控与竞赛资格门禁**：继续保留双范围门禁，任何正式竞赛提交候选必须先核销上述两项 `NOT_SUBMISSION_CLEARED` 未决项。
