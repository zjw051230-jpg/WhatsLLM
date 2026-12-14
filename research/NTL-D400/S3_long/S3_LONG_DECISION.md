# WhatsLLM · NTL-D400-S3 Long｜最终科研决策与完整交付报告（`S3_LONG_DECISION.md`）

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0` · **全部可执行工作已完成，硬停止**
- **资源账（真实 vs 合成严格分列）**：
  - **真实执行与费用**：新增付费 **`$0.00`** · 远端 GPU 耗时 **`0.0 h`** · 真实训练 **`0`** 次 · 真实 Dev50 计分 **`0`** 次 · 新 API 生成 **`0`** 次 · 封存集（`train.csv` / 100-Holdout / Lockbox / 隐藏测试 / 未许可旧预测）访问 **`0`** 次。
  - **本轮只读与纯 CPU 准备**：① 抢先只读保全阿里云百炼 40 批 `qwen3.8-max` 原始输出（`¥0.00`）；② 内网只读探查 8×L40（`GPU 5` 仅 `14 MiB` / `0` 进程）并纯 CPU 零删除同级准备 `deberta-v3-large-safetensors/`（`use_safetensors=True` 加载通过、`hidden_size=1024`、`tree_sha256 = f2ad441ecb51a478...`）；③ 实网只读核查 Kaggle 12 个公开源（零下载、零登录）。
- **历史锚点与裁决保持不变**：`p0 = 411/900 (LL 1.630415)`、`C9 = 406/900 (LL 1.698715)`；R11 维持 `PARTIAL`，R12 维持 `WAITING_A400 / NOT_AUTHORIZED`，E1 维持 `NO_GO`，E2 与 R13 未启动。

---

## 首屏四问直答

1. **有无真实净增益**
   - **无**。现场不存在 Controller 签发的正式 Route 2 训练或计分许可，本轮严守「执行者绝不代签」红线，未执行任何真实 GPU 拟合或真实 Dev50 计分。全部 `124 / 124` 项通过单测与 `Sol` 终轮 `PASS (0 HIGH / 0 MEDIUM / 0 LOW)` 均为**合成全流程与只读历史证据验证**，绝不以合成成绩代表真实增益。
2. **收益来自哪里（理论边界与可证伪机制）**
   - 真实收益待获批实跑测定；在接触任何新分前，`GPT-6.3 Astra (high)` 已完成完整理论推导与反例设计（[ASTRA_FOLLOWUP_FALSIFICATION_RESEARCH.md](ASTRA_FOLLOWUP_FALSIFICATION_RESEARCH.md)）并由 `Luna Max` 独立编码验证（[ASTRA_SYNTHETIC_PROTO_VERIFICATION.json](ASTRA_SYNTHETIC_PROTO_VERIFICATION.json)，`17/17` 合成测试通过，`Sol high` 核验无误）：
     - 精确证明单篇将第一名 $i$ 换成第二名 $j$ 的期望净命中为 $\Delta_{\text{swap}}(x)=P(Y=j\mid x)-P(Y=i\mid x)=m(2q-1)$，与单纯低置信度 $1-P(Y=i\mid x)$ 本质不同（两者相差 $1-p_j$，固定 $p_i$ 与熵时收益可从 $+0.05$ 翻至 $-0.20$）；
     - 构造出严格凸最优全局截距 $b$（最优性残差 $1.04\times 10^{-17}$）在触发子群发生符号反转的精确反例（16 行 / 8 题触发，救回 3、损失 4、错换错 9，净损 **$-1$**，跨厂商错误净增 **$+10$**，且候选可救上界 $K=3<9$）；
     - 锁定唯一未来可证伪假说 **Q**（在相同候选上按校正间距 $u$ 与前二质量 $s$ 四格收缩估计条件净命中）对等成本对照 **L**（单阈值），并锁定评分后只读诊断漏斗：$J-F_A\le J\le K\le T\le E$——**若获准实跑后 `rank_2_eligible_ceiling` $K<9$，则任何拒改规则都不可能通过 H1 的 `+9/900`，应立即停止同候选拒改投入**。
3. **A 与 P 实际可用多少**
   - **A400**：今日完整题实际可用 **`0 / 400`**（`N_tech = 0`、`N_admit = 0`、`N_comp = 0`；严格剔除 `<70` 词条件上限仍为 **`320 / 326`**，保留短答 **`346 / 352`**；逐批逐方明细见 [A400_BATCH_PROVENANCE_MATRIX.csv](A400_BATCH_PROVENANCE_MATRIX.csv) 与 [A400_S3_LONG_DATA_LEDGER.json](A400_S3_LONG_DATA_LEDGER.json)）。其中阿里云百炼 `qwen3.8-max` **40 / 40 批（400 / 400 行）**已抢先零费用保全并通过原生 `response.body` 双哈希精确核验 `PASS`（`1d025a4a...`，独立复算一致，`format_conversion_is_not_full_admission = true`）；OpenRouter `gemini-3.7-flash` 本地可回连 **`0 / 397`**（旧 key 只读返回 `HTTP 401` 且采集时未记录逐行 `generation_id`），Kimi `0 / 400`，GLM `0 / 800`。
   - **P137 与公开池扩充**（[PUBLIC_DATA_EXPANSION_S3_LONG_AUDIT.md](PUBLIC_DATA_EXPANSION_S3_LONG_AUDIT.md)、[PUBLIC_DATA_CANDIDATES_S3_LONG.csv](PUBLIC_DATA_CANDIDATES_S3_LONG.csv)）：本机 `P137` 实核 **`137` 组完整 18 版（`2,466` 行，跨 R03/R05B 严格只计一次，严禁填入 A400）**，实网核实 `prvsiyan` v15 相对 v14 零新增题组，并如实披露其 `CC BY 4.0` vs v4 `CC BY-SA 4.0` 冲突、无独立 `LICENSE` 文件、按 `prompt×model` 抽样 `target_words` 及 `passes_funnel` 依赖；另实网分级备案 12 个公开源（首选未来扩充候选为带独立 `LICENSE.txt` 的 `alisheryusufov` 13k 全 18 类、`CC0` 的 `coltondowning` 补齐集，以及 `davidpiln` v2 & `c0nn1e` Vertex 3.7 vs 3.8 诊断对），本轮严格零下载、零混入。
4. **下一笔资源投向哪里**
   - **唯一优先投入（两步分离授权，`< 0.25` L40 GPU-h）**：优先签批 **Route 2（`G/B/U/L` 冻结 R06 Dev50）第一步授权（训练与无标签预测封存）**——全部前置硬件/权重/续跑障碍已清零，即签锁草案 [EXECUTION_LOCK_DRAFT.json](EXECUTION_LOCK_DRAFT.json) 已填入真实 `deberta-v3-large-safetensors` 哈希 `f2ad441e...` 与冻结 R06 摘要；封存完成后再针对实际 `sealed_predictions_manifest_sha256` 另批**第二步授权（单次关联计分 + 全新只读节点独立复算）**。
   - **第二顺位（暂缓、二选一，本单绝不启动 20 拟合）**：A400 仍 `< 200` 且 `P137` 许可获批时，仅提交 **`D0 + P100`**（`≈ 4.95` GPU-h）；若 A400 先达 `≥ 200` 且满足整簇/预算/锁定，改为仅提交 **S1 `D0 + D200`**（`≈ 4.95` GPU-h）。**二者严格互斥，且绝不依据 Route 2 分数更改外部数据方案。**

---

## 一、全链路工程与科研验真矩阵（合成与真实分列）

| 交付线 | 实测状态（合成 / 只读） | 关键量化证据与独立复核 | 距离真实上卡的唯一缺口 |
|---|---|---|---|
| **Route 2（`G/B/U/L`）真实入口 + 断点中断恢复** | **合成全流程 PASS**（`107 / 107` 测试通过） | `route2_scientific_config_sha256 = a4945f12...`；零边界 `9,748/115/137` 精确下界 `0.0`（H1/H2 `STOP`）；5 折外折标签置换 `max_abs_diff = 0.0`；20/50 头中断与零头特征缓存续跑 **`crash_resume_max_abs_diff = 0.0`**（零重提、账本实时累计、解码前验账本摘要、提取与续跑共享 `authorized_gpu_uuid` 解析）；纯 NumPy 独立复算 + 故障注入通过；**`GPT-6.2 Sol` 终轮 `PASS (0 HIGH / 0 MEDIUM / 0 LOW)`** | 仅缺 Controller 签发 `EXECUTION_LOCK.json` + `ROUTE2_TRAINING_AUTHORIZATION.json`（训练）及封存后的 `ROUTE2_SCORING_AUTHORIZATION.json`（计分） |
| **Astra 独立理论与隔离合成原型** | **理论 + 合成原型 PASS**（`17 / 17` 测试通过） | 精确复现 §1.3 凸最优反转（残差 `1.04e-17`）、§4.2 负收益反例（`G=841`, `swap=840`, `3/4/9`, 跨厂商 `+10`, `K=3<9`, 全量非短路弃用触发）与 Q-vs-L 独立双种子/包装反转/`Q−L` LL 门控；**`GPT-6.2 Sol` 核验无误** | 严格独立于 Route 2；仅待未来具备可核验跨渠道交叉支持的新面板时另行评估，不在 Dev50 上运行 |
| **百炼 40 批保全与原生解析** | **真实只读 PASS**（`40/40` 批、`400/400` 行） | 原始输出 JSONL 已 `0600` 落盘；双哈希精确匹配 `400/400`（`HTTP 200`、字面 `stop`、单条 `user` 消息、`1d025a4a...`）；**`Sol high` 独立复算一致** | `format_conversion_is_not_full_admission = true`；A400 仍受 G1/G2（OpenRouter 397 格）/其余 G3/G4 阻塞 |
| **远端内网 `deberta-v3-large-safetensors`** | **真实纯 CPU 准备 PASS**（`0` GPU、`0` 删除） | 实测 `use_safetensors=True` 加载通过、`hidden_size=1024`、`2H=2048`、`tree_sha256 = f2ad441e...`；8×L40 `0%` 空闲（`GPU 5` 仅 `14 MiB` / `0` 进程） | 待写入 Controller 签发版 `EXECUTION_LOCK.json` |
| **公开池 `P137` 与 12 源扩充核查** | **真实只读核验 PASS**（零下载） | `prvsiyan` v15 证实零新增题组；锁定 `alisheryusufov`（`CC BY 4.0 + LICENSE.txt`）与 `coltondowning`（`CC0`）为未来扩充首选 | `P137` 需 Controller 签核本地研究许可后方可批 `D0 + P100` |

---

## 二、最小人工导出范围（OpenRouter 可选只读排查）

若仍需核查 A400 中 397 条 `gemini-3.7-flash` 是否存在上游转发，仅需在 OpenRouter 控制台导出 **`2026-12-11` 至 `2026-12-12`** 对应项目的 Activity CSV（不发密钥、不改日志开关、不发新请求），所需最小列样例：
```csv
generation_id,provider_name,served_model,finish_reason,timestamp
gen-example-0001,Google Vertex,google/gemini-3.7-flash,stop,2026-12-12T02:45:10Z
```
若导出后仍无法与本地 397 篇文章建立无歧义的 1-to-1 绑定，则维持 `0 / 397` 结论并停止追查。

---

## 三、一键复验命令与代码补丁

```sh
# 1. 全量 107 项后端单测（含 S1/S2/S3 零边界、百炼原生、Route 2 R06 生产加载/续跑/复算）
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-D400/S3_backend_copy/src:src \
  reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v \
  runs/NTL-D400/S3_backend_copy/tests/test_d400_s1.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s2_real_backend.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s2_gbul.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s3_bootstrap_and_bailian.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s3_route2_gbul.py

# 2. 全量 17 项 Astra 隔离合成原型与 §4 负收益反例单测
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-D400/S3_long_proto \
  reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v \
  runs/NTL-D400/S3_long_proto/test_s3_long_proto.py

# 3. 干跑检验两份可移植补丁（12 后端文件 + 3 原型文件）
patch -p1 --dry-run -i research/NTL-D400/S3_long/d400_s3_long_backend.patch
patch -p1 --dry-run -i research/NTL-D400/S3_long/d400_s3_long_proto.patch
```

---

## 四、协作审验台账

| 角色 / 模型 | 任务标识 | 实测结论 |
|---|---|---|
| **Gemini（总控 · 数据）** | 文献实网检索、只读浏览器 `8a75fa2c...`（仅访问 `kaggle.com`）、A400 批次矩阵、远端内网 CPU `safetensors` 准备、总决与封包 | 全部数据与硬件前置核查落盘，零费用零泄漏 |
| **GPT-6.3 Astra (high)** | `ntl-d400-s3long-astra-research`（`378s`） | 产出 [ASTRA_FOLLOWUP_FALSIFICATION_RESEARCH.md](ASTRA_FOLLOWUP_FALSIFICATION_RESEARCH.md)（`scope_audit=OK`） |
| **GPT-6 Luna Max / High** | `ntl-d400-s3long-luna-r2-resume-and-e2e` → `ntl-d400-s3long-luna-astra-proto` → `ntl-d400-s3long-luna-fix-resume` → `ntl-d400-s3long-luna-fix-proto` → `ntl-d400-s3long-luna-microfix-f1-f2` | 完整实现并多轮加固 Route 2 断点续跑与 Astra 隔离合成原型，合计 **`124 / 124`** 测试通过、AST 13 文件零违禁 |
| **GPT-6.2 Sol (high / medium)** | `ntl-d400-s3long-sol-final-review` → `ntl-d400-s3long-sol-r2-approve` → `ntl-d400-s3long-sol-r3-approve` → `ntl-d400-s3long-sol-r4-approve`（全新只读临时上下文） | 逐轮闭环全部 7 项高/中危隐患，终轮 **`PASS`（`0 HIGH / 0 MEDIUM / 0 LOW`，`re_review_required=false`）** |
