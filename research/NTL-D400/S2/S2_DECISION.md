# WhatsLLM · NTL-D400-S2｜总决报告与集中审批清单（`S2_DECISION.md`）

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0` · **阶段封存并硬停止**
- **实际资源实耗**：新增付费 **`$0.00`** · GPU 耗时 **`0.0 h`** · 真实训练 **`0`** 次 · 真实 Dev50 计分 **`0`** 次 · 新 API 调用 **`0`** 次 · 受保护集（`train.csv` / 100-Holdout / Lockbox / 隐藏测试）访问 **`0`** 次

---

## 首屏四问直答

1. **新增可用题数**
   - **A400 今日可合法直接入训题数 = `0 / 400`**（技术证据齐备数 `N_tech = 0`、本地研究正式准入数 `N_admit = 0`、比赛使用资格数 `N_comp = 0`；本地磁盘无 `0/397` 条 `gemini-3.7-flash` 的逐行 OpenRouter `generation_id / served_model` 回执）。经精确题级交集重算（不以格数减题数）：400 题中有 354 题有全 18 版文本（46 题缺格 = 43 质量拒收 + 4 结局未知 − 1 重叠），26 题宽表残余 `<70` 词 Gemini 短答与 2 题跨 block 重复互斥落在 348 全-`O` 题内；**一旦四项全局阻塞 G1–G4 解除，统一剔除 `<70` 词后的条件上限为 `320`（纯原库 `O`）或 `326`（含 OR-7）题，保留短答为 `346 / 352` 题**（均可覆盖 S1 `D200`，仍不满 400 题）。
   - **公共池 `P137`（本机 `passages_clean:new`，严格只计一次）技术溯源已完全核实为 `137` 组完整 18 版（`2,466` 行）**：Live Kaggle 原页（`prvsiyan` v14/v15，`CC BY 4.0`）与本机 Parquet 双重证实 **`137/137` `gemini-3.7-flash` 为 Google Vertex AI Express 一手直连**（`requested == served`，`STOP`，`2026-10-17`）、`2,466/2,466` 精确版本匹配、`0` proxy、`0` R03 漏网、`0` A400 重叠；可独立支持 **`P100 vs D0`**（严格单列，绝不混入 A400 或冒充 `Dk` / `B-Public vs A400`），仅待 Controller 签核本地研究许可（如实披露按 `prompt×model` 从 `train.csv` 词长分布抽样 `target_words` 及 `passes_funnel` `<3` 8-gram 过滤）。
2. **真实后端已走到哪一步**
   - **S1 `RESUME.md` 末段缺失的真实后端已全部打通，且已清零 Astra 靶向核查的全部 6 项生产阻塞（`44 / 44` 测试全过，`255` 份受保护原件与 ZIP 字节未变）**：
     - 实跑组件：真实 `transformers.DebertaV2Model` 顶半层 `query_proj/value_proj` LoRA 注入与冻结基座（实测 `lora_max_abs_delta = 1.99e-4 > 0`、`head_max_abs_delta = 1.00e-3 > 0`、`frozen_base_max_abs_delta = 0.0`）、FP32 mean+std 池化与无仿射 LayerNorm、精确 `2:1` 加权 CE 与非均匀微批累积、AdamW+warmup/cosine、无 `pickle` `safetensors` 断点保存与中断恢复（**`crash_resume_max_abs_diff = 0.0`**，恢复后 AdamW 状态张量迁移至目标 `param.device`）、`batch_size=1` 单篇推理不变性（**`inference_repeat_shuffle_unrelated_max_abs_diff = 0.0`**）、OOF `safetensors` 封存、授权绑定单一规范账本单次关联计分（跨目录切换拒绝，**`calls["n"] == 1`**，失效预约 `0`）、`s1_receipt_audit.py` 历史回执导入校验器（自动隔离重路由 `3.7→3.8` 及 `finish_reason=length` 截断行）、独立 `P137` 入口（`--mode train-p137 / score-p137`，隔离命名空间严禁把 `P100` 改名 `D100`）、可执行 **`G/B/U/L` 双嵌套难类后端**（`s2_gbul_runner.py`，精确复现 Astra 18 触发反例净 `-2` / 跨厂商 `+6`、FP64 校准梯度 `9.99e-9`、50 次双嵌套小头缓存与 10,000 次重采样摘要 `6c6e6736...`）；静态 AST 扫描证实全模块**零 `unlink`/零 `os.remove`/零 `rmtree`/零 `pickle`/零 `joblib`/零 `torch.save`**、零 CLI 绕过开关。
     - 合成替身与剩余生产前提：演练使用同架构小型随机 `DebertaV2Config`（`vocab=256, H=64, L=4`）+ 合成字符分词器与 CPU FP32；真实上卡仅差 Controller 签发运行时绑定、本地锁哈希 DeBERTa-v3-large 权重/分词器路径、获批远端 L40 设备与独立训练/计分授权。
3. **有无实测增益**
   - **无**。本单未消耗 GPU 或执行任何真实训练与新 Dev50 计分，全部结果均为协议与后端合成验证。保留历史锚点 `p0 = 411/900 (LL 1.630415)` 与 `C9 = 406/900 (LL 1.698715)`；R11 保持 `PARTIAL`，E1 保持 `NO_GO`，E2/R13 不启动，R12 保持 `WAITING_A400 / NOT_AUTHORIZED`。
4. **下一步最值得做的一件事**
   - **推荐采用「双轨并行、先轻后重」一次性集中审批**：① **立即（零费用）**由用户导出 OpenRouter `2026-12-11..12` Activity CSV 与阿里云百炼 40 批 Qwen 输出 JSONL，用已就绪的 `--mode audit-receipts` 核验 A400；② **首选先批 Route 2（Astra `G/B/U/L` 难类双嵌套局部重排，`< 0.15` L40 GPU-h）**——零外部数据与许可阻塞、成本不足一次 20-fit 学习的 `1/33`，立刻测定单篇前二名候选天花板与拒改净值；③ **次选**：若 A400 凭证在批完 Route 2 前清零且满足 `N >= 200`，直接批 **S1 `D0 + D200`（`≈ 4.95` GPU-h）**；若 A400 仍阻塞，则批独立公共对照 **Route 1 `P137_S2`（`D0 + P100`，`≈ 4.95` GPU-h）**，不跑 `P50` 也不单跑 `D0`。

---

## 1. 集中审批清单（超出本单权限的事项一次报齐）

每项均独立审批；**训练许可绝不自动代表计分许可**（预测封存后另批计分并由全新只读节点独立复算）；任一项不批准均有明确替代路线：

| 推荐顺序 | 待审批事项 | 解锁实测规模与估算算力 | 审批通过后立刻执行 | 若不批准的替代路线 |
|---|---|---|---|---|
| **并行（0 费用）** | 用户导出 OpenRouter `2026-12-11..12` Activity CSV + 阿里云百炼 40 批 Qwen 输出 JSONL，并由 Controller 启动 5,157 新格受控边界防重与原库 `O` 权属签核 | 若全通过可解锁 **`320–352` 题**（覆蓋 S1 `D50/D100/D200`，仍 `<400`）；**`0` GPU-h / `$0.00`** | 运行 `--mode audit-receipts` 自动逐行回连并生成新截止快照 | A400 维持 `WAITING_A400`，绝不按时间戳猜版本、不补采、不回填 |
| **第一顺位 · Route 2** | 批准 `G/B/U/L` 难类试验在冻结 R06 Dev50 上远端训练（`≤900` 冻结前向 + `50` 小头拟合 + `75` 校准）及封存后独立计分 | 覆盖全部 **50 题 / 900 行**（零外部数据）；**`< 0.15` L40 GPU-h** | 立即在远端空闲 L40 `tmux` 跑完 `s2_gbul_runner.py` 封存并按 H1→H2→H3 裁决 | 跳过 Route 2，直接评估下一项获批对照，不借用任何旧 OOF |
| **第二顺位 · 择一（`≈4.95` GPU-h）** | **若 A400 未就绪**：批准 `P137`（137 组本地研究使用许可）+ 远端 `D0 + P100` 20 拟合训练与独立计分；**若 A400 已清零至 `N≥200`**：优先批 S1 `D0 + D200` 20 拟合训练与独立计分 | **`P100`**：100 组 / 1,800 独有外部行（4× 轮换）；**`D200`**：200 组 / 3,600 独有外部行（2× 轮换）；均为 **20 拟合 ≈ `4.95` L40 GPU-h**（`P50` 默认不开） | 补丁合入正式树或直接于隔离副本按 6+2 运行绑定执行 `tmux` 训练与单次关联计分 | 若 `P137` 许可或两项均暂缓，保留封存状态硬停止，不占卡等待 |

---

## 2. 最小人工操作说明与可恢复入口

### 2.1 导出历史凭证并一键本地核验 A400（零生成费）
1. 在 OpenRouter Activity Dashboard 导出 `2026-12-11` 至 `2026-12-12` 的请求级 CSV（含 `generation_id / provider_name / model / finish_reason`），放至本机受控路径（如 `data/anyrouter/log/openrouter_activity_export.csv`，勿提交仓库）。
2. 在阿里云百炼控制台按 `data/anyrouter/qwen_batch_run_20261213/manifest.json` 的 40 个已完成批次下载 `output_file_id` JSONL 至 `data/anyrouter/qwen_batch_run_20261213/outputs/`。
3. 运行只读核验入口（绝不向外部发任何请求，自动隔离重路由 `3.7→3.8` 与 `finish_reason=length` 截断）：
```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-D400/S2_backend_copy/src:src \
  reproduction/.venvs/ntl-r01-n09-mps/bin/python -m whatsllm.experiments.d400.s1_cli \
  --mode audit-receipts --help
```

### 2.2 复现全部 44/44 后端与 G/B/U/L 测试及可移植补丁检验
```sh
# 1. 全量 44 项测试（不改写回执 JSON）
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-D400/S2_backend_copy/src:src \
  reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v \
  runs/NTL-D400/S2_backend_copy/tests/test_d400_s1.py \
  runs/NTL-D400/S2_backend_copy/tests/test_s2_real_backend.py \
  runs/NTL-D400/S2_backend_copy/tests/test_s2_gbul.py

# 2. 合入前干跑校验可移植补丁（10 个对称 a/b 文件）
patch -p1 --dry-run -i research/NTL-D400/S2/d400_s2_backend.patch
```

### 2.3 获批后启动入口（当前严格 fail-closed）
- **S1 A400**：`--mode train` / `--mode score`（绑定 `S1_REGISTRY.json` 6+2 槽与单一规范账本）
- **独立 `P137` 公共对照**：`--mode train-p137` / `--mode score-p137`（绑定 `P137_PUBLIC_CONTRAST_REGISTRY.json`，SHA-256 `424942db735fd7d2...`，仅允许 `D0 / P100 / P50`）
- **`G/B/U/L` 难类试验**：`s2_gbul_runner.py` 授权入口 `run_gbul_authorized(...)`（仅冻结 R06 Dev50，零外部数据）

---

## 3. 实际分工、任务标识与剩余风险

| 角色 / 模型 | 实际任务标识 | 状态与实测产物 |
|---|---|---|
| **Gemini（总控 · 数据）** | 本会话本地只读实测 + 只读浏览器 `535d4746-5ab3-4458-a945-2613f9b5aff1`（仅访问 `https://www.kaggle.com`） | 完成 A400 题级精确交集、本地历史回执可回连核验、Live `prvsiyan` v14/v15 / `davidpiln` / `olegzholobov` 上游核验及 `P137` 深度审计 |
| **GPT-6.3 Astra (high)** | `ntl-d400-s2-astra-arbitration`（`01a270c5-c9f7-7b90-bc73-016a94d421d7`，291s） | 完成 `S2_ROUTE_ARBITRATION.md`、`P137_PUBLIC_CONTRAST_REGISTRY.json`（`424942db...`）及后端 6 项生产阻塞靶向发现 |
| **GPT-6 Luna Max** | `ntl-d400-s2-luna-real-backend`（`01a27096-...`，3,038s）→ `ntl-d400-s2-luna-gbul-and-portability`（`01a270c5-dd9a-...`，1,707s）→ `ntl-d400-s2-luna-prod-hardening`（`01a270c5-dd9a-...`，2,410s） | 完整实现并加固真实 S1 / P137 / G/B/U/L 后端与回执导入器，清零全部 6 项阻塞，**`44/44` 测试通过**，`d400_s2_backend.patch` 干跑通过 |

- **剩余风险与未覆盖项**：① 尚未在真实远端 NVIDIA L40 CUDA 上跑过 24 层 `microsoft/deberta-v3-large` 真实拟合与真实 CUDA 断点恢复（仅在 CPU FP32 小型同架构 `DebertaV2` 验证了设备状态迁移逻辑与位级恢复一致）；② A400 历史导出回执若缺失每行可绑定键，则 `gemini-3.7-flash` 仍可能无法解阻；③ `P137` 存在按 `prompt×model` 抽样 `target_words`（106.5–123.6 词均值浮动）与 `train.csv` 词长直方图弱依赖，结果仅可解释为该公共配方下的对照；④ R06 Dev50 已被多轮复用，不可据此声称独立泛化或替换 `p0`。
