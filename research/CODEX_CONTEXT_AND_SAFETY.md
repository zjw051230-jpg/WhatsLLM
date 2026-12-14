# Codex 上下文与设备安全硬规则（WhatsLLM 持久化简报）

> 本文件供所有 Codex 工作节点（Luna / Sol / Astra）与总控 Neon 共享阅读；**严禁写入任何 IP、SSH 密钥、API Key、密码或竞赛原始正文**。每当用户向 Neon 补充新的设备安全、算力、数据或协作约束时，Neon 必须同步更新本文件并在派发/恢复 Codex 线程时显式注入，避免 Codex 上下文信息滞后。

## 1. 远端 8×L40 GPU 服务器与算力调度硬边界（最高优先级）

0. **严禁本机执行训练（所有训练任务一律放远端服务器或用户授权的 Modal 云端 GPU）**：
   - **绝对禁止在本机 Mac（MPS 或 CPU）启动任何模型训练任务**（含深度学习微调、多折训练等）；所有训练任务必须在远端 8×L40 服务器（`~/文档/WLLM/`）或用户已明确授权的 **Modal 云端 GPU** 上运行。
   - **若远端服务器与 Modal 均不可用，严禁擅自回退到本机 Mac 执行训练**；必须立即暂停并向用户汇报。
   - 本机仅允许执行轻量只读核查、单测、文档/报告汇总、小规模元数据校验与 `modal run` 轻装调度。
0b. **Modal 云端 GPU 临时替代授权与硬边界（2026-12-09 / 2026-12-10 用户已明确批准）**：
   - **账号轮换、时间价格台账与预算阈值**：初始使用 `modal_new_01`（workspace `xiweixiwei1`，`/Users/zhangjiawei/miniconda3/bin/modal`，初始余额 `\$30`）；在含 `15%` 计费冗余估算前提下，**单号安全切换阈值设为 `\$27.50–\$28.50`（保留 `\$1.50` 兜底余量）**。每次运行必须记录起止时间戳、卡型、耗时与估算费用至 `research/NTL-R06A/artifacts/modal_cost_ledger.json`；触及阈值前先确认 `modal container list` 为零，将 `/vol/runs/` 下全部训练产物（权重/adapter/OOF/特征/清单）完整下载回本地并校验 SHA-256，随后**删除远端 Modal Volume（如 `modal volume delete whatsllm-r06-cache -y`）清空计费存储**，再切换至备用账号 `zhangwb1972` 继续探索；整轮结束后同样回传全部产物并删除远端 Modal 存储。
   - **卡型与省钱纪律**：`ModernBERT-base` 用 **`L4`**（`\$0.74/h`）；`1.7B` LM（`M7B`/`M7C-1`）用 **`A10`**（`\$0.99/h`）或 **`L4`**；395M–4B 深度探索（`ModernBERT-large` / `DeBERTa-v3-large` / `Qwen3-4B-Base` LoRA）用 **`L40S`**（`\$1.99/h`）；**禁止在 GPU 容器内慢速下载模型或建镜像**（模型权重先用廉价 CPU 函数下载缓存到持久 Modal Volume，再挂给 GPU 函数）；全部用一次性 `modal run` 批任务 + `single_use_containers=True` + `min_containers=0` + `scaledown_window=2` + 显式 `timeout`（≤ 2700s），**每次函数返回立刻释放全部 GPU/CPU/内存计费容器**，严禁 `modal deploy` 或常驻服务；每次跑完须检查 `modal container list` 与 `modal app list` 确认零运行中计费实例。
   - **严禁从本机上传大文件到云端/远端（带宽流量硬红线，用户 2026-12-10 明确要求）**：单次 Modal 任务从本机上传的代码与白名单数据总量须严格 `< 10 MB`；严禁将 `runs/`、`data/` 整目录、权重 `.pt`/`.safetensors` 或大特征文件从本机上传；所有 HF 模型权重须在 Modal 云端 CPU 容器内直接拉取至持久 Volume；7B–8B 大模型仅保存 LoRA adapter + 分类头（约 `40–90 MB/折`），严禁保存 16 GB 全量权重；集成/评估类任务直接读取 Volume 内 `/vol/runs/` 的 OOF，不得再从本机上传。
   - **Modal 实际余额记录（2026-12-10 06:49 CST，用户 UI 截图）**：`modal_new_01` 实际剩余 `\\$16.15`（实际已花 `\\$13.85`，距 `\\$28.50` 硬上限可用 `\\$14.65`；Wave-2 公式 GPU 预算上限 `\\$10.50`，实际花费软停线 `\\$27.50`）。
   - **严格上传白名单（防泄漏最高红线）**：仅允许上传 `data/curated/NTL-R06/r06_dev50_projection.parquet`、`data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet`、`data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet`、`data/curated/NTL-R06/admission_manifest_r06_p1_p2.json`、`research/NTL-R06/artifacts/r06_split_assignments.csv` 与 `src/whatsllm/` 代码；**严禁上传官方完整 `train.csv`、任何 100-Holdout 原始数据、SSH 配置或本机密钥**。
1. **硬性禁止删除任何文件**：严禁在远端服务器执行 `rm`、`rmdir`、`unlink`、`shutil.rmtree`、`rsync --delete` 或任何删除/清空既有目录的操作。
2. **存储边界**：所有代码副本、模型权重、缓存、日志与独立虚拟环境一律存放在 `~/文档/WLLM/` 内（如 `~/文档/WLLM/models/`、`~/文档/WLLM/venv/`、`~/文档/WLLM/whatsllm/`、`~/文档/WLLM/logs/`）；严禁修改服务器既有 conda 环境或 `~/文档/WLLM/` 之外的任何路径。
3. **GPU 拓扑与空闲卡保护**：
   - 服务器 8×L40（46 GB VRAM/卡）按 `0–3`（1–4）与 `4–7`（5–8）分为两组拓扑。
   - 启动任何 GPU 进程前，**必须先实时执行 `nvidia-smi` 检查显存占用**，仅允许显式绑定空闲卡（如显存 `< 2000 MiB` 的 GPU `3, 5, 6, 7`）；**严禁触碰、抢占或干扰已有任务占用的卡位（如 GPU `0, 1, 2, 4`）**。
4. **脱壳运行与盯盘职责**：远端训练必须在服务器 `tmux` 会话中脱壳运行；盯进度、查日志、处理 OOM/异常恢复与汇总由 `GPT-6 Luna Max` 承担，禁止 Neon 在 Antigravity 主会话长期挂 `1 task running`。
5. **敏感配置隔离**：SSH 连接信息仅存于本机私密路径 `~/.config/anti-codex/remote_gpu.json`，禁止将其内容、IP、用户名或密钥写入仓库、日志、报告或压缩包；直连服务器勿走代理。

## 2. 本地项目与竞赛科研硬边界

1. **受保护不可变资产**：严禁修改 `reproduction/data/official/train.csv`、`research/NTL-R02/`、`research/NTL-R03/`、`research/NTL-R04/`、冻结切分清单及共享只读仓库 `/Users/zhangjiawei/Documents/小插件/anti-codex/`。
2. **Lockbox 保持 SEALED**：严禁读取、推理或使用 Prospective Lockbox（540 行 / 30 prompt）正文与标签。
3. **外部数据 `admit = 0`**：未经 Controller 明确授权，严禁将任何外部数据引入训练、拟合、校准或验证。
4. **模型与推理契约**：严禁下载 GLM 权重或继承任何参赛者下游权重/adapter/head；推理接口严禁使用 `prompt_id` 作为输入特征；模型工件禁止使用 `pickle`/`joblib` 任意反序列化（须使用非可执行格式 + SHA-256 清单，PyTorch 检查点严格 `weights_only=True`）。
5. **消费批准与平台边界**：任何消费（包括 OpenRouter/LLM API 调用、充值、订阅等）均须 Controller 事前明确批准；严禁未经批准自行消费。另严禁 Kaggle 账户/kernel/提交操作或使用 OAI 重置卡。
6. **模型来源限制**：用户明确要求所有中国模型一律不使用。调用模型时按模型所属厂商识别，排除中国厂商模型（包括但不限于 Z.AI/GLM、Moonshot/Kimi、Alibaba/Qwen、DeepSeek）；若模型或实际路由提供方归属不明，先跳过并确认。**全量任务例外（2026-12-12）**：用户授权本轮对补齐表全部 3,239 条唯一提示词分别调用 `glm-5.3` 与 `glm-5.3-flash`（每模型各 3,239 次），默认分别使用本地私密配置 `data/anyrouter/glm-3.json` 与 `data/anyrouter/glm-flash.json` 中的 key；若某模型收到明确的余额不足错误，用户另行授权可改用 `data/anyrouter/glm-3+flash补充.json` 中的补充 key 继续该模型，其他错误不触发切换或自动重试，结果未知的请求不得重试。只有两模型各自仍使用独立 key 时才可并行；若两模型都需共用补充 key，则串行发送。对每个提示词的每次请求仅发送当前行原始提示词、零历史上下文；提示词对之间随机等待 5–15 秒，并按每 10 条提示词保存断点。该授权不构成后续中国模型调用的常设许可。
   **Qwen3.8-Max 本轮 Batch File 例外（2026-12-13）**：用户明确授权本轮使用本机私密配置 `data/anyrouter/qwen.json` 中的 key，经已验证的阿里云百炼北京地域原生 OpenAI-compatible Batch File API，处理补齐表 `data/anyrouter/claude_heavy_supplement_table.csv` 中属于 `qwen3.8-max` 的缺项；本轮 API 实际消费总额硬上限为 **人民币 ¥18.50**，按 ¥20 充值额至少保留 ¥1.50 缓冲；超过剩余额度最坏成本预留的批次不得提交，预算用尽即停，允许因此留下未补题。仅使用官方 Batch File 五折计价（北京输入/输出每百万 Token 分别 ¥6/¥18）。每个文件最多 10 条提示词；单条请求只含该行原始提示词的一条 `user` 消息，不加 system、历史或其他提示词；`max_completion_tokens=8192`，提交每批前按其最坏 token 成本预留额度，完成后按 usage 累计成本再决定是否继续，并尽量使用预算但不得突破 ¥18.50。成功回答写入独立表 `data/anyrouter/reslut/qwen3_8_max_results.csv`。仅限本轮这一型号/数据集/私钥，不构成后续中国模型的常设许可；不切换 key 或模型，结果状态不明的任务/请求不自动重发，先按唯一任务元数据核实已创建批次并保留可审计清单。

## 3. Codex 协作、配额与线程维护约定

1. **细粒度原子任务 + Luna/Sol 闭环**：核心代码与实验任务由 Neon 拆细为单一目标原子任务 → `Luna (max)` 实现与自测 → `Sol`（全新只读上下文）独立批量审查 → `Luna (max)` 按编号清单定点修复与复测 → `Neon` 验收。
2. **分类化线程维护**：线程台账记录在 `research/codex_threads.json`，按角色复用干净线程并在 450k–650k 上下文窗口内轮换；**若触发 OAI 切号，绝不跨账号 `resume` 旧 `thread_id`**。
3. **双平台只读配额**：通过 `quota_snapshot.py` 独立监控 OAI（1–3 号）与 Google Pro；仅在当前 OAI 账号彻底耗尽且无 RUNNING Codex 任务时使用 `--switch-if-exhausted`。

## 4. NTL-R07 专项执行边界（2026-12-10 更新）

1. **零新增云付费与 Modal 清零关闭（2026-12-10 22:00 CST 用户最新指令）**：NTL-R07 新增云付费上限 **`\$0.00`**；须先校验本地已回传的 R06/R06A 核心产物与清单完整性，随后**关闭并删除 `modal_new_01` 上所有可能产生计费的资源（包括 Volume `whatsllm-r06-cache`，确保 0 containers / 0 apps / 0 volumes / 0 ongoing billing）**；禁止触碰备用账号 `zhangwb1972` 下的无关历史 Volume（`neurogolf-data`）。严禁启动任何新的付费 Modal 容器、充值或新 API 采集。
2. **远端 8×L40 调度白名单与隔离训练**：全部 NTL-R07 实验在远端 8×L40 服务器（`~/文档/WLLM/`）执行。当前允许调度的物理 GPU 白名单严格限定为 **`GPU 0, 1, 2, 4`**；**`GPU 3, 5, 6, 7` 永久排除（即使瞬时空闲也禁止触碰）**；每次启动任何 GPU 任务前必须实时执行 `nvidia-smi` 确认所选白名单卡显存 `< 2000 MiB` 且无竞争进程。严禁在本机 Mac 训练，严禁远端删除操作（禁止 `rm`/`rmdir`/`unlink`/`rsync --delete`）。
3. **R07 独立落盘与防泄漏**：所有新代码放 `src/whatsllm/experiments/r07/` 与 `tests/test_r07_*.py`，所有产物放 `research/NTL-R07/` 与 `runs/NTL-R07/`；严禁覆写 R06/R06A 历史工件；严禁打开 `train.csv` 或 100 组 Holdout；所有外折 `k` 训练/特征选择/投影/标准化/原型/校准仅允许使用外折 `k` 的 40 组官方训练 prompt 与合法准入的 P1/P2 外部数据；推理必须严格支持单条独立 passage（禁止使用 `prompt_id`、同题居中、测试批次统计或全局均匀类别配额）。
4. **额度与 Astra 严格节流纪律（2026-12-10 22:16 CST 用户硬规则）**：**`GPT-6.2 Astra` 消耗配额极快（单次约耗 30%–40% 5h 额度），仅限用于最高层级的战略/科研终审判断，严禁频繁或常规调用 Astra**；常规原子代码实现、远程训练盯盘与确定性自测一律交给 `GPT-6 Luna Max`，独立只读审查交给 `GPT-6.2 Sol (high/medium)`。遵循自然 5h 窗口（`W1/W2/W3`），每窗保留 ~20–25% 缓冲；仅在当前 OAI 账号彻底耗尽且无 RUNNING 任务时按门控切号，切号后严禁跨账号 `resume` 旧 `thread_id`。

## 5. NTL-R08 通宵自主研究硬边界（2026-12-11 01:34 CST 新增）

1. **绝不干扰其他程序（最高红线）**：**绝对禁止关闭、暂停、杀死、抢占、重启或修改服务器上任何其他程序或用户任务**。启动前必须实时检查 `nvidia-smi` 与 `--query-compute-apps`，仅使用显存 `< 2000 MiB` 且无他人计算进程（`>= 500 MiB`）的已授权物理卡；优先检查 `GPU 0/1/2`，确认实时空闲后再考虑 `GPU 4/5`（不扩展未准入卡 `3/6/7`）；`GPU 4` 曾触发 DeBERTa-v2 反向传播 `cudaErrorLaunchFailure`，严禁在 `GPU 4` 上运行 DeBERTa 反向训练，如遇异常仅安全停止自身 R08 任务，严禁重置 GPU。运行中若发现他人新任务竞争，须安全保存并退出自身 R08 任务。
2. **独立隔离落盘与零新增付费**：所有 R08 代码放入 `src/whatsllm/experiments/r08/` 与 `tests/test_r08_*.py`，所有结果放入 `research/NTL-R08/` 与 `runs/NTL-R08/`；只读复用经 SHA-256 核验的 R07 无标签冻结缓存（`runs/NTL-R07/frozen_embeddings_v2/`）及历史 OOF，禁止覆写历史产物，禁止远端任何删除操作（`rm`/`rmdir`/`unlink`/`rsync --delete`），禁止重新创建 Modal 资源，新增付费上限 **`\$0.00`**。
3. **严格数据与评估红线**：沿用冻结 `r06_split_sha256`（50 Dev / 900 行，固定 5 折）；严禁触碰 `reproduction/data/official/train.csv` 及 100 组 Holdout/Lockbox；严禁使用 AnyRouter 或 925 隔离数据；所有预处理、PCA、投影、子空间、门控与校准均须严格隔离于外折训练集，推理单条 passage 独立（无 `prompt_id`、无批次统计、无类别配额）。全部结果标记 `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`。
4. **聚焦高价值机制与收敛纪律**：禁止无差别 65 路赛马，默认关闭已证伪的 CT / NP patch atop B8 / SR 推理残差；核心聚焦 8–12 个有清晰机制的匹配对照配置（R08-F 多层/多骨干解剖与 Layer-wise Style Mixer、R08-N 有界类条件去混淆子空间、R08-G 训练内校准/真嵌套小面板）；定点修复 R07 Sol 提出的路径校验先于哈希与自比较舍入问题。
5. **配额与通宵窗口纪律**：每 5h 窗口保留 20–25% 缓冲，依赖自然 5h 重置推进（`oai_acct_3` 下次重置 `03:00 CST`），严禁自动切号规避限额；Astra 最多 1 次最高层战略调用且非必需（余量偏紧时由 `Sol high` 主导算法设计与独立审查，全部代码/实验实现与调试交 `Luna Max`）。8–10 小时内必须安全收尾并交付脱敏 ZIP。

## 6. NTL-R09 深度算法研究专项边界与临时协作规则（2026-12-12 新增）

1. **【仅 R09 期间生效的临时切号联动规则（用户 2026-12-12 03:30 CST 明确要求）】**：
   - 在 `NTL-R09` 长任务运行期间，**每当按严格耗尽门控切换 OAI 账号（`--switch-if-exhausted`）后，必须首先派发一个 `GPT-6 Luna Max` 任务，指示其给本地对话 `01a256ad-ccab-7ed2-81e3-58fb693aa0d4` 和 `01a26601-f0fa-70f2-b5a8-b5fbbd32be62` 各发送一句「继续」**；该规则仅在 R09 期间有效，且仍须严格遵守“仅当前 OAI 账号耗尽（5h==0% 或 weekly==0%）且无 RUNNING Codex 任务时才允许切号，切号后绝不跨账号 `resume` 旧 `thread_id`”。
2. **远端 GPU/CPU 与零干扰红线**：
   - 物理 GPU 优先检查 `0/1/2`，`4/5` 仅在实时 `nvidia-smi` 与 `--query-compute-apps` 双核验显存 `< 2000 MiB` 且无竞争计算进程（`>= 500 MiB`）时方可使用；`3/6/7` 永久排除；严禁在 GPU 4 上跑 DeBERTa 反向传播（前向 teacher-forcing 提取与小头训练安全可用）。严禁抢卡、杀/停/改他人进程或重置 GPU；遇竞争只保存并退出自身 R09 任务，回退至总计 `<= 16` 线程的远端 CPU。
   - 严禁本机 Mac 执行训练/特征批提取；严禁远端删除任何文件（`rm`/`rmdir`/`unlink`/`rsync --delete` 零容忍）；新增云付费上限 **`\$0.00`**（Modal 永不重建/重启，新 API 采集=0，不下载 GLM 权重或大型新骨干，优先复用 `~/文档/WLLM/models/` 既有本地模型与 `runs/NTL-R07/frozen_embeddings_v2/` 冻结缓存）。
3. **四轨科研聚焦与隔离落盘**：
   - 代码放入 `src/whatsllm/experiments/r09/` 与 `tests/test_r09_*.py`，产物放入 `research/NTL-R09/` 与 `runs/NTL-R09/`；历史 `R06/R06A/R07/R08` 工件只读；禁止保存全 vocab logits 或完整 token hidden states 大文件（流式提取低维标量轨迹并落盘带 SHA-256 的非 pickle 格式）。
   - 严格单条独立 passage 推理；冻结 R06 split（50 Dev / 900 行，100 Holdout/Lockbox 继续 SEALED）；仅用已准入 D2（720 官方训练 + P1 2466 + P2 767，P2 不构造虚假完整题组）；所有结果标注 `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`；严禁自动进入 R10。
4. **R09 阶段 Astra 算法设计放宽授权（2026-12-12 03:43 CST 用户最新指令）**：
   - 因 `oai_acct_2`（周余 `47%`，`12/12 22:20 CST` 重置）与 `oai_acct_1`（周余 `67%`，`12/12 23:12 CST` 重置）周配额将在约 19h 内重置，用户明确批准在 R09 阶段充分利用 **`GPT-6.2 Astra (high)`** 进行高水准前沿算法设计、机制推导与关键科研复审（仍保留 5h 窗安全缓冲、严禁跨账号 resume、严禁使用 OAI 重置卡）。



## 6. NTL-R05B OpenRouter 补题采集（2026-12-12 新增）

1. **授权范围与目标**：Controller 已授权仅补齐 `research/NTL-R05B-DATA01/claude_heavy_supplement_table.csv` 中缺失的提示词/模型组合，目标是用户列出的 Anthropic、OpenAI、Google 型号；不覆盖已成功存在的 `(canonical_prompt_id, model_id)` 组合，不调用中国厂商模型。
2. **干净请求与批次顺序**：每次请求仅发送该行原始提示词作为一条 `user` message；不加 system message、不携带历史或跨题上下文、不复用会话；一次只发一个 API 请求。按源总表顺序每 10 条提示词组成一批，先补齐第 1–10 条所有可用模型缺项，再处理第 11–20 条，依此类推；请求间至少间隔 5 秒，不自动重试结果未知或可能已计费的请求。遇到“无可用端点”时，可以在保持模型 ID 不变的前提下调整到官方目录明确列出的该模型承载方后再试。
3. **落盘与合并键**：结果分为 `data/anyrouter/reslut/openrouter_anthropic_results.csv`、`openrouter_openai_results.csv`、`openrouter_google_results.csv` 三张表。列严格沿用既有可合并结果表：`canonical_prompt_id, source_prompt_id, block, domain, topic, exact_prompt_sha256, model_id, user_prompt, response_text`。主表只写成功回答；错误按供应商写入 `data/anyrouter/log/{anthropic,openai,gemini}/errors.jsonl`，不把错误行混入结果表。
4. **消费核账**：每 100 次请求读取 OpenRouter 当前 key 用量并记录该批请求数、成功/失败数、实际费用和 key 累计用量至 `data/anyrouter/log/usage.csv`；不足 100 的收尾批也记录。不得超过当前 key 的消费上限；达到上限或额度不足时立即停下，不自动充值、不切换 key。
5. **隐私路由与 RPM**：每次仅允许对应型号的明确承载方，设 `allow_fallbacks=false`、`data_collection="deny"`；不额外强制 `zdr=true`，因为这会排除不提供 ZDR 的端点。若拒绝数据收集策略后仍无可用端点，记录缺项并暂停该型号，不改为允许数据收集。按 OpenRouter 官方说明，付费模型 RPM 由上游提供商决定，OpenRouter 不公布一个适用于这些模型的统一 RPM；`GET /api/v1/key` 中的 `rate_limit` 标为 deprecated，模型端点当前也未提供 `limit_rpm`。因此不得把免费模型 20 RPM 或已弃用字段误当作这些付费路由的官方上限；固定 5 秒串行间隔并记录 429/上游限制。若之后取得具体提供商 RPM，才按其 80% 重新设定节奏。
6. **型号标注**：`model_id` 使用来源表/用户所列短型号名；请求用 OpenRouter 完整模型 ID。承载方可选该模型官方目录明确列出的非中国提供方，并须在运行清单注明；这不改变模型 ID 或表格归属。目录找不到精确型号时记为不可路由并保留缺项，不得静默替换型号。
7. **本轮 Kimi 专项临时授权（2026-12-12 用户明确要求）**：仅针对本次 `kimi-k3` 补齐任务，使用本机私密配置 `data/anyrouter/kimi.json` 中的密钥，经已验证可用的 Kimi/Moonshot 官方中国区原生 API `https://api.moonshot.cn/v1` 调用（同一 key 在 `api.moonshot.ai` 返回 401）。用户明确授权完成源表全部 3,239 条 Kimi 缺项，每批 10 条、最多 10 个请求并发；每个请求仅包含当前行原始提示词的一条 `user` message，不加 system、其他提示词或历史上下文，不复用会话。每批开始及结束查询余额（用户已确认余额单位为人民币），按官方中国区人民币定价核算（K3 输入 ¥20/MTok、输出 ¥100/MTok），余额端点未反映的已知用量先从可用余额中预留；余额不足以覆盖下一批保守费用时暂停并汇报，不自动充值或换 key。用户要求 `mid` 推理强度；原生 K3 只支持 `low/high/max`，故按中间档 `high` 执行，`max_completion_tokens=768`；若首答因 `finish_reason=length` 截断，恢复请求可提高到 2048。遇到 429、余额不足、用量核算异常或结果未知时暂停并汇报；用户本次明确要求继续全量任务，允许对已中断且状态未知的第 71–80 条重发一次以完成覆盖，重复计费风险计入预留；用户最新要求“保证每一个提示词都有结果”；对任何缺少完整最终答案的提示词，每条缺项最多允许两次恢复请求（仅重发缺项，不重发已有完整答案），并将可能重复计费的请求按保守上限预留；若恢复后仍失败、余额不足或账务异常则暂停汇报。K3 始终启用思考；调节强度不增加任何提示词或历史上下文。此项仅覆盖本轮 Kimi 调用，不构成其他中国模型的许可；不改变其他模型任务的逐条串行规则。
8. **OpenAI 型号分段范围（2026-12-12 用户补充）**：本次按 `claude_heavy_supplement_table.csv` 的源表行序补缺；第 1–400 行按各行 `missing_models_needed` 补齐用户指定的 OpenAI 型号，第 401 行起仅补 `gpt-5.5`。Google 与 Anthropic 仍只补每行 `missing_models_needed` 中属于用户指定型号的缺项。该分段限制适用于本次三张结果表，不改变每批 10 行、5 秒串行间隔、费用上限或未知请求不重试规则。

## 7. NTL-R10 运行期间约束（2026-12-12 生效；R09 已结项归档）

- **R09 临时切号规则已到期**：此前仅限 R09 运行期间生效的临时切号发“继续”规则随 R09 结项归档终止；R10 恢复标准 OAI 切号门控（仅当激活账号 `5h==0%` 或 `weekly==0%` 且零 Codex 任务 RUNNING 时执行 `--switch-if-exhausted`，严禁跨账号 `resume` 旧 `thread_id`）。
- **算法设计模型升级**：用户明确指示算法设计多请 **`gpt-6.3-astra`**（`high`）提供创新方案与深度理论审阅，配合 **`gpt-6.2-sol`**（`high`）独立只读设计审查/终审及 **`gpt-6-luna`**（`max`）原子实现与测试。
- **R10 数据与推理边界**：冻结 R06 5 折 Dev-50（900 行 / 50 Prompt，`r06_split_sha256 = 2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`）与 D2 准入（`P1=2,466` + `P2=767`）；严禁打开/拟合 `train.csv`、100 组 Holdout/Lockbox、925 隔离或未准入新语料；所有推理严格逐篇单文本（禁 batch norm/同题推理/盲聚类/类别配额）；所有产物标记 `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`；严禁自动进入 R11/R12 或提交 Kaggle。
- **R10 远端 8×L40 算力安全**：仅写 `~/文档/WLLM/whatsllm/{src/whatsllm/experiments/r10,tests,research/NTL-R10,runs/NTL-R10}`，严禁远端删除任何文件；CPU 总上限 16 线程；物理 GPU 优先 `0/1/2`（`4/5` 仅确空闲且符合白名单时可用，`3/6/7` 永久禁触，GPU 4 禁跑 DeBERTa 反传），启动前实测 `nvidia-smi < 2000 MiB` 且无外部计算进程（`>= 500 MiB`），遇竞争立即保存并退出自身任务，永不干预他人进程；新增云端费用 `$0.00`；零 `pickle`/`joblib`；报告与 ZIP 严禁含主机绝对路径、远端用户名、IP、密钥或原文文本。


## 8. 本轮 Kimi 补题改用 Modal 的临时约束（2026-12-12）

- 用户要求剩余 Kimi 补题改由 Modal 继续；本项仅适用于 `data/anyrouter/reslut/kimi_k3_results.csv` 对应的 3,239 条任务，不改动 NTL-R07/R08/R09/R10 的零新增云付费边界。
- Modal 硬停线为 **每个账号各自 `$28.50`**（每个账号按 `$30` 额度至少保留 `$1.50`）；用户于 2026-12-13 再次明确确认是每个账号分别计算，而不是三个账号合计 `$28.50`。用户授权本轮可使用 `modal_new_01` / workspace `xiweixiwei1`、`zhangwb1972` / workspace `zhangwb1972` 与 `second-account` / workspace `zjw051230`；可以在各自停线内分别使用，但不能通过切换账号规避任何一个账号的 `$28.50` 停线，不自动充值。每批请求前后都核对该 workspace 累计本月 metered usage，并预留未入账请求费用。
- 本轮 Modal 账号与用量核对只使用本机 Modal CLI，不使用 Computer Use；`profile list` 只代表本机配置，不等同于余额清单。
- 2026-12-12 三 profile CLI `billing summary` 最新核对（各账号独立停线）：`zjw051230`（profile `second-account`）本月 metered `$2.87410511`，距其 `$28.50` 停线余 `$25.62589489`；`zhangwb1972` `$0.00`，余 `$28.50`；`xiweixiwei1`（profile `modal_new_01`）`$18.77412469`，余 `$9.72587531`。按账单汇总中的 metered cost 保守核算；credits/billed 字段不代表 Model API 可用余额。
- 2026-12-12 首批 Modal Kimi K3：在 `zjw051230` 的 shared endpoint `whatsllm-kimi-k3` 以 high 推理并发 10 请求源表第 1,131–1,140 行，10/10 完整结果已追加至 CSV；现有总结果 1,140，缺项 2,099。首批 Model API 计费报告 `$0.05207924`，response usage 算得 `$0.05190900`，预算按较高的报告值计。
- 首批后 `zjw051230` workspace 当前 metered 约 `$2.8741`，到该账号 `$28.50` 停线余约 `$25.6259`；Kimi K3 `high` 档按首批成本外推剩余 2,099 条约 `$10.93`，在此账号预算内。Kimi K3 没有 medium 档，继续按用户此前选择的 mid 映射 high；若单账号预测费用接近其自身停线，可使用用户已授权的另一账号，并按新账号自己的累计用量计算。共享 endpoint 留存但无专用 GPU 容器；临时 Proxy Token 已删除，当前无运行中 app/container。
- 2026-12-12 续跑尝试：10 并发的源表 1,141–1,150 请求均收到 HTTP 429，billing summary 未见新增 token 用量，结果 CSV 未追加。Modal 的 429 与 workspace 并发限制相符；后续将改为逐条串行，遵守 `Retry-After` 或指数退避，仅重试明确被拒绝且未计费的 429；超时/未知状态不重发。
- 2026-12-13 续跑：在 `zhangwb1972` workspace 单条生成成功补入源表第 1,141 行，随后第 1,142 行遭 6 次明确 429（指数退避后仍拒绝），拒绝调用无 token 费用；该 workspace Kimi token metered `$0.004455`，当前总 metered `$0.00000445`（CLI breakdown 与 Model API report 存在金额级差异，预算采用较高 `$0.004455` 响应用量并加 10% 预留）。`zjw051230` 的 HTTP 429 未增加 token 用量。继续时最多 1 个请求在途、请求间隔 10 秒，收到 429 遵循 `Retry-After`/指数退避；不跨 workspace 并发规避速率限制。每个已完成答案须立即追加结果 CSV 并同步 fsync，避免批内停顿丢失已计费答案。
- 2026-12-13 后续续跑：用户重申继续执行全表并严格零上下文、零额外提示；结果表已有 1,142/3,239 条，均非空且与源提示一致，第 1,143 行仍为首个缺项。分别按单条原始 user prompt 尝试 `second-account` / `zjw051230`、`zhangwb1972`、`modal_new_01`，三个 workspace 均返回相同 HTTP 429 账单门槛：`Plan credits cannot be applied to shared endpoint usage. Add a payment method or increase your spend limit`；未加付款方式、未改限额、未新增结果。runner 已识别此错误并即时停止，临时 Proxy Token 清理，无运行进程，三账号均无运行中的 app/container。最新账单仍是：`zjw051230` metered `$2.87410511`（Kimi token `$0.05190900`）；`zhangwb1972` metered `$0.00000445`（Kimi token breakdown `$0.00445500`）；`xiweixiwei1` metered `$18.77412953`（Kimi token `$0.00273600`）。硬停线是每个账号分别 `$28.50`。Model API 套餐 credits 不可抵扣；CLI 未提供账单限额修改命令。若要继续，必须由用户在 Usage & Billing 配置共享 Model API 所需的付款方式/支出限额，且保持软件侧逐账号 `$28.50` 硬停线。当前 runner 只发送一条原始 user prompt，无 system/history；并发 1，完成答案逐条立即 fsync。
- 继续沿用原始提示词单条独立上下文，不加 system 或历史；每 10 条一批、并发不超过 10；逐批登记余额/使用额。按保守预估无法覆盖下一批时停止。
- 当前 Kimi 原生任务曾在源表第 1,130 条暂停；Modal 已完成 1,131–1,140。继续从当前结果表第一个缺项开始，不得覆盖已有成功项；每个请求仅包含该行原始 prompt 的单条 user 消息，不带 system、history、其他文本或会话状态。

## 9. 本轮 Kimi K3 转用 OpenRouter 的临时约束（2026-12-13）

- 用户明确改为使用 `data/anyrouter/openrouter4kimi.json` 继续当前 `kimi-k3` 缺项，结果继续写入 `data/anyrouter/reslut/kimi_k3_results.csv`，不覆盖已有成功项。该许可只针对这项 Kimi K3 任务，不扩展至其他中国厂商型号。
- 继续从源表第一个缺项按 10 行一批、单请求串行执行、请求间隔至少 5 秒；每条 API 请求严格只含该行原始 `user_prompt` 的一条 `user` message，无 system、历史、跨题上下文、工具或其他提示词。OpenRouter 用模型 ID `moonshotai/kimi-k3`；Mid 推理按 `reasoning_effort=medium`。只走 OpenRouter 官方目录列出的美国 Wafer endpoint，显式设置 provider `order=["wafer"]`、`allow_fallbacks=false`、`data_collection="deny"`，不设 `zdr=true`。
- 开始生成前查询 `/api/v1/key`；按 API 响应费用与本地日志预留核算，至少每 100 次请求及每个收尾批记录到 `data/anyrouter/log/usage.csv`；若剩余额度无法覆盖下一批最大响应保守预留，立即停下，不自动充值、提限额或换 key。未配置有限且足够的 key limit 时暂停并请 Controller 处理。
- `openrouter4kimi.json` 当前 `api_key_env` 字段保存的是实际 key；用户确认已轮换，且新 key 与共享配置 `openrouter.json` 不同。文件权限为 `600`，已加入本机 `.git/info/exclude`。新 key 的只读限额为 `$11`。截至 2026-12-13 00:07 UTC，结果表有 `3,238/3,239` 条；唯一缺口是源表第 2,844 行（`priv_s1_02930`），其请求日志仅有 `submitted`、无回执，预留成本 `$0.01348181`，尚未重发。`/api/v1/key` 最新读数为 usage `$9.494691`、remaining `$1.505309`；按已知响应费用加 10% 计算的有效用量约 `$10.446739`，再扣除该待核实请求预留后保守可用约 `$0.539779`。本轮只可在该 key 自带的 `$11` 限额内执行，不充值、不提额、不切换 key；结果不明的请求不重试，除非用户明确授权该条重发。密钥值不得输出或写入日志；调用仍须遵守单条原始 user prompt、零历史、逐条串行且间隔至少 5 秒、Wafer 固定承载方与 `data_collection=deny`。余额只读查询遇到网络/429/上游 5xx 时有限重试并遵守 Retry-After。

## 10. NTL-R12-R1 隔离工程副本临时边界（2026-12-13，已封存只读）

- R1 工程副本 `runs/NTL-R12/R1_engineering_copy/`、R1 审计产物 `research/NTL-R12/R1/` 与 `WhatsLLM_NTL_R12_R1_Audit_and_Fix_Bundle.zip` 均已封存，后续保持**严格只读**。原始 `src/whatsllm/experiments/r12/`、`tests/test_r12_*.py`、签署的 `EXPERIMENT_REGISTRY.json`、`ASTRA_DECISION.md`、`WAITING_A400_STATUS_AND_RESUME.md` 与 Stage Bundle ZIP 同样保持不可变。

## 11. 远端 8×L40 连接更新与 NTL-R12-R2 临时边界（2026-12-13 20:24 CST 更新）

- **远端 8×L40 通用直连更新（脱敏摘要）**：本机私密配置 `~/.config/anti-codex/remote_gpu.json` 已切换为校内外通用直连端口映射方式（密钥免密直达原 8×L40 主机，无需 `ProxyJump`，旧跳板端口已停用；原校内直连地址作为备用保留于私密配置中）。严禁将任何 IP、端口、用户名或私钥写入共享仓、日志或交付包。2026-12-13 20:24 实测 8×L40（GPU 0–7）全部空闲可用（`0%` 利用率，`<= 448 MiB`）；后续任何实际 GPU 训练前仍须实时执行 `nvidia-smi` 核验并显式绑定空闲卡、在服务器 `tmux` 脱壳运行并由 `GPT-6 Luna Max` 盯盘，严禁远端删除任何文件。
- **NTL-R12-R2 临时范围（零 GPU / 零训练 / 零费用）**：本单新代码仅写入 `runs/NTL-R12/R2_engineering_copy/`，新报告与补丁仅写入 `research/NTL-R12/R2/`；禁止修改 R1 副本、R1 报告、原 `src/whatsllm/experiments/r12/`、原 `tests/test_r12_*.py` 或任何既有签定配置/ZIP。本单新增费用上限 `$0.00`、GPU 耗时 `0.0 h`，严禁发起真实训练、生产计分、API 补采、补跑 R11 或启动 R13；严禁读取原始 `train.csv`、100-Holdout、Lockbox 或隐藏测试集；禁止 `pickle`/`joblib`。
  - **本次仅限合成数值验证的明确例外**：用户明确要求在 CPU 上对人工生成的 `7,920×363` 与 `6,480×363` 矩阵各执行至少一次 FP64 FISTA 1,000 步拟合，并写入/重载 safetensors；这只用于 solver 与入口形状核验，不接触真实数据、不构成真实训练或收敛证据，不得使用 GPU。
