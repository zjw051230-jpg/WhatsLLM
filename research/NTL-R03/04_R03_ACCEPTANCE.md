# NTL-R03-04｜R03 验收测试、独立代码审查与保护边界核验报告

日期：2026-12-07（Asia/Shanghai）  
总控：Gemini 4 Neon High · 主力开发：GPT-6 Luna Max · 独立只读工程审查：GPT-6.2 Sol（v1 `high` + v2 `medium`）

---

## 1. 预检门控验收（R02 交接核验）

1. **R02 归档与六份报告 SHA-256 全匹配**：
   - `research/NTL-R02/NTL-R02_reports_2026-12-07.zip`：`54ea70de8840cebf149b5a6a73a2b66871f6f27c487838b2da937ca2c6e6552b`（PASS）
   - `01_PUBLIC_STRATEGIES.md` (`471c35b6d3642da0`)、`02_RESEARCH_METHODS.md` (`69fc3308ec152fd8`)、`03_MODEL_AND_DATA_RESOURCES.md` (`dff76fb8446be63a`)、`04_METHOD_PRIORITY_MATRIX.md` (`c4fbff1a2f9821af`)、`05_MASTER_RESEARCH_PLAN.md` (`d113970db4446658`)、`SOURCES.md` (`689d32dfe9da9deb`) 全部精确匹配。
2. **R02 Astra 评审记录核实**：`.anti-codex-state/tasks/ntl-r02-astra-review-v1.json` 确认 `COMPLETED`、`gpt-6.2-astra`、`high`、`read-only`、`shared_repo_integrity = UNCHANGED`，且 8 项修订均已落地。

---

## 2. 自动化测试、稳定性复跑与失败注入验收

| 验收项目 | 执行命令 / 范围 | 结果 | 关键证据与哈希 |
|---|---|---|---|
| **单元测试套件** | `PYTHONPATH=src reproduction/.venv/bin/python -m unittest discover -s tests -v` | **27/27 PASS**（0.728s） | 覆盖数据契约、严格 CSV 列宽、120/30 切分与打乱复现、信任摘要防伪、R06 原子单次打开锁与严格 JSON、路径解析旧缓存拦截、概率 `<=1.0` 与 ID 对齐、缺类显式处理、多行题组 Bootstrap、OOF 折级 provenance 与权威真值绑定、压力测试无放回同题子采样与全禁头、跨源及同源污染传播。 |
| **双次独立全流程复跑** | `PYTHONHASHSEED=0` 与 `PYTHONHASHSEED=42` 两次运行 `python -m whatsllm.run_r03_pipeline` | **100% 字节一致（PASS）** | 两次 `canonical_split_sha256` 均为 `03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35`；两次 `canonical_run_summary_sha256` 均为 `170a21b9da733cc1ee9923731aaefd0d203bfacf02b9e2f1f4f6ed62a63b044d`。 |
| **输入打乱不变性** | `verify_split_reproducibility`（随机打乱官方 CSV 行序后重算） | **PASS** | `canonical_split_sha256` 与 `manifest_canonical_sha256` (`35671200f6cbd71a...`) 完全不变。 |
| **失败注入套（14 项）** | `stress.run_negative_failure_injection_suite()` | **14/14 PASS** | 非法标签、重复 ID、错位 ID、缺类、OOF 混入 Lockbox ID、跨折、NaN/Inf/负值/非单位和概率、错标签顺序、推理含 `prompt_id`、旧缓存路径全部 fail closed。 |
| **M1 隔离与零漏网核验** | 24 源单元 / 68,642 行 + 6 伴随 Prompt 文件 | **PASS** | `unquarantined_linked_official_rows = 0`、`unquarantined_benchmark_copies = 0`、`admitted_source_units = 0`；全部 R04 源组键名与 `public_data_sources.csv` 精确一致。 |
| **隐私与零泄漏扫描** | 扫描 `research/NTL-R03/artifacts/` 全部 9 份工件与本机隔离索引 | **PASS** | 0 条官方/外部完整正文、0 条 Lockbox 标签或逐类计数、0 次 Lockbox 解封记录。 |

---

## 3. 多模型自审与独立代码审查闭环记录

遵循 Anti-Codex 路由（`Luna Max 开发自审 → Sol 只读独立审查 → Luna Max 定点修复 → Sol 只读复审 → Neon 收尾加固与终验`）：

| 轮次 | 任务 ID | 模型 / 档位 / 沙箱 | 共享仓校验 | 裁决与关键进展 |
|---|---|---|---|---|
| **开发 1** | `ntl-r03-luna-impl-v1` (turn 1) | `gpt-6-luna` / `max` / `workspace-write` | `UNCHANGED` | 实现 M0/EDA/M1 9 模块 + 17 单测 + 双次复跑。 |
| **独立审查 1** | `ntl-r03-sol-review-v1` | `gpt-6.2-sol` / `high` / `read-only` | `UNCHANGED` | 裁决 **`FAILED`**：确认切分算法与零正文泄露，但抓出 **4 High / 7 Medium / 3 Low** 共 14 项漏洞（切分防伪、Lockbox 非原子打开锁、OOF 缺失 provenance 放行、M1 跨源 215 官方关联与 455 Benchmarks 副本未传播、CSV 第 5 列静默索引、压力测试组 ID 碰撞等）。 |
| **修复 1** | `ntl-r03-luna-impl-v1` (turn 2) | `gpt-6-luna` / `max` / `workspace-write` | `UNCHANGED` | 逐项修复 14 项问题，单测扩至 27 项，跨源污染漏网降至 0，隔离索引由 33.8 MB 压缩至 1.51 MB。 |
| **独立复审 2** | `ntl-r03-sol-review-v2` | `gpt-6.2-sol` / `medium` / `read-only` | `UNCHANGED` | 确认 High 3/Medium 5/7/8/Low 13/14 全闭环、实存 68,642 行零官方/Benchmarks 漏网、双次复跑一致，但精准指出最后 **6 项收尾边界**（调用方可传重签清单、`load_prospective_lockbox` 的 `_state_dir` 参数、预注册 JSON 接受 `NaN`、重合门暴露 `max_features`、同源规范化副本未并图、压力测试 `sibling_heavy`/`composite` 有放回重复文本、R04 束键名带 `:all_rows` 后缀）。 |
| **收尾加固与终验** | Neon 直接定点加固 + 全套回归 | Neon High + 本地确定性验证 | `UNCHANGED` | 全部 6 项收尾边界逐一修复（硬编码信任摘要锚点、移除 `_state_dir` 与 `max_features` 参数、严格 JSON 拒 `NaN`、同源规范化副本并入连通分量、无放回同题抽样、修正 R04 键名），补全断言，27/27 单测与 `PYTHONHASHSEED=0/42` 双次复跑全通过。 |

*(注：Sol v2 后 Neon 针对其指出的 6 处具体代码行执行了定点收尾加固并通过了新增回归测试；按 Anti-Codex「禁止每次小改都调用 Sol」原则未再启动第三次 Sol 审查，已将“最后 6 处收尾变更由 Neon 终验与确定性回归覆盖、未经第三轮 Sol 再审”如实记为透明度注记。)*

---

## 4. 保护边界与红线合规核查

1. **只读保护资产**：
   - 共享仓 `/Users/zhangjiawei/Documents/小插件/anti-codex`：`git status` 为 clean，每次 Codex 派发前后 14 个共享文件 SHA-256 均为 `UNCHANGED`。
   - `research/NTL-R02/`：6 份报告与归档 ZIP 哈希与预检前 100% 一致。
   - `reproduction/` 与 `downloads/`：本轮零写入（工作区历史既有的 R01 未提交文件保持原样未触碰）。
2. **红线执行核查**：
   - 零训练（无模型权重拟合、无新模型分数报告）；
   - 零付费 API 调用、零余额购买、零新建生成数据集；
   - 零 Kaggle 远端查询/推送/取消/提交，零 L40 登录；
   - 零 GLM 权重下载，零 >50 GB 文件下载；
   - 零配额重置卡使用，零自动切号（活跃绑定账号 `oai_acct_3` 全程遵守 `ABUNDANT`→`NORMAL` 降档纪律）。

---

## 5. 剩余阻塞项与未决风险

1. **M1 零外部源准入（合规门未关）**：17 个非 Benchmarks 源单元仍处 `unresolved`，等待人工核阅 Kaggle 完整 Rules 逐字全文、Discussion 752084 原帖与 6 家上游模型提供商 API Terms 对归因分类器训练数据的适用性。
2. **150 题历史暴露不可逆**：前瞻封存 Lockbox 只能防止 R03 之后的新泄漏，无法消除 R01/R02 对 150 题的历史接触。
3. **本机无完全独立外测集**：`passages_clean:new` 与 `dahal/pool_v1` 重合 3,759/4,158 行，且 `extra_claude` 与 `extra_gpt_gemini` 共享 430 题；在合法独立新外测集获得授权前，本地终审只能依靠 30 题前瞻 Lockbox 的 R06 单次预注册打开。
