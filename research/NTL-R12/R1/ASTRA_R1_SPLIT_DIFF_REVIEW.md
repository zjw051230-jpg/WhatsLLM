# NTL-R12-R1｜Astra 协议差异裁决

2026-12-13 · `WAITING_A400` · `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`

## §2.2 来源分折

**以签署版 [EXPERIMENT_REGISTRY.json](../EXPERIMENT_REGISTRY.json) 的 `source_check.grouping` 为唯一依据。当前实现不符合签署版，阻止生产接入。** 按 [ASTRA_DECISION.md](../ASTRA_DECISION.md) 排除自摘要和四个运行时字段后复算，`scientific_config_sha256` 与签署值逐字节一致，必须保持不变。

`e697cb316efb4c540383a90deaf2c8a536266619abcb82d71c8c87aa049dc6e2`

三者均按簇内题数降序处理，整簇分给当前题数最少的折，负载相同时取最小 R06 折号（0–4）。差异在于同大小簇的先后顺序。

| 依据 | 同大小簇的排序键 |
|---|---|
| 早期 `NTL-R12_A400_Prefix_Choice_Goal.md` §5 | 固定带种子的簇摘要。 |
| 签署版 `source_check.grouping` | 将簇内每题完整的 `exact_prompt_sha256` 升序排列，直接按所得元组的字典序升序比较，不加种子、不再哈希。 |
| [contracts.py](../../../src/whatsllm/experiments/r12/contracts.py#L274) 的 `split_external_prompt_clusters`（274–311 行） | 将种子（默认 `20261213`）和排序后的哈希以 NUL 分隔，再取 SHA-256 排序。缺省 `cluster_hashes` 时回退到成员 ID。即使传齐哈希也沿用早期规则。 |

合成复核用十进制字符串 `0` 至 `399` 各作一题一簇，传入各字符串的 SHA-256。默认实现与签署规则均为每折 80 题，但 **335/400** 题的折号不同。此数仅为合成反例。

**生产必须逐题提供并核验完整的 `exact_prompt_sha256`，缺失、无效或错配即停止，禁止以 ID 替代。** 每题 18 个版本与获准的重复／模板簇不可拆分。拟合前按签署规则重算并冻结映射。已有封存折表时，逐题比对完整映射并核验摘要。任一差异立即停止接入，上报封存版与重算版两份 SHA-256，严禁覆盖原表。

## §2.5 数值合同

R12 主实验及来源重拟合保持官方与外部总损失权重 **1:2**，按各折实际训练行数分配。M 固定执行 **FP64 全批量 FISTA 1,000 步**。逐折逐臂记录 `Lmax`、末步 `B1000` 的全梯度欧氏范数和收敛标志。范数须有限且 **≤ 1e-4**，等号合格。任何必需拟合缺失、非有限或超限，均按 `NONCONVERGED` 阻断有效结论，不得签发。禁止择优迭代、选择性加步、改容差或更换观察者。

**另案待议**。L-BFGS、FISTA 重启或调整步数均未获批，不进入 R12。阶段清单中的建议不改变签署合同。

## §2.6 E1 勘误与权限

[阶段清单](../WAITING_A400_STATUS_AND_RESUME.md) §2 表中 **1.7B R** 命中数 `172` 为笔误。[E1 JSON](../DEV50_EXPLORATORY_E1_PILOT.json) 的 `readers["1.7B"].metrics.R` 给出 **179 / 900**，`ba18 = 0.198889`，`ll = 3.2288`。五折 P−R 净命中合计 `−9 − 4 − 4 − 2 − 12 = −31`，故 `R = 148 − (−31) = 179`。仅在此勘误，保留原件。

E1（`EXPLORATORY_DEV50_ONLY_PRE_A400`）维持 **`NO_GO`**、`promotes_primary = false`。不得据此改选主臂、改变 R12 主终点或放宽六项门槛。E1 与 smoke 的独立执行许可凭据在本次材料中未核验，不补签。**E2 未获批准，不启动。** 本审阅不授权训练或开分。
