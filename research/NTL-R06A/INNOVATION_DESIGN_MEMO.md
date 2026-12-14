# NTL-R06A Innovation Research Design Memo (GPT-6.2 Astra High)

> Source: `ntl-r06a-astra-innovation` (`thread_id: 01a25bdd-52c4-7d72-bce2-80055f7604c3`, read-only audit of `RESEARCH_AND_HYPOTHESES.md`, `schema.py`, `run_b03_r06.py`, `m7c1_shared_trunk.py`, `modernbert_r06_summary.json`, `stress_label_noise_summary.json`).
> All metrics/gates below are pre-registered Dev-50 design decisions (`900` rows / `50` prompts, `3,953` train rows/fold, `r06_split_sha256=2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`).

---

## 1. Shared Experimental & Class-Mass Contract
- **5 frozen outer folds**: `720` official + `3,233` admitted `P1+P2` = `3,953` train rows/fold; `180` val rows/fold.
- **Exact FP64 Class/Source Mass**: `M = N / 18`. Official row weight `2M / (3 * n_ok)`; external row `i` weight `(M / 3) * a_i / sum_{external,k} a_j` (`M7C-2` uses `a_P1 = a_P2 = 1`; `E4`/`E5` use `H4` `a_P1 = 1, a_P2 = 0.5`). Optimize `sum_i w_i L_i / U` where `U` is the actual accumulated update passage count (never dividing by per-microbatch weight sum).
- **Seed & Bootstrap**: Seed `20261210 + fold`, deterministic uniform permutation per epoch, fixed final checkpoint, `2,000` whole-prompt bootstrap draws (`seed=20261207`).

---

## 2. Innovation 1 — `M7C-2`: Discriminatively-Trained Shared-Trunk Generative Attribution
- **Backbone & Adapter**: `Qwen/Qwen3-1.7B-Base` (`28` blocks, `H=2048`, `Dv=1024`, `V=151936`). Freeze embeddings, blocks `0..26`, final norm, and `lm_head`. Final block `v_proj` only, rank `r=4`, `alpha=4`, shared `A [4,2048]`, family means `B [6,1024,4]`, orthonormal Helmert family contrasts `C_f [n_f-1,1024,4]` (`81,920` trainable FP32 scalars).
- **Registered Sequence Window**: Raw text, special tokens off, first `127` content tokens + 1 fixed left EOS context, right-padded to `T=128`; score content tokens only (`L_i` tokens). Sequence score `S_{ik} = sum_t (z_{ikt,target} - logsumexp_v z_{iktv}) / L_i`.
- **Objective**: `tau = 0.05`, `lambda = 0.05`, `beta_f = 0.01`, `beta_Delta = 0.04`:
  - Weighted mean of `-log softmax((S_i - mean_k S_{ik}) / tau)_y - lambda * S_{iy}` + `beta_f * mean(B^2) + beta_Delta * mean(Delta_B^2)`.
  - `AdamW(lr=1e-3, betas=(0.9,0.999), eps=1e-8, wd=0.0)`, global grad clip `1.0`, `1` epoch (`124` updates: `7` warmup + cosine decay, physical batch `8`, accum `4`, effective batch `32`).
- **Exact Streamed Backward (Avoids 11.2 GB Dense Logits)**:
  1. Run frozen blocks `0..26` ONCE per physical batch under `no_grad`, saving detached `[8,128,2048]` hidden states + causal mask/rotary/position tensors.
  2. For condition groups of size `c=3` (no graph), run final block + norm, then position tiles of `J=32`: compute full-vocab logits in FP32, store `g_{ikt} = (W_{target} - p_{ikt} W) / L_i` in FP32 `[b,18,T-1,H]` (`~0.15 GB`) & accumulate `S_{ik}`; discard vocab tiles immediately.
  3. Form exact outer gradient `d_{ik} = (w_i / U) * ((softmax(S_i / tau)_k - 1[k=y]) / tau - lambda * 1[k=y])`.
  4. Replay final block + norm per group of 3 conditions with autograd enabled, injecting upstream gradient `d_{ik} * g_{ikt}` at final norm output and releasing graph after each group!
- **Pre-Flight Verification & Resource Gates**:
  - Dense vs streamed FP32 parity on `b=2, T=9` padded fixture with nonzero `B, C` and singleton target (`TF32` off): `atol=1e-5, rtol=1e-4`; family contrast sums `< 1e-6`; `bf16` streamed vs dense `max_err < 0.005` nats/token.
  - Dedicated `L40S` whole-device & reserved peak `< 36 GB`; 20-update timing check projecting 5 folds `< 2,700s` (with matched `v`-only rank-4 MLE control on the identical 127-token 1-epoch budget for clean loss attribution!).
- **Falsification Gate**: Fixed `0.8 B03 + 0.2 softmax(S / 0.05)` must gain `>= +0.0100 BA` (`Delta LL <= 0`) vs `B03`, AND `>= +0.0050 BA` (`Delta LL <= 0`) vs `0.8 B03 + 0.2 M7C1`, AND beat the matched MLE control!

---

## 3. Innovation 2 — `E4`: Hierarchical Factored Family-then-Sibling + Margin Architecture
- **Backbone**: `ModernBERT-large` (`H=1024`), `6` canonical families (`anthropic=5, google=4, zai=2, openai=5, moonshot=1, qwen=1`).
- **Architecture**: `h = LayerNorm_FP32(cls)` + dropout `0.1`; `a = W_f h + b_f` (`[6,1024]`, init `b_f = log n_f`); non-singleton heads `s_f = W_{s,f} h + b_{s,f}` (`[n_f, 1024]`). Joint log prob `log P_k = logsoftmax(a)_f + logsoftmax(s_f)_k` (singletons use `0.0` conditional log prob).
- **Sibling Margin Loss**: Targeting the weak triples `Gemini Flash (3.6/3.7/3.8)` and `GPT-5.6 (Luna/Sol/Terra)`:
  `m_i = 0.5 * sum_{j in R_y} max(0, 0.30 + s_j - s_y)` else `0`; row loss `-log P_y + 0.20 * m_i` weighted by **`H4`** (`a_P1=1, a_P2=0.5`, `2:1` official:external).
- **Recipe**: `max_length=384`, `microbatch=8 × accum=4`, `4` epochs (`496` updates), backbone `lr=3e-5`, heads `lr=3e-4`, `wd=0.01`, `10%` linear warmup + linear decay; match against `E1b` flat `H4` (and `margin=0` factored CE ablation if needed).
- **Falsification Gate**: Mean gain on the two weak triples `>= +0.030` (neither declining), pooled `ΔBA >= +0.005`, `ΔLL <= 0`.

---

## 4. Innovation 3 — `E5`: Multi-Layer Span-Attention Pooling + Gated `M7B` UID Trajectory Fusion
- **Representation**: Last 4 transformer block outputs of `ModernBERT-large`, learned FP32 softmax scalar mix -> exclude padding/specials -> divide passage into `8` contiguous spans `s = floor(8j / L)` -> hierarchical within-span + cross-span (`+ E_s`) tanh-attention pooling (`W[128,1024], v[128]`) -> `h_i [1024]`.
- **Fold-Safe UID Branch**: Validate `m7b_uid_features.parquet` by exact ID & text SHA-256; compute fold-local unweighted FP64 `mu, sigma` on train rows only -> `z = clip((u - mu)/sigma, -5, 5)` -> `q = GELU(W_u z + b_u)` (`R^64`) -> zero-init FiLM `[gamma, delta] = W_d q + b_d` (`R^2048`) -> zero-init gate `g = sigmoid(w_q^T q + w_h^T h_bar - 2)` -> `h_bar + g * (0.25 * tanh(gamma) * h_bar + delta)` -> linear `[18, 1024]` + `H4` CE.
- **Cold-Start**: `(id, text, precomputed_uid_60) -> 18 canonical probabilities` (`FP32` batch-1 `< 1e-4`, `0` mismatch).
- **Falsification Gate**: Beat text-only pooling control (`ΔLL <= -0.015, ΔBA >= 0`) AND flat `H4` (`ΔBA >= +0.005, ΔLL <= 0`).

---

## 5. Seven-Group Entropic Log-Pool & Zero-Leakage Nested Cross-Fitting Contract
- **Groups (`7`)**: `G1` B03; `G2` ModernBERT family (`base, large, H4, E4, E5`); `G3` DeBERTa-large; `G4` Qwen3-4B-LoRA; `G5` M7B-90; `G6` M7C-0 byte `C0`; `G7` M7C-1 & M7C-2.
- **Fixed Prior**: `L_{igk} = mean_{m in g} log p_{imk}`, `pi_{ik} = softmax_k(sum_g w_g L_{igk})` with `w_g = 1/G` (zero outer-fold leakage!).
- **Strict Nested Meta-Fit**: Only valid when all members' meta-training predictions come from **30-prompt inner fits** (NOT slicing 900-row outer OOFs!). Optimize `mean_prompt LL + 0.10 * sum_g w_g log(G * w_g)` subject to `sum w = 1, w >= 0, sum w^2 <= 1/3` (guaranteeing effective groups `>= 3`) via FP64 SLSQP. Any global-OOF-sliced stack must be explicitly tagged as an exploratory upper-bound diagnostic rather than zero-leakage nested evidence!
