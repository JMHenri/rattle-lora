# Rattle-LoRA & Rattle-100

A compact (`82.6 MB` BF16) PEFT LoRA adapter that teaches `Qwen/Qwen3.5-9B` [Anthropic's Rattle](https://github.com/anthropics/rattle) (a formally verified Rust-like systems language) and AnTT (its cubical dependent type theory proof assistant), evaluated on **Rattle-100** — a 100-problem, compiler- and proof-verified benchmark with strict anti-cheat auditing.

## Key Results on Rattle-100 (`Qwen/Qwen3.5-9B`)

Every candidate is evaluated single-turn (`T = 0.0` greedy for `@1`; `T = 0.6` for `@4`) against the real self-hosted `rattle` compiler, hidden x86-64 I/O test binaries, and full `rattle theorem` AnTT verification. Any use of `#![dialect(Rust)]`, `unsafe`, `axiom`, `sorry`, `admit`, proof holes (`?`), or contract tampering receives a strict `0.0` score before invoking the compiler.

| Arm | Prompt Tokens | Avg Latency | Cheat Rate | Compile@1 | Pass@1 I/O | Verified@1 | E / M / H Compile@1 | E / M / H Pass@1 I/O | E / M / H Verified@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Arm 1: Base Zero-Shot** | 429 | 0.35s | 43.0% | 8.0% | 8.0% | 0.0% | 20.0% / 2.5% / 0.0% | 20.0% / 2.5% / 0.0% | 0.0% / 0.0% / 0.0% |
| **Arm 2: Base + Steel-Man Docs** | 15,540 | 0.41s | 42.0% | 19.0% | 16.0% | 2.0% | 25.7% / 20.0% / 8.0% | 22.9% / 17.5% / 4.0% | 2.9% / 2.5% / 0.0% |
| **Arm 2b: Base + Docs + Thinking (4096 tok)** | 15,538 | 0.72s | 37.0% | 26.0% | 21.0% | 0.0% | 31.4% / 35.0% / 4.0% | 28.6% / 25.0% / 4.0% | 0.0% / 0.0% / 0.0% |
| **Arm 3: Rattle-LoRA (SFT)** | 429 | 0.20s | **0.0%** | 85.0% | **50.0%** | **6.0%** | 85.7% / 92.5% / 72.0% | 71.4% / 50.0% / 20.0% | 17.1% / 0.0% / 0.0% |
| **Arm 4: Rattle-LoRA (SFT + GRPO)** | **429** | **0.21s** | **0.0%** | **88.0%** | **50.0%** | **6.0%** | **88.6%** / 90.0% / **84.0%** | **74.3%** / 47.5% / **20.0%** | **17.1%** / 0.0% / 0.0% |

Additional `Pass@4` (`T = 0.6`) measurements:
- **Arm 1 (`base_zeroshot`)**: `Compile@4 = 15.0%`, `Pass@4 I/O = 12.0%`, `Verified@4 = 0.0%`
- **Arm 2 (`base_steelman_docs`)**: `Compile@4 = 36.0%`, `Pass@4 I/O = 30.0%`, `Verified@4 = 1.0%`
- **Arm 3 (`lora_sft`)**: `Compile@4 = 94.0%`, `Pass@4 I/O = 65.0%`, `Verified@4 = 6.0%`

### Takeaways & Honest Analysis

1. **Massive single-turn Rattle skill with 36× fewer prompt tokens:** With zero Rattle documentation in context (`429` vs `15,540` prompt tokens), `Rattle-LoRA (SFT + GRPO)` lifts `Compile@1` from `8.0% → 88.0%` (`+80.0 pts`; `4.6×` higher than the 15.5K-token Steel-Man Docs baseline), `Pass@1 I/O` from `8.0% → 50.0%` (`3.1×` Steel-Man Docs), `Verified@1` from `0.0% → 6.0%` (`3.0×` Steel-Man Docs), cuts generation latency roughly in half (`0.21s` vs `0.41s`), and eliminates contract tampering / cheat attempts (`43.0% → 0.0%`).
2. **Compiler-in-the-loop GRPO improves out-of-distribution compilation & Hard-tier syntax:** Across 3 online rounds (`2,016` live compiler- and `rattle theorem --trial`-graded rollouts across 168 strictly unseen RL tasks; 36/36 zero-abort gradient steps), GRPO raised unseen RL rollout verification from `53.6% → 56.8%` (and `31.2%` on the hardest-84 curriculum round) and lifted Rattle-100 `Compile@1` from `85.0% → 88.0%`, Hard `Compile@1` from `72.0% → 84.0%` (`+12.0 pts`), and Easy `Pass@1 I/O` from `71.4% → 74.3%`.
3. **Why single-turn `Verified@1` remains hard on Medium/Hard:** On 44/100 Rattle-100 problems — including 19 Medium algorithms (e.g., `knapsack_01`, `longest_common_subseq_len`, `trapping_rain_water`, `sliding_window_max`, `kth_largest_element`) and 5 Hard algorithms (`maximal_square_area`, `z_function_max`, `varint_encode_u64`, `hex_encode_bytes`, `hex_decode_bytes`) — `Rattle-LoRA` writes valid, compiling, I/O-passing plain Rattle code, yet single-turn `proofs/Invariants.antt` fails `rattle theorem` due to exact compiler-synthesized loop-record field names (e.g. `loop-row-measure`, `loop-col-measure`, `loop-i` vs `i-end`) or multi-loop AnTT tactics. Multi-turn compiler-feedback repair (feeding `rattle theorem` diagnostics back to the model) is the natural next step to unlock Medium/Hard verification.

## Benchmark & Dataset Integrity (Zero Leakage)

All 380 benchmark and RL tasks were verified end-to-end on the self-hosted `anthropics/rattle` toolchain (commit `3237c1496bb7`, Stage 4 == Stage 5 byte-for-byte identical):

- **`data/rattle100_eval.jsonl` (`100` problems: `35` Easy, `40` Medium, `25` Hard):** **100/100 (100.0%)** gold solutions pass anti-cheat audit, unproved compilation, hidden x86-64 I/O tests, and full `rattle theorem` verification. **Never used during SFT or GRPO.**
- **`data/rattle_train_rl.jsonl` (`280` problems: `140` Easy, `140` Medium, 10 categories × 28):** **280/280 (100.0%)** gold solutions pass anti-cheat, compilation, hidden I/O, and `rattle theorem --trial` verification. Verified strictly disjoint from `Rattle-100` (`0` slug overlap, `0` signature overlap, `0` description 5-gram overlap).
- **Negative controls:** **5/5** intentionally buggy solutions compile cleanly, fail hidden I/O (`0/5`), and are rejected by `rattle theorem` (`0/5`).
- **Disjoint SFT vs. GRPO split:**
  - **Stage B SFT (`1,785` examples):** `1,561` single-file examples extracted from `anthropics/rattle` (`data/sft_rattle.jsonl`) + `112` tasks from 4 format-bridge categories (`rl_affine`, `rl_filter`, `rl_window`, `rl_vecop`, upsampled `2×` = `224`).
  - **Stage C Online GRPO (`168` strictly unseen tasks):** 6 completely held-out categories (`rl_bitfield`, `rl_fold`, `rl_fsm`, `rl_poly`, `rl_pred`, `rl_table`) never seen during SFT.

## Adapter Architecture & Forgetting Audit

- **Base model:** `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, BF16)
- **LoRA config:** `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05` (disabled during GRPO), `bias = "none"`, targeting all `248` text-backbone linear layers (GDN `in_proj_*`/`out_proj`, full attention `q/k/v/o_proj`, SwiGLU MLP `gate/up/down_proj`).
- **Strict isolation:** `43,278,336` trainable parameters (`0.4578%`), **0** vision tower, multimodal projector, MTP, embedding, or `lm_head` parameters touched (`496` BF16 tensors, `82.62 MB`).

| 50-Task Forgetting Suite | Python Coding (25) | Instruction Following (25) | Overall (50) | Delta vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **Base `Qwen/Qwen3.5-9B`** | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | — |
| **+ Rattle-LoRA (plugged in)** | 24/25 (96.0%) | 22/25 (88.0%) | 92.0% | -4.0% |
| **+ Rattle-LoRA (unplugged)** | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | **0.0%** |

## Reproducing the Pipeline

### 1. Local CPU Unit Tests
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Bootstrap Standalone Rattle + AnTT Toolchain on Modal CPU
```bash
uv run --with modal modal run scripts/bootstrap_rattle_modal.py
```

### 3. Verify All 380 Gold References (`Rattle-100` + `Rattle-Train-RL`)
```bash
uv run --with modal modal run scripts/verify_rattle100_modal.py
```

### 4. Run the Full 4-Arm `Qwen/Qwen3.5-9B` Shootout on 1× Modal B200
```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run scripts/run_rattle_lora_b200.py --stage all
```

### Compute Cost Summary (Actual Measured Spend)
- Modal CPU 6-stage `rattle` + `antt` + stdlib bootstrap: `$9.14`
- Modal CPU `380/380` benchmark verification + negative controls: `$0.07`
- Modal 1× B200 GPU shootout (baselines + SFT + GRPO + forgetting, `9,231s` cumulative @ `$6.25/hr`): `$16.03`
- **Total end-to-end project compute:** **`$25.24`**

## Repository Layout

- `artifacts/rattle-lora-qwen3.5-9b/` — Ready-to-upload Hugging Face PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, `README.md`)
- `data/` — `rattle100_eval.jsonl` (100 eval tasks), `rattle_train_rl.jsonl` (280 disjoint RL tasks), `sft_rattle.jsonl` (1,561 repo SFT tasks)
- `prompts/steelman_rattle_prompt.md` — Full official Anthropic Rattle & AnTT skill prompt used in Arm 2
- `scripts/` — `bootstrap_rattle_modal.py`, `verify_rattle100_modal.py`, `run_rattle_lora_b200.py`
- `src/rattle_lora/` — Anti-cheat linter, parser, parallel compiler/verifier runner, and dataset builders
- `results/` — Verbatim JSON reports (`bootstrap_report.json`, `benchmark_verification.json`, `rattle_lora_results.json`)
- `tests/` — Fast CPU unit test suite (31 tests)

## License

Apache-2.0
