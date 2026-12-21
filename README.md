# Rattle-LoRA & Rattle-100

**Hugging Face Weights (`PBloom`):** https://huggingface.co/PBloom/rattle-lora-qwen3.5-9b · **License:** [`MITNC-1.0`](LICENSE) (*MIT + No Claude*)

A compact (`165.17 MB` BF16, `r=32, alpha=64`) text-only PEFT LoRA adapter that teaches `Qwen/Qwen3.5-9B` [Anthropic's Rattle](https://github.com/anthropics/rattle) (a formally verified Rust-like systems language) and AnTT (its cubical dependent type theory proof assistant), evaluated on **Rattle-100** — a 100-problem, compiler- and proof-verified benchmark with strict anti-cheat auditing and matched **Python-100** / **Rust-100** cross-language ceilings.

## Cross-Language & Rattle-LoRA v2 Scoreboard (`Qwen/Qwen3.5-9B`)

Every candidate is evaluated on the **exact same 100 problems** (`35` Easy, `40` Medium, `25` Hard) against real compilers (`python3`, `rustc`, and self-hosted `rattle`), hidden x86-64 I/O test harnesses, and full `rattle theorem` AnTT verification. On Rattle-100, any use of `#![dialect(Rust)]`, `unsafe`, `axiom`, `sorry`, `admit`, proof holes (`?`), or contract tampering receives a strict `0.0` score before invoking the compiler.

| Model / Regime | Language | Prompt Tok | Avg Lat | Cheat | Compile@1 | Pass@1 I/O | Verified@1 | Compile@4 | Pass@4 I/O | Verified@4 | E / M / H Pass@1 I/O |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Stock Base (No Think)** | Python 3 | 174 | 0.05s | — | 100.0% | 92.0% | — | 100.0% | 96.0% | — | 100.0 / 92.5 / 80.0 |
| **Stock Base (Think)** | Python 3 | 172 | 0.21s | — | 100.0% | 92.0% | — | — | — | — | 100.0 / 95.0 / 76.0 |
| **Stock Base (No Think)** | Rust | 191 | 0.10s | — | 87.0% | 71.0% | — | 96.0% | 88.0% | — | 88.6 / 70.0 / 48.0 |
| **Stock Base (Think)** | Rust | 189 | 0.19s | — | 89.0% | 74.0% | — | — | — | — | 85.7 / 75.0 / 56.0 |
| **Arm 1: Base Zero-Shot** | Rattle | 429 | 0.35s | 43.0% | 8.0% | 8.0% | 0.0% | 15.0% | 12.0% | 0.0% | 20.0 / 2.5 / 0.0 |
| **Arm 2: Base + Steel-Man Docs** | Rattle | 15,540 | 0.41s | 42.0% | 19.0% | 16.0% | 2.0% | 36.0% | 30.0% | 1.0% | 22.9 / 17.5 / 4.0 |
| **Arm 2b: Base + Docs + Think** | Rattle | 15,538 | 0.72s | 37.0% | 26.0% | 21.0% | 0.0% | — | — | — | 28.6 / 25.0 / 4.0 |
| **v1: Rattle-LoRA (`r=16`, SFT)** | Rattle | 429 | 0.20s | 0.0% | 85.0% | 50.0% | 6.0% | 94.0% | 65.0% | 6.0% | 71.4 / 50.0 / 20.0 |
| **v1: Rattle-LoRA (`r=16`, SFT+GRPO)** | Rattle | 429 | 0.21s | 0.0% | 88.0% | 50.0% | 6.0% | — | — | — | 74.3 / 47.5 / 20.0 |
| **v2 Mid-Check: SFT+Repair (Fast)** | Rattle | 429 | 0.18s | 1.0% | 81.0% | 49.0% | 6.0% | — | — | — | 82.9 / 45.0 / 8.0 |
| **v2 Mid-Check: SFT+Repair (Think)** | Rattle | 427 | 0.21s | 1.0% | 80.0% | 49.0% | 7.0% | — | — | — | 65.7 / 50.0 / 24.0 |
| **v2: Rattle-LoRA (`r=32`, Fast)** | Rattle | **429** | **0.18s** | 1.0% | 86.0% | **54.0%** | 8.0% | 95.0% | 65.0% | 11.0% | **77.1** / **55.0** / 20.0 |
| **v2: Rattle-LoRA (`r=32`, Think)** | Rattle | **427** | 0.29s | **0.0%** | 83.0% | 52.0% | **9.0%** | **99.0%** | **80.0%** | **17.0%** | 74.3 / 52.5 / 20.0 |
| **v2: Agentic 3-Turn `Repair@3`** | Rattle | 427+diag | 3 turns | **0.0%** | **91.0%** | **62.0%** | **12.0%** | — | — | — | **88.6** / **62.5** / **24.0** |

### Agentic 3-Turn Compiler-Feedback Repair (`v2_grpo_repair3`, `T = 0.0`, Zero Hidden I/O Leakage)

Starting from Turn 1 (`v2_grpo_think`, greedy `T = 0.0`), any problem not yet formally verified receives ONLY real `rattle` compiler or `rattle theorem` AnTT stderr diagnostics (or a generic `"hidden I/O test failed"` notice with **zero** test inputs/outputs revealed) for Turn 2 and Turn 3:

| Turn | Cumulative Compile | Cumulative Pass I/O | Cumulative Verified (AnTT) | E / M / H Pass I/O | E / M / H Verified (AnTT) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Turn 1** | 83.0% | 52.0% | 9.0% | 74.3% / 52.5% / 20.0% | 22.9% / 2.5% / 0.0% |
| **Turn 2** | 90.0% (+7.0) | 60.0% (+8.0) | 10.0% (+1.0) | 85.7% / 62.5% / 20.0% | 25.7% / 2.5% / 0.0% |
| **Turn 3** | **91.0% (+8.0)** | **62.0% (+10.0)** | **12.0% (+3.0)** | **88.6% / 62.5% / 24.0%** | **28.6% / 5.0% / 0.0%** |

### Key Takeaways & Honest Analysis

1. **Closing the gap with native Rust using 36× fewer prompt tokens:** Stock `Qwen/Qwen3.5-9B` achieves `71.0%` (`88.0%` Pass@4) in native Rust after trillions of pretraining tokens, versus just `8.0%` zero-shot (`16.0%–21.0%` with 15.5K-token official docs) in Rattle. With **0 Rattle docs in context** (`427–429` prompt tokens), **Rattle-LoRA v2** reaches **`54.0%` Pass@1 I/O** (Fast), **`99.0%` Compile@4** (beating Rust's `96.0%` Compile@4!), **`80.0%` Pass@4 I/O** (within `8 pts` of native Rust's `88.0%` Pass@4 and `+15.0 pts` over v1), and **`62.0%` Pass@1 I/O** via 3-turn compiler-feedback repair (matching Rust's `88.6%` Easy I/O!).
2. **2×–2.8× jump in formal AnTT proof verification across Easy, Medium, and Hard:** Proof-boosted online GRPO (`+0.20` compile / `+0.40` I/O / `+0.40` AnTT verification) plus real-stderr repair training lifted `Verified@1` from `6.0% → 9.0%` (`1.5×`, proving loop-based `tribonacci`, `is_sorted`, and Medium `longest_consecutive_run`), `Repair@3` verification to **`12.0%`** (`2.0×` v1, repairing `count_occurrences`, `reverse_bits_u32`, and Medium `rotate_slice_right`), and `Verified@4` to **`17.0%`** (`2.83×` v1, `8.5×` Steel-Man Docs, verifying `31.4%` Easy / `12.5%` Medium / `4.0%` Hard!).
3. **Strong compiler-in-the-loop online GRPO learning on strictly unseen families:** Across 5 online rounds (`3,072` live `rattle` + `rattle theorem --trial`-graded rollouts across `224` strictly held-out `grpo_unseen` tasks), GRPO lifted hardest-curriculum unseen rollout performance from Round 4 (`86.2%` compile / `42.5%` I/O / `7.0%` verified / `0.3706` reward) to Round 5 (**`91.9%` compile / `61.6%` I/O / `16.6%` verified / `0.4962` reward**), while lifting Rattle-100 `Pass@1 I/O` from `49.0% → 54.0%` (`+5.0 pts`) and `Verified@1` from `7.0% → 9.0%` (`+2.0 pts`).
4. **Honest remaining bottleneck:** Single-turn `Verified@1` (`9.0%`) and `Repair@3` (`12.0%`) still lag `Pass@1 I/O` (`54%–62%`) on multi-loop Medium/Hard algorithms because proving complex array/DP invariants requires synthesizing problem-specific AnTT helper lemmas beyond the default tactic ruleset. Scaling interactive AnTT tactic-level feedback and multi-lemma proof data is the next frontier.

## Benchmark & Dataset Integrity (Zero Leakage)

All benchmark and training tasks are verified end-to-end on the self-hosted `anthropics/rattle` toolchain (commit `3237c1496bb7`, Stage 4 == Stage 5 byte-for-byte identical):

- **`data/rattle100_eval.jsonl` (`100` problems: `35` Easy, `40` Medium, `25` Hard):** **100/100 (100.0%)** gold solutions pass anti-cheat audit, unproved compilation, hidden x86-64 I/O tests, and full `rattle theorem` verification. **Never used during SFT, repair mining, or GRPO.**
- **`data/python100_eval.jsonl` & `data/rust100_eval.jsonl` (`100` matched problems each):** **100/100** Python and **100/100** Rust gold references pass native execution.
- **`data/rattle_train_v2.jsonl` (`560` problems across `20` algorithmic families: `140` Easy, `336` Medium, `84` Hard):** **560/560 (100.0%)** gold solutions pass anti-cheat, compilation, hidden I/O, and `rattle theorem --trial` verification, with **0** slug, signature, or 5-gram description overlap with `Rattle-100` and **0** trivial `⊤` contracts:
  - **Stage 1 Dual-Mode SFT (`2,569` examples):** `1,561` `data/sft_rattle.jsonl` rows (`enable_thinking=False`) + `336` `split == "sft_algo"` tasks (`12` families: `2×` thinking with `gold_reasoning_plan` = `672`, `1×` fast = `336`).
  - **Stage 1.5 + 1.75 Compiler-Error Repair Polish (`sft_algo` ONLY):** On-policy rollouts + `282` live-compiled real-stderr perturbed `sft_algo` repair pairs across 7 failure classes (`drop_measure`, `wrong_level_args`, `wrong_loop_field`, `wrong_now_field`, `missing_prelude_import`, `weak_default_tactic`, `missing_mut_rt`) + balanced refresh.
  - **Stage 2 Online GRPO (`224` strictly unseen tasks):** `8` completely held-out families (`split == "grpo_unseen"`: `rl_bitfield`, `rl_fold`, `rl_fsm`, `rl_pred`, `rl2_twoptr`, `rl2_dp2d_roll`, `rl2_greedy`, `rl2_graph`) never seen in SFT or repair data.

## Adapter Architecture & Forgetting Audit (`v2`)

- **Base model:** `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, BF16)
- **LoRA config:** `r = 32`, `lora_alpha = 64`, `lora_dropout = 0.05` (disabled during GRPO), `bias = "none"`, targeting all `248` text-backbone linear layers (GDN `in_proj_*`/`out_proj`, full attention `q/k/v/o_proj`, SwiGLU MLP `gate/up/down_proj`).
- **Strict isolation:** `86,556,672` trainable parameters (`0.9115%`), **0** vision tower, multimodal projector, MTP, embedding, or `lm_head` parameters touched (`496` BF16 tensors, `165.17 MB`).

| 50-Task Forgetting Suite | Python Coding (25) | Instruction Following (25) | Overall (50) | Delta vs. Base |
| :--- | :---: | :---: | :---: | :---: |
| **Base `Qwen/Qwen3.5-9B`** | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | — |
| **+ Rattle-LoRA v1 (plugged in)** | 24/25 (96.0%) | 22/25 (88.0%) | 92.0% | -4.0% |
| **+ Rattle-LoRA v2 (plugged in)** | 24/25 (96.0%) | **23/25 (92.0%)** | **94.0%** | **-2.0%** |
| **+ Rattle-LoRA v2 (unplugged)** | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | **0.0%** |

## Reproducing the Pipeline

### 1. Local CPU Unit Tests
```bash
uv run --with pytest pytest -q
```

### 2. Bootstrap Standalone Rattle + AnTT Toolchain on Modal CPU
```bash
uv run --with modal modal run scripts/bootstrap_rattle_modal.py
```

### 3. Verify All Benchmark & Training Gold References
```bash
uv run --with modal modal run scripts/verify_rattle100_modal.py
uv run --with modal modal run scripts/verify_train_v2_modal.py
```

### 4. Evaluate Cross-Language Ceilings (`Python-100` & `Rust-100`) on 1× Modal B200
```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run scripts/eval_cross_lang_b200.py
```

### 5. Train & Evaluate `Rattle-LoRA v2` (Dual-Mode SFT + Repair Boost + 5-Round GRPO + `Repair@3`)
```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run scripts/train_rattle_lora_v2_b200.py --stage all
```

### Compute Cost Summary (Actual Measured Spend)
- **Phase 1 (Bootstrap + Rattle-100 + v1 `r=16` Shootout):** `$25.24` (`$9.14` toolchain bootstrap + `$0.07` verify + `$16.03` B200)
- **Phase 2 (Cross-Language Ceilings + `train_v2` 560/560 Verify + v2 `r=32` SFT/Repair/5-Round GRPO/Full Eval/`Repair@3`/Forgetting):** **`$14.08`** (`$0.53` cross-lang B200 + `$0.12` CPU verify + `$13.43` B200 v2 pipeline)

## Repository Layout

- `artifacts/rattle-lora-qwen3.5-9b/` — Flagship Hugging Face PEFT LoRA adapter (`v2`, `r=32, alpha=64`, `165.17 MB` BF16; weights gitignored via `*.safetensors`)
- `artifacts/rattle-lora-v2-qwen3.5-9b/` — Versioned `v2` PEFT LoRA adapter directory
- `data/` — `rattle100_eval.jsonl`, `python100_eval.jsonl`, `rust100_eval.jsonl`, `rattle_train_v2.jsonl` (560 tasks), `rattle_train_rl.jsonl` (280 v1 tasks), `sft_rattle.jsonl` (1,561 repo tasks)
- `prompts/steelman_rattle_prompt.md` — Full official Anthropic Rattle & AnTT skill prompt used in Arm 2
- `scripts/` — `bootstrap_rattle_modal.py`, `verify_rattle100_modal.py`, `verify_train_v2_modal.py`, `eval_cross_lang_b200.py`, `run_rattle_lora_b200.py` (v1), `train_rattle_lora_v2_b200.py` (v2)
- `src/rattle_lora/` — Anti-cheat linter, parser, parallel compiler/verifier runner, cross-language evaluator, and dataset builders
- `results/` — Verbatim JSON reports (`bootstrap_report.json`, `benchmark_verification.json`, `train_v2_verification.json`, `cross_lang_results.json`, `rattle_lora_results.json`, `rattle_lora_v2_results.json`)
- `tests/` — Fast CPU unit test suite (51 tests)

## License

**MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream excerpts from `anthropics/rattle` (in `prompts/steelman_rattle_prompt.md` and `data/sft_rattle.jsonl`) remain under their original Apache-2.0 license.
