---
base_model: Qwen/Qwen3.5-9B
library_name: peft
license: other
license_name: mitnc-1.0
license_link: LICENSE
language:
  - en
pipeline_tag: text-generation
tags:
  - rattle
  - antt
  - formal-verification
  - lora
  - code
  - grpo
  - qwen3_5
  - mitnc-1.0
---

# Rattle-LoRA v2 (`Qwen/Qwen3.5-9B`)

**Code & Benchmarks (`Rattle-100`, `Python-100`, `Rust-100`):** https://github.com/JMHenri/rattle-lora · **License:** [`MITNC-1.0`](LICENSE) (*MIT + No Claude*)

A `165.17 MB` (BF16) text-backbone PEFT LoRA adapter (`r=32`, `alpha=64`) trained via Dual-Mode Thinking + Fast SFT, Real-Stderr Compiler-Error Repair Polish, and 5-Round Online Compiler-in-the-Loop DAPO-GRPO to write plain [Rattle](https://github.com/anthropics/rattle) (`.rt`) code with formal contracts (`requires`/`ensures`/`#[total]`) and AnTT (`.antt`) loop invariants and proofs — with **zero** Rattle documentation needed in the prompt.

## Quick Usage (`peft`)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-9B"
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    base_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, "PBloom/rattle-lora-qwen3.5-9b")
```

> **Dual-Mode Support:** Works cleanly in both **Fast Mode** (`enable_thinking=False`, highest single-turn `Pass@1 I/O = 54.0%`, `0.18s` avg latency) and **Thinking Mode** (`enable_thinking=True`, highest `Verified@1 = 9.0%`, `Pass@4 I/O = 80.0%`, `Verified@4 = 17.0%`, and `Repair@3 = 62.0% I/O / 12.0% Verified`). Unplugging the adapter (`model.disable_adapter()`) restores exact `0.0%`-delta stock `Qwen/Qwen3.5-9B` behavior.

## Evaluation Results on Rattle-100 (+ Native Python / Rust Ceilings)

Evaluated on **Rattle-100** (`35` Easy, `40` Medium, `25` Hard; 100% disjoint from all training data) using the real self-hosted `rattle` compiler, hidden x86-64 I/O tests, full `rattle theorem` AnTT verification, and strict anti-cheat auditing (blocking `#![dialect(Rust)]`, `unsafe`, `axiom`, `sorry`, `admit`, `?` holes, and contract tampering).

| Model / Regime | Prompt Tok | Avg Lat | Cheat | Compile@1 | Pass@1 I/O | Verified@1 | Compile@4 | Pass@4 I/O | Verified@4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `Qwen/Qwen3.5-9B` (Python 3, No Think) | 174 | 0.05s | — | 100.0% | 92.0% | — | 100.0% | 96.0% | — |
| Stock `Qwen/Qwen3.5-9B` (Rust, No Think / Think) | 191 | 0.10s | — | 87.0% / 89.0% | 71.0% / 74.0% | — | 96.0% | 88.0% | — |
| Base `Qwen/Qwen3.5-9B` Zero-Shot (Rattle) | 429 | 0.35s | 43.0% | 8.0% | 8.0% | 0.0% | 15.0% | 12.0% | 0.0% |
| Base + Full Anthropic Rattle Docs (No Think / Think) | 15,540 | 0.41s | 42.0% | 19.0% / 26.0% | 16.0% / 21.0% | 2.0% / 0.0% | 36.0% | 30.0% | 1.0% |
| Rattle-LoRA v1 (`r=16`, SFT + GRPO) | 429 | 0.21s | 0.0% | 88.0% | 50.0% | 6.0% | 94.0%* | 65.0%* | 6.0%* |
| **Rattle-LoRA v2 (`r=32`, Fast / `enable_thinking=False`)** | **429** | **0.18s** | 1.0% | 86.0% | **54.0%** | 8.0% | 95.0% | 65.0% | 11.0% |
| **Rattle-LoRA v2 (`r=32`, Think / `enable_thinking=True`)** | **427** | 0.29s | **0.0%** | 83.0% | 52.0% | **9.0%** | **99.0%** | **80.0%** | **17.0%** |
| **Rattle-LoRA v2 Agentic 3-Turn `Repair@3` (`T=0.0`)** | 427+diag | 3 turns | **0.0%** | **91.0%** | **62.0%** | **12.0%** | — | — | — |

*\*v1 Pass@4 metrics measured on `v1 lora_sft`.*

## Training Details

- **Architecture:** Text-only LoRA (`r = 32`, `lora_alpha = 64`, `bias = "none"`) across all `248` text-backbone linear projections (`q/k/v/o_proj`, `in_proj_a/b/qkv/z`, `out_proj`, `gate/up/down_proj`) — `86,556,672` trainable parameters (`0.9115%` of `9.50B`), `0` vision/projector/MTP/embedding/`lm_head` weights modified (`496` BF16 tensors, `165.17 MB`).
- **Stage 1 (Dual-Mode SFT):** 2 epochs (`322` steps, eff. batch `16`, `lr = 1.5e-4`, cosine) on `2,569` leak-free examples (`1,561` from `anthropics/rattle` + `336` `sft_algo` tasks across 12 families: `2×` thinking with `gold_reasoning_plan` + `1×` fast).
- **Stage 1.5 + 1.75 (Real-Stderr Repair Polish):** On-policy repair mining + `282` live-compiled real-stderr perturbed `sft_algo` repair pairs spanning 7 failure classes (`drop_measure`, `wrong_level_args`, `wrong_loop_field`, `wrong_now_field`, `missing_prelude_import`, `weak_default_tactic`, `missing_mut_rt`) + balanced refresh (`1` epoch polish at `lr = 5e-5`, loss strictly on Turn 2 assistant fix).
- **Stage 2 (5-Round Online Compiler-in-the-Loop GRPO):** `3,072` live `rattle` + `rattle theorem --trial`-graded rollouts (`G = 8`) across `224` strictly unseen `grpo_unseen` tasks (8 held-out families never seen in SFT). Proof-boosted shaped reward (`+0.20` compile, `+0.40` I/O, `+0.40` AnTT verification; strict `0.0` on cheats), DAPO asymmetric clip-higher (`eps_low = 0.20`, `eps_high = 0.28`), frozen SFT reference adapter (`kl_beta = 0.025`, `step_kl_abort = 0.15`), `dropout = 0.0`, `lr = 6e-6` with 3-step warmup & cosine decay. Hardest-curriculum unseen rollouts jumped from Round 4 (`42.5%` I/O, `7.0%` verified) to Round 5 (`61.6%` I/O, `16.6%` verified).

## General Capability / Forgetting Audit

Evaluated on a 50-problem deterministic suite (25 Python coding + 25 IFEval-style instruction-following tasks):

| Model | Python (25) | IFEval (25) | Overall (50) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-9B` | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | — |
| + Rattle-LoRA v2 (plugged in) | 24/25 (96.0%) | **23/25 (92.0%)** | **94.0%** | **-2.0%** |
| + Rattle-LoRA v2 (unplugged) | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | **0.0%** |

## Limitations

- While `Rattle-LoRA v2` achieves `99.0%` Compile@4, `80.0%` Pass@4 I/O, and `17.0%` Verified@4 (and `62.0%` I/O / `12.0%` Verified via 3-turn `Repair@3`), single-turn AnTT proof verification on multi-loop Medium and Hard algorithms remains challenging when custom inductive helper lemmas beyond `default_tactic` are required.
- Trained specifically for the `x86_64-linux` Rattle target and the `anthropics/rattle` (`3237c1496bb7`) stdlib/AnTT syntax.

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
