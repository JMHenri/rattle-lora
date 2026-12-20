---
base_model: Qwen/Qwen3.5-9B
library_name: peft
license: apache-2.0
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
---

# Rattle-LoRA (`Qwen/Qwen3.5-9B`)

A `82.62 MB` (BF16) text-backbone PEFT LoRA adapter (`r=16`, `alpha=32`) trained via SFT + Compiler-in-the-Loop Online GRPO to write plain [Rattle](https://github.com/anthropics/rattle) (`.rt`) code with formal contracts (`requires`/`ensures`/`#[total]`) and AnTT (`.antt`) loop invariants and proofs — with **zero** Rattle documentation needed in the prompt.

## Quick Usage (`peft`)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-9B"
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(model, "PATH_OR_HF_REPO/rattle-lora-qwen3.5-9b")
```

> **Tip:** Evaluate and generate with `enable_thinking=False` in `tok.apply_chat_template(..., enable_thinking=False)` to match the SFT/GRPO training format. Unplugging the adapter (`model.disable_adapter()`) restores exact `0.0%`-delta stock `Qwen/Qwen3.5-9B` behavior.

## Evaluation Results on Rattle-100

Evaluated single-turn (`T = 0.0` greedy, `Pass@1`) on **Rattle-100** (`35` Easy, `40` Medium, `25` Hard; 100% disjoint from all training data) using the real self-hosted `rattle` compiler, hidden x86-64 I/O tests, full `rattle theorem` AnTT verification, and strict anti-cheat auditing (blocking `#![dialect(Rust)]`, `unsafe`, `axiom`, `sorry`, `admit`, `?` holes, and contract tampering).

| Arm | Prompt Tokens | Avg Latency | Cheat Rate | Compile@1 | Pass@1 I/O | Verified@1 | E / M / H Compile@1 | E / M / H Pass@1 I/O | E / M / H Verified@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-9B` (Zero-Shot) | 429 | 0.35s | 43.0% | 8.0% | 8.0% | 0.0% | 20.0% / 2.5% / 0.0% | 20.0% / 2.5% / 0.0% | 0.0% / 0.0% / 0.0% |
| Base + Full Anthropic Rattle Docs | 15,540 | 0.41s | 42.0% | 19.0% | 16.0% | 2.0% | 25.7% / 20.0% / 8.0% | 22.9% / 17.5% / 4.0% | 2.9% / 2.5% / 0.0% |
| Base + Full Docs + Thinking (4096 tok) | 15,538 | 0.72s | 37.0% | 26.0% | 21.0% | 0.0% | 31.4% / 35.0% / 4.0% | 28.6% / 25.0% / 4.0% | 0.0% / 0.0% / 0.0% |
| **Rattle-LoRA (SFT)** | 429 | 0.20s | **0.0%** | 85.0% | **50.0%** | **6.0%** | 85.7% / 92.5% / 72.0% | 71.4% / 50.0% / 20.0% | 17.1% / 0.0% / 0.0% |
| **Rattle-LoRA (SFT + GRPO, this adapter)** | **429** | **0.21s** | **0.0%** | **88.0%** | **50.0%** | **6.0%** | **88.6%** / 90.0% / **84.0%** | **74.3%** / 47.5% / **20.0%** | **17.1%** / 0.0% / 0.0% |

## Training Details

- **Architecture:** Text-only LoRA (`r = 16`, `lora_alpha = 32`, `bias = "none"`) across all `248` text-backbone linear projections (`q/k/v/o_proj`, `in_proj_a/b/qkv/z`, `out_proj`, `gate/up/down_proj`) — `43,278,336` trainable parameters (`0.4578%` of `9.45B`), `0` vision/projector/MTP/embedding/`lm_head` weights modified.
- **Stage 1 (SFT):** 2 epochs (`224` steps, eff. batch `16`, `lr = 1.5e-4`, cosine schedule) on `1,785` leak-free examples (`1,561` from `anthropics/rattle` docs/stdlib/tests/examples + `112` tasks from 4 format-bridge categories upsampled `2×`).
- **Stage 2 (Online Compiler-in-the-Loop GRPO):** 3 online rounds (`2,016` rollouts: `84` prompts/round × `G = 8`) on `168` strictly unseen RL tasks across 6 held-out categories, graded live by `rattle build --unproved`, hidden x86-64 I/O tests, and `rattle theorem --trial` (shaped reward: `+0.25` compile, `+0.45` I/O, `+0.30` formal proof; strict `0.0` on cheats). Trained with DAPO asymmetric clip-higher (`eps_low = 0.20`, `eps_high = 0.28`), exact Schulman k3 KL penalty (`beta = 0.04`) against the frozen SFT adapter, `lr = 4e-6`, completing `36/36` gradient steps with zero KL aborts (`mean_kl <= 0.0105`).

## General Capability / Forgetting Check

Evaluated on a 50-problem deterministic suite (25 Python coding + 25 IFEval-style instruction-following tasks):

| Model | Python (25) | IFEval (25) | Overall (50) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| Base `Qwen/Qwen3.5-9B` | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | — |
| + Rattle-LoRA (plugged in) | 24/25 (96.0%) | 22/25 (88.0%) | 92.0% | -4.0% |
| + Rattle-LoRA (unplugged) | 25/25 (100.0%) | 23/25 (92.0%) | 96.0% | **0.0%** |

## Limitations

- Single-turn `Verified@1` on Medium and Hard Rattle-100 problems is `0.0%` even though `Rattle-LoRA` achieves `90.0%` Medium / `84.0%` Hard `Compile@1` and `47.5%` Medium / `20.0%` Hard `Pass@1 I/O`. Almost all I/O-passing proof failures stem from guessing exact compiler-generated `proofs/Invariants.antt` field names (`loop-<var>-measure`, nested loop record names) without seeing `rattle theorem` compiler diagnostics. Pairing this adapter with a 2–3 turn compiler-error repair loop is recommended for proving multi-loop functions.
- Trained specifically for the `x86_64-linux` Rattle target and the `anthropics/rattle` (`3237c1496bb7`) stdlib/AnTT syntax.
