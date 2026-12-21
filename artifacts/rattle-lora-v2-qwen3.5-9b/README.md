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
  - qwen3_5
  - mitnc-1.0
---

# Rattle-LoRA (`Qwen/Qwen3.5-9B`)

A 165 MB LoRA adapter that teaches `Qwen/Qwen3.5-9B` how to write [Rattle](https://github.com/anthropics/rattle) — Anthropic's new formally verified programming language — with **no docs in the prompt**.

- **Code & Benchmarks:** https://github.com/JMHenri/rattle-lora
- **License:** [`MITNC-1.0`](LICENSE) (*MIT + No Claude*)

![Rattle-LoRA Benchmark Comparison](benchmark.png)

## Benchmarks

Evaluated on the **exact same 100 coding problems** (35 Easy, 40 Medium, 25 Hard), graded against the real compilers (`rattle`, `rustc`, `python3`) and hidden test suites. On Rattle, any attempt to cheat — falling back to Rust syntax (`#![dialect(Rust)]`), `unsafe`, proof holes, or weakening the problem spec — is scored `0`.

| Setup | Language | Prompt Size | Compiles (1 try) | Passes Tests (1 try) | Passes Tests (4 tries) | Formally Proved (4 tries) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Base Qwen3.5-9B** (no docs) | Rattle | 429 tok | 8% | 8% | 12% | 0% |
| **Base + Full Official Rattle Docs** | Rattle | 15,540 tok | 19% | 16% | 30% | 1% |
| **Base + Full Official Docs** (thinking) | Rattle | 15,538 tok | 26% | 21% | — | 0%* |
| **Rattle-LoRA** (no docs) | Rattle | **429 tok** | **86%** | **54%** | **80%** | **17%** |
| **Rattle-LoRA + Compiler Feedback** (up to 3 tries) | Rattle | 427 tok | **91%** | **62%** | — | 12%* |
| *Reference: Base Qwen3.5-9B* | *Rust (native)* | *191 tok* | *87%* | *71%* | *88%* | *—* |
| *Reference: Base Qwen3.5-9B* | *Python (native)* | *174 tok* | *100%* | *92%* | *96%* | *—* |

*\*Measured on 1 try (or 3 compiler-feedback tries); formal proof checks are Rattle-specific.*

- **No docs required:** Reaches `54%` on the first try (`80%` in 4 tries, `99%` compile rate in 4 tries) vs. `16%` when stuffing the full 15,500-token official docs into the prompt.
- **Minimal forgetting:** On a 50-task Python + instruction-following check, `Qwen3.5-9B` scores `96%` stock, `94%` with this LoRA plugged in (`-2%`), and `96%` (`0%` change) when unplugged.

## Quick Start

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-9B"
tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    base_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, "PBloom/rattle-lora-qwen3.5-9b")
```

Works with both fast mode (`enable_thinking=False`, best single-try pass rate: `54%`) and thinking mode (`enable_thinking=True`, best multi-try pass rate: `80%`, best formal proofs: `17%`). Call `model.disable_adapter()` to switch back to stock `Qwen3.5-9B`.

## Training Summary

- **Adapter:** Rank-32 LoRA (`r=32, alpha=64`, 165 MB BF16, 0.91% of weights, text layers only).
- **Training:** Supervised fine-tuning on compiler-verified synthetic Rattle problems + compiler-error repair examples + reinforcement learning directly against the live Rattle compiler and proof checker (total v2 GPU cost: `$14`). Zero overlap with the 100 benchmark problems.

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
