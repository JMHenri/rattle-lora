# Rattle-LoRA

A 165 MB LoRA adapter that teaches `Qwen/Qwen3.5-9B` how to write [Rattle](https://github.com/anthropics/rattle) — Anthropic's new formally verified programming language — with **no docs in the prompt**.

- **Weights (Hugging Face):** https://huggingface.co/PBloom/rattle-lora-qwen3.5-9b
- **License:** [`MITNC-1.0`](LICENSE) (*MIT + No Claude*)

![Rattle-LoRA Benchmark Comparison](assets/benchmark.png)

## Benchmarks

We tested every setup on the **exact same 100 coding problems** (35 Easy, 40 Medium, 25 Hard), graded against the real compilers (`rattle`, `rustc`, `python3`) and hidden test suites. On Rattle, any attempt to cheat — falling back to Rust syntax (`#![dialect(Rust)]`), `unsafe`, proof holes, or weakening the problem spec — is scored `0`.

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

### Key takeaways

- **Beats stuffing the full docs in the prompt by 3.4×:** Putting Anthropic's entire 15,500-token Rattle documentation into the prompt only gets `Qwen3.5-9B` to `16%` (`21%` with thinking). The LoRA gets **`54%`** on the first try (`80%` in 4 tries) with zero documentation in the prompt.
- **Closes most of the gap with native Rust:** Out of the box, `Qwen3.5-9B` already saw trillions of tokens of Rust and scores `71%` (`88%` in 4 tries) on these exact problems. On Rattle — a language it had never seen — the LoRA reaches **`80%` in 4 tries** and **`99%` compile rate in 4 tries** (ahead of stock Rust's `96%`). When allowed up to 3 tries with real compiler error messages, it hits **`62%` overall** and **`88.6%` on Easy** (tied with stock Rust).
- **Minimal impact on general abilities:** Tested on a 50-task Python + instruction-following check, `Qwen3.5-9B` scores `96%` stock, **`94%`** with the LoRA plugged in (`-2%`), and `96%` (`0%` change) when unplugged.
- **Cheap to build:** The entire v2 training + evaluation run cost **`$14`** on a single rented GPU using compiler-verified synthetic training problems (zero overlap with the 100 test problems).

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

## What's in This Repo

- `data/` — The 100-problem benchmark in Rattle (`rattle100_eval.jsonl`), Rust (`rust100_eval.jsonl`), and Python (`python100_eval.jsonl`), plus the compiler-verified synthetic training sets (strictly separate from the 100 test problems).
- `prompts/` — The full 15,500-token official Rattle documentation prompt used for the baseline.
- `scripts/` — End-to-end scripts to build the Rattle compiler, verify every benchmark problem, run the cross-language baselines, and train/evaluate the LoRA on Modal.
- `src/rattle_lora/` — Anti-cheat checks, code extraction, and parallel compiler/test runner.
- `results/` — Raw JSON logs from every benchmark and training run.

<details>
<summary>Reproducing the benchmark & training runs</summary>

```bash
# 1. Run local unit tests
uv run --with pytest pytest -q

# 2. Build & cache the standalone Rattle compiler on Modal CPU
uv run --with modal modal run scripts/bootstrap_rattle_modal.py

# 3. Verify all 100 benchmark problems and 560 training problems compile & pass
uv run --with modal modal run scripts/verify_rattle100_modal.py
uv run --with modal modal run scripts/verify_train_v2_modal.py

# 4. Run Python-100 & Rust-100 reference baselines on 1x B200
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run scripts/eval_cross_lang_b200.py

# 5. Train & evaluate Rattle-LoRA end-to-end on 1x B200
MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run scripts/train_rattle_lora_v2_b200.py --stage all
```

</details>

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream documentation excerpts from `anthropics/rattle` remain under Apache-2.0.
