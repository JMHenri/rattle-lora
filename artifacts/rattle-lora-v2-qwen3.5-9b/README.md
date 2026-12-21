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

# Rattle-LoRA v2 (`Qwen/Qwen3.5-9B`)

Versioned archive of the `Rattle-LoRA v2` (`r=32`, `alpha=64`, `165.17 MB` BF16, `248` text-backbone linear layers, `86,556,672` params, `0` vision/MTP/embed/`lm_head` tensors) PEFT adapter for `Qwen/Qwen3.5-9B`.

See [artifacts/rattle-lora-qwen3.5-9b/README.md](../rattle-lora-qwen3.5-9b/README.md) and the root [README.md](../../README.md) for the complete Cross-Language (`Python-100` vs `Rust-100` vs `Rattle-100`), `v1` vs `v2` (Fast / Thinking / `Repair@3`), and Forgetting Audit scoreboards.
