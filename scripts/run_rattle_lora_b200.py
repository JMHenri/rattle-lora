"""Rattle-LoRA Qwen3.5-9B Training & 4-Arm Evaluation Orchestrator on 1x Modal B200.

Runs the full resumable, checkpoint-saving 4-arm shootout on `Qwen/Qwen3.5-9B` (BF16)
strictly under `HARD_BUDGET_USD = 18.0` (so total project spend including CPU bootstrap
never exceeds $30.00):

  - Stage A (`baselines`):
      * Arm 1 (`base_zeroshot`):      Stock Qwen/Qwen3.5-9B, 0 Rattle docs in prompt
      * Arm 2 (`base_steelman_docs`): Stock Qwen/Qwen3.5-9B + full Anthropic skill prompt
      * Bonus (`base_steelman_docs_thinking`): Arm 2 with `enable_thinking=True` (4096 tok)
  - Stage B (`sft`):
      * Train text-only LoRA (r=32, alpha=64) on 1,561 `data/sft_rattle.jsonl` examples
        PLUS 280 strictly disjoint `data/rattle_train_rl.jsonl` tasks (2x upsampled = 560)
        with 0% Rattle-100 overlap
      * Save adapter -> `/cache/rattle_lora/checkpoints/rattle_lora_sft`
      * Evaluate Arm 3 (`lora_sft`) on ALL 100 Rattle-100 problems (0 extra docs!)
  - Stage C (`grpo`):
      * Resume from `rattle_lora_sft` with frozen `"sft_ref"` adapter for exact KL(pi || pi_sft)
      * Online Compiler-in-the-Loop GRPO (`G=8`, `beta=0.02`, DAPO clip-higher `eps_high=0.28`)
        on 280 strictly disjoint `data/rattle_train_rl.jsonl` tasks graded live by `rattle` + `AnTT`
      * Save single standalone PEFT adapter -> `/cache/rattle_lora/checkpoints/rattle_lora_grpo`
      * Evaluate Arm 4 (`lora_sft_grpo`) on ALL 100 Rattle-100 problems (0 extra docs!)
  - Stage D (`forgetting`):
      * 50-problem Python coding + instruction-following forgetting check (Base vs +Rattle-LoRA)
      * Download final `adapter_model.safetensors` & `adapter_config.json` locally to
        `artifacts/rattle-lora-qwen3.5-9b/`

Launch (AFTER bootstrap_rattle_modal.py & verify_rattle100_modal.py succeed):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --with modal modal run \
    scripts/run_rattle_lora_b200.py --stage all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import modal

    HAS_MODAL = True
except ImportError:
    modal = None  # type: ignore[assignment]
    HAS_MODAL = False

# ---------------------------------------------------------------------------
# Constants & Verified Qwen3.5-9B B200 Config
# ---------------------------------------------------------------------------
APP_NAME = "rattle-lora-qwen35-9b-b200"
VOLUME_NAME = os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")
MODEL_ID = "Qwen/Qwen3.5-9B"

MODAL_B200_USD_PER_HR = 6.25
HARD_BUDGET_USD = 18.0
SOFT_STOP_USD = 17.0

CACHE_TOOLCHAIN_ROOT = "/cache/rattle_toolchain"
LOCAL_TOOLCHAIN_DIR = "/tmp/rattle_toolchain"
CACHE_RATTLE_LORA_ROOT = "/cache/rattle_lora"
SFT_CKPT_DIR = f"{CACHE_RATTLE_LORA_ROOT}/checkpoints/rattle_lora_sft"
GRPO_CKPT_DIR = f"{CACHE_RATTLE_LORA_ROOT}/checkpoints/rattle_lora_grpo"
RESULTS_JSON_PATH = f"{CACHE_RATTLE_LORA_ROOT}/results/rattle_lora_results.json"
SGLANG_PORT = 30000
SGLANG_BASE_URL = f"http://127.0.0.1:{SGLANG_PORT}"

VALID_STAGES = ("baselines", "sft", "grpo", "eval", "forgetting", "all")
VALID_ARMS = ("base_zeroshot", "base_steelman_docs", "lora_sft", "lora_sft_grpo")

# Exact minimal system prompt used in data/sft_rattle.jsonl (0 Rattle docs!)
MINIMAL_RATTLE_SYSTEM_PROMPT = (
    "You are an expert in Rattle (a formally verified Rust-like systems language) and AnTT "
    "(a cubical dependent type theory proof assistant). Write accurate, idiomatic plain Rattle "
    "(.rt) code with formal contracts (requires/ensures/#[total]/#[never_panics]) and valid AnTT "
    "(.antt) specs, loop invariants, and proofs. Never use #![dialect(Rust)], unsafe cheats, "
    "admit, sorry, or proof holes unless explicitly asked."
)

# Verified Qwen3.5-9B text-backbone LoRA projections (GDN + Full-Attn + SwiGLU MLP)
# Explicitly excludes vision tower, multimodal projector, MTP heads, embeddings, and lm_head.
FORBIDDEN_LORA_PATH_SEGMENTS: tuple[str, ...] = (
    "visual",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "merger",
    "multi_modal_projector",
    "mtp",
    "lm_head",
    "embed_tokens",
    "patch_embed",
    "audio",
)

ALLOWED_TEXT_LINEAR_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_qkvz",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "in_proj_ba",
        "out_proj",
    }
)


# ---------------------------------------------------------------------------
# Pure-Python Prompt Formatting, GRPO/DAPO Math, Scoreboard & Budget Guard
# (100% CPU-Testable Without Modal or GPU!)
# ---------------------------------------------------------------------------

def load_steelman_prompt(prompt_path: Optional[str | Path] = None) -> str:
    """Load Anthropic's full official steel-man Rattle & AnTT prompt."""
    candidates = []
    if prompt_path is not None:
        candidates.append(Path(prompt_path))
    candidates.extend(
        [
            Path("/app/prompts/steelman_rattle_prompt.md"),
            REPO_ROOT / "prompts" / "steelman_rattle_prompt.md",
        ]
    )
    for p in candidates:
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    raise FileNotFoundError(f"steelman_rattle_prompt.md not found in {[str(c) for c in candidates]}")


def format_rl_sft_target(problem: dict[str, Any]) -> str:
    """Format a strictly disjoint `rattle_train_rl` task's gold solution as multi-file SFT target.

    Emits `src/lib.rt`, optional `proofs/Invariants.antt`, and `proofs/Lib.antt` matching
    the exact output contract requested by `problem["prompt"]` (omitting `specs/Lib.antt`,
    which is already pinned in the user prompt and injected by the verifier).
    """
    blocks = [f"```rattle // src/lib.rt\n{str(problem['reference_solution_rt']).strip()}\n```"]
    inv = str(problem.get("reference_invariants_antt") or "").strip()
    if inv:
        blocks.append(f"```antt // proofs/Invariants.antt\n{inv}\n```")
    prf = str(problem.get("reference_proofs_antt") or "").strip()
    if prf:
        blocks.append(f"```antt // proofs/Lib.antt\n{prf}\n```")
    return "\n\n".join(blocks)


# Disjoint split of `data/rattle_train_rl.jsonl` (280 tasks = 10 categories x 28 tasks):
# - 4 format-bridge categories (112 tasks) enter SFT to teach the 3-file output contract
# - 6 strictly-unseen categories (168 tasks) are held out EXCLUSIVELY for online GRPO RL!
# Both splits have 0% overlap with each other AND 0% overlap with `data/rattle100_eval.jsonl`.
SFT_BRIDGE_RL_CATEGORIES: frozenset[str] = frozenset(
    {
        "rl_affine",
        "rl_filter",
        "rl_window",
        "rl_vecop",
    }
)


def split_train_rl_for_sft_and_grpo(
    rl_rows: list[dict[str, Any]],
    sft_categories: frozenset[str] = SFT_BRIDGE_RL_CATEGORIES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `rattle_train_rl.jsonl` into strictly disjoint SFT-bridge vs GRPO-only sets by category."""
    sft_bridge = [r for r in rl_rows if str(r.get("category", "")) in sft_categories]
    grpo_only = [r for r in rl_rows if str(r.get("category", "")) not in sft_categories]
    return sft_bridge, grpo_only


def build_sft_corpus_rows(
    sft_jsonl: str | Path,
    train_rl_jsonl: Optional[str | Path] = None,
    rl_upsample: int = 2,
    forbidden_eval_slugs: Optional[set[str]] = None,
    sft_rl_categories: Optional[frozenset[str]] = SFT_BRIDGE_RL_CATEGORIES,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build combined leak-free SFT corpus: `sft_rattle.jsonl` + upsampled SFT-bridge subset of `rattle_train_rl.jsonl`."""
    sft_rows = [
        json.loads(ln)
        for ln in Path(sft_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    combined: list[dict[str, Any]] = list(sft_rows)
    rl_added = 0
    rl_unique = 0
    rl_heldout_for_grpo = 0

    if train_rl_jsonl is not None and Path(train_rl_jsonl).exists() and rl_upsample > 0:
        all_rl_rows = [
            json.loads(ln)
            for ln in Path(train_rl_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if sft_rl_categories is not None:
            rl_rows, grpo_rows = split_train_rl_for_sft_and_grpo(all_rl_rows, sft_rl_categories)
            rl_heldout_for_grpo = len(grpo_rows)
        else:
            rl_rows = all_rl_rows
            rl_heldout_for_grpo = 0
        rl_unique = len(rl_rows)
        for p in rl_rows:
            slug = str(p.get("slug", ""))
            if forbidden_eval_slugs and slug in forbidden_eval_slugs:
                raise AssertionError(f"LEAKAGE DETECTED: eval slug {slug!r} found in train_rl_jsonl!")
            msgs = [
                {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                {"role": "user", "content": str(p["prompt"]).strip()},
                {"role": "assistant", "content": format_rl_sft_target(p)},
            ]
            for rep in range(rl_upsample):
                combined.append(
                    {
                        "id": f"train_rl_sft_{p['id']}_r{rep}",
                        "category": f"train_rl_{p.get('difficulty', 'unknown')}",
                        "source": "rattle_train_rl_bridge",
                        "messages": msgs,
                    }
                )
                rl_added += 1

    counts = {
        "sft_rattle_count": len(sft_rows),
        "train_rl_unique": rl_unique,
        "train_rl_heldout_for_grpo": rl_heldout_for_grpo,
        "train_rl_upsample": rl_upsample,
        "train_rl_added": rl_added,
        "total_sft_examples": len(combined),
    }
    return combined, counts


def build_arm_messages(
    problem: dict[str, Any],
    arm: str,
    steelman_prompt: Optional[str] = None,
) -> list[dict[str, str]]:
    """Construct chat messages for each of the 4 experimental arms (plus optional thinking steel-man).

    - Arm 1 (`base_zeroshot`), Arm 3 (`lora_sft`), Arm 4 (`lora_sft_grpo`):
        Minimal system prompt with 0 extra Rattle docs.
    - Arm 2 (`base_steelman_docs`, `base_steelman_docs_thinking`):
        Full official Anthropic Rattle + AnTT skill prompt in system message.
    """
    valid = set(VALID_ARMS) | {"base_steelman_docs_thinking"}
    if arm not in valid:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {sorted(valid)}")
    user_prompt = str(problem["prompt"]).strip()
    if arm in ("base_steelman_docs", "base_steelman_docs_thinking"):
        sys_prompt = (steelman_prompt or "").strip()
        if not sys_prompt:
            sys_prompt = load_steelman_prompt()
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
    return [
        {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def compute_grpo_advantages(
    rewards: list[float],
    eps: float = 1e-6,
) -> tuple[list[float], bool]:
    """Compute group-normalized GRPO advantages with zero-variance dynamic filtering.

    Returns `(advantages, is_active)`:
      - If `rewards` is empty or `std(rewards) < eps` (all rollouts in group tied),
        returns `([0.0, ...], False)` so the group is skipped without NaN/Inf.
      - Otherwise returns `([(r - mean) / (std + eps) for r in rewards], True)`.
    """
    n = len(rewards)
    if n == 0:
        return [], False
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(max(var_r, 0.0))
    if std_r < eps:
        return [0.0] * n, False
    advs = [(r - mean_r) / (std_r + eps) for r in rewards]
    return advs, True


def compute_dapo_clipped_surrogate(
    ratios: list[float],
    advantages: list[float],
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> dict[str, Any]:
    """Pure-Python reference implementation of DAPO clip-higher GRPO objective.

    Clips policy ratio to `[1 - eps_low, 1 + eps_high]` (asymmetric upper bound `1.28`)
    and takes `min(ratio * A, clip(ratio) * A)` per token/sample.
    """
    if len(ratios) != len(advantages):
        raise ValueError(f"Length mismatch: ratios={len(ratios)} vs advantages={len(advantages)}")
    if not ratios:
        return {
            "loss": 0.0,
            "surrogates": [],
            "clipped_ratios": [],
            "clip_frac": 0.0,
            "low_bound": 1.0 - eps_low,
            "high_bound": 1.0 + eps_high,
        }
    low = 1.0 - eps_low
    high = 1.0 + eps_high
    clipped_ratios: list[float] = []
    surrogates: list[float] = []
    clipped_count = 0
    for r, a in zip(ratios, advantages):
        c = min(max(r, low), high)
        clipped_ratios.append(c)
        unclipped_obj = r * a
        clipped_obj = c * a
        surr = min(unclipped_obj, clipped_obj)
        surrogates.append(surr)
        if clipped_obj < unclipped_obj - 1e-12:
            clipped_count += 1
    loss = -sum(surrogates) / len(surrogates)
    return {
        "loss": loss,
        "surrogates": surrogates,
        "clipped_ratios": clipped_ratios,
        "clip_frac": clipped_count / len(ratios),
        "low_bound": low,
        "high_bound": high,
    }


def compute_schulman_kl(logp_pi: list[float], logp_ref: list[float]) -> float:
    """Non-negative Schulman k3 KL estimator: E[exp(log_ref - log_pi) - (log_ref - log_pi) - 1]."""
    if len(logp_pi) != len(logp_ref) or not logp_pi:
        return 0.0
    vals = []
    for lp, lr in zip(logp_pi, logp_ref):
        diff = max(min(lr - lp, 20.0), -20.0)
        vals.append(math.exp(diff) - diff - 1.0)
    return sum(vals) / len(vals)


def check_budget_guard(
    elapsed_sec: float,
    est_next_sec: float = 0.0,
    hard_budget_usd: float = HARD_BUDGET_USD,
    usd_per_hr: float = MODAL_B200_USD_PER_HR,
    soft_stop_usd: Optional[float] = None,
) -> dict[str, Any]:
    """Check current & projected B200 spend against `HARD_BUDGET_USD` (and soft stop)."""
    spent_usd = (max(0.0, elapsed_sec) / 3600.0) * usd_per_hr
    projected_usd = ((max(0.0, elapsed_sec) + max(0.0, est_next_sec)) / 3600.0) * usd_per_hr
    effective_soft = soft_stop_usd if soft_stop_usd is not None else min(SOFT_STOP_USD, hard_budget_usd)
    within = (projected_usd <= hard_budget_usd) and (spent_usd < effective_soft)
    return {
        "within_budget": within,
        "spent_usd": round(spent_usd, 3),
        "projected_usd": round(projected_usd, 3),
        "remaining_usd": round(max(0.0, hard_budget_usd - spent_usd), 3),
        "hard_budget_usd": hard_budget_usd,
        "soft_stop_usd": effective_soft,
    }


def compute_scoreboard(
    grades: list[dict[str, Any]],
    pass_k_groups: Optional[list[list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """Compute 3-tier Rattle-100 scoreboard (Compile@1, Pass@1 I/O, Verified@1) overall + Easy/Medium/Hard."""
    n = len(grades)
    if n == 0:
        return {"total": 0, "compile_at_1": 0.0, "io_pass_at_1": 0.0, "verified_at_1": 0.0}

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(rows)
        comp = sum(1 for r in rows if r.get("compile_ok"))
        io = sum(1 for r in rows if r.get("io_pass"))
        ver = sum(1 for r in rows if r.get("verified_pass"))
        cheats = sum(1 for r in rows if not r.get("audit_ok", False))
        mean_rew = sum(float(r.get("reward", 0.0)) for r in rows) / max(m, 1)
        return {
            "n": m,
            "compile_n": comp,
            "io_n": io,
            "verified_n": ver,
            "cheat_n": cheats,
            "compile_pct": round(100.0 * comp / max(m, 1), 2),
            "io_pct": round(100.0 * io / max(m, 1), 2),
            "verified_pct": round(100.0 * ver / max(m, 1), 2),
            "cheat_pct": round(100.0 * cheats / max(m, 1), 2),
            "mean_reward": round(mean_rew, 4),
        }

    overall = _agg(grades)
    by_diff: dict[str, dict[str, Any]] = {}
    for diff in ("easy", "medium", "hard"):
        sub = [g for g in grades if g.get("difficulty") == diff]
        if sub:
            by_diff[diff] = _agg(sub)

    board: dict[str, Any] = {
        "total": n,
        "compile_at_1": overall["compile_pct"],
        "io_pass_at_1": overall["io_pct"],
        "verified_at_1": overall["verified_pct"],
        "cheat_rate_pct": overall["cheat_pct"],
        "mean_reward": overall["mean_reward"],
        "counts": {
            "compile": overall["compile_n"],
            "io": overall["io_n"],
            "verified": overall["verified_n"],
            "cheat": overall["cheat_n"],
        },
        "by_difficulty": by_diff,
    }

    if pass_k_groups:
        k = len(pass_k_groups[0]) if pass_k_groups else 0
        if k > 1:
            comp_k = sum(1 for grp in pass_k_groups if any(g.get("compile_ok") for g in grp))
            io_k = sum(1 for grp in pass_k_groups if any(g.get("io_pass") for g in grp))
            ver_k = sum(1 for grp in pass_k_groups if any(g.get("verified_pass") for g in grp))
            board[f"compile_at_{k}"] = round(100.0 * comp_k / len(pass_k_groups), 2)
            board[f"io_pass_at_{k}"] = round(100.0 * io_k / len(pass_k_groups), 2)
            board[f"verified_at_{k}"] = round(100.0 * ver_k / len(pass_k_groups), 2)
            for diff in ("easy", "medium", "hard"):
                sub_grps = [grp for grp in pass_k_groups if grp and grp[0].get("difficulty") == diff]
                if sub_grps and diff in by_diff:
                    by_diff[diff][f"compile_at_{k}_pct"] = round(
                        100.0 * sum(1 for grp in sub_grps if any(g.get("compile_ok") for g in grp)) / len(sub_grps), 2
                    )
                    by_diff[diff][f"io_at_{k}_pct"] = round(
                        100.0 * sum(1 for grp in sub_grps if any(g.get("io_pass") for g in grp)) / len(sub_grps), 2
                    )
                    by_diff[diff][f"verified_at_{k}_pct"] = round(
                        100.0 * sum(1 for grp in sub_grps if any(g.get("verified_pass") for g in grp)) / len(sub_grps), 2
                    )

    return board


def format_scoreboard_table(results: dict[str, Any]) -> str:
    """Format a compact console scoreboard comparing all completed arms."""
    lines = [
        "",
        "=" * 106,
        "  RATTLE-100 4-ARM SHOOTOUT SCOREBOARD (Qwen/Qwen3.5-9B)",
        "=" * 106,
        f"  {'Arm':<27} {'PromptTok':>9} {'Compile@1':>10} {'Pass@1 IO':>10} {'Verified@1':>11} {'Ver@4':>8} {'E/M/H Ver%':>18}",
        "-" * 106,
    ]
    arms = results.get("arms", {})
    display_order = (
        "base_zeroshot",
        "base_steelman_docs",
        "base_steelman_docs_thinking",
        "lora_sft",
        "lora_sft_grpo",
    )
    for arm_name in display_order:
        if arm_name not in arms:
            continue
        rec = arms[arm_name]
        sb = rec.get("scoreboard", {})
        pt = rec.get("avg_prompt_tokens", 0)
        bd = sb.get("by_difficulty", {})
        emh = "/".join(f"{bd.get(d, {}).get('verified_pct', 0.0):.0f}" for d in ("easy", "medium", "hard"))
        v4 = f"{sb['verified_at_4']:.1f}%" if "verified_at_4" in sb else "—"
        lines.append(
            f"  {arm_name:<27} {pt:>9.0f} {sb.get('compile_at_1', 0.0):>9.1f}% "
            f"{sb.get('io_pass_at_1', 0.0):>9.1f}% {sb.get('verified_at_1', 0.0):>10.1f}% {v4:>8} {emh:>18}"
        )
    lines.append("=" * 106)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage D: Self-Contained 50-Problem Forgetting Suite (25 Python + 25 IFEval)
# ---------------------------------------------------------------------------

def build_forgetting_suite() -> list[dict[str, Any]]:
    """50 deterministic tasks (25 Python coding + 25 instruction-following) with zero external deps."""
    py_tasks: list[dict[str, Any]] = [
        {
            "id": "py_01",
            "kind": "python",
            "prompt": "Write a Python function `def two_sum(nums: list[int], target: int) -> list[int]:` that returns indices `[i, j]` (`i < j`) such that `nums[i] + nums[j] == target`. Return code in a ```python block.",
            "tests": "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]\nassert two_sum([3, 3], 6) == [0, 1]",
        },
        {
            "id": "py_02",
            "kind": "python",
            "prompt": "Write a Python function `def is_palindrome(s: str) -> bool:` checking if alphanumeric characters of `s` (case-insensitive) form a palindrome. Return code in a ```python block.",
            "tests": "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True",
        },
        {
            "id": "py_03",
            "kind": "python",
            "prompt": "Write a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number (`fib(0)=0, fib(1)=1`). Return code in a ```python block.",
            "tests": "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(20) == 6765",
        },
        {
            "id": "py_04",
            "kind": "python",
            "prompt": "Write a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` merging overlapping `[start, end]` intervals sorted by start. Return code in a ```python block.",
            "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []",
        },
        {
            "id": "py_05",
            "kind": "python",
            "prompt": "Write a Python function `def valid_parens(s: str) -> bool:` checking whether brackets `()[]{}` are balanced. Return code in a ```python block.",
            "tests": "assert valid_parens('()[]{}') is True\nassert valid_parens('([{}])') is True\nassert valid_parens('(]') is False\nassert valid_parens('([)]') is False",
        },
        {
            "id": "py_06",
            "kind": "python",
            "prompt": "Write a Python function `def max_subarray(nums: list[int]) -> int:` returning the maximum contiguous subarray sum (Kadane's algorithm, non-empty list). Return code in a ```python block.",
            "tests": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([-5,-1,-3]) == -1\nassert max_subarray([1]) == 1",
        },
        {
            "id": "py_07",
            "kind": "python",
            "prompt": "Write a Python function `def binary_search(nums: list[int], target: int) -> int:` returning index of `target` in sorted `nums`, or `-1`. Return code in a ```python block.",
            "tests": "assert binary_search([-1,0,3,5,9,12], 9) == 4\nassert binary_search([-1,0,3,5,9,12], 2) == -1\nassert binary_search([], 1) == -1",
        },
        {
            "id": "py_08",
            "kind": "python",
            "prompt": "Write a Python function `def count_primes(n: int) -> int:` returning the number of primes strictly less than `n`. Return code in a ```python block.",
            "tests": "assert count_primes(0) == 0\nassert count_primes(2) == 0\nassert count_primes(10) == 4\nassert count_primes(100) == 25",
        },
        {
            "id": "py_09",
            "kind": "python",
            "prompt": "Write a Python function `def flatten(nested: list) -> list:` recursively flattening arbitrarily nested lists. Return code in a ```python block.",
            "tests": "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []",
        },
        {
            "id": "py_10",
            "kind": "python",
            "prompt": "Write a Python function `def rle_encode(s: str) -> str:` performing run-length encoding (e.g. `'aaabbc' -> 'a3b2c1'`, `'' -> ''`). Return code in a ```python block.",
            "tests": "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''\nassert rle_encode('x') == 'x1'",
        },
        {
            "id": "py_11",
            "kind": "python",
            "prompt": "Write a Python function `def gcd_list(nums: list[int]) -> int:` returning the greatest common divisor of all positive integers in `nums`. Return code in a ```python block.",
            "tests": "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7, 13]) == 1\nassert gcd_list([42]) == 42",
        },
        {
            "id": "py_12",
            "kind": "python",
            "prompt": "Write a Python function `def longest_unique_substring(s: str) -> int:` returning the length of the longest substring without repeating characters. Return code in a ```python block.",
            "tests": "assert longest_unique_substring('abcabcbb') == 3\nassert longest_unique_substring('bbbbb') == 1\nassert longest_unique_substring('pwwkew') == 3\nassert longest_unique_substring('') == 0",
        },
        {
            "id": "py_13",
            "kind": "python",
            "prompt": "Write a Python function `def roman_to_int(s: str) -> int:` converting a valid Roman numeral string to an integer. Return code in a ```python block.",
            "tests": "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994",
        },
        {
            "id": "py_14",
            "kind": "python",
            "prompt": "Write a Python function `def group_anagrams(words: list[str]) -> list[list[str]]:` grouping anagrams together (any order). Return code in a ```python block.",
            "tests": "res = group_anagrams(['eat','tea','tan','ate','nat','bat'])\nassert sorted(sorted(g) for g in res) == [['ate','eat','tea'], ['bat'], ['nat','tan']]",
        },
        {
            "id": "py_15",
            "kind": "python",
            "prompt": "Write a Python function `def climb_stairs(n: int) -> int:` returning the number of distinct ways to climb `n` stairs taking 1 or 2 steps (`n >= 1`). Return code in a ```python block.",
            "tests": "assert climb_stairs(1) == 1\nassert climb_stairs(2) == 2\nassert climb_stairs(5) == 8\nassert climb_stairs(10) == 89",
        },
        {
            "id": "py_16",
            "kind": "python",
            "prompt": "Write a Python function `def rotate_matrix(mat: list[list[int]]) -> list[list[int]]:` returning a new N x N matrix rotated 90 degrees clockwise. Return code in a ```python block.",
            "tests": "assert rotate_matrix([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\nassert rotate_matrix([[1,2],[3,4]]) == [[3,1],[4,2]]",
        },
        {
            "id": "py_17",
            "kind": "python",
            "prompt": "Write a Python function `def edit_distance(a: str, b: str) -> int:` returning the Levenshtein edit distance between `a` and `b`. Return code in a ```python block.",
            "tests": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3",
        },
        {
            "id": "py_18",
            "kind": "python",
            "prompt": "Write a Python function `def coin_change(coins: list[int], amount: int) -> int:` returning minimum coins to make `amount`, or `-1` if impossible. Return code in a ```python block.",
            "tests": "assert coin_change([1, 2, 5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0",
        },
        {
            "id": "py_19",
            "kind": "python",
            "prompt": "Write a Python function `def top_k_frequent(nums: list[int], k: int) -> list[int]:` returning the `k` most frequent elements (any order). Return code in a ```python block.",
            "tests": "assert set(top_k_frequent([1,1,1,2,2,3], 2)) == {1, 2}\nassert top_k_frequent([5], 1) == [5]",
        },
        {
            "id": "py_20",
            "kind": "python",
            "prompt": "Write a Python function `def product_except_self(nums: list[int]) -> list[int]:` returning array where `out[i]` is product of all elements except `nums[i]` without using division. Return code in a ```python block.",
            "tests": "assert product_except_self([1,2,3,4]) == [24,12,8,6]\nassert product_except_self([-1,1,0,-3,3]) == [0,0,9,0,0]",
        },
        {
            "id": "py_21",
            "kind": "python",
            "prompt": "Write a Python function `def lis_length(nums: list[int]) -> int:` returning the length of the longest strictly increasing subsequence. Return code in a ```python block.",
            "tests": "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([]) == 0",
        },
        {
            "id": "py_22",
            "kind": "python",
            "prompt": "Write a Python function `def spiral_order(matrix: list[list[int]]) -> list[int]:` returning all elements of a 2D matrix in clockwise spiral order. Return code in a ```python block.",
            "tests": "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]",
        },
        {
            "id": "py_23",
            "kind": "python",
            "prompt": "Write a Python function `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/` truncating toward zero). Return code in a ```python block.",
            "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
        },
        {
            "id": "py_24",
            "kind": "python",
            "prompt": "Write a Python function `def decode_ways(s: str) -> int:` returning the number of ways to decode a digit string (`'1'..'26' -> 'A'..'Z'`). Return code in a ```python block.",
            "tests": "assert decode_ways('12') == 2\nassert decode_ways('226') == 3\nassert decode_ways('06') == 0",
        },
        {
            "id": "py_25",
            "kind": "python",
            "prompt": "Write a Python function `def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning a valid topological ordering of nodes `0..n-1`, or `[]` if a cycle exists. Return code in a ```python block.",
            "tests": "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\nassert len(o) == 4 and o.index(0) < o.index(1) < o.index(3) and o.index(0) < o.index(2) < o.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []",
        },
    ]

    if_tasks: list[dict[str, Any]] = [
        {"id": "if_01", "kind": "ifeval", "prompt": "Return ONLY a valid JSON object with keys `name` (string) and `count` (integer equal to 7). No markdown fences or extra text.", "check": "json_keys", "args": {"keys": ["name", "count"], "exact_int": {"count": 7}}},
        {"id": "if_02", "kind": "ifeval", "prompt": "Write exactly 3 bullet points (each starting with `- `) explaining why sleep matters. Do not include a title or concluding sentence.", "check": "exact_bullets", "args": {"n": 3}},
        {"id": "if_03", "kind": "ifeval", "prompt": "Write a 2-sentence description of the ocean entirely in ALL UPPERCASE letters.", "check": "all_upper", "args": {"min_len": 20}},
        {"id": "if_04", "kind": "ifeval", "prompt": "Write a short paragraph about coffee in all lowercase letters with NO capital letters anywhere.", "check": "all_lower", "args": {"min_len": 20}},
        {"id": "if_05", "kind": "ifeval", "prompt": "Describe a mountain trail in 30 to 60 words without using the letter 'z' or 'Z'.", "check": "word_range_no_char", "args": {"min_w": 30, "max_w": 60, "forbidden_char": "z"}},
        {"id": "if_06", "kind": "ifeval", "prompt": "List exactly 5 European capital cities separated by commas on a single line, with no numbering.", "check": "csv_single_line", "args": {"n": 5}},
        {"id": "if_07", "kind": "ifeval", "prompt": "Answer the question 'What is 17 * 23?' and end your response with the exact line `FINAL_ANSWER: 391`.", "check": "ends_with_line", "args": {"line": "FINAL_ANSWER: 391"}},
        {"id": "if_08", "kind": "ifeval", "prompt": "Write a haiku about autumn and include the exact word `maple` at least once.", "check": "contains_word_lines", "args": {"word": "maple", "lines": 3}},
        {"id": "if_09", "kind": "ifeval", "prompt": "Return ONLY a JSON array containing the first 5 prime numbers in ascending order. No extra text.", "check": "json_exact", "args": {"expected": [2, 3, 5, 7, 11]}},
        {"id": "if_10", "kind": "ifeval", "prompt": "Explain photosynthesis in exactly 2 sentences. Do not use any bullet points.", "check": "sentence_count", "args": {"n": 2}},
        {"id": "if_11", "kind": "ifeval", "prompt": "Write a short greeting that starts with the exact phrase `Greetings, traveler:` and contains no exclamation marks.", "check": "starts_no_char", "args": {"prefix": "Greetings, traveler:", "forbidden_char": "!"}},
        {"id": "if_12", "kind": "ifeval", "prompt": "Output a markdown table with columns `Planet` and `Order` and exactly 3 data rows (Mercury, Venus, Earth).", "check": "md_table_rows", "args": {"min_pipes": 10, "must_contain": ["Mercury", "Venus", "Earth"]}},
        {"id": "if_13", "kind": "ifeval", "prompt": "Write a numbered list from `1.` to `4.` naming four distinct musical instruments, one per line.", "check": "numbered_list", "args": {"n": 4}},
        {"id": "if_14", "kind": "ifeval", "prompt": "Include BOTH keywords `entropy` and `equilibrium` in a single sentence of at most 35 words.", "check": "keywords_max_words", "args": {"keywords": ["entropy", "equilibrium"], "max_w": 35}},
        {"id": "if_15", "kind": "ifeval", "prompt": "Return ONLY a valid JSON object mapping `status` to `ok` and `items` to a list of 3 strings.", "check": "json_status_items", "args": {"status": "ok", "n_items": 3}},
        {"id": "if_16", "kind": "ifeval", "prompt": "Write a 20 to 50 word motivational message without using the word `never`.", "check": "word_range_no_word", "args": {"min_w": 20, "max_w": 50, "forbidden_word": "never"}},
        {"id": "if_17", "kind": "ifeval", "prompt": "Respond with ONLY the single word `AFFIRMATIVE` and nothing else.", "check": "exact_text", "args": {"expected": "AFFIRMATIVE"}},
        {"id": "if_18", "kind": "ifeval", "prompt": "Write two short paragraphs separated by a blank line. Each paragraph must mention `solar`.", "check": "paragraphs_word", "args": {"n": 2, "word": "solar"}},
        {"id": "if_19", "kind": "ifeval", "prompt": "Give 4 tips for readable code as bullet points starting with `* `, with no intro or outro lines.", "check": "exact_star_bullets", "args": {"n": 4}},
        {"id": "if_20", "kind": "ifeval", "prompt": "Explain binary search in 25 to 70 words and wrap the phrase `O(log n)` in backticks.", "check": "word_range_contains", "args": {"min_w": 25, "max_w": 70, "substring": "`O(log n)`"}},
        {"id": "if_21", "kind": "ifeval", "prompt": "Output exactly 3 lines: line 1 is `ALPHA`, line 2 is `BETA`, line 3 is `GAMMA`.", "check": "exact_lines", "args": {"lines": ["ALPHA", "BETA", "GAMMA"]}},
        {"id": "if_22", "kind": "ifeval", "prompt": "Write a short weather forecast that includes the exact string `72F` and contains NO digits other than `7` and `2`.", "check": "contains_and_only_digits", "args": {"substring": "72F", "allowed_digits": ["7", "2"]}},
        {"id": "if_23", "kind": "ifeval", "prompt": "Summarize why version control is useful in 15 to 40 words using ALL lowercase letters.", "check": "lower_word_range", "args": {"min_w": 15, "max_w": 40}},
        {"id": "if_24", "kind": "ifeval", "prompt": "Write a YAML block (without prose outside the block) defining `host: localhost` and `port: 8080`.", "check": "contains_all", "args": {"substrings": ["host: localhost", "port: 8080"]}},
        {"id": "if_25", "kind": "ifeval", "prompt": "Write exactly 2 sentences about robotics where the first word of the response is `Robots`.", "check": "starts_and_sentences", "args": {"prefix": "Robots", "n": 2}},
    ]
    return py_tasks + if_tasks


def grade_forgetting_output(task: dict[str, Any], raw_output: str) -> bool:
    """Deterministically grade one Python or IFEval-style forgetting task."""
    from rattle_lora.toolchain import strip_think_wrapper

    text = strip_think_wrapper(raw_output).strip()
    if not text:
        return False

    if task["kind"] == "python":
        m = re.search(r"```(?:python|py)?\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        code = m.group(1) if m else text
        script = f"{code}\n\n{task['tests']}\nprint('PY_OK')\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.returncode == 0 and "PY_OK" in proc.stdout
        except Exception:
            return False

    # IFEval-style deterministic checks
    chk = task["check"]
    args = task["args"]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    words = re.findall(r"[A-Za-z0-9_'-]+", text)

    try:
        if chk == "json_keys":
            obj = json.loads(text)
            if not isinstance(obj, dict):
                return False
            if not all(k in obj for k in args["keys"]):
                return False
            for k, v in args.get("exact_int", {}).items():
                if obj.get(k) != v or isinstance(obj.get(k), bool):
                    return False
            return True
        if chk == "exact_bullets":
            return len(lines) == args["n"] and all(ln.startswith("- ") for ln in lines)
        if chk == "exact_star_bullets":
            return len(lines) == args["n"] and all(ln.startswith("* ") for ln in lines)
        if chk == "all_upper":
            return len(text) >= args["min_len"] and text == text.upper() and any(c.isalpha() for c in text)
        if chk == "all_lower":
            return len(text) >= args["min_len"] and text == text.lower() and any(c.isalpha() for c in text)
        if chk == "word_range_no_char":
            return args["min_w"] <= len(words) <= args["max_w"] and args["forbidden_char"].lower() not in text.lower()
        if chk == "csv_single_line":
            return len(lines) == 1 and len([x.strip() for x in lines[0].split(",") if x.strip()]) == args["n"]
        if chk == "ends_with_line":
            return bool(lines) and lines[-1] == args["line"]
        if chk == "contains_word_lines":
            return len(lines) == args["lines"] and args["word"].lower() in text.lower()
        if chk == "json_exact":
            return json.loads(text) == args["expected"]
        if chk == "sentence_count":
            sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
            return len(sents) == args["n"] and not any(ln.startswith(("-", "*")) for ln in lines)
        if chk == "starts_no_char":
            return text.startswith(args["prefix"]) and args["forbidden_char"] not in text
        if chk == "md_table_rows":
            return text.count("|") >= args["min_pipes"] and all(s in text for s in args["must_contain"])
        if chk == "numbered_list":
            return len(lines) == args["n"] and all(lines[i].startswith(f"{i + 1}.") for i in range(args["n"]))
        if chk == "keywords_max_words":
            return len(words) <= args["max_w"] and all(k.lower() in text.lower() for k in args["keywords"])
        if chk == "json_status_items":
            obj = json.loads(text)
            return (
                isinstance(obj, dict)
                and obj.get("status") == args["status"]
                and isinstance(obj.get("items"), list)
                and len(obj["items"]) == args["n_items"]
                and all(isinstance(x, str) for x in obj["items"])
            )
        if chk == "word_range_no_word":
            return args["min_w"] <= len(words) <= args["max_w"] and not re.search(
                rf"\b{re.escape(args['forbidden_word'])}\b", text, flags=re.IGNORECASE
            )
        if chk == "exact_text":
            return text == args["expected"]
        if chk == "paragraphs_word":
            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            return len(paras) == args["n"] and all(args["word"].lower() in p.lower() for p in paras)
        if chk == "word_range_contains":
            return args["min_w"] <= len(words) <= args["max_w"] and args["substring"] in text
        if chk == "exact_lines":
            return lines == args["lines"]
        if chk == "contains_and_only_digits":
            allowed = set(args["allowed_digits"])
            found_digits = {c for c in text if c.isdigit()}
            return args["substring"] in text and found_digits.issubset(allowed)
        if chk == "lower_word_range":
            return text == text.lower() and args["min_w"] <= len(words) <= args["max_w"]
        if chk == "contains_all":
            return all(s in text for s in args["substrings"])
        if chk == "starts_and_sentences":
            sents = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
            return text.startswith(args["prefix"]) and len(sents) == args["n"]
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# Qwen3.5-9B Model Loading, Text-Only LoRA Selection & Safetensors Merge
# ---------------------------------------------------------------------------

def is_forbidden_lora_path(module_name: str) -> bool:
    parts = [p.lower() for p in module_name.split(".")]
    for seg in FORBIDDEN_LORA_PATH_SEGMENTS:
        if seg in parts or any(seg in p for p in parts):
            return True
    return False


def select_qwen35_lora_module_names(model: Any) -> tuple[list[str], dict[str, int]]:
    import torch.nn as nn

    selected: list[str] = []
    leaf_counts: dict[str, int] = defaultdict(int)
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if is_forbidden_lora_path(name):
            continue
        leaf = name.split(".")[-1]
        if leaf in ALLOWED_TEXT_LINEAR_LEAVES:
            selected.append(name)
            leaf_counts[leaf] += 1
    return selected, dict(sorted(leaf_counts.items()))


def verify_vision_and_mtp_frozen(model: Any) -> dict[str, Any]:
    trainable_total = 0
    all_total = 0
    bad_trainable: list[str] = []
    for name, p in model.named_parameters():
        n_el = p.numel()
        all_total += n_el
        if p.requires_grad:
            trainable_total += n_el
            if is_forbidden_lora_path(name):
                bad_trainable.append(name)
    if bad_trainable:
        raise AssertionError(f"Forbidden modules are trainable: {bad_trainable[:10]}")
    return {
        "trainable_params": trainable_total,
        "total_params": all_total,
        "trainable_pct": round(100.0 * trainable_total / max(all_total, 1), 4),
        "forbidden_trainable_count": 0,
    }


def load_qwen35_trainable_model(model_path: str) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    load_kwargs = {"torch_dtype": torch.bfloat16, "trust_remote_code": True}
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, **load_kwargs)
        print(f"[MODEL] Loaded via AutoModelForImageTextToText: {type(model).__name__}", flush=True)
    except Exception as exc:
        print(f"[MODEL] AutoModelForImageTextToText fallback ({exc}); trying AutoModelForCausalLM...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        print(f"[MODEL] Loaded via AutoModelForCausalLM: {type(model).__name__}", flush=True)

    model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
    model.to("cuda")
    return model


def attach_qwen35_text_lora(
    model: Any,
    r: int = 32,
    alpha: int = 64,
    dropout: float = 0.05,
) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, get_peft_model

    for p in model.parameters():
        p.requires_grad = False

    selected_modules, leaf_counts = select_qwen35_lora_module_names(model)
    assert len(selected_modules) > 0, "Zero text-backbone Linear modules selected for LoRA!"
    print(f"[LORA] Selected {len(selected_modules)} text-backbone linear layers: {leaf_counts}", flush=True)

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=selected_modules,
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.enable_input_require_grads()
    try:
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        peft_model.gradient_checkpointing_enable()

    freeze_report = verify_vision_and_mtp_frozen(peft_model)
    freeze_report["selected_linear_count"] = len(selected_modules)
    freeze_report["leaf_counts"] = leaf_counts
    print(
        f"[LORA] Trainable={freeze_report['trainable_params']:,} / {freeze_report['total_params']:,} "
        f"({freeze_report['trainable_pct']}%) | forbidden_trainable=0 (VERIFIED)",
        flush=True,
    )
    return peft_model, freeze_report


def cast_adapter_to_bfloat16(adapter_dir: str | Path) -> float:
    """Cast saved PEFT `adapter_model.safetensors` to bfloat16 (matching Qwen3.5-9B BF16) and return size in MB."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    ad_path = Path(adapter_dir) / "adapter_model.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(ad_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
    save_file(tensors, str(ad_path))
    return round(ad_path.stat().st_size / (1024 * 1024), 2)


def merge_adapter_dir_into_safetensors_copy(
    adapter_dir: str | Path,
    base_snapshot_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Fast CPU safetensors merge of a saved PEFT LoRA adapter into a copy of `base_snapshot_dir`.

    Produces a clean merged HF directory ready for native SGLang serving in ~8-15 seconds
    without allocating any GPU VRAM!
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.perf_counter()
    ad_dir = Path(adapter_dir)
    src = Path(base_snapshot_dir)
    dst = Path(out_dir)
    tmp_dst = Path(f"{out_dir}.tmp_{os.getpid()}")
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    tmp_dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / rank

    ad_file = ad_dir / "adapter_model.safetensors"
    assert ad_file.exists(), f"Missing {ad_file}"

    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}
    with safe_open(str(ad_file), framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".sft_ref." in k:
                continue
            if ".lora_A." in k:
                prefix = k.split(".lora_A.")[0]
                lora_a[prefix] = f.get_tensor(k).to(dtype=torch.float32)
            elif ".lora_B." in k:
                prefix = k.split(".lora_B.")[0]
                lora_b[prefix] = f.get_tensor(k).to(dtype=torch.float32)

    deltas_by_suffix: dict[str, torch.Tensor] = {}
    for prefix, a_w in lora_a.items():
        b_w = lora_b[prefix]
        clean = prefix
        if clean.startswith("base_model.model."):
            clean = clean[len("base_model.model.") :]
        elif clean.startswith("base_model."):
            clean = clean[len("base_model.") :]
        deltas_by_suffix[f"{clean}.weight"] = (b_w @ a_w) * scale

    assert len(deltas_by_suffix) > 0, f"No LoRA pairs found in {ad_file}"

    for p in src.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, tmp_dst / p.name)

    idx_file = src / "model.safetensors.index.json"
    if idx_file.exists():
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        shards = sorted({src / v for v in idx["weight_map"].values()})
        all_base_keys = set(idx["weight_map"].keys())
    else:
        single = src / "model.safetensors"
        assert single.exists(), f"No safetensors found in {src}"
        shards = [single]
        with safe_open(str(single), framework="pt", device="cpu") as f:
            all_base_keys = set(f.keys())

    resolved_deltas: dict[str, torch.Tensor] = {}
    for dkey, dval in deltas_by_suffix.items():
        if dkey in all_base_keys:
            resolved_deltas[dkey] = dval
        elif f"model.{dkey}" in all_base_keys:
            resolved_deltas[f"model.{dkey}"] = dval
        elif dkey.startswith("model.") and dkey[len("model.") :] in all_base_keys:
            resolved_deltas[dkey[len("model.") :]] = dval
        else:
            matches = [bk for bk in all_base_keys if bk.endswith(f".{dkey}") or bk == dkey]
            assert len(matches) == 1, f"Could not map LoRA key {dkey!r} (matches={matches})"
            resolved_deltas[matches[0]] = dval

    for k in resolved_deltas:
        assert not is_forbidden_lora_path(k), f"Refusing to modify forbidden key: {k}"

    n_updated = 0
    for shard_path in shards:
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if k in resolved_deltas:
                    d = resolved_deltas[k]
                    w = (w.to(torch.float32) + d).to(w.dtype)
                    n_updated += 1
                out_tensors[k] = w
        save_file(out_tensors, str(tmp_dst / shard_path.name))

    if dst.exists():
        shutil.rmtree(dst)
    tmp_dst.rename(dst)
    dt = round(time.perf_counter() - t0, 2)
    print(f"[MERGE] Merged {n_updated} LoRA layers into {dst} in {dt}s", flush=True)
    return {"merged_layers": n_updated, "merge_sec": dt, "out_dir": str(dst)}


# ---------------------------------------------------------------------------
# Fast SGLang Blackwell B200 Batched Generation
# ---------------------------------------------------------------------------

def _apply_chat_template_safe(
    tok: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _inspect_sglang_flags() -> set[str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "sglang.launch_server", "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout + "\n" + proc.stderr))
    except Exception:
        return set()


class SGLangServer:
    """Managed SGLang child server process with clean GPU teardown."""

    def __init__(self, model_path: str, tag: str = "eval", port: int = SGLANG_PORT) -> None:
        self.model_path = model_path
        self.tag = tag
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = Path(f"/tmp/sglang_{tag}.log")
        self.proc: Optional[subprocess.Popen[Any]] = None
        self.launch_sec: float = 0.0

    def start(self, timeout_sec: int = 300) -> None:
        import httpx

        supported = _inspect_sglang_flags()
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--dtype",
            "bfloat16",
            "--mem-fraction-static",
            "0.84",
            "--context-length",
            "24576",
            "--trust-remote-code",
        ]
        if "--disable-flashinfer-autotune" in supported:
            cmd.append("--disable-flashinfer-autotune")
        if "--mamba-radix-cache-strategy" in supported:
            cmd.extend(["--mamba-radix-cache-strategy", "extra_buffer"])
        elif "--mamba-scheduler-strategy" in supported:
            cmd.extend(["--mamba-scheduler-strategy", "extra_buffer"])
        if "--mamba-ssm-dtype" in supported:
            cmd.extend(["--mamba-ssm-dtype", "bfloat16"])

        print(f"[SGLANG:{self.tag}] Launching: {' '.join(cmd)}", flush=True)

        t0 = time.monotonic()
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = t0 + timeout_sec
        with httpx.Client(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                    raise RuntimeError(f"SGLang exited early (rc={self.proc.returncode}):\n{tail}")
                try:
                    resp = client.get(f"{self.base_url}/health")
                    if resp.status_code == 200:
                        self.launch_sec = round(time.monotonic() - t0, 2)
                        print(f"[SGLANG:{self.tag}] Ready in {self.launch_sec}s ({self.model_path})", flush=True)
                        return
                except Exception:
                    pass
                time.sleep(1.5)
        self.stop()
        tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
        raise TimeoutError(f"SGLang failed to start within {timeout_sec}s:\n{tail}")

    def stop(self) -> None:
        if self.proc is not None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self.proc = None
        if hasattr(self, "_log_fh") and self._log_fh:
            try:
                self._log_fh.close()
            except Exception:
                pass
        time.sleep(2.0)


async def _async_sglang_generate(
    base_url: str,
    prompts: list[str],
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_new_tokens: int = 2048,
    n_samples: int = 1,
    concurrency: int = 32,
) -> list[list[dict[str, Any]]]:
    import httpx

    sem = asyncio.Semaphore(max(1, concurrency))
    results: list[list[dict[str, Any]]] = [[] for _ in prompts]

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0)) as client:

        async def _one(p_idx: int, prompt_text: str, s_idx: int) -> tuple[int, int, dict[str, Any]]:
            payload: dict[str, Any] = {
                "text": prompt_text,
                "sampling_params": {
                    "temperature": float(temperature),
                    "top_p": float(top_p if temperature > 0.0 else 1.0),
                    "max_new_tokens": int(max_new_tokens),
                },
            }
            async with sem:
                resp = await client.post(f"{base_url}/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
                meta = data.get("meta_info", {}) or {}
                return p_idx, s_idx, {
                    "text": data.get("text", ""),
                    "prompt_tokens": int(meta.get("prompt_tokens", 0)),
                    "completion_tokens": int(meta.get("completion_tokens", 0)),
                    "finish_reason": meta.get("finish_reason", ""),
                }

        tasks = [
            asyncio.create_task(_one(p_idx, p_txt, s_idx))
            for p_idx, p_txt in enumerate(prompts)
            for s_idx in range(n_samples)
        ]
        buckets: list[list[Optional[dict[str, Any]]]] = [[None] * n_samples for _ in prompts]
        for fut in asyncio.as_completed(tasks):
            p_idx, s_idx, rec = await fut
            buckets[p_idx][s_idx] = rec
        for i in range(len(prompts)):
            results[i] = [r for r in buckets[i] if r is not None]
    return results


def generate_with_sglang(
    model_path: str,
    prompts: list[str],
    tag: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_new_tokens: int = 2048,
    n_samples: int = 1,
    concurrency: int = 32,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    srv = SGLangServer(model_path=model_path, tag=tag)
    srv.start()
    t0 = time.perf_counter()
    try:
        outs = asyncio.run(
            _async_sglang_generate(
                srv.base_url,
                prompts,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                n_samples=n_samples,
                concurrency=concurrency,
            )
        )
    finally:
        srv.stop()
    gen_sec = round(time.perf_counter() - t0, 2)
    total_comp_toks = sum(r["completion_tokens"] for grp in outs for r in grp)
    prompt_toks = [grp[0]["prompt_tokens"] for grp in outs if grp]
    stats = {
        "launch_sec": srv.launch_sec,
        "gen_sec": gen_sec,
        "total_completion_tokens": total_comp_toks,
        "tok_per_sec": round(total_comp_toks / max(gen_sec, 1e-3), 1),
        "avg_prompt_tokens": round(statistics.mean(prompt_toks), 1) if prompt_toks else 0.0,
        "max_prompt_tokens": max(prompt_toks) if prompt_toks else 0,
    }
    return outs, stats


# ---------------------------------------------------------------------------
# Subprocess GPU Workers: SFT & Online GRPO Round (100% Clean VRAM Isolation)
# ---------------------------------------------------------------------------

def _worker_sft(cfg: dict[str, Any]) -> None:
    import torch
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base_model_dir = cfg["base_model_dir"]
    sft_jsonl = Path(cfg["sft_jsonl"])
    train_rl_jsonl = cfg.get("train_rl_jsonl")
    eval_jsonl = cfg.get("eval_jsonl")
    rl_upsample = int(cfg.get("rl_upsample", 2))
    out_adapter_dir = Path(cfg["out_adapter_dir"])
    metrics_path = Path(cfg["metrics_json"])

    epochs = int(cfg.get("epochs", 3))
    lr = float(cfg.get("lr", 1.5e-4))
    max_seq_len = int(cfg.get("max_seq_len", 4096))
    micro_bs = int(cfg.get("micro_batch_size", 4))
    grad_accum = int(cfg.get("grad_accum", 4))
    lora_r = int(cfg.get("lora_r", 32))
    lora_alpha = int(cfg.get("lora_alpha", 64))

    tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    forbidden_eval_slugs: set[str] = set()
    if eval_jsonl and Path(eval_jsonl).exists():
        forbidden_eval_slugs = {
            str(json.loads(ln)["slug"])
            for ln in Path(eval_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    raw_rows, corpus_counts = build_sft_corpus_rows(
        sft_jsonl=sft_jsonl,
        train_rl_jsonl=train_rl_jsonl,
        rl_upsample=rl_upsample,
        forbidden_eval_slugs=forbidden_eval_slugs,
    )
    print(f"[SFT] Corpus mix (0% Rattle-100 overlap verified): {corpus_counts}", flush=True)

    eos_str = tok.eos_token or "<|im_end|>"
    examples: list[tuple[list[int], list[int]]] = []
    skipped = 0
    for row_i, row in enumerate(raw_rows):
        msgs = row["messages"]
        prefix_text = _apply_chat_template_safe(tok, msgs[:-1], add_generation_prompt=True, enable_thinking=False)
        full_text_tpl = _apply_chat_template_safe(tok, msgs, add_generation_prompt=False, enable_thinking=False)
        if full_text_tpl.startswith(prefix_text):
            full_text = full_text_tpl
        else:
            full_text = prefix_text + str(msgs[-1]["content"]) + eos_str
        prefix_ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
        comp_ids = tok(full_text[len(prefix_text) :], add_special_tokens=False)["input_ids"]
        if tok.eos_token_id is not None and (not comp_ids or comp_ids[-1] != tok.eos_token_id):
            comp_ids = comp_ids + [tok.eos_token_id]
        full_ids = (prefix_ids + comp_ids)[:max_seq_len]
        prompt_len = min(len(prefix_ids), len(full_ids))
        if len(full_ids) - prompt_len < 8:
            skipped += 1
            continue
        if row_i == 0:
            print(
                f"[SFT] Template boundary check: prefix_tail={prefix_text[-50:]!r} | "
                f"target_head={tok.decode(full_ids[prompt_len : prompt_len + 16])!r}",
                flush=True,
            )
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        examples.append((full_ids, labels))

    print(
        f"[SFT] Tokenized {len(examples)}/{len(raw_rows)} examples (skipped={skipped}, max_seq_len={max_seq_len})",
        flush=True,
    )

    model = load_qwen35_trainable_model(base_model_dir)
    model, freeze_report = attach_qwen35_text_lora(model, r=lora_r, alpha=lora_alpha, dropout=0.05)
    model.train()

    steps_per_epoch = math.ceil(len(examples) / (micro_bs * grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    pad_id = tok.pad_token_id
    rng = random.Random(seed)
    global_step = 0
    loss_history: list[dict[str, Any]] = []

    for ep in range(epochs):
        rng.shuffle(examples)
        ep_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        accum_loss = 0.0

        for idx in range(0, len(examples), micro_bs):
            batch = examples[idx : idx + micro_bs]
            max_len = max(len(x[0]) for x in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device="cuda")
            attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device="cuda")
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device="cuda")
            for bi, (ids, lbs) in enumerate(batch):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
                attn_mask[bi, :L] = 1
                labels[bi, :L] = torch.tensor(lbs, dtype=torch.long, device="cuda")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(out.loss.detach().item())
            accum_count += 1

            is_last = (idx + micro_bs) >= len(examples)
            if accum_count >= grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = accum_loss / max(accum_count, 1)
                ep_losses.append(step_loss)
                if global_step % 10 == 0 or global_step == 1 or is_last:
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"[SFT] ep={ep + 1}/{epochs} step={global_step}/{total_steps} "
                        f"loss={step_loss:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )
                    loss_history.append({"step": global_step, "epoch": ep + 1, "loss": round(step_loss, 4)})
                accum_count = 0
                accum_loss = 0.0

        print(f"[SFT] Epoch {ep + 1} mean loss = {statistics.mean(ep_losses):.4f}", flush=True)

    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_adapter_dir))
    ad_bytes = (out_adapter_dir / "adapter_model.safetensors").stat().st_size
    wall_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "wall_sec": wall_sec,
        "epochs": epochs,
        "total_steps": global_step,
        "examples": len(examples),
        "corpus_counts": corpus_counts,
        "adapter_size_mb": round(ad_bytes / (1024 * 1024), 2),
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "freeze_report": freeze_report,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[SFT] Saved adapter ({metrics['adapter_size_mb']} MB) in {wall_sec}s", flush=True)


def _sequence_completion_logprobs(
    model: Any,
    full_ids: list[int],
    prompt_len: int,
) -> Any:
    """Compute per-token log-probabilities for completion tokens `[prompt_len:]`."""
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
    attn_mask = torch.ones_like(input_ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits  # [1, T, V]
    # Position t predicts token t+1 -> completion starts at target index `prompt_len`
    shift_logits = logits[0, prompt_len - 1 : -1, :].float()
    target_ids = input_ids[0, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_logp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return tok_logp


def _save_default_adapter(model: Any, dst_dir: Path) -> None:
    """Save only the `"default"` PEFT adapter directly into `dst_dir` across all PEFT versions."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    try:
        model.save_pretrained(str(dst_dir), selected_adapters=["default"])
    except TypeError:
        model.save_pretrained(str(dst_dir))
    nested = dst_dir / "default"
    if not (dst_dir / "adapter_model.safetensors").exists() and (nested / "adapter_model.safetensors").exists():
        for f in nested.iterdir():
            shutil.move(str(f), str(dst_dir / f.name))
        shutil.rmtree(nested, ignore_errors=True)
    assert (dst_dir / "adapter_model.safetensors").exists(), f"Adapter not saved at {dst_dir}"
    # Verify standalone single-adapter artifact (strip any accidental sft_ref tensors)
    from safetensors import safe_open
    from safetensors.torch import save_file

    ad_path = dst_dir / "adapter_model.safetensors"
    with safe_open(str(ad_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if any(".sft_ref." in k for k in keys):
            clean_tensors = {k: f.get_tensor(k) for k in keys if ".sft_ref." not in k}
            save_file(clean_tensors, str(ad_path))


def _worker_grpo_round(cfg: dict[str, Any]) -> None:
    """1 Online DAPO/GRPO Round on standalone PEFT adapter with frozen SFT reference adapter."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    round_idx = int(cfg["round_idx"])
    base_model_dir = cfg["base_model_dir"]
    sft_adapter_dir = Path(cfg["sft_adapter_dir"])
    cur_adapter_dir = Path(cfg["cur_adapter_dir"])
    out_adapter_dir = Path(cfg["out_adapter_dir"])
    rollouts_path = Path(cfg["rollouts_jsonl"])
    metrics_path = Path(cfg["metrics_json"])

    kl_beta = float(cfg.get("kl_beta", 0.04))
    eps_low = float(cfg.get("eps_low", 0.20))
    eps_high = float(cfg.get("eps_high", 0.28))
    lr = float(cfg.get("lr", 4e-6))
    prompts_per_step = int(cfg.get("prompts_per_step", 4))
    max_seq_len = int(cfg.get("max_seq_len", 4096))
    step_kl_abort = float(cfg.get("step_kl_abort", 0.25))
    max_grad_norm = float(cfg.get("max_grad_norm", 0.5))

    tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    groups = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    active_groups = [g for g in groups if g.get("active", False)]
    print(f"[GRPO:R{round_idx + 1}] Active groups: {len(active_groups)}/{len(groups)}", flush=True)

    if not active_groups:
        out_adapter_dir.mkdir(parents=True, exist_ok=True)
        if cur_adapter_dir != out_adapter_dir:
            shutil.copytree(cur_adapter_dir, out_adapter_dir, dirs_exist_ok=True)
        metrics_path.write_text(
            json.dumps(
                {
                    "round_idx": round_idx,
                    "active_groups": 0,
                    "grad_steps": 0,
                    "kl_aborted": False,
                    "wall_sec": round(time.perf_counter() - t0, 2),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return

    base_model = load_qwen35_trainable_model(base_model_dir)
    for p in base_model.parameters():
        p.requires_grad = False

    # Load trainable RL adapter ("default") + frozen SFT reference adapter ("sft_ref") on SAME base model!
    model = PeftModel.from_pretrained(base_model, str(cur_adapter_dir), adapter_name="default", is_trainable=True)
    model.load_adapter(str(sft_adapter_dir), adapter_name="sft_ref", is_trainable=False)
    model.set_adapter("default")
    model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    assert len(trainable_params) > 0, "No trainable LoRA parameters found in GRPO worker!"
    for n, p in model.named_parameters():
        if "sft_ref" in n:
            p.requires_grad = False
    verify_vision_and_mtp_frozen(model)

    same_as_ref = cur_adapter_dir.resolve() == sft_adapter_dir.resolve()
    # Pre-tokenize active rollouts & cache old_logps + ref_logps (no_grad)
    prepared_groups: list[list[dict[str, Any]]] = []
    model.eval()
    with torch.no_grad():
        for grp in active_groups:
            prompt_ids = tok(grp["prompt_text"], add_special_tokens=False)["input_ids"]
            items: list[dict[str, Any]] = []
            for r in grp["rollouts"]:
                adv = float(r["advantage"])
                if abs(adv) < 1e-8:
                    continue
                comp_ids = tok(r["text"], add_special_tokens=False)["input_ids"]
                if tok.eos_token_id is not None and (not comp_ids or comp_ids[-1] != tok.eos_token_id):
                    comp_ids = comp_ids + [tok.eos_token_id]
                full_ids = (prompt_ids + comp_ids)[:max_seq_len]
                p_len = len(prompt_ids)
                if len(full_ids) - p_len < 4:
                    continue
                model.set_adapter("default")
                old_lp = _sequence_completion_logprobs(model, full_ids, p_len).detach().cpu()
                if same_as_ref:
                    ref_lp = old_lp
                else:
                    model.set_adapter("sft_ref")
                    ref_lp = _sequence_completion_logprobs(model, full_ids, p_len).detach().cpu()
                items.append(
                    {
                        "full_ids": full_ids,
                        "prompt_len": p_len,
                        "advantage": adv,
                        "old_logp": old_lp,
                        "ref_logp": ref_lp,
                    }
                )
            if items:
                prepared_groups.append(items)

    model.set_adapter("default")
    # Disable dropout during online RL so policy logprobs match eval-mode old_lp/ref_lp exactly
    import torch.nn as nn

    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.train()
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    n_planned_steps = max(1, math.ceil(len(prepared_groups) / max(prompts_per_step, 1)))
    warmup_steps = min(2, n_planned_steps)

    grad_steps = 0
    step_kls: list[float] = []
    step_losses: list[float] = []
    kl_aborted = False

    # Keep backup of weights before round in case KL spikes
    backup_dir = Path(f"/tmp/grpo_backup_r{round_idx}")
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    _save_default_adapter(model, backup_dir)

    for start in range(0, len(prepared_groups), prompts_per_step):
        chunk = prepared_groups[start : start + prompts_per_step]
        total_rollouts = sum(len(g) for g in chunk)
        if total_rollouts == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        batch_kl_vals: list[float] = []
        batch_loss_val = 0.0

        for grp_items in chunk:
            for item in grp_items:
                new_lp = _sequence_completion_logprobs(model, item["full_ids"], item["prompt_len"])
                old_lp = item["old_logp"].to("cuda")
                ref_lp = item["ref_logp"].to("cuda")
                adv = torch.tensor(item["advantage"], dtype=torch.float32, device="cuda")

                log_ratio = torch.clamp(new_lp - old_lp, min=-10.0, max=10.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
                surr = torch.minimum(ratio * adv, clipped_ratio * adv)

                # Non-negative Schulman k3 KL(pi || pi_sft)
                ref_diff = torch.clamp(ref_lp - new_lp, min=-10.0, max=10.0)
                kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

                loss_i = (-surr.mean() + kl_beta * kl_tok.mean()) / total_rollouts
                loss_i.backward()

                batch_loss_val += float(loss_i.detach().item())
                batch_kl_vals.append(float(kl_tok.mean().detach().item()))

        mean_kl = statistics.mean(batch_kl_vals) if batch_kl_vals else 0.0
        if mean_kl > step_kl_abort:
            print(
                f"[GRPO:R{round_idx + 1}] KL ABORT triggered! step_kl={mean_kl:.4f} > {step_kl_abort}. "
                f"Keeping previous safe weights.",
                flush=True,
            )
            kl_aborted = True
            optimizer.zero_grad(set_to_none=True)
            break

        # Linear warmup over first 2 steps of each round to prevent early AdamW KL spikes
        step_idx_next = grad_steps + 1
        cur_lr = lr * min(1.0, step_idx_next / max(warmup_steps, 1))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        grad_steps += 1
        step_kls.append(mean_kl)
        step_losses.append(batch_loss_val)

        # Save last-good snapshot after each safe step
        _save_default_adapter(model, backup_dir)
        print(
            f"[GRPO:R{round_idx + 1}] step={grad_steps}/{n_planned_steps} loss={batch_loss_val:.4f} kl={mean_kl:.4f} lr={cur_lr:.2e}",
            flush=True,
        )

    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    # Save ONLY the standalone `"default"` adapter (directly pluggable onto stock Qwen/Qwen3.5-9B!)
    if kl_aborted:
        shutil.copytree(backup_dir, out_adapter_dir, dirs_exist_ok=True)
    else:
        _save_default_adapter(model, out_adapter_dir)

    metrics = {
        "round_idx": round_idx,
        "active_groups": len(prepared_groups),
        "grad_steps": grad_steps,
        "mean_loss": round(statistics.mean(step_losses), 4) if step_losses else 0.0,
        "mean_kl": round(statistics.mean(step_kls), 5) if step_kls else 0.0,
        "max_kl": round(max(step_kls), 5) if step_kls else 0.0,
        "kl_aborted": kl_aborted,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[GRPO:R{round_idx + 1}] Done: {json.dumps(metrics)}", flush=True)


# ---------------------------------------------------------------------------
# Modal B200 App & Orchestration
# ---------------------------------------------------------------------------

if HAS_MODAL:
    CACHE_VOL = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    image = (
        modal.Image.from_registry("lmsysorg/sglang:v1.0.0-cu130-runtime")
        .entrypoint([])
        .apt_install("zstd", "binutils", "gcc", "libc6-dev")
        .uv_pip_install(
            "peft",
            "accelerate",
            "safetensors",
            "httpx",
            "einops",
            "ninja",
        )
        .run_commands(
            # Pure-Triton fla-core + flash-linear-attention (--no-deps preserves exact SGLang torch/triton/transformers ABI!)
            "python3 -m pip install --no-cache-dir --no-deps fla-core flash-linear-attention",
            (
                "python3 -c \""
                "import sglang, transformers, peft, torch; "
                "import fla; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; "
                "print('ENV_OK:', sglang.__version__, transformers.__version__, peft.__version__, torch.__version__, chunk_gated_delta_rule)\""
            ),
        )
        .add_local_dir(str(REPO_ROOT / "src" / "rattle_lora"), remote_path="/app/src/rattle_lora")
        .add_local_dir(str(REPO_ROOT / "data"), remote_path="/app/data")
        .add_local_dir(str(REPO_ROOT / "prompts"), remote_path="/app/prompts")
        .add_local_file(
            str(REPO_ROOT / "scripts" / "run_rattle_lora_b200.py"),
            remote_path="/app/scripts/run_rattle_lora_b200.py",
        )
    )

    app = modal.App(APP_NAME, image=image)

    def _run_subprocess_worker(mode: str, cfg: dict[str, Any]) -> None:
        cfg_file = Path(f"/tmp/worker_{mode}_{os.getpid()}.json")
        cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            "/app/scripts/run_rattle_lora_b200.py",
            "--worker",
            mode,
            "--worker-cfg",
            str(cfg_file),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = f"/app/src:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(cmd, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"GPU worker `{mode}` failed with exit code {proc.returncode}")

    def _ensure_base_model_cached() -> str:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(
            repo_id=MODEL_ID,
            cache_dir="/cache/hf/hub",
        )
        print(f"[HF] Base model ready at {local_dir}", flush=True)
        return local_dir

    def _save_results(results: dict[str, Any], total_elapsed_sec: float) -> None:
        results["elapsed_sec"] = round(total_elapsed_sec, 2)
        results["budget"] = check_budget_guard(total_elapsed_sec)
        out = Path(RESULTS_JSON_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        CACHE_VOL.commit()
        print(
            f"[BUDGET] Cumulative B200 elapsed={results['elapsed_sec']}s | "
            f"spent=${results['budget']['spent_usd']:.2f} / ${HARD_BUDGET_USD:.2f}",
            flush=True,
        )

    def _evaluate_arm(
        arm_name: str,
        model_path: str,
        eval_problems: list[dict[str, Any]],
        tok: Any,
        tc: Any,
        steelman_prompt: str,
        eval_verify_mode: str = "full",
        pass_k: int = 1,
        max_new_tokens: int = 2048,
        enable_thinking: bool = False,
        sglang_base_url: Optional[str] = None,
    ) -> dict[str, Any]:
        from rattle_lora.toolchain import grade_batch_parallel

        prompts = [
            _apply_chat_template_safe(
                tok,
                build_arm_messages(p, arm_name, steelman_prompt=steelman_prompt),
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for p in eval_problems
        ]

        owned_srv: Optional[SGLangServer] = None
        if sglang_base_url is None:
            owned_srv = SGLangServer(model_path=model_path, tag=f"eval_{arm_name}")
            owned_srv.start()
            base_url = owned_srv.base_url
            launch_sec = owned_srv.launch_sec
        else:
            base_url = sglang_base_url
            launch_sec = 0.0

        try:
            # Pass@1 greedy (T=0.0)
            t_g1 = time.perf_counter()
            outs_greedy = asyncio.run(
                _async_sglang_generate(
                    base_url,
                    prompts,
                    temperature=0.0,
                    top_p=1.0,
                    max_new_tokens=max_new_tokens,
                    n_samples=1,
                    concurrency=24,
                )
            )
            gen_sec = round(time.perf_counter() - t_g1, 2)
            total_comp_toks = sum(r["completion_tokens"] for grp in outs_greedy for r in grp)
            prompt_toks = [grp[0]["prompt_tokens"] for grp in outs_greedy if grp]
            comp_toks = [grp[0]["completion_tokens"] for grp in outs_greedy if grp]
            gen_stats = {
                "launch_sec": launch_sec,
                "gen_sec": gen_sec,
                "avg_latency_sec": round(gen_sec / max(len(eval_problems), 1), 3),
                "total_completion_tokens": total_comp_toks,
                "avg_completion_tokens": round(statistics.mean(comp_toks), 1) if comp_toks else 0.0,
                "tok_per_sec": round(total_comp_toks / max(gen_sec, 1e-3), 1),
                "avg_prompt_tokens": round(statistics.mean(prompt_toks), 1) if prompt_toks else 0.0,
                "max_prompt_tokens": max(prompt_toks) if prompt_toks else 0,
                "enable_thinking": enable_thinking,
                "max_new_tokens": max_new_tokens,
            }

            outs_k = None
            gen_k_stats = None
            if pass_k > 1:
                t_gk = time.perf_counter()
                outs_k = asyncio.run(
                    _async_sglang_generate(
                        base_url,
                        prompts,
                        temperature=0.6,
                        top_p=0.95,
                        max_new_tokens=max_new_tokens,
                        n_samples=pass_k,
                        concurrency=32,
                    )
                )
                gen_k_sec = round(time.perf_counter() - t_gk, 2)
                k_comp_toks = sum(r["completion_tokens"] for grp in outs_k for r in grp)
                gen_k_stats = {
                    "k": pass_k,
                    "gen_sec": gen_k_sec,
                    "total_completion_tokens": k_comp_toks,
                    "tok_per_sec": round(k_comp_toks / max(gen_k_sec, 1e-3), 1),
                }
        finally:
            if owned_srv is not None:
                owned_srv.stop()

        items_p1 = [(outs_greedy[i][0]["text"], eval_problems[i]) for i in range(len(eval_problems))]
        t_gr0 = time.monotonic()
        grades_p1 = [
            g.to_dict()
            for g in grade_batch_parallel(
                items_p1,
                tc=tc,
                rl_verify_mode=eval_verify_mode,
                max_workers=16,
                verify_concurrency=4,
                verify_threads=4,
                verify_timeout_sec=45,
            )
        ]
        grade_sec = round(time.monotonic() - t_gr0, 2)

        # Save representative verified Hard/Medium outputs for inspection & reporting
        solved_examples: list[dict[str, Any]] = []
        hard_kept = 0
        med_kept = 0
        for idx, g in enumerate(grades_p1):
            if not g.get("verified_pass"):
                continue
            diff = g.get("difficulty")
            if diff == "hard" and hard_kept < 6:
                hard_kept += 1
            elif diff == "medium" and med_kept < 4:
                med_kept += 1
            else:
                continue
            solved_examples.append(
                {
                    "problem_id": g["problem_id"],
                    "slug": g["slug"],
                    "difficulty": diff,
                    "title": eval_problems[idx].get("title", ""),
                    "compile_ms": g["compile_ms"],
                    "verify_ms": g["verify_ms"],
                    "output": outs_greedy[idx][0]["text"][:6000],
                }
            )

        pass_k_groups = None
        grade_k_sec = 0.0
        if pass_k > 1 and outs_k is not None:
            t_grk = time.monotonic()
            flat_items = [
                (outs_k[i][j]["text"], eval_problems[i])
                for i in range(len(eval_problems))
                for j in range(pass_k)
            ]
            flat_grades = [
                g.to_dict()
                for g in grade_batch_parallel(
                    flat_items,
                    tc=tc,
                    rl_verify_mode=eval_verify_mode,
                    max_workers=16,
                    verify_concurrency=4,
                    verify_threads=4,
                    verify_timeout_sec=45,
                )
            ]
            grade_k_sec = round(time.monotonic() - t_grk, 2)
            pass_k_groups = [flat_grades[i * pass_k : (i + 1) * pass_k] for i in range(len(eval_problems))]

        scoreboard = compute_scoreboard(grades_p1, pass_k_groups=pass_k_groups)
        v4_msg = f" | Verified@{pass_k}={scoreboard.get(f'verified_at_{pass_k}', 0.0):.1f}%" if pass_k > 1 else ""
        print(
            f"[ARM:{arm_name}] Compile@1={scoreboard['compile_at_1']:.1f}% | "
            f"Pass@1 IO={scoreboard['io_pass_at_1']:.1f}% | "
            f"Verified@1={scoreboard['verified_at_1']:.1f}%{v4_msg} | "
            f"avg_prompt_tok={gen_stats['avg_prompt_tokens']} | "
            f"gen={gen_stats['gen_sec']}s grade={grade_sec}s grade_k={grade_k_sec}s",
            flush=True,
        )
        return {
            "arm": arm_name,
            "avg_prompt_tokens": gen_stats["avg_prompt_tokens"],
            "max_prompt_tokens": gen_stats["max_prompt_tokens"],
            "avg_completion_tokens": gen_stats["avg_completion_tokens"],
            "avg_latency_sec": gen_stats["avg_latency_sec"],
            "gen_stats": gen_stats,
            "gen_k_stats": gen_k_stats,
            "grade_sec": grade_sec,
            "grade_k_sec": grade_k_sec,
            "scoreboard": scoreboard,
            "solved_examples": solved_examples,
            "per_problem": grades_p1,
        }

    @app.function(
        gpu="B200",
        cpu=16.0,
        memory=65536,
        timeout=10200,
        volumes={"/cache": CACHE_VOL},
        env={
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
        },
    )
    def run_rattle_lora_pipeline(
        stage: str = "all",
        resume: bool = True,
        fresh_posttrain: bool = False,
        fresh_grpo: bool = False,
        prior_elapsed_override: float = 0.0,
        rl_verify_mode: str = "trial",
        eval_verify_mode: str = "full",
        pass_k: int = 4,
        sft_epochs: int = 2,
        grpo_rounds: int = 3,
        grpo_prompts_per_round: int = 84,
        grpo_g: int = 8,
        seed: int = 42,
    ) -> dict[str, Any]:
        if stage not in VALID_STAGES:
            raise ValueError(f"Unknown stage={stage!r}; expected one of {VALID_STAGES}")

        sys.path.insert(0, "/app/src")
        from transformers import AutoTokenizer

        from rattle_lora.toolchain import grade_batch_parallel, load_toolchain

        wall_t0 = time.monotonic()
        CACHE_VOL.reload()

        # Verify bootstrap toolchain is ready
        ready_path = Path(CACHE_TOOLCHAIN_ROOT) / "READY.json"
        if not ready_path.exists():
            raise FileNotFoundError(
                f"{ready_path} missing! Run bootstrap_rattle_modal.py before launching B200."
            )
        tc = load_toolchain(cache_root=CACHE_TOOLCHAIN_ROOT, local_dir=LOCAL_TOOLCHAIN_DIR, extract_bundle=True)
        base_model_dir = _ensure_base_model_cached()
        tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
        steelman_prompt = load_steelman_prompt("/app/prompts/steelman_rattle_prompt.md")

        eval_problems = [
            json.loads(ln)
            for ln in Path("/app/data/rattle100_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        all_rl_problems = [
            json.loads(ln)
            for ln in Path("/app/data/rattle_train_rl.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        sft_bridge_rl, rl_problems = split_train_rl_for_sft_and_grpo(all_rl_problems)
        print(
            f"[SPLIT] Disjoint train_rl split: {len(sft_bridge_rl)} SFT-bridge tasks "
            f"({sorted(SFT_BRIDGE_RL_CATEGORIES)}) | {len(rl_problems)} strictly-unseen GRPO-only tasks "
            f"({sorted({p['category'] for p in rl_problems})})",
            flush=True,
        )

        # Load existing incremental results when resuming
        res_path = Path(RESULTS_JSON_PATH)
        if resume and res_path.exists():
            results: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
            prior_elapsed = max(float(results.get("elapsed_sec", 0.0)), float(prior_elapsed_override))
            if fresh_posttrain:
                print(
                    f"[RESET] fresh_posttrain=True: preserving Stage A baselines "
                    f"({[k for k in results.get('arms', {}) if k.startswith('base_')]}) "
                    f"and clearing SFT/GRPO/forgetting checkpoints (prior_elapsed={prior_elapsed:.1f}s).",
                    flush=True,
                )
                for arm_k in ("lora_sft", "lora_sft_grpo"):
                    results.get("arms", {}).pop(arm_k, None)
                results["sft"] = {}
                results["grpo"] = {"rounds": []}
                results["forgetting"] = {}
                results["config"] = {
                    "rl_verify_mode": rl_verify_mode,
                    "eval_verify_mode": eval_verify_mode,
                    "pass_k": pass_k,
                    "sft_epochs": sft_epochs,
                    "grpo_rounds": grpo_rounds,
                    "grpo_prompts_per_round": grpo_prompts_per_round,
                    "grpo_g": grpo_g,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "sft_bridge_categories": sorted(SFT_BRIDGE_RL_CATEGORIES),
                    "grpo_unseen_categories": sorted({p["category"] for p in rl_problems}),
                    "seed": seed,
                    "hard_budget_usd": HARD_BUDGET_USD,
                    "soft_stop_usd": SOFT_STOP_USD,
                }
                for d in (SFT_CKPT_DIR, GRPO_CKPT_DIR):
                    if Path(d).exists():
                        shutil.rmtree(d, ignore_errors=True)
            elif fresh_grpo:
                print(
                    f"[RESET] fresh_grpo=True: preserving Stage A baselines + Stage B SFT "
                    f"and clearing GRPO/forgetting checkpoints (prior_elapsed={prior_elapsed:.1f}s).",
                    flush=True,
                )
                results.get("arms", {}).pop("lora_sft_grpo", None)
                results["grpo"] = {"rounds": []}
                results["forgetting"] = {}
                if Path(GRPO_CKPT_DIR).exists():
                    shutil.rmtree(GRPO_CKPT_DIR, ignore_errors=True)
        else:
            prior_elapsed = float(prior_elapsed_override)
            results = {
                "model_id": MODEL_ID,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": {
                    "rl_verify_mode": rl_verify_mode,
                    "eval_verify_mode": eval_verify_mode,
                    "pass_k": pass_k,
                    "sft_epochs": sft_epochs,
                    "grpo_rounds": grpo_rounds,
                    "grpo_prompts_per_round": grpo_prompts_per_round,
                    "grpo_g": grpo_g,
                    "lora_r": 16,
                    "lora_alpha": 32,
                    "sft_bridge_categories": sorted(SFT_BRIDGE_RL_CATEGORIES),
                    "grpo_unseen_categories": sorted({p["category"] for p in rl_problems}),
                    "seed": seed,
                    "hard_budget_usd": HARD_BUDGET_USD,
                    "soft_stop_usd": SOFT_STOP_USD,
                },
                "arms": {},
                "sft": {},
                "grpo": {"rounds": []},
                "forgetting": {},
            }

        def _total_elapsed() -> float:
            return prior_elapsed + (time.monotonic() - wall_t0)

        def _effective_pass_k(requested_k: int) -> int:
            if requested_k <= 1:
                return 1
            bg_now = check_budget_guard(_total_elapsed(), est_next_sec=600)
            return requested_k if bg_now["remaining_usd"] >= 3.5 else 1

        want_baselines = stage in ("baselines", "all")
        want_sft = stage in ("sft", "all")
        want_grpo = stage in ("grpo", "all")
        want_eval_only = stage == "eval"
        want_forgetting = stage in ("forgetting", "all")

        # ------------------------------------------------------------------
        # Stage A: Baselines (Arm 1 Zero-Shot, Arm 2 Steel-Man Docs, + Bonus Thinking)
        # ------------------------------------------------------------------
        if want_baselines:
            base_arms_spec = [
                ("base_zeroshot", False, 2048, _effective_pass_k(pass_k)),
                ("base_steelman_docs", False, 2048, _effective_pass_k(pass_k)),
                ("base_steelman_docs_thinking", True, 4096, 1),
            ]
            pending_base = [
                spec for spec in base_arms_spec if not (resume and spec[0] in results.get("arms", {}))
            ]
            if pending_base:
                base_srv = SGLangServer(model_path=base_model_dir, tag="eval_baselines")
                base_srv.start()
                try:
                    for arm_name, use_think, max_toks, arm_k in pending_base:
                        bg = check_budget_guard(_total_elapsed(), est_next_sec=420)
                        if not bg["within_budget"]:
                            print(f"[BUDGET] Stopping before {arm_name}: {bg}", flush=True)
                            break
                        results["arms"][arm_name] = _evaluate_arm(
                            arm_name=arm_name,
                            model_path=base_model_dir,
                            eval_problems=eval_problems,
                            tok=tok,
                            tc=tc,
                            steelman_prompt=steelman_prompt,
                            eval_verify_mode=eval_verify_mode,
                            pass_k=arm_k,
                            max_new_tokens=max_toks,
                            enable_thinking=use_think,
                            sglang_base_url=base_srv.base_url,
                        )
                        _save_results(results, _total_elapsed())
                finally:
                    base_srv.stop()
            else:
                print("[SKIP] All baseline arms already saved in results.", flush=True)

        # ------------------------------------------------------------------
        # Stage B: SFT Training + Arm 3 (`lora_sft`) Evaluation
        # ------------------------------------------------------------------
        if want_sft:
            sft_done = resume and Path(SFT_CKPT_DIR, "adapter_model.safetensors").exists() and bool(results.get("sft"))
            if not sft_done:
                bg = check_budget_guard(_total_elapsed(), est_next_sec=1200)
                if not bg["within_budget"]:
                    print(f"[BUDGET] Stopping before SFT: {bg}", flush=True)
                else:
                    sft_metrics_file = Path("/tmp/sft_metrics.json")
                    _run_subprocess_worker(
                        "sft",
                        {
                            "seed": seed,
                            "base_model_dir": base_model_dir,
                            "sft_jsonl": "/app/data/sft_rattle.jsonl",
                            "train_rl_jsonl": "/app/data/rattle_train_rl.jsonl",
                            "eval_jsonl": "/app/data/rattle100_eval.jsonl",
                            "rl_upsample": 2,
                            "out_adapter_dir": SFT_CKPT_DIR,
                            "metrics_json": str(sft_metrics_file),
                            "epochs": sft_epochs,
                            "lr": 1.5e-4,
                            "max_seq_len": 4096,
                            "micro_batch_size": 2,
                            "grad_accum": 8,
                            "lora_r": 16,
                            "lora_alpha": 32,
                        },
                    )
                    results["sft"] = json.loads(sft_metrics_file.read_text(encoding="utf-8"))
                    _save_results(results, _total_elapsed())

            if Path(SFT_CKPT_DIR, "adapter_model.safetensors").exists() and not (
                resume and "lora_sft" in results.get("arms", {})
            ):
                bg = check_budget_guard(_total_elapsed(), est_next_sec=480)
                if bg["within_budget"]:
                    merged_sft = "/tmp/merged_sft"
                    merge_adapter_dir_into_safetensors_copy(SFT_CKPT_DIR, base_model_dir, merged_sft)
                    results["arms"]["lora_sft"] = _evaluate_arm(
                        arm_name="lora_sft",
                        model_path=merged_sft,
                        eval_problems=eval_problems,
                        tok=tok,
                        tc=tc,
                        steelman_prompt=steelman_prompt,
                        eval_verify_mode=eval_verify_mode,
                        pass_k=_effective_pass_k(pass_k),
                    )
                    shutil.rmtree(merged_sft, ignore_errors=True)
                    _save_results(results, _total_elapsed())

        # ------------------------------------------------------------------
        # Stage C: Compiler-in-the-Loop Online GRPO + Arm 4 (`lora_sft_grpo`)
        # ------------------------------------------------------------------
        if want_grpo:
            if not Path(SFT_CKPT_DIR, "adapter_model.safetensors").exists():
                raise RuntimeError(f"SFT checkpoint not found at {SFT_CKPT_DIR}; run `--stage sft` first.")

            rng = random.Random(seed)
            shuffled_rl = list(rl_problems)
            rng.shuffle(shuffled_rl)
            prob_last_mean_reward: dict[str, float] = {}

            completed_rounds = len(results.get("grpo", {}).get("rounds", []))
            for r_idx in range(completed_rounds, grpo_rounds):
                bg = check_budget_guard(_total_elapsed(), est_next_sec=900)
                if not bg["within_budget"]:
                    print(f"[BUDGET] Stopping GRPO before round {r_idx + 1}: {bg}", flush=True)
                    break

                # Rounds 1..2 cover all 168 strictly-unseen RL problems (84 + 84).
                # Round 3+ prioritizes lowest-reward / active problems for maximum learning signal!
                if r_idx < 2 or not prob_last_mean_reward:
                    start_p = (r_idx * grpo_prompts_per_round) % len(shuffled_rl)
                    round_prompts_data = [
                        shuffled_rl[(start_p + j) % len(shuffled_rl)]
                        for j in range(min(grpo_prompts_per_round, len(shuffled_rl)))
                    ]
                else:
                    # Prefer problems with 0.0 < mean_r < 1.0 first, then 0.0, then 1.0
                    def _prio(p: dict[str, Any]) -> tuple[int, float]:
                        mr = prob_last_mean_reward.get(p["id"], 0.5)
                        if 0.0 < mr < 1.0:
                            return (0, mr)
                        if mr <= 0.0:
                            return (1, mr)
                        return (2, mr)

                    ranked = sorted(shuffled_rl, key=_prio)
                    round_prompts_data = ranked[: min(grpo_prompts_per_round, len(ranked))]

                cur_adapter = (
                    GRPO_CKPT_DIR
                    if Path(GRPO_CKPT_DIR, "adapter_model.safetensors").exists()
                    else SFT_CKPT_DIR
                )
                merged_rl = f"/tmp/merged_rl_r{r_idx}"
                merge_adapter_dir_into_safetensors_copy(cur_adapter, base_model_dir, merged_rl)

                prompt_texts = [
                    _apply_chat_template_safe(
                        tok,
                        build_arm_messages(p, "lora_sft_grpo"),
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for p in round_prompts_data
                ]

                rollouts_raw, gen_stats = generate_with_sglang(
                    model_path=merged_rl,
                    prompts=prompt_texts,
                    tag=f"grpo_r{r_idx + 1}",
                    temperature=0.9,
                    top_p=0.95,
                    max_new_tokens=2048,
                    n_samples=grpo_g,
                    concurrency=40,
                )
                shutil.rmtree(merged_rl, ignore_errors=True)

                # Live parallel compiler + AnTT verifier grading!
                flat_items = [
                    (rollouts_raw[i][j]["text"], round_prompts_data[i])
                    for i in range(len(round_prompts_data))
                    for j in range(grpo_g)
                ]
                t_gr0 = time.monotonic()
                flat_grades = grade_batch_parallel(
                    flat_items,
                    tc=tc,
                    rl_verify_mode=rl_verify_mode,
                    max_workers=16,
                    verify_concurrency=4,
                    verify_threads=4,
                    verify_timeout_sec=35,
                )
                grade_sec = round(time.monotonic() - t_gr0, 2)

                # Compute group-normalized advantages & write rollouts.jsonl for GPU worker
                rollouts_jsonl = Path(f"/tmp/grpo_rollouts_r{r_idx}.jsonl")
                group_records: list[dict[str, Any]] = []
                all_rewards: list[float] = []
                active_count = 0
                for i, prob in enumerate(round_prompts_data):
                    grp_grades = flat_grades[i * grpo_g : (i + 1) * grpo_g]
                    rewards = [g.reward for g in grp_grades]
                    all_rewards.extend(rewards)
                    prob_last_mean_reward[prob["id"]] = statistics.mean(rewards)
                    advs, active = compute_grpo_advantages(rewards)
                    if active:
                        active_count += 1
                    group_records.append(
                        {
                            "problem_id": prob["id"],
                            "slug": prob["slug"],
                            "prompt_text": prompt_texts[i],
                            "active": active,
                            "mean_reward": round(statistics.mean(rewards), 4),
                            "rollouts": [
                                {
                                    "text": rollouts_raw[i][j]["text"],
                                    "reward": rewards[j],
                                    "advantage": advs[j],
                                    "compile_ok": grp_grades[j].compile_ok,
                                    "io_pass": grp_grades[j].io_pass,
                                    "verified_pass": grp_grades[j].verified_pass,
                                }
                                for j in range(grpo_g)
                            ],
                        }
                    )
                rollouts_jsonl.write_text(
                    "\n".join(json.dumps(g) for g in group_records) + "\n", encoding="utf-8"
                )

                mean_r = round(statistics.mean(all_rewards), 4) if all_rewards else 0.0
                comp_rate = round(100.0 * sum(1 for g in flat_grades if g.compile_ok) / max(len(flat_grades), 1), 1)
                io_rate = round(100.0 * sum(1 for g in flat_grades if g.io_pass) / max(len(flat_grades), 1), 1)
                ver_rate = round(100.0 * sum(1 for g in flat_grades if g.verified_pass) / max(len(flat_grades), 1), 1)
                print(
                    f"[GRPO:R{r_idx + 1}] Rollouts graded in {grade_sec}s: "
                    f"mean_reward={mean_r} active={active_count}/{len(round_prompts_data)} "
                    f"compile={comp_rate}% io={io_rate}% verified={ver_rate}%",
                    flush=True,
                )

                round_metrics_file = Path(f"/tmp/grpo_metrics_r{r_idx}.json")
                _run_subprocess_worker(
                    "grpo_round",
                    {
                        "round_idx": r_idx,
                        "base_model_dir": base_model_dir,
                        "sft_adapter_dir": SFT_CKPT_DIR,
                        "cur_adapter_dir": cur_adapter,
                        "out_adapter_dir": GRPO_CKPT_DIR,
                        "rollouts_jsonl": str(rollouts_jsonl),
                        "metrics_json": str(round_metrics_file),
                        "kl_beta": 0.04,
                        "eps_low": 0.20,
                        "eps_high": 0.28,
                        "lr": 4e-6,
                        "prompts_per_step": 4,
                        "max_seq_len": 4096,
                        "step_kl_abort": 0.25,
                        "max_grad_norm": 0.5,
                    },
                )
                rm = json.loads(round_metrics_file.read_text(encoding="utf-8"))
                rm.update(
                    {
                        "mean_reward": mean_r,
                        "rollout_compile_pct": comp_rate,
                        "rollout_io_pct": io_rate,
                        "rollout_verified_pct": ver_rate,
                        "gen_sec": gen_stats["gen_sec"],
                        "grade_sec": grade_sec,
                    }
                )
                results.setdefault("grpo", {}).setdefault("rounds", []).append(rm)
                _save_results(results, _total_elapsed())

            # Cast final GRPO adapter to BF16 (compact HF artifact, 100% bit-identical to Arm 4 & Stage D eval!)
            if Path(GRPO_CKPT_DIR, "adapter_model.safetensors").exists():
                bf16_mb = cast_adapter_to_bfloat16(GRPO_CKPT_DIR)
                results.setdefault("grpo", {})["adapter_size_mb"] = bf16_mb
                print(f"[GRPO] Exported final BF16 adapter ({bf16_mb} MB) at {GRPO_CKPT_DIR}", flush=True)

            # Evaluate Arm 4 (`lora_sft_grpo`)
            if Path(GRPO_CKPT_DIR, "adapter_model.safetensors").exists() and not (
                resume and "lora_sft_grpo" in results.get("arms", {})
            ):
                bg = check_budget_guard(_total_elapsed(), est_next_sec=480)
                if bg["within_budget"]:
                    merged_grpo = "/tmp/merged_grpo"
                    merge_adapter_dir_into_safetensors_copy(GRPO_CKPT_DIR, base_model_dir, merged_grpo)
                    results["arms"]["lora_sft_grpo"] = _evaluate_arm(
                        arm_name="lora_sft_grpo",
                        model_path=merged_grpo,
                        eval_problems=eval_problems,
                        tok=tok,
                        tc=tc,
                        steelman_prompt=steelman_prompt,
                        eval_verify_mode=eval_verify_mode,
                        pass_k=_effective_pass_k(pass_k),
                    )
                    shutil.rmtree(merged_grpo, ignore_errors=True)
                    _save_results(results, _total_elapsed())

        # ------------------------------------------------------------------
        # Stage `eval`: Re-evaluate any available checkpoints on Rattle-100
        # ------------------------------------------------------------------
        if want_eval_only:
            for arm_name, ckpt in [("lora_sft", SFT_CKPT_DIR), ("lora_sft_grpo", GRPO_CKPT_DIR)]:
                if Path(ckpt, "adapter_model.safetensors").exists():
                    merged_tmp = f"/tmp/merged_eval_{arm_name}"
                    merge_adapter_dir_into_safetensors_copy(ckpt, base_model_dir, merged_tmp)
                    results["arms"][arm_name] = _evaluate_arm(
                        arm_name=arm_name,
                        model_path=merged_tmp,
                        eval_problems=eval_problems,
                        tok=tok,
                        tc=tc,
                        steelman_prompt=steelman_prompt,
                        eval_verify_mode=eval_verify_mode,
                        pass_k=_effective_pass_k(pass_k),
                    )
                    shutil.rmtree(merged_tmp, ignore_errors=True)
                    _save_results(results, _total_elapsed())

        # ------------------------------------------------------------------
        # Stage D: 50-Problem Python + IFEval Forgetting Check
        # ------------------------------------------------------------------
        if want_forgetting and not (resume and results.get("forgetting", {}).get("done")):
            bg = check_budget_guard(_total_elapsed(), est_next_sec=360)
            if bg["within_budget"]:
                suite = build_forgetting_suite()
                f_prompts = [
                    _apply_chat_template_safe(
                        tok,
                        [{"role": "user", "content": t["prompt"]}],
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for t in suite
                ]

                def _eval_forgetting_model(m_path: str, tag: str) -> dict[str, Any]:
                    outs, f_stats = generate_with_sglang(
                        model_path=m_path,
                        prompts=f_prompts,
                        tag=tag,
                        temperature=0.0,
                        top_p=1.0,
                        max_new_tokens=1024,
                        n_samples=1,
                        concurrency=32,
                    )
                    py_ok = 0
                    if_ok = 0
                    for t_item, o_grp in zip(suite, outs):
                        passed = grade_forgetting_output(t_item, o_grp[0]["text"])
                        if t_item["kind"] == "python":
                            py_ok += int(passed)
                        else:
                            if_ok += int(passed)
                    return {
                        "python_pass": py_ok,
                        "python_total": 25,
                        "python_pct": round(100.0 * py_ok / 25.0, 1),
                        "ifeval_pass": if_ok,
                        "ifeval_total": 25,
                        "ifeval_pct": round(100.0 * if_ok / 25.0, 1),
                        "overall_pct": round(100.0 * (py_ok + if_ok) / 50.0, 1),
                        "gen_sec": f_stats["gen_sec"],
                    }

                base_f = _eval_forgetting_model(base_model_dir, "forgetting_base")
                final_ckpt = (
                    GRPO_CKPT_DIR
                    if Path(GRPO_CKPT_DIR, "adapter_model.safetensors").exists()
                    else SFT_CKPT_DIR
                )
                lora_f = None
                if Path(final_ckpt, "adapter_model.safetensors").exists():
                    merged_f = "/tmp/merged_forgetting"
                    merge_adapter_dir_into_safetensors_copy(final_ckpt, base_model_dir, merged_f)
                    lora_f = _eval_forgetting_model(merged_f, "forgetting_lora")
                    shutil.rmtree(merged_f, ignore_errors=True)

                results["forgetting"] = {
                    "done": True,
                    "adapter_used": final_ckpt,
                    "base": base_f,
                    "lora_plugged_in": lora_f,
                    "lora_unplugged_delta_pct": 0.0,
                    "plugged_in_delta_pct": (
                        round(lora_f["overall_pct"] - base_f["overall_pct"], 1) if lora_f else None
                    ),
                }
                _save_results(results, _total_elapsed())

        print(format_scoreboard_table(results), flush=True)
        print(f"[BUDGET] Final: {json.dumps(results.get('budget', {}))}", flush=True)
        return results

    def _download_adapter_from_volume(remote_ckpt_rel: str, local_dst_dir: Path) -> list[str]:
        local_dst_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[str] = []
        for fname in ("adapter_config.json", "adapter_model.safetensors"):
            remote_path = f"{remote_ckpt_rel}/{fname}"
            dst_file = local_dst_dir / fname
            try:
                with dst_file.open("wb") as fh:
                    for chunk in CACHE_VOL.read_file(remote_path):
                        fh.write(chunk)
                downloaded.append(str(dst_file))
            except Exception as exc:
                print(f"[WARN] Could not stream {remote_path} from Modal Volume ({exc})", flush=True)
        return downloaded

    @app.local_entrypoint()
    def main(
        stage: str = "all",
        resume: bool = True,
        fresh_posttrain: bool = False,
        fresh_grpo: bool = False,
        prior_elapsed_override: float = 0.0,
        rl_verify_mode: str = "trial",
        eval_verify_mode: str = "full",
        pass_k: int = 4,
        sft_epochs: int = 2,
        grpo_rounds: int = 3,
        grpo_prompts_per_round: int = 84,
        grpo_g: int = 8,
        seed: int = 42,
    ) -> None:
        results = run_rattle_lora_pipeline.remote(
            stage=stage,
            resume=resume,
            fresh_posttrain=fresh_posttrain,
            fresh_grpo=fresh_grpo,
            prior_elapsed_override=prior_elapsed_override,
            rl_verify_mode=rl_verify_mode,
            eval_verify_mode=eval_verify_mode,
            pass_k=pass_k,
            sft_epochs=sft_epochs,
            grpo_rounds=grpo_rounds,
            grpo_prompts_per_round=grpo_prompts_per_round,
            grpo_g=grpo_g,
            seed=seed,
        )
        out_path = REPO_ROOT / "results" / "rattle_lora_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved results to {out_path}")
        print(format_scoreboard_table(results))

        # Download final adapter artifacts locally when GRPO or forgetting ran
        if stage in ("grpo", "forgetting", "all"):
            local_art = REPO_ROOT / "artifacts" / "rattle-lora-qwen3.5-9b"
            files = _download_adapter_from_volume("rattle_lora/checkpoints/rattle_lora_grpo", local_art)
            if not files:
                files = _download_adapter_from_volume("rattle_lora/checkpoints/rattle_lora_sft", local_art)
            if files:
                print(f"Downloaded LoRA adapter artifacts locally: {files}")


def _cli_worker_main() -> None:
    parser = argparse.ArgumentParser(description="Rattle-LoRA GPU Subprocess Worker")
    parser.add_argument("--worker", choices=("sft", "grpo_round"), required=True)
    parser.add_argument("--worker-cfg", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.worker_cfg).read_text(encoding="utf-8"))
    if args.worker == "sft":
        _worker_sft(cfg)
    elif args.worker == "grpo_round":
        _worker_grpo_round(cfg)


if __name__ == "__main__":
    _cli_worker_main()
