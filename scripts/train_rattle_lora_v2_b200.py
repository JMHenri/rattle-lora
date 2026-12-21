"""Rattle-LoRA v2 Grandmaster Training & Comprehensive Evaluation on 1x Modal B200.

Trains and evaluates `Rattle-LoRA v2` (`Qwen/Qwen3.5-9B`, text-only LoRA `r=32, alpha=64`)
with strict zero-leakage separation (`sft_algo` vs `grpo_unseen` vs `Rattle-100`) and hard
B200 budget ceiling (`HARD_BUDGET_USD = 22.0`, `SOFT_STOP_USD = 20.5`):

  - Stage 1 (`sft`):
      Dual-Mode Thinking + Fast SFT (2 epochs, lr=1.5e-4, eff_batch=16, r=32, alpha=64):
        * 1,561 `data/sft_rattle.jsonl` rows (`enable_thinking=False`)
        *   672 `sft_algo` thinking rows (336 x 2, `enable_thinking=True` w/ gold reasoning plan)
        *   336 `sft_algo` fast rows (336 x 1, `enable_thinking=False`)
        = 2,569 examples -> `/cache/rattle_lora_v2/checkpoints/v2_sft_stage1`
  - Stage 1.5 (`repair_sft`):
      On-Policy Compiler-Error Repair Mining on ONLY `sft_algo` (336 tasks x K=2: 1 think + 1 fast,
      T=0.6) -> collect real compiler/`rattle theorem` stderr failures -> 1-epoch Polish SFT
      (`lr=6e-5`) mixing real multi-turn repair pairs + sft_algo refresh + sft_rattle subsample
      -> `/cache/rattle_lora_v2/checkpoints/v2_sft_repair` + Rattle-100 mid-check!
  - Stage 2 (`grpo`):
      5-Round Online Compiler-in-the-Loop DAPO-GRPO on ONLY `224` strictly unseen `grpo_unseen`
      tasks (`enable_thinking=True`, `G=8`, proof-boosted reward `+0.20/+0.40/+0.40`, `dropout=0.0`,
      `eps_low=0.20`, `eps_high=0.28`, `kl_beta=0.025`, `step_kl_abort=0.15`, `lr=6e-6` w/ 3-step
      warmup + cosine decay). Saves `v2_grpo_r{1..5}` and `v2_grpo_final`.
  - Stage 3 (`eval`):
      Full `Rattle-100` (`full` `rattle theorem` verification, 0 docs, strict anti-cheat):
        1. `v2_grpo_nothink`: Pass@1 (T=0.0, 2048 tok) + Pass@4 (T=0.6, K=4)
        2. `v2_grpo_think`:   Pass@1 (T=0.0, 4096 tok) + Pass@4 (T=0.6, K=4, if spend < $19.50)
        3. `v2_grpo_repair3`: Agentic 3-Turn Compiler-Feedback Repair (Turn 1/2/3, zero I/O leak!)
  - Stage 4 (`forgetting`):
      50-problem Python + IFEval forgetting audit (Base vs +Rattle-LoRA v2).

Launch:
  RATTLE_MODAL_VOLUME=rattle-lora-cache MODAL_IMAGE_BUILDER_VERSION=2025.06 \\
    uv run --with modal modal run scripts/train_rattle_lora_v2_b200.py --stage all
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
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), "/app/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import modal

    HAS_MODAL = True
except ImportError:
    modal = None  # type: ignore[assignment]
    HAS_MODAL = False

# ---------------------------------------------------------------------------
# V2 Constants & Budget Guards
# ---------------------------------------------------------------------------
APP_NAME = "rattle-lora-v2-qwen35-9b-b200"
VOLUME_NAME = os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")
MODEL_ID = "Qwen/Qwen3.5-9B"

MODAL_B200_USD_PER_HR = 6.25
HARD_BUDGET_USD = 21.25
SOFT_STOP_USD = 20.25
GRPO_BUDGET_STOP_USD = 16.25
THINK_PASS4_BUDGET_CAP_USD = 19.25

LORA_R = 32
LORA_ALPHA = 64

CACHE_TOOLCHAIN_ROOT = "/cache/rattle_toolchain"
LOCAL_TOOLCHAIN_DIR = "/tmp/rattle_toolchain"
CACHE_V2_ROOT = "/cache/rattle_lora_v2"
V2_SFT1_CKPT_DIR = f"{CACHE_V2_ROOT}/checkpoints/v2_sft_stage1"
V2_SFT_REPAIR_CKPT_DIR = f"{CACHE_V2_ROOT}/checkpoints/v2_sft_repair"
V2_SFT_REPAIR_V2_CKPT_DIR = f"{CACHE_V2_ROOT}/checkpoints/v2_sft_repair_v2"
V2_GRPO_FINAL_CKPT_DIR = f"{CACHE_V2_ROOT}/checkpoints/v2_grpo_final"
V2_RESULTS_JSON_PATH = f"{CACHE_V2_ROOT}/results/rattle_lora_v2_results.json"
SGLANG_PORT = 30000

VALID_V2_STAGES = ("sft", "repair_sft", "repair_boost", "grpo", "eval", "forgetting", "all")

MINIMAL_RATTLE_SYSTEM_PROMPT = (
    "You are an expert in Rattle (a formally verified Rust-like systems language) and AnTT "
    "(a cubical dependent type theory proof assistant). Write accurate, idiomatic plain Rattle "
    "(.rt) code with formal contracts (requires/ensures/#[total]/#[never_panics]) and valid AnTT "
    "(.antt) specs, loop invariants, and proofs. Never use #![dialect(Rust)], unsafe cheats, "
    "admit, sorry, or proof holes unless explicitly asked."
)

REPAIR_TURN_INSTRUCTION = (
    "Fix the errors above while keeping the exact pinned function signature and "
    "`requires`/`ensures` contracts verbatim. Return the complete corrected "
    "`src/lib.rt`, `proofs/Invariants.antt`, and `proofs/Lib.antt`."
)

REPAIR_THINK_PREFIX = (
    "Fix the reported compiler/prover error cleanly by matching the exact Rattle types, "
    "mutability, Prelude imports, and loop-invariant field names."
)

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
# Pure-Python V2 Helpers (100% CPU-Testable Without Modal or GPU)
# ---------------------------------------------------------------------------


def check_v2_budget_guard(
    elapsed_sec: float,
    est_next_sec: float = 0.0,
    hard_budget_usd: float = HARD_BUDGET_USD,
    soft_stop_usd: float = SOFT_STOP_USD,
    usd_per_hr: float = MODAL_B200_USD_PER_HR,
) -> dict[str, Any]:
    """Check current & projected B200 spend against v2 budget limits ($20.5 soft / $22.0 hard)."""
    spent_usd = (max(0.0, elapsed_sec) / 3600.0) * usd_per_hr
    projected_usd = ((max(0.0, elapsed_sec) + max(0.0, est_next_sec)) / 3600.0) * usd_per_hr
    within = (projected_usd <= hard_budget_usd) and (spent_usd < soft_stop_usd)
    return {
        "within_budget": within,
        "spent_usd": round(spent_usd, 3),
        "projected_usd": round(projected_usd, 3),
        "remaining_usd": round(max(0.0, hard_budget_usd - spent_usd), 3),
        "hard_budget_usd": hard_budget_usd,
        "soft_stop_usd": soft_stop_usd,
    }


def compute_v2_reward(
    audit_ok: bool,
    compile_ok: bool,
    io_pass: bool,
    verified_pass: bool,
) -> float:
    """Proof-boosted v2 shaped RL reward with strict 0.0 on any anti-cheat violation.

    - Any cheat / contract tamper / proof hole (`not audit_ok`): 0.0
    - `compile_ok`:    +0.20
    - `io_pass`:       +0.40 (cumulative 0.60)
    - `verified_pass`: +0.40 (cumulative 1.00)
    """
    if not audit_ok:
        return 0.0
    reward = 0.0
    if compile_ok:
        reward += 0.20
        if io_pass:
            reward += 0.40
            if verified_pass:
                reward += 0.40
    return round(reward, 4)


def apply_v2_reward_to_grade(grade: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a serialized CandidateGrade dict with `reward` set by `compute_v2_reward`."""
    out = dict(grade)
    out["reward"] = compute_v2_reward(
        audit_ok=bool(out.get("audit_ok", False)),
        compile_ok=bool(out.get("compile_ok", False)),
        io_pass=bool(out.get("io_pass", False)),
        verified_pass=bool(out.get("verified_pass", False)),
    )
    return out


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """Compute group-normalized GRPO advantages with zero-variance dynamic filtering."""
    n = len(rewards)
    if n == 0:
        return [], False
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(max(var_r, 0.0))
    if std_r < eps:
        return [0.0] * n, False
    return [(r - mean_r) / (std_r + eps) for r in rewards], True


def compute_scoreboard(
    grades: list[dict[str, Any]],
    pass_k_groups: Optional[list[list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """Compute 3-tier Rattle-100 scoreboard (Compile@1, Pass@1 I/O, Verified@1) overall + E/M/H."""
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


def is_length_truncated(finish_reason: Any) -> bool:
    """Detect length truncation across SGLang dict (`{'type': 'length'}`) and string finish reasons."""
    if isinstance(finish_reason, dict):
        return str(finish_reason.get("type", "")).lower() == "length"
    return str(finish_reason or "").lower() == "length"


def format_v2_gold_solution(problem: dict[str, Any]) -> str:
    """Format a problem's verified 3-file Rattle + AnTT gold solution."""
    blocks = [f"```rattle // src/lib.rt\n{str(problem['reference_solution_rt']).strip()}\n```"]
    inv = str(problem.get("reference_invariants_antt") or "").strip()
    if inv:
        blocks.append(f"```antt // proofs/Invariants.antt\n{inv}\n```")
    prf = str(problem.get("reference_proofs_antt") or "").strip()
    if prf:
        blocks.append(f"```antt // proofs/Lib.antt\n{prf}\n```")
    return "\n\n".join(blocks)


def load_v2_train_splits(
    train_v2_jsonl: str | Path,
    eval_jsonl: Optional[str | Path] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `rattle_train_v2.jsonl` into strictly disjoint (`sft_algo`, `grpo_unseen`) splits."""
    rows = [
        json.loads(ln)
        for ln in Path(train_v2_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sft_algo = [r for r in rows if r.get("split") == "sft_algo"]
    grpo_unseen = [r for r in rows if r.get("split") == "grpo_unseen"]
    if len(sft_algo) + len(grpo_unseen) != len(rows):
        raise ValueError(
            f"Unexpected split values in {train_v2_jsonl}: "
            f"sft_algo={len(sft_algo)}, grpo_unseen={len(grpo_unseen)}, total={len(rows)}"
        )

    sft_slugs = {str(r["slug"]) for r in sft_algo}
    grpo_slugs = {str(r["slug"]) for r in grpo_unseen}
    sft_fams = {str(r.get("family", r.get("category", ""))) for r in sft_algo}
    grpo_fams = {str(r.get("family", r.get("category", ""))) for r in grpo_unseen}
    if sft_slugs & grpo_slugs:
        raise AssertionError(f"Slug overlap between sft_algo and grpo_unseen: {sorted(sft_slugs & grpo_slugs)[:5]}")
    if sft_fams & grpo_fams:
        raise AssertionError(f"Family overlap between sft_algo and grpo_unseen: {sorted(sft_fams & grpo_fams)}")

    if eval_jsonl is not None and Path(eval_jsonl).exists():
        eval_rows = [
            json.loads(ln)
            for ln in Path(eval_jsonl).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        eval_slugs = {str(r["slug"]) for r in eval_rows}
        eval_sigs = {re.sub(r"\s+", " ", str(r.get("signature_and_contract", ""))).strip() for r in eval_rows}
        all_train_slugs = sft_slugs | grpo_slugs
        if all_train_slugs & eval_slugs:
            raise AssertionError(f"LEAKAGE: eval slugs in train_v2: {sorted(all_train_slugs & eval_slugs)[:5]}")
        for r in rows:
            sig = re.sub(r"\s+", " ", str(r.get("signature_and_contract", ""))).strip()
            if sig and sig in eval_sigs:
                raise AssertionError(f"LEAKAGE: eval signature found in train_v2 slug={r['slug']!r}")

    return sft_algo, grpo_unseen


def build_stage1_sft_corpus(
    sft_rattle_jsonl: str | Path,
    train_v2_jsonl: str | Path,
    eval_jsonl: Optional[str | Path] = None,
    thinking_upsample: int = 2,
    fast_upsample: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build Stage 1 Dual-Mode SFT corpus strictly from `sft_rattle.jsonl` + `sft_algo` (0% leakage)."""
    sft_rows = [
        json.loads(ln)
        for ln in Path(sft_rattle_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sft_algo, grpo_unseen = load_v2_train_splits(train_v2_jsonl, eval_jsonl=eval_jsonl)

    items: list[dict[str, Any]] = []
    for row in sft_rows:
        msgs = row["messages"]
        items.append(
            {
                "id": str(row["id"]),
                "source": "sft_rattle",
                "enable_thinking": False,
                "messages": msgs[:-1],
                "thinking_content": "",
                "final_content": str(msgs[-1]["content"]).strip(),
            }
        )

    think_added = 0
    for p in sft_algo:
        plan = str(p.get("gold_reasoning_plan") or "").strip()
        if not plan:
            raise ValueError(f"Missing gold_reasoning_plan in sft_algo task {p.get('id')}")
        sol = format_v2_gold_solution(p)
        prompt_msgs = [
            {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
            {"role": "user", "content": str(p["prompt"]).strip()},
        ]
        for rep in range(thinking_upsample):
            items.append(
                {
                    "id": f"v2_sft_think_{p['id']}_r{rep}",
                    "source": "sft_algo_think",
                    "enable_thinking": True,
                    "messages": prompt_msgs,
                    "thinking_content": plan,
                    "final_content": sol,
                }
            )
            think_added += 1

    fast_added = 0
    for p in sft_algo:
        sol = format_v2_gold_solution(p)
        prompt_msgs = [
            {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
            {"role": "user", "content": str(p["prompt"]).strip()},
        ]
        for rep in range(fast_upsample):
            items.append(
                {
                    "id": f"v2_sft_fast_{p['id']}_r{rep}",
                    "source": "sft_algo_fast",
                    "enable_thinking": False,
                    "messages": prompt_msgs,
                    "thinking_content": "",
                    "final_content": sol,
                }
            )
            fast_added += 1

    counts = {
        "sft_rattle_count": len(sft_rows),
        "sft_algo_unique": len(sft_algo),
        "grpo_unseen_heldout": len(grpo_unseen),
        "sft_algo_think_added": think_added,
        "sft_algo_fast_added": fast_added,
        "total_stage1_examples": len(items),
    }
    return items, counts


def format_repair_feedback_message(
    grade: dict[str, Any],
    max_diag_chars: int = 1800,
) -> str:
    """Build zero-leakage Turn-2/Turn-3 compiler/prover feedback prompt from a CandidateGrade dict."""
    if not grade.get("audit_ok", False):
        flags = grade.get("cheat_flags") or []
        details = grade.get("cheat_details") or {}
        lines = [f"Anti-cheat / contract check failed: {flags}"]
        for k, v in details.items():
            lines.append(f"- {k}: {v}")
        diag = "\n".join(lines)
    elif not grade.get("compile_ok", False):
        diag = str(grade.get("compile_stderr") or "Compilation failed with non-zero exit code.").strip()
    elif not grade.get("io_pass", False):
        diag = (
            "Compilation succeeded, but hidden I/O test failed (exit code non-zero). "
            "Check edge cases, loop bounds, arithmetic, and algorithmic logic."
        )
    elif not grade.get("verified_pass", False):
        diag = str(grade.get("verify_stderr") or "AnTT formal verification (`rattle theorem`) failed.").strip()
    else:
        diag = "All checks passed."

    if len(diag) > max_diag_chars:
        head = diag[: max_diag_chars // 2]
        tail = diag[-(max_diag_chars - len(head) - 18) :]
        diag = f"{head}\n...[truncated]...\n{tail}"

    return f"Compiler / AnTT verifier output:\n```\n{diag}\n```\n{REPAIR_TURN_INSTRUCTION}"


def build_repair_sft_corpus(
    mined_failures: list[dict[str, Any]],
    sft_algo_rows: list[dict[str, Any]],
    sft_rattle_jsonl: str | Path,
    max_repair_examples: int = 500,
    sft_rattle_subsample: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build Stage 1.5 Repair Polish SFT corpus strictly on `sft_algo` + `sft_rattle` subsample."""
    from rattle_lora.toolchain import strip_think_wrapper

    allowed_ids = {str(p["id"]) for p in sft_algo_rows}
    algo_by_id = {str(p["id"]): p for p in sft_algo_rows}

    valid_failures: list[dict[str, Any]] = []
    for f in mined_failures:
        pid = str(f["problem_id"])
        if pid not in allowed_ids:
            raise AssertionError(f"LEAKAGE: mined failure problem_id={pid!r} not in sft_algo!")
        grade = f["grade"]
        if grade.get("verified_pass"):
            continue
        valid_failures.append(f)

    def _fail_priority(rec: dict[str, Any]) -> tuple[int, str]:
        g = rec["grade"]
        if g.get("compile_ok") and g.get("io_pass") and not g.get("verified_pass"):
            rank = 0
        elif not g.get("compile_ok") and g.get("audit_ok"):
            rank = 1
        elif g.get("compile_ok") and not g.get("io_pass"):
            rank = 2
        else:
            rank = 3
        return (rank, str(rec.get("problem_id", "")))

    sorted_fails = sorted(valid_failures, key=_fail_priority)
    selected_fails: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    leftover: list[dict[str, Any]] = []
    for rec in sorted_fails:
        pid = str(rec["problem_id"])
        if pid not in seen_pids:
            seen_pids.add(pid)
            selected_fails.append(rec)
        else:
            leftover.append(rec)
    selected_fails.extend(leftover)
    selected_fails = selected_fails[:max_repair_examples]

    items: list[dict[str, Any]] = []
    fail_breakdown = {"verify_fail": 0, "compile_fail": 0, "io_fail": 0, "audit_fail": 0}
    for idx, rec in enumerate(selected_fails):
        prob = algo_by_id[str(rec["problem_id"])]
        grade = rec["grade"]
        if not grade.get("audit_ok"):
            fail_breakdown["audit_fail"] += 1
        elif not grade.get("compile_ok"):
            fail_breakdown["compile_fail"] += 1
        elif not grade.get("io_pass"):
            fail_breakdown["io_fail"] += 1
        else:
            fail_breakdown["verify_fail"] += 1

        attempt_code = strip_think_wrapper(str(rec.get("raw_output", ""))).strip()
        if not attempt_code:
            attempt_code = str(rec.get("raw_output", "")).strip()
        if len(attempt_code) > 3600:
            attempt_code = attempt_code[:3600] + "\n// ...[truncated]"

        feedback_msg = format_repair_feedback_message(grade, max_diag_chars=1800)
        plan = str(prob.get("gold_reasoning_plan") or "").strip()
        items.append(
            {
                "id": f"v2_repair_{prob['id']}_{idx}",
                "source": "on_policy_repair",
                "enable_thinking": True,
                "messages": [
                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                    {"role": "user", "content": str(prob["prompt"]).strip()},
                    {"role": "assistant", "content": attempt_code},
                    {"role": "user", "content": feedback_msg},
                ],
                "thinking_content": f"{REPAIR_THINK_PREFIX}\n{plan}",
                "final_content": format_v2_gold_solution(prob),
            }
        )

    for p in sft_algo_rows:
        sol = format_v2_gold_solution(p)
        plan = str(p.get("gold_reasoning_plan") or "").strip()
        prompt_msgs = [
            {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
            {"role": "user", "content": str(p["prompt"]).strip()},
        ]
        items.append(
            {
                "id": f"v2_polish_think_{p['id']}",
                "source": "sft_algo_think_refresh",
                "enable_thinking": True,
                "messages": prompt_msgs,
                "thinking_content": plan,
                "final_content": sol,
            }
        )
        items.append(
            {
                "id": f"v2_polish_fast_{p['id']}",
                "source": "sft_algo_fast_refresh",
                "enable_thinking": False,
                "messages": prompt_msgs,
                "thinking_content": "",
                "final_content": sol,
            }
        )

    sft_rattle_rows = [
        json.loads(ln)
        for ln in Path(sft_rattle_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rng = random.Random(seed)
    sub_n = min(sft_rattle_subsample, len(sft_rattle_rows))
    sub_rattle = rng.sample(sft_rattle_rows, sub_n)
    for row in sub_rattle:
        msgs = row["messages"]
        items.append(
            {
                "id": f"v2_polish_rattle_{row['id']}",
                "source": "sft_rattle_refresh",
                "enable_thinking": False,
                "messages": msgs[:-1],
                "thinking_content": "",
                "final_content": str(msgs[-1]["content"]).strip(),
            }
        )

    counts = {
        "mined_total_failures": len(valid_failures),
        "repair_examples_kept": len(selected_fails),
        "unique_repair_problems": len({str(r["problem_id"]) for r in selected_fails}),
        "repair_verify_fail": fail_breakdown["verify_fail"],
        "repair_compile_fail": fail_breakdown["compile_fail"],
        "repair_io_fail": fail_breakdown["io_fail"],
        "repair_audit_fail": fail_breakdown["audit_fail"],
        "sft_algo_think_refresh": len(sft_algo_rows),
        "sft_algo_fast_refresh": len(sft_algo_rows),
        "sft_rattle_refresh": len(sub_rattle),
        "total_repair_sft_examples": len(items),
    }
    return items, counts


def _format_custom_submission(rt: str, inv: str, prf: str) -> str:
    blocks = [f"```rattle // src/lib.rt\n{rt.strip()}\n```"]
    if inv.strip():
        blocks.append(f"```antt // proofs/Invariants.antt\n{inv.strip()}\n```")
    if prf.strip():
        blocks.append(f"```antt // proofs/Lib.antt\n{prf.strip()}\n```")
    return "\n\n".join(blocks)


def _apply_synthetic_perturbation(
    problem: dict[str, Any],
    kind: str,
) -> Optional[tuple[str, str]]:
    """Apply one realistic Rattle/AnTT perturbation to a gold `sft_algo` solution.

    Returns `(perturbed_submission_text, repair_hint)` or `None` if `kind` does not apply.
    Preserves the pinned signature and `requires`/`ensures` contracts verbatim so the real
    `rattle` / `rattle theorem --trial` compiler (not anti-cheat) generates authentic stderr!
    """
    rt = str(problem["reference_solution_rt"]).strip()
    inv = str(problem.get("reference_invariants_antt") or "").strip()
    prf = str(problem.get("reference_proofs_antt") or "").strip()

    if kind == "drop_measure":
        if not inv:
            return None
        m = re.search(r"^\s*loop-[A-Za-z0-9_-]+-measure\s*=.*?;[ \t]*$", inv, flags=re.MULTILINE)
        if not m:
            return None
        new_inv = (inv[: m.start()] + inv[m.end() :]).replace("\n\n\n", "\n\n")
        return _format_custom_submission(rt, new_inv, prf), (
            "The verifier reported a missing `loop-*-measure` termination field in `proofs/Invariants.antt`. "
            "Restore the exact decreasing loop measure field."
        )

    if kind == "wrong_level_args":
        if not inv:
            return None
        if "{𝓁, _}" in inv:
            new_inv = inv.replace("{𝓁, _}", "{𝓁}", 1)
        elif "{𝓁}" in inv and "-given" in inv:
            new_inv = inv.replace("-given {𝓁}", "-given {𝓁, _}", 1)
            if new_inv == inv:
                return None
        else:
            return None
        return _format_custom_submission(rt, new_inv, prf), (
            "The verifier reported a level-argument arity mismatch on `*-given`. "
            "Match the exact number of universe level arguments expected by the generated `-given` record."
        )

    if kind == "wrong_loop_field":
        if not inv:
            return None
        m = re.search(r"^(\s*)(loop-(?!idx\b)[A-Za-z0-9_]+)(\s*=)", inv, flags=re.MULTILINE)
        if not m:
            return None
        old_field = m.group(2)
        new_inv = inv[: m.start(2)] + "loop-idx" + inv[m.end(2) :]
        return _format_custom_submission(rt, new_inv, prf), (
            f"The verifier rejected `loop-idx` and reported missing field `{old_field}`. "
            f"Rename the invariant record field to match the exact compiler-synthesized `{old_field}`."
        )

    if kind == "wrong_now_field":
        if not inv:
            return None
        m = re.search(r"\bnow\.(?!args\b|bad_var\b)([a-z][a-z0-9_]*)\b", inv)
        if not m:
            return None
        old_var = m.group(1)
        new_inv = inv[: m.start(1)] + "bad_var" + inv[m.end(1) :]
        return _format_custom_submission(rt, new_inv, prf), (
            f"The verifier reported unknown field `bad_var` on `now` and listed valid record fields. "
            f"Replace `now.bad_var` with the real loop state variable `now.{old_var}`."
        )

    if kind == "missing_prelude_import":
        if not inv:
            return None
        if "from native.List use " in inv:
            new_inv = re.sub(r"^from native\.List use [^\n]+\n?", "", inv, count=1, flags=re.MULTILINE)
            hint = "Restore the missing `from native.List use ...` import in `proofs/Invariants.antt`."
        elif "length, " in inv:
            new_inv = inv.replace("length, ", "", 1)
            hint = "Restore the missing `length` import from `RattleGenerated.Prelude`."
        else:
            return None
        if new_inv == inv:
            return None
        return _format_custom_submission(rt, new_inv, prf), hint

    if kind == "weak_default_tactic":
        if "pub ruleset default_tactic" not in prf:
            return None
        weak_prf = (
            "from RattleGenerated.Prelude use ThisTarget\n"
            "mod proofs ⦃this_target : ThisTarget⦄ where\n\n"
            "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic"
        )
        return _format_custom_submission(rt, inv, weak_prf), (
            "The bare `auto` tactic could not discharge list/multiplication obligations. "
            "Import `with_elements`, `elements`, `at_bound`, and list/nat lemmas into `pub ruleset default_tactic`."
        )

    if kind == "missing_mut_rt":
        # Only perturb inside the function body (after pinned signature/contracts)
        m = re.search(r"\blet\s+mut\s+([a-z_][a-z0-9_]*)", rt)
        if not m:
            return None
        new_rt = rt[: m.start()] + f"let {m.group(1)}" + rt[m.end() :]
        return _format_custom_submission(new_rt, inv, prf), (
            f"The Rattle compiler rejected mutation of immutable binding `{m.group(1)}`. "
            f"Declare `let mut {m.group(1)}` cleanly in `src/lib.rt`."
        )

    return None


SYNTHETIC_PERTURBATION_KINDS: tuple[str, ...] = (
    "drop_measure",
    "wrong_level_args",
    "wrong_loop_field",
    "wrong_now_field",
    "missing_prelude_import",
    "weak_default_tactic",
    "missing_mut_rt",
)


def generate_synthetic_repair_candidates(
    sft_algo_rows: list[dict[str, Any]],
    target_count: int = 320,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate ~320 diverse, realistic perturbed `sft_algo` submissions spanning 7 real error classes.

    STRICTLY operates on `sft_algo` (asserts `split == "sft_algo"` on every row) — ZERO `grpo_unseen`,
    ZERO `Rattle-100`. Every candidate is then graded live by the real `rattle` + `rattle theorem --trial`
    toolchain to capture 100% authentic compiler/AnTT diagnostic stderr!
    """
    for p in sft_algo_rows:
        if p.get("split") != "sft_algo":
            raise AssertionError(f"LEAKAGE: non-sft_algo task {p.get('id')!r} passed to synthetic repair generator!")

    rng = random.Random(seed)
    shuffled = list(sft_algo_rows)
    rng.shuffle(shuffled)

    candidates: list[dict[str, Any]] = []
    # Pass 1: evenly cycle across all 7 perturbation kinds across unique sft_algo tasks
    for idx, prob in enumerate(shuffled):
        if len(candidates) >= target_count:
            break
        start_k = idx % len(SYNTHETIC_PERTURBATION_KINDS)
        for off in range(len(SYNTHETIC_PERTURBATION_KINDS)):
            kind = SYNTHETIC_PERTURBATION_KINDS[(start_k + off) % len(SYNTHETIC_PERTURBATION_KINDS)]
            res = _apply_synthetic_perturbation(prob, kind)
            if res is not None:
                sub_text, hint = res
                candidates.append(
                    {
                        "problem_id": str(prob["id"]),
                        "problem": prob,
                        "perturbation_kind": kind,
                        "raw_output": sub_text,
                        "repair_hint": hint,
                    }
                )
                break

    # Pass 2: if still below target_count, add a distinct 2nd perturbation on remaining tasks
    if len(candidates) < target_count:
        used_pairs = {(c["problem_id"], c["perturbation_kind"]) for c in candidates}
        for idx, prob in enumerate(shuffled):
            if len(candidates) >= target_count:
                break
            start_k = (idx + 3) % len(SYNTHETIC_PERTURBATION_KINDS)
            for off in range(len(SYNTHETIC_PERTURBATION_KINDS)):
                kind = SYNTHETIC_PERTURBATION_KINDS[(start_k + off) % len(SYNTHETIC_PERTURBATION_KINDS)]
                if (str(prob["id"]), kind) in used_pairs:
                    continue
                res = _apply_synthetic_perturbation(prob, kind)
                if res is not None:
                    sub_text, hint = res
                    used_pairs.add((str(prob["id"]), kind))
                    candidates.append(
                        {
                            "problem_id": str(prob["id"]),
                            "problem": prob,
                            "perturbation_kind": kind,
                            "raw_output": sub_text,
                            "repair_hint": hint,
                        }
                    )
                    break

    return candidates[:target_count]


def build_synthetic_repair_boost_corpus(
    graded_failures: list[dict[str, Any]],
    sft_algo_rows: list[dict[str, Any]],
    sft_rattle_jsonl: str | Path,
    max_repair_examples: int = 300,
    algo_think_refresh: int = 200,
    algo_fast_refresh: int = 200,
    sft_rattle_refresh: int = 250,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Stage 1.75 Repair Boost SFT corpus from real-stderr synthetic failures + balanced refresh."""
    allowed_ids = {str(p["id"]) for p in sft_algo_rows}
    algo_by_id = {str(p["id"]): p for p in sft_algo_rows}
    rng = random.Random(seed)

    valid_fails: list[dict[str, Any]] = []
    for rec in graded_failures:
        pid = str(rec["problem_id"])
        if pid not in allowed_ids:
            raise AssertionError(f"LEAKAGE: repair boost problem_id={pid!r} not in sft_algo!")
        g = rec["grade"]
        if not g.get("audit_ok", False):
            continue  # Skip accidental audit failures; keep genuine compiler / prover stderr!
        if g.get("verified_pass", False):
            continue
        valid_fails.append(rec)

    kept = valid_fails[:max_repair_examples]
    items: list[dict[str, Any]] = []
    by_kind: dict[str, int] = defaultdict(int)

    for idx, rec in enumerate(kept):
        prob = algo_by_id[str(rec["problem_id"])]
        kind = str(rec.get("perturbation_kind", "unknown"))
        by_kind[kind] += 1
        fb = format_repair_feedback_message(rec["grade"], max_diag_chars=1800)
        hint = str(rec.get("repair_hint") or REPAIR_THINK_PREFIX).strip()
        plan = str(prob.get("gold_reasoning_plan") or "").strip()
        items.append(
            {
                "id": f"v2_syn_repair_{prob['id']}_{kind}_{idx}",
                "source": "synthetic_real_stderr_repair",
                "enable_thinking": True,
                "messages": [
                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                    {"role": "user", "content": str(prob["prompt"]).strip()},
                    {"role": "assistant", "content": str(rec["raw_output"]).strip()},
                    {"role": "user", "content": fb},
                ],
                "thinking_content": f"{hint}\n{plan}",
                "final_content": format_v2_gold_solution(prob),
            }
        )

    think_sub = rng.sample(sft_algo_rows, min(algo_think_refresh, len(sft_algo_rows)))
    for p in think_sub:
        items.append(
            {
                "id": f"v2_boost_think_{p['id']}",
                "source": "sft_algo_think_refresh",
                "enable_thinking": True,
                "messages": [
                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                    {"role": "user", "content": str(p["prompt"]).strip()},
                ],
                "thinking_content": str(p.get("gold_reasoning_plan") or "").strip(),
                "final_content": format_v2_gold_solution(p),
            }
        )

    fast_sub = rng.sample(sft_algo_rows, min(algo_fast_refresh, len(sft_algo_rows)))
    for p in fast_sub:
        items.append(
            {
                "id": f"v2_boost_fast_{p['id']}",
                "source": "sft_algo_fast_refresh",
                "enable_thinking": False,
                "messages": [
                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                    {"role": "user", "content": str(p["prompt"]).strip()},
                ],
                "thinking_content": "",
                "final_content": format_v2_gold_solution(p),
            }
        )

    sft_rattle_rows = [
        json.loads(ln)
        for ln in Path(sft_rattle_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rattle_sub = rng.sample(sft_rattle_rows, min(sft_rattle_refresh, len(sft_rattle_rows)))
    for row in rattle_sub:
        msgs = row["messages"]
        items.append(
            {
                "id": f"v2_boost_rattle_{row['id']}",
                "source": "sft_rattle_refresh",
                "enable_thinking": False,
                "messages": msgs[:-1],
                "thinking_content": "",
                "final_content": str(msgs[-1]["content"]).strip(),
            }
        )

    counts = {
        "valid_real_stderr_failures": len(valid_fails),
        "repair_examples_kept": len(kept),
        "by_perturbation_kind": dict(sorted(by_kind.items())),
        "sft_algo_think_refresh": len(think_sub),
        "sft_algo_fast_refresh": len(fast_sub),
        "sft_rattle_refresh": len(rattle_sub),
        "total_repair_boost_examples": len(items),
    }
    return items, counts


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


def build_assistant_target_text(
    prefix_text: str,
    enable_thinking: bool,
    thinking_content: str,
    final_content: str,
    eos_str: str,
) -> str:
    """Align `<think>...</think>` target text cleanly with `prefix_text` from `apply_chat_template`."""
    final_clean = final_content.strip()
    if enable_thinking:
        think_clean = thinking_content.strip()
        if prefix_text.endswith("<think>\n"):
            return f"{think_clean}\n</think>\n\n{final_clean}{eos_str}"
        if prefix_text.rstrip(" ").endswith("<think>"):
            return f"\n{think_clean}\n</think>\n\n{final_clean}{eos_str}"
        return f"<think>\n{think_clean}\n</think>\n\n{final_clean}{eos_str}"
    return f"{final_clean}{eos_str}"


def tokenize_v2_sft_example(
    tok: Any,
    item: dict[str, Any],
    max_seq_len: int = 4608,
) -> Optional[tuple[list[int], list[int], str, str]]:
    """Tokenize one SFT example with strict assistant-only loss masking (`-100` on all prompt/prior turns)."""
    eos_str = tok.eos_token or "<|im_end|>"
    enable_thinking = bool(item.get("enable_thinking", False))
    prefix_text = _apply_chat_template_safe(
        tok,
        item["messages"],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    target_text = build_assistant_target_text(
        prefix_text=prefix_text,
        enable_thinking=enable_thinking,
        thinking_content=str(item.get("thinking_content", "")),
        final_content=str(item.get("final_content", "")),
        eos_str=eos_str,
    )
    prefix_ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
    comp_ids = tok(target_text, add_special_tokens=False)["input_ids"]
    if tok.eos_token_id is not None and (not comp_ids or comp_ids[-1] != tok.eos_token_id):
        comp_ids = comp_ids + [tok.eos_token_id]

    full_ids = (prefix_ids + comp_ids)[:max_seq_len]
    prompt_len = min(len(prefix_ids), len(full_ids))
    if len(full_ids) - prompt_len < 8:
        return None
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    return full_ids, labels, prefix_text, target_text


def select_grpo_round_prompts(
    grpo_problems: list[dict[str, Any]],
    round_idx: int,
    prob_stats: dict[str, dict[str, float]],
    seed: int = 42,
    sweep_sizes: tuple[int, int, int] = (75, 75, 74),
    curriculum_size: int = 80,
) -> list[dict[str, Any]]:
    """Select prompts for online GRPO round `round_idx` (0-indexed)."""
    rng = random.Random(seed)
    shuffled = list(grpo_problems)
    rng.shuffle(shuffled)

    if round_idx < len(sweep_sizes):
        start = sum(sweep_sizes[:round_idx])
        size = sweep_sizes[round_idx]
        if start < len(shuffled):
            return shuffled[start : min(start + size, len(shuffled))]
        return shuffled[: min(size, len(shuffled))]

    def _prio(p: dict[str, Any]) -> tuple[int, float, str]:
        st = prob_stats.get(str(p["id"]), {})
        mr = float(st.get("mean_reward", 0.5))
        io_r = float(st.get("io_rate", 0.0))
        ver_r = float(st.get("verified_rate", 0.0))
        if io_r > 0.0 and ver_r < 1.0 and 0.0 < mr < 0.95:
            return (0, ver_r, str(p["id"]))
        if 0.0 < mr < 0.95:
            return (1, mr, str(p["id"]))
        if io_r > 0.0 and ver_r < 1.0:
            return (2, ver_r, str(p["id"]))
        if mr <= 0.0:
            return (3, mr, str(p["id"]))
        return (4, mr, str(p["id"]))

    ranked = sorted(shuffled, key=_prio)
    return ranked[: min(curriculum_size, len(ranked))]


def compute_repair3_scoreboard(
    turn_grades: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute exact cumulative monotonic Compile, Pass I/O, and Verified (AnTT) at Turn 1..T."""
    if not turn_grades or not turn_grades[0]:
        return {"turns": {}, "final_scoreboard": {"total": 0}}
    n = len(turn_grades[0])
    turns_out: dict[str, Any] = {}
    cum_grades_last: list[dict[str, Any]] = []

    for t in range(len(turn_grades)):
        cum_rows: list[dict[str, Any]] = []
        for i in range(n):
            hist = [turn_grades[k][i] for k in range(t + 1)]
            base = dict(hist[-1])
            base["audit_ok"] = any(bool(h.get("audit_ok")) for h in hist)
            base["compile_ok"] = any(bool(h.get("compile_ok")) for h in hist)
            base["io_pass"] = any(bool(h.get("io_pass")) for h in hist)
            base["verified_pass"] = any(bool(h.get("verified_pass")) for h in hist)
            base["reward"] = compute_v2_reward(
                base["audit_ok"], base["compile_ok"], base["io_pass"], base["verified_pass"]
            )
            cum_rows.append(base)
        sb_t = compute_scoreboard(cum_rows)
        turns_out[f"turn_{t + 1}"] = sb_t
        cum_grades_last = cum_rows

    return {
        "turns": turns_out,
        "final_scoreboard": turns_out[f"turn_{len(turn_grades)}"],
        "cumulative_per_problem": cum_grades_last,
    }


def select_winning_v2_adapter(results: dict[str, Any]) -> tuple[str, str, str]:
    """Choose best v2 adapter between `v2_grpo_final` and `v2_sft_repair` on Rattle-100."""
    arms = results.get("arms", {})

    def _score_pair(think_key: str, nothink_key: str) -> tuple[float, float, float, float]:
        th = arms.get(think_key, {}).get("scoreboard", {})
        nt = arms.get(nothink_key, {}).get("scoreboard", {})
        if not th and not nt:
            return (-1.0, -1.0, -1.0, -1.0)
        ver_th = float(th.get("verified_at_1", 0.0))
        io_th = float(th.get("io_pass_at_1", 0.0))
        io_nt = float(nt.get("io_pass_at_1", 0.0))
        ver_nt = float(nt.get("verified_at_1", 0.0))
        composite = 1.5 * ver_th + 1.0 * io_th + 0.8 * io_nt + 0.5 * ver_nt
        return (round(composite, 3), ver_th, io_th, io_nt)

    grpo_score = _score_pair("v2_grpo_think", "v2_grpo_nothink")
    sft_score = _score_pair("v2_sft_repair_think", "v2_sft_repair_nothink")

    if grpo_score[0] >= 0.0 and grpo_score >= sft_score:
        return ("v2_grpo_final", V2_GRPO_FINAL_CKPT_DIR, "rattle_lora_v2/checkpoints/v2_grpo_final")
    if sft_score[0] >= 0.0:
        return ("v2_sft_repair", V2_SFT_REPAIR_CKPT_DIR, "rattle_lora_v2/checkpoints/v2_sft_repair")
    return ("v2_grpo_final", V2_GRPO_FINAL_CKPT_DIR, "rattle_lora_v2/checkpoints/v2_grpo_final")


def format_v2_scoreboard_table(results: dict[str, Any]) -> str:
    """Format a compact console scoreboard for all completed Rattle-LoRA v2 evaluations."""
    lines = [
        "",
        "=" * 114,
        "  RATTLE-100 — RATTLE-LORA v2 SCOREBOARD (Qwen/Qwen3.5-9B, r=32, alpha=64)",
        "=" * 114,
        f"  {'Arm / Regime':<28} {'PromptTok':>9} {'Compile@1':>10} {'Pass@1 IO':>10} "
        f"{'Verified@1':>11} {'IO@4':>7} {'Ver@4':>7} {'E/M/H IO%':>16}",
        "-" * 114,
    ]
    arms = results.get("arms", {})
    for k in ("v2_sft_repair_nothink", "v2_sft_repair_think", "v2_grpo_nothink", "v2_grpo_think"):
        if k not in arms:
            continue
        rec = arms[k]
        sb = rec.get("scoreboard", {})
        bd = sb.get("by_difficulty", {})
        emh_io = "/".join(f"{bd.get(d, {}).get('io_pct', 0.0):.0f}" for d in ("easy", "medium", "hard"))
        io4 = f"{sb['io_pass_at_4']:.1f}%" if "io_pass_at_4" in sb else "—"
        v4 = f"{sb['verified_at_4']:.1f}%" if "verified_at_4" in sb else "—"
        lines.append(
            f"  {k:<28} {rec.get('avg_prompt_tokens', 0):>9.0f} {sb.get('compile_at_1', 0.0):>9.1f}% "
            f"{sb.get('io_pass_at_1', 0.0):>9.1f}% {sb.get('verified_at_1', 0.0):>10.1f}% "
            f"{io4:>7} {v4:>7} {emh_io:>16}"
        )

    rep3 = results.get("repair3", {})
    if rep3 and rep3.get("turns"):
        lines.append("-" * 114)
        for tk in ("turn_1", "turn_2", "turn_3"):
            sb = rep3["turns"].get(tk)
            if not sb:
                continue
            bd = sb.get("by_difficulty", {})
            emh_v = "/".join(f"{bd.get(d, {}).get('verified_pct', 0.0):.0f}" for d in ("easy", "medium", "hard"))
            lines.append(
                f"  {'v2_grpo_repair3_' + tk:<28} {'—':>9} {sb.get('compile_at_1', 0.0):>9.1f}% "
                f"{sb.get('io_pass_at_1', 0.0):>9.1f}% {sb.get('verified_at_1', 0.0):>10.1f}% "
                f"{'—':>7} {'—':>7} {'V:' + emh_v:>16}"
            )

    lines.append("=" * 114)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage 4: Self-Contained 50-Problem Forgetting Suite (25 Python + 25 IFEval)
# ---------------------------------------------------------------------------


def build_forgetting_suite() -> list[dict[str, Any]]:
    """50 deterministic tasks (25 Python coding + 25 instruction-following) with zero external deps."""
    py_tasks: list[dict[str, Any]] = [
        {"id": "py_01", "kind": "python", "prompt": "Write a Python function `def two_sum(nums: list[int], target: int) -> list[int]:` that returns indices `[i, j]` (`i < j`) such that `nums[i] + nums[j] == target`. Return code in a ```python block.", "tests": "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]\nassert two_sum([3, 3], 6) == [0, 1]"},
        {"id": "py_02", "kind": "python", "prompt": "Write a Python function `def is_palindrome(s: str) -> bool:` checking if alphanumeric characters of `s` (case-insensitive) form a palindrome. Return code in a ```python block.", "tests": "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True"},
        {"id": "py_03", "kind": "python", "prompt": "Write a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number (`fib(0)=0, fib(1)=1`). Return code in a ```python block.", "tests": "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(20) == 6765"},
        {"id": "py_04", "kind": "python", "prompt": "Write a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` merging overlapping `[start, end]` intervals sorted by start. Return code in a ```python block.", "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []"},
        {"id": "py_05", "kind": "python", "prompt": "Write a Python function `def valid_parens(s: str) -> bool:` checking whether brackets `()[]{}` are balanced. Return code in a ```python block.", "tests": "assert valid_parens('()[]{}') is True\nassert valid_parens('([{}])') is True\nassert valid_parens('(]') is False\nassert valid_parens('([)]') is False"},
        {"id": "py_06", "kind": "python", "prompt": "Write a Python function `def max_subarray(nums: list[int]) -> int:` returning the maximum contiguous subarray sum (Kadane's algorithm, non-empty list). Return code in a ```python block.", "tests": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([-5,-1,-3]) == -1\nassert max_subarray([1]) == 1"},
        {"id": "py_07", "kind": "python", "prompt": "Write a Python function `def binary_search(nums: list[int], target: int) -> int:` returning index of `target` in sorted `nums`, or `-1`. Return code in a ```python block.", "tests": "assert binary_search([-1,0,3,5,9,12], 9) == 4\nassert binary_search([-1,0,3,5,9,12], 2) == -1\nassert binary_search([], 1) == -1"},
        {"id": "py_08", "kind": "python", "prompt": "Write a Python function `def count_primes(n: int) -> int:` returning the number of primes strictly less than `n`. Return code in a ```python block.", "tests": "assert count_primes(0) == 0\nassert count_primes(2) == 0\nassert count_primes(10) == 4\nassert count_primes(100) == 25"},
        {"id": "py_09", "kind": "python", "prompt": "Write a Python function `def flatten(nested: list) -> list:` recursively flattening arbitrarily nested lists. Return code in a ```python block.", "tests": "assert flatten([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\nassert flatten([]) == []"},
        {"id": "py_10", "kind": "python", "prompt": "Write a Python function `def rle_encode(s: str) -> str:` performing run-length encoding (e.g. `'aaabbc' -> 'a3b2c1'`, `'' -> ''`). Return code in a ```python block.", "tests": "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''\nassert rle_encode('x') == 'x1'"},
        {"id": "py_11", "kind": "python", "prompt": "Write a Python function `def gcd_list(nums: list[int]) -> int:` returning the greatest common divisor of all positive integers in `nums`. Return code in a ```python block.", "tests": "assert gcd_list([12, 18, 24]) == 6\nassert gcd_list([7, 13]) == 1\nassert gcd_list([42]) == 42"},
        {"id": "py_12", "kind": "python", "prompt": "Write a Python function `def longest_unique_substring(s: str) -> int:` returning the length of the longest substring without repeating characters. Return code in a ```python block.", "tests": "assert longest_unique_substring('abcabcbb') == 3\nassert longest_unique_substring('bbbbb') == 1\nassert longest_unique_substring('pwwkew') == 3\nassert longest_unique_substring('') == 0"},
        {"id": "py_13", "kind": "python", "prompt": "Write a Python function `def roman_to_int(s: str) -> int:` converting a valid Roman numeral string to an integer. Return code in a ```python block.", "tests": "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994"},
        {"id": "py_14", "kind": "python", "prompt": "Write a Python function `def group_anagrams(words: list[str]) -> list[list[str]]:` grouping anagrams together (any order). Return code in a ```python block.", "tests": "res = group_anagrams(['eat','tea','tan','ate','nat','bat'])\nassert sorted(sorted(g) for g in res) == [['ate','eat','tea'], ['bat'], ['nat','tan']]"},
        {"id": "py_15", "kind": "python", "prompt": "Write a Python function `def climb_stairs(n: int) -> int:` returning the number of distinct ways to climb `n` stairs taking 1 or 2 steps (`n >= 1`). Return code in a ```python block.", "tests": "assert climb_stairs(1) == 1\nassert climb_stairs(2) == 2\nassert climb_stairs(5) == 8\nassert climb_stairs(10) == 89"},
        {"id": "py_16", "kind": "python", "prompt": "Write a Python function `def rotate_matrix(mat: list[list[int]]) -> list[list[int]]:` returning a new N x N matrix rotated 90 degrees clockwise. Return code in a ```python block.", "tests": "assert rotate_matrix([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\nassert rotate_matrix([[1,2],[3,4]]) == [[3,1],[4,2]]"},
        {"id": "py_17", "kind": "python", "prompt": "Write a Python function `def edit_distance(a: str, b: str) -> int:` returning the Levenshtein edit distance between `a` and `b`. Return code in a ```python block.", "tests": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3"},
        {"id": "py_18", "kind": "python", "prompt": "Write a Python function `def coin_change(coins: list[int], amount: int) -> int:` returning minimum coins to make `amount`, or `-1` if impossible. Return code in a ```python block.", "tests": "assert coin_change([1, 2, 5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0"},
        {"id": "py_19", "kind": "python", "prompt": "Write a Python function `def top_k_frequent(nums: list[int], k: int) -> list[int]:` returning the `k` most frequent elements (any order). Return code in a ```python block.", "tests": "assert set(top_k_frequent([1,1,1,2,2,3], 2)) == {1, 2}\nassert top_k_frequent([5], 1) == [5]"},
        {"id": "py_20", "kind": "python", "prompt": "Write a Python function `def product_except_self(nums: list[int]) -> list[int]:` returning array where `out[i]` is product of all elements except `nums[i]` without using division. Return code in a ```python block.", "tests": "assert product_except_self([1,2,3,4]) == [24,12,8,6]\nassert product_except_self([-1,1,0,-3,3]) == [0,0,9,0,0]"},
        {"id": "py_21", "kind": "python", "prompt": "Write a Python function `def lis_length(nums: list[int]) -> int:` returning the length of the longest strictly increasing subsequence. Return code in a ```python block.", "tests": "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([]) == 0"},
        {"id": "py_22", "kind": "python", "prompt": "Write a Python function `def spiral_order(matrix: list[list[int]]) -> list[int]:` returning all elements of a 2D matrix in clockwise spiral order. Return code in a ```python block.", "tests": "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]"},
        {"id": "py_23", "kind": "python", "prompt": "Write a Python function `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/` truncating toward zero). Return code in a ```python block.", "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"},
        {"id": "py_24", "kind": "python", "prompt": "Write a Python function `def decode_ways(s: str) -> int:` returning the number of ways to decode a digit string (`'1'..'26' -> 'A'..'Z'`). Return code in a ```python block.", "tests": "assert decode_ways('12') == 2\nassert decode_ways('226') == 3\nassert decode_ways('06') == 0"},
        {"id": "py_25", "kind": "python", "prompt": "Write a Python function `def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning a valid topological ordering of nodes `0..n-1`, or `[]` if a cycle exists. Return code in a ```python block.", "tests": "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\nassert len(o) == 4 and o.index(0) < o.index(1) < o.index(3) and o.index(0) < o.index(2) < o.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []"},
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
            proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
            return proc.returncode == 0 and "PY_OK" in proc.stdout
        except Exception:
            return False

    chk = task["check"]
    args = task["args"]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    words = re.findall(r"[A-Za-z0-9_'-]+", text)
    try:
        if chk == "json_keys":
            obj = json.loads(text)
            if not isinstance(obj, dict) or not all(k in obj for k in args["keys"]):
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
# Qwen3.5-9B Model Loading, Text-Only LoRA Selection, Merge & SGLang Server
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
        if not isinstance(mod, nn.Linear) or is_forbidden_lora_path(name):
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
    r: int = LORA_R,
    alpha: int = LORA_ALPHA,
    dropout: float = 0.05,
) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, get_peft_model

    for p in model.parameters():
        p.requires_grad = False

    selected_modules, leaf_counts = select_qwen35_lora_module_names(model)
    assert len(selected_modules) > 0, "Zero text-backbone Linear modules selected for LoRA!"
    print(f"[LORA] Selected {len(selected_modules)} text-backbone linear layers (r={r}, alpha={alpha}): {leaf_counts}", flush=True)

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=selected_modules,
    )
    peft_model = get_peft_model(model, lora_cfg)
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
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
    """Cast saved PEFT `adapter_model.safetensors` to bfloat16, sanitize config, verify 0 forbidden keys."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    ad_dir = Path(adapter_dir)
    ad_path = ad_dir / "adapter_model.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(ad_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if is_forbidden_lora_path(k):
                raise AssertionError(f"Forbidden key in exported adapter: {k}")
            t = f.get_tensor(k)
            tensors[k] = t.to(torch.bfloat16) if t.is_floating_point() else t
    save_file(tensors, str(ad_path))

    cfg_path = ad_dir / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = MODEL_ID
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    return round(ad_path.stat().st_size / (1024 * 1024), 2)


def merge_adapter_dir_into_safetensors_copy(
    adapter_dir: str | Path,
    base_snapshot_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Fast CPU safetensors merge of a PEFT LoRA adapter into a copy of `base_snapshot_dir`."""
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
                lora_a[k.split(".lora_A.")[0]] = f.get_tensor(k).to(dtype=torch.float32)
            elif ".lora_B." in k:
                lora_b[k.split(".lora_B.")[0]] = f.get_tensor(k).to(dtype=torch.float32)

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
                    w = (w.to(torch.float32) + resolved_deltas[k]).to(w.dtype)
                    n_updated += 1
                out_tensors[k] = w
        save_file(out_tensors, str(tmp_dst / shard_path.name))

    if dst.exists():
        shutil.rmtree(dst)
    tmp_dst.rename(dst)
    dt = round(time.perf_counter() - t0, 2)
    print(f"[MERGE] Merged {n_updated} LoRA layers into {dst} in {dt}s", flush=True)
    return {"merged_layers": n_updated, "merge_sec": dt, "out_dir": str(dst)}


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


def _sequence_completion_logprobs(model: Any, full_ids: list[int], prompt_len: int) -> Any:
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
    attn_mask = torch.ones_like(input_ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
    shift_logits = logits[0, prompt_len - 1 : -1, :].float()
    target_ids = input_ids[0, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)


def _save_default_adapter(model: Any, dst_dir: Path) -> None:
    """Save only the `"default"` PEFT adapter directly into `dst_dir` across all PEFT versions."""
    from safetensors import safe_open
    from safetensors.torch import save_file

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
    ad_path = dst_dir / "adapter_model.safetensors"
    with safe_open(str(ad_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if any(".sft_ref." in k for k in keys):
            clean_tensors = {k: f.get_tensor(k) for k in keys if ".sft_ref." not in k}
            save_file(clean_tensors, str(ad_path))


# ---------------------------------------------------------------------------
# Subprocess GPU Workers: SFT v2 (Fresh or Resume) & Online GRPO Round v2
# ---------------------------------------------------------------------------


def _worker_sft_v2(cfg: dict[str, Any]) -> None:
    """Train Dual-Mode SFT (Stage 1) or Repair Polish SFT (Stage 1.5) with FP32 LoRA master weights."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base_model_dir = cfg["base_model_dir"]
    items_jsonl = Path(cfg["items_jsonl"])
    init_adapter_dir = cfg.get("init_adapter_dir")
    out_adapter_dir = Path(cfg["out_adapter_dir"])
    metrics_path = Path(cfg["metrics_json"])

    epochs = int(cfg.get("epochs", 2))
    lr = float(cfg.get("lr", 1.5e-4))
    max_seq_len = int(cfg.get("max_seq_len", 4608))
    micro_bs = int(cfg.get("micro_batch_size", 4))
    grad_accum = int(cfg.get("grad_accum", 4))
    lora_r = int(cfg.get("lora_r", LORA_R))
    lora_alpha = int(cfg.get("lora_alpha", LORA_ALPHA))
    stage_tag = str(cfg.get("stage_tag", "SFT_V2"))

    tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    raw_items = [
        json.loads(ln)
        for ln in items_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    examples: list[tuple[list[int], list[int]]] = []
    skipped = 0
    logged_sources: set[str] = set()
    for item in raw_items:
        res = tokenize_v2_sft_example(tok, item, max_seq_len=max_seq_len)
        if res is None:
            skipped += 1
            continue
        full_ids, labels, prefix_text, target_text = res
        src = str(item.get("source", "unknown"))
        if src not in logged_sources:
            logged_sources.add(src)
            n_sup = sum(1 for lb in labels if lb != -100)
            print(
                f"[{stage_tag}] Template check ({src}, think={item.get('enable_thinking')}): "
                f"len={len(full_ids)} sup_toks={n_sup} | "
                f"prefix_tail={prefix_text[-55:]!r} | target_head={target_text[:65]!r}",
                flush=True,
            )
        examples.append((full_ids, labels))

    print(
        f"[{stage_tag}] Tokenized {len(examples)}/{len(raw_items)} examples "
        f"(skipped={skipped}, max_seq_len={max_seq_len})",
        flush=True,
    )

    base_model = load_qwen35_trainable_model(base_model_dir)
    if init_adapter_dir and Path(init_adapter_dir, "adapter_model.safetensors").exists():
        for p in base_model.parameters():
            p.requires_grad = False
        model = PeftModel.from_pretrained(base_model, str(init_adapter_dir), is_trainable=True)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        model.enable_input_require_grads()
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        freeze_report = verify_vision_and_mtp_frozen(model)
        print(
            f"[{stage_tag}] Resumed FP32 LoRA from {init_adapter_dir}: "
            f"trainable={freeze_report['trainable_params']:,} ({freeze_report['trainable_pct']}%)",
            flush=True,
        )
    else:
        model, freeze_report = attach_qwen35_text_lora(base_model, r=lora_r, alpha=lora_alpha, dropout=0.05)

    model.train()

    eff_bs = micro_bs * grad_accum
    steps_per_epoch = math.ceil(len(examples) / eff_bs)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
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
        shuffled = list(examples)
        rng.shuffle(shuffled)
        batches: list[list[tuple[list[int], list[int]]]] = []
        bucket_sz = micro_bs * 16
        for b0 in range(0, len(shuffled), bucket_sz):
            chunk = sorted(shuffled[b0 : b0 + bucket_sz], key=lambda x: len(x[0]))
            for j in range(0, len(chunk), micro_bs):
                batches.append(chunk[j : j + micro_bs])
        rng.shuffle(batches)

        ep_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        accum_loss = 0.0

        for b_idx, batch in enumerate(batches):
            max_len = max(len(x[0]) for x in batch)
            sub_bs = 2 if (max_len > 3072 and len(batch) > 2) else len(batch)
            n_subs = math.ceil(len(batch) / sub_bs)
            batch_loss_acc = 0.0
            for s0 in range(0, len(batch), sub_bs):
                sub = batch[s0 : s0 + sub_bs]
                s_max = max(len(x[0]) for x in sub)
                input_ids = torch.full((len(sub), s_max), pad_id, dtype=torch.long, device="cuda")
                attn_mask = torch.zeros((len(sub), s_max), dtype=torch.long, device="cuda")
                labels = torch.full((len(sub), s_max), -100, dtype=torch.long, device="cuda")
                for bi, (ids, lbs) in enumerate(sub):
                    L = len(ids)
                    input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device="cuda")
                    attn_mask[bi, :L] = 1
                    labels[bi, :L] = torch.tensor(lbs, dtype=torch.long, device="cuda")

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                    loss = out.loss / (grad_accum * n_subs)
                loss.backward()
                batch_loss_acc += float(out.loss.detach().item()) / n_subs

            accum_loss += batch_loss_acc
            accum_count += 1

            is_last = (b_idx + 1) >= len(batches)
            if accum_count >= grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = accum_loss / max(accum_count, 1)
                ep_losses.append(step_loss)
                if global_step % 15 == 0 or global_step == 1 or is_last:
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"[{stage_tag}] ep={ep + 1}/{epochs} step={global_step}/{total_steps} "
                        f"loss={step_loss:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )
                    loss_history.append({"step": global_step, "epoch": ep + 1, "loss": round(step_loss, 4)})
                accum_count = 0
                accum_loss = 0.0

        print(f"[{stage_tag}] Epoch {ep + 1} mean loss = {statistics.mean(ep_losses):.4f}", flush=True)

    # Save full FP32 LoRA weights so downstream Repair SFT & GRPO AdamW updates never underflow!
    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_adapter_dir))
    ad_mb = round((out_adapter_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2)
    wall_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "stage_tag": stage_tag,
        "wall_sec": wall_sec,
        "epochs": epochs,
        "total_steps": global_step,
        "examples": len(examples),
        "skipped": skipped,
        "adapter_size_mb": ad_mb,
        "final_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "freeze_report": freeze_report,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[{stage_tag}] Saved FP32 adapter ({ad_mb} MB) to {out_adapter_dir} in {wall_sec}s", flush=True)


def _worker_grpo_round_v2(cfg: dict[str, Any]) -> None:
    """1 Online DAPO-GRPO Round with frozen SFT reference adapter, FP32 LoRA weights, 3-step warmup & cosine."""
    import torch
    import torch.nn as nn
    from peft import PeftModel
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    round_idx = int(cfg["round_idx"])
    base_model_dir = cfg["base_model_dir"]
    sft_adapter_dir = Path(cfg["sft_adapter_dir"])
    cur_adapter_dir = Path(cfg["cur_adapter_dir"])
    out_adapter_dir = Path(cfg["out_adapter_dir"])
    round_ckpt_dir = Path(cfg["round_ckpt_dir"])
    rollouts_path = Path(cfg["rollouts_jsonl"])
    metrics_path = Path(cfg["metrics_json"])

    kl_beta = float(cfg.get("kl_beta", 0.025))
    eps_low = float(cfg.get("eps_low", 0.20))
    eps_high = float(cfg.get("eps_high", 0.28))
    lr = float(cfg.get("lr", 6e-6))
    prompts_per_step = int(cfg.get("prompts_per_step", 4))
    max_seq_len = int(cfg.get("max_seq_len", 4096))
    step_kl_abort = float(cfg.get("step_kl_abort", 0.15))
    max_grad_norm = float(cfg.get("max_grad_norm", 0.5))
    warmup_steps_cfg = int(cfg.get("warmup_steps", 3))

    tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
    groups = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    active_groups = [g for g in groups if g.get("active", False)]
    print(f"[GRPO_V2:R{round_idx + 1}] Active groups: {len(active_groups)}/{len(groups)}", flush=True)

    if not active_groups:
        for dst in (round_ckpt_dir, out_adapter_dir):
            dst.mkdir(parents=True, exist_ok=True)
            if cur_adapter_dir.resolve() != dst.resolve():
                shutil.copytree(cur_adapter_dir, dst, dirs_exist_ok=True)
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

    model = PeftModel.from_pretrained(base_model, str(cur_adapter_dir), adapter_name="default", is_trainable=True)
    model.load_adapter(str(sft_adapter_dir), adapter_name="sft_ref", is_trainable=False)
    model.set_adapter("default")
    for n, p in model.named_parameters():
        if "sft_ref" in n:
            p.requires_grad = False
        elif p.requires_grad:
            p.data = p.data.float()
    model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    assert len(trainable_params) > 0, "No trainable LoRA parameters in GRPO v2 worker!"
    verify_vision_and_mtp_frozen(model)

    same_as_ref = cur_adapter_dir.resolve() == sft_adapter_dir.resolve()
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
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.train()

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    n_planned_steps = max(1, math.ceil(len(prepared_groups) / max(prompts_per_step, 1)))
    warmup_steps = min(warmup_steps_cfg, n_planned_steps)

    def _step_lr(step_1idx: int) -> float:
        if step_1idx <= warmup_steps:
            return lr * (step_1idx / max(warmup_steps, 1))
        denom = max(1, n_planned_steps - warmup_steps)
        progress = min(1.0, (step_1idx - warmup_steps) / denom)
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
        return lr * (0.20 + 0.80 * cos_mult)

    grad_steps = 0
    step_kls: list[float] = []
    step_losses: list[float] = []
    kl_aborted = False

    backup_dir = Path(f"/tmp/grpo_v2_backup_r{round_idx}")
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

                ref_diff = torch.clamp(ref_lp - new_lp, min=-10.0, max=10.0)
                kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

                loss_i = (-surr.mean() + kl_beta * kl_tok.mean()) / total_rollouts
                loss_i.backward()

                batch_loss_val += float(loss_i.detach().item())
                batch_kl_vals.append(float(kl_tok.mean().detach().item()))

        mean_kl = statistics.mean(batch_kl_vals) if batch_kl_vals else 0.0
        if mean_kl > step_kl_abort:
            print(
                f"[GRPO_V2:R{round_idx + 1}] KL ABORT triggered! step_kl={mean_kl:.4f} > {step_kl_abort}. "
                f"Restoring last safe step weights.",
                flush=True,
            )
            kl_aborted = True
            optimizer.zero_grad(set_to_none=True)
            break

        cur_lr = _step_lr(grad_steps + 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        grad_steps += 1
        step_kls.append(mean_kl)
        step_losses.append(batch_loss_val)

        _save_default_adapter(model, backup_dir)
        print(
            f"[GRPO_V2:R{round_idx + 1}] step={grad_steps}/{n_planned_steps} "
            f"loss={batch_loss_val:.4f} kl={mean_kl:.4f} lr={cur_lr:.2e}",
            flush=True,
        )

    for dst in (round_ckpt_dir, out_adapter_dir):
        dst.mkdir(parents=True, exist_ok=True)
        if kl_aborted:
            shutil.copytree(backup_dir, dst, dirs_exist_ok=True)
        else:
            _save_default_adapter(model, dst)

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
    print(f"[GRPO_V2:R{round_idx + 1}] Done: {json.dumps(metrics)}", flush=True)


# ---------------------------------------------------------------------------
# Modal B200 App & V2 Full Pipeline Orchestrator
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
            "python3 -m pip install --no-cache-dir --no-deps fla-core flash-linear-attention",
            (
                "python3 -c \""
                "import sglang, transformers, peft, torch; "
                "import fla; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; "
                "print('ENV_V2_OK:', sglang.__version__, transformers.__version__, peft.__version__, torch.__version__)\""
            ),
        )
        .add_local_dir(str(REPO_ROOT / "src" / "rattle_lora"), remote_path="/app/src/rattle_lora")
        .add_local_dir(str(REPO_ROOT / "data"), remote_path="/app/data")
        .add_local_dir(str(REPO_ROOT / "prompts"), remote_path="/app/prompts")
        .add_local_file(
            str(REPO_ROOT / "scripts" / "train_rattle_lora_v2_b200.py"),
            remote_path="/app/scripts/train_rattle_lora_v2_b200.py",
        )
    )

    app = modal.App(APP_NAME, image=image)

    def _run_v2_worker(mode: str, cfg: dict[str, Any]) -> None:
        cfg_file = Path(f"/tmp/v2_worker_{mode}_{os.getpid()}.json")
        cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        cmd = [
            sys.executable,
            "/app/scripts/train_rattle_lora_v2_b200.py",
            "--worker",
            mode,
            "--worker-cfg",
            str(cfg_file),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = f"/app/src:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(cmd, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"V2 GPU worker `{mode}` failed with exit code {proc.returncode}")

    def _ensure_base_model_cached() -> str:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=MODEL_ID, cache_dir="/cache/hf/hub")
        print(f"[HF] Base model ready at {local_dir}", flush=True)
        return local_dir

    def _save_v2_results(results: dict[str, Any], total_elapsed_sec: float) -> None:
        results["elapsed_sec"] = round(total_elapsed_sec, 2)
        results["budget"] = check_v2_budget_guard(total_elapsed_sec)
        out = Path(V2_RESULTS_JSON_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        CACHE_VOL.commit()
        print(
            f"[BUDGET_V2] Elapsed={results['elapsed_sec']}s | "
            f"spent=${results['budget']['spent_usd']:.2f} / ${HARD_BUDGET_USD:.2f} "
            f"(soft_stop=${SOFT_STOP_USD:.2f})",
            flush=True,
        )

    def _eval_v2_regime_on_server(
        arm_name: str,
        base_url: str,
        eval_problems: list[dict[str, Any]],
        tok: Any,
        tc: Any,
        enable_thinking: bool,
        max_new_tokens: int,
        pass_k: int = 1,
        eval_verify_mode: str = "full",
    ) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
        from rattle_lora.toolchain import grade_batch_parallel

        prompts = [
            _apply_chat_template_safe(
                tok,
                [
                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                    {"role": "user", "content": str(p["prompt"]).strip()},
                ],
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for p in eval_problems
        ]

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
        trunc_n = sum(1 for grp in outs_greedy if grp and is_length_truncated(grp[0].get("finish_reason")))

        gen_stats = {
            "gen_sec": gen_sec,
            "avg_latency_sec": round(gen_sec / max(len(eval_problems), 1), 3),
            "total_completion_tokens": total_comp_toks,
            "avg_completion_tokens": round(statistics.mean(comp_toks), 1) if comp_toks else 0.0,
            "tok_per_sec": round(total_comp_toks / max(gen_sec, 1e-3), 1),
            "avg_prompt_tokens": round(statistics.mean(prompt_toks), 1) if prompt_toks else 0.0,
            "max_prompt_tokens": max(prompt_toks) if prompt_toks else 0,
            "truncated_count": trunc_n,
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

        raw_texts = [outs_greedy[i][0]["text"] for i in range(len(eval_problems))]
        items_p1 = [(raw_texts[i], eval_problems[i]) for i in range(len(eval_problems))]
        t_gr0 = time.monotonic()
        grades_p1 = [
            apply_v2_reward_to_grade(g.to_dict())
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

        solved_examples: list[dict[str, Any]] = []
        hard_kept = 0
        med_kept = 0
        for idx, g in enumerate(grades_p1):
            if not g.get("verified_pass"):
                continue
            diff = g.get("difficulty")
            if diff == "hard" and hard_kept < 8:
                hard_kept += 1
            elif diff == "medium" and med_kept < 6:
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
                    "output": raw_texts[idx][:6000],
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
                apply_v2_reward_to_grade(g.to_dict())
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

        sb = compute_scoreboard(grades_p1, pass_k_groups=pass_k_groups)
        k_msg = (
            f" | IO@{pass_k}={sb.get(f'io_pass_at_{pass_k}', 0.0):.1f}% "
            f"Ver@{pass_k}={sb.get(f'verified_at_{pass_k}', 0.0):.1f}%"
            if pass_k > 1
            else ""
        )
        print(
            f"[V2_EVAL:{arm_name}] Compile@1={sb['compile_at_1']:.1f}% | "
            f"Pass@1 IO={sb['io_pass_at_1']:.1f}% | Verified@1={sb['verified_at_1']:.1f}%{k_msg} | "
            f"cheat={sb['cheat_rate_pct']:.1f}% trunc={trunc_n} | "
            f"gen={gen_sec}s grade={grade_sec}s grade_k={grade_k_sec}s",
            flush=True,
        )
        rec = {
            "arm": arm_name,
            "avg_prompt_tokens": gen_stats["avg_prompt_tokens"],
            "max_prompt_tokens": gen_stats["max_prompt_tokens"],
            "avg_completion_tokens": gen_stats["avg_completion_tokens"],
            "avg_latency_sec": gen_stats["avg_latency_sec"],
            "gen_stats": gen_stats,
            "gen_k_stats": gen_k_stats,
            "grade_sec": grade_sec,
            "grade_k_sec": grade_k_sec,
            "scoreboard": sb,
            "solved_examples": solved_examples,
            "per_problem": grades_p1,
        }
        return rec, raw_texts, grades_p1

    def _run_repair3_on_server(
        base_url: str,
        eval_problems: list[dict[str, Any]],
        tok: Any,
        tc: Any,
        turn1_texts: list[str],
        turn1_grades: list[dict[str, Any]],
        max_new_tokens: int = 4096,
        eval_verify_mode: str = "full",
    ) -> dict[str, Any]:
        """Agentic 3-Turn Compiler-Feedback Repair (`enable_thinking=True`, `T=0.0`, zero I/O leak!)."""
        from rattle_lora.toolchain import grade_batch_parallel, strip_think_wrapper

        n = len(eval_problems)
        convs: list[list[dict[str, str]]] = [
            [
                {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                {"role": "user", "content": str(p["prompt"]).strip()},
            ]
            for p in eval_problems
        ]
        all_turn_grades: list[list[dict[str, Any]]] = [list(turn1_grades)]
        prev_texts = list(turn1_texts)
        prev_grades = list(turn1_grades)
        turn_stats: list[dict[str, Any]] = [
            {
                "turn": 1,
                "attempted": n,
                "newly_verified": sum(1 for g in turn1_grades if g.get("verified_pass")),
                "gen_sec": 0.0,
                "grade_sec": 0.0,
            }
        ]
        repair_verified_examples: list[dict[str, Any]] = []

        for turn_num in (2, 3):
            pending_idxs = [i for i in range(n) if not prev_grades[i].get("verified_pass")]
            if not pending_idxs:
                all_turn_grades.append(list(prev_grades))
                turn_stats.append(
                    {"turn": turn_num, "attempted": 0, "newly_verified": 0, "gen_sec": 0.0, "grade_sec": 0.0}
                )
                continue

            turn_prompts: list[str] = []
            for idx in pending_idxs:
                clean_prev = strip_think_wrapper(prev_texts[idx]).strip() or prev_texts[idx].strip()
                if len(clean_prev) > 4000:
                    clean_prev = clean_prev[:4000] + "\n// ...[truncated]"
                fb = format_repair_feedback_message(prev_grades[idx], max_diag_chars=1800)
                convs[idx].append({"role": "assistant", "content": clean_prev})
                convs[idx].append({"role": "user", "content": fb})
                turn_prompts.append(
                    _apply_chat_template_safe(
                        tok,
                        convs[idx],
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                )

            t_g = time.perf_counter()
            outs = asyncio.run(
                _async_sglang_generate(
                    base_url,
                    turn_prompts,
                    temperature=0.0,
                    top_p=1.0,
                    max_new_tokens=max_new_tokens,
                    n_samples=1,
                    concurrency=24,
                )
            )
            gen_sec = round(time.perf_counter() - t_g, 2)

            items_to_grade = [(outs[j][0]["text"], eval_problems[idx]) for j, idx in enumerate(pending_idxs)]
            t_gr = time.monotonic()
            graded_sub = [
                apply_v2_reward_to_grade(g.to_dict())
                for g in grade_batch_parallel(
                    items_to_grade,
                    tc=tc,
                    rl_verify_mode=eval_verify_mode,
                    max_workers=16,
                    verify_concurrency=4,
                    verify_threads=4,
                    verify_timeout_sec=45,
                )
            ]
            grade_sec = round(time.monotonic() - t_gr, 2)

            next_texts = list(prev_texts)
            next_grades = list(prev_grades)
            newly_verified = 0
            for j, idx in enumerate(pending_idxs):
                next_texts[idx] = outs[j][0]["text"]
                next_grades[idx] = graded_sub[j]
                if graded_sub[j].get("verified_pass"):
                    newly_verified += 1
                    if len(repair_verified_examples) < 12:
                        repair_verified_examples.append(
                            {
                                "turn": turn_num,
                                "problem_id": graded_sub[j]["problem_id"],
                                "slug": graded_sub[j]["slug"],
                                "difficulty": graded_sub[j]["difficulty"],
                                "output": outs[j][0]["text"][:5000],
                            }
                        )

            all_turn_grades.append(next_grades)
            prev_texts = next_texts
            prev_grades = next_grades
            turn_stats.append(
                {
                    "turn": turn_num,
                    "attempted": len(pending_idxs),
                    "newly_verified": newly_verified,
                    "gen_sec": gen_sec,
                    "grade_sec": grade_sec,
                }
            )
            cum_now = compute_repair3_scoreboard(all_turn_grades)["final_scoreboard"]
            print(
                f"[V2_REPAIR3:Turn {turn_num}] attempted={len(pending_idxs)} newly_verified={newly_verified} | "
                f"Cum Compile={cum_now['compile_at_1']:.1f}% IO={cum_now['io_pass_at_1']:.1f}% "
                f"Verified={cum_now['verified_at_1']:.1f}% | gen={gen_sec}s grade={grade_sec}s",
                flush=True,
            )

        summary = compute_repair3_scoreboard(all_turn_grades)
        summary["turn_stats"] = turn_stats
        summary["repair_verified_examples"] = repair_verified_examples
        return summary

    @app.function(
        gpu="B200",
        cpu=16.0,
        memory=65536,
        timeout=14400,
        volumes={"/cache": CACHE_VOL},
        env={
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
        },
    )
    def run_rattle_lora_v2_pipeline(
        stage: str = "all",
        resume: bool = True,
        prior_elapsed_override: float = 0.0,
        rl_verify_mode: str = "trial",
        eval_verify_mode: str = "full",
        grpo_rounds: int = 5,
        grpo_g: int = 8,
        seed: int = 42,
    ) -> dict[str, Any]:
        if stage not in VALID_V2_STAGES:
            raise ValueError(f"Unknown stage={stage!r}; expected one of {VALID_V2_STAGES}")

        sys.path.insert(0, "/app/src")
        from transformers import AutoTokenizer

        from rattle_lora.toolchain import grade_batch_parallel, load_toolchain

        wall_t0 = time.monotonic()
        CACHE_VOL.reload()

        ready_path = Path(CACHE_TOOLCHAIN_ROOT) / "READY.json"
        if not ready_path.exists():
            raise FileNotFoundError(f"{ready_path} missing! Run bootstrap_rattle_modal.py first.")
        tc = load_toolchain(cache_root=CACHE_TOOLCHAIN_ROOT, local_dir=LOCAL_TOOLCHAIN_DIR, extract_bundle=True)
        base_model_dir = _ensure_base_model_cached()
        tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)

        eval_problems = [
            json.loads(ln)
            for ln in Path("/app/data/rattle100_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        sft_algo_rows, grpo_unseen_rows = load_v2_train_splits(
            "/app/data/rattle_train_v2.jsonl",
            eval_jsonl="/app/data/rattle100_eval.jsonl",
        )
        print(
            f"[V2_SPLIT] Zero-leakage verified: sft_algo={len(sft_algo_rows)} | "
            f"grpo_unseen={len(grpo_unseen_rows)} | eval_rattle100={len(eval_problems)}",
            flush=True,
        )

        res_path = Path(V2_RESULTS_JSON_PATH)
        if resume and res_path.exists():
            results: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8"))
            prior_elapsed = max(float(results.get("elapsed_sec", 0.0)), float(prior_elapsed_override))
        else:
            prior_elapsed = float(prior_elapsed_override)
            results = {
                "version": "v2",
                "model_id": MODEL_ID,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": {
                    "lora_r": LORA_R,
                    "lora_alpha": LORA_ALPHA,
                    "rl_verify_mode": rl_verify_mode,
                    "eval_verify_mode": eval_verify_mode,
                    "grpo_rounds": grpo_rounds,
                    "grpo_g": grpo_g,
                    "reward_weights": {"compile": 0.20, "io": 0.40, "verified": 0.40},
                    "sft_algo_count": len(sft_algo_rows),
                    "grpo_unseen_count": len(grpo_unseen_rows),
                    "grpo_unseen_families": sorted({str(r.get("family", r.get("category"))) for r in grpo_unseen_rows}),
                    "seed": seed,
                    "hard_budget_usd": HARD_BUDGET_USD,
                    "soft_stop_usd": SOFT_STOP_USD,
                    "grpo_budget_stop_usd": GRPO_BUDGET_STOP_USD,
                },
                "sft_stage1": {},
                "repair_mining": {},
                "sft_repair": {},
                "sft_repair_v2": {},
                "grpo": {"rounds": [], "prob_stats": {}, "grpo_max_new_tokens": 2048},
                "arms": {},
                "repair3": {},
                "forgetting": {},
            }

        def _total_elapsed() -> float:
            return prior_elapsed + (time.monotonic() - wall_t0)

        want_sft = stage in ("sft", "all")
        want_repair_sft = stage in ("repair_sft", "all")
        want_repair_boost = stage in ("repair_boost", "all")
        want_grpo = stage in ("grpo", "all")
        want_eval = stage in ("eval", "all")
        want_forgetting = stage in ("forgetting", "all")

        # ------------------------------------------------------------------
        # Stage 1: Dual-Mode Thinking + Fast SFT (r=32, alpha=64, 2 epochs)
        # ------------------------------------------------------------------
        if want_sft:
            sft1_done = (
                resume
                and Path(V2_SFT1_CKPT_DIR, "adapter_model.safetensors").exists()
                and bool(results.get("sft_stage1"))
            )
            if not sft1_done:
                bg = check_v2_budget_guard(_total_elapsed(), est_next_sec=1400)
                if not bg["within_budget"]:
                    print(f"[BUDGET_V2] Stopping before Stage 1 SFT: {bg}", flush=True)
                else:
                    sft1_items, sft1_counts = build_stage1_sft_corpus(
                        sft_rattle_jsonl="/app/data/sft_rattle.jsonl",
                        train_v2_jsonl="/app/data/rattle_train_v2.jsonl",
                        eval_jsonl="/app/data/rattle100_eval.jsonl",
                        thinking_upsample=2,
                        fast_upsample=1,
                    )
                    print(f"[STAGE1_SFT] Corpus counts: {sft1_counts}", flush=True)
                    items_file = Path("/tmp/v2_sft1_items.jsonl")
                    items_file.write_text("\n".join(json.dumps(x) for x in sft1_items) + "\n", encoding="utf-8")
                    metrics_file = Path("/tmp/v2_sft1_metrics.json")
                    _run_v2_worker(
                        "sft",
                        {
                            "stage_tag": "V2_SFT1",
                            "seed": seed,
                            "base_model_dir": base_model_dir,
                            "items_jsonl": str(items_file),
                            "out_adapter_dir": V2_SFT1_CKPT_DIR,
                            "metrics_json": str(metrics_file),
                            "epochs": 2,
                            "lr": 1.5e-4,
                            "max_seq_len": 4096,
                            "micro_batch_size": 4,
                            "grad_accum": 4,
                            "lora_r": LORA_R,
                            "lora_alpha": LORA_ALPHA,
                        },
                    )
                    m1 = json.loads(metrics_file.read_text(encoding="utf-8"))
                    m1["corpus_counts"] = sft1_counts
                    results["sft_stage1"] = m1
                    _save_v2_results(results, _total_elapsed())
            else:
                print("[SKIP] Stage 1 SFT already complete.", flush=True)

        # ------------------------------------------------------------------
        # Stage 1.5: On-Policy Compiler-Error Repair Mining & SFT Polish + Mid-Check
        # ------------------------------------------------------------------
        if want_repair_sft:
            if not Path(V2_SFT1_CKPT_DIR, "adapter_model.safetensors").exists():
                raise RuntimeError(f"Missing Stage 1 checkpoint at {V2_SFT1_CKPT_DIR}")

            repair_done = (
                resume
                and Path(V2_SFT_REPAIR_CKPT_DIR, "adapter_model.safetensors").exists()
                and bool(results.get("sft_repair"))
            )
            if not repair_done:
                bg = check_v2_budget_guard(_total_elapsed(), est_next_sec=1200)
                if not bg["within_budget"]:
                    print(f"[BUDGET_V2] Stopping before Stage 1.5 Repair SFT: {bg}", flush=True)
                else:
                    merged_sft1 = "/tmp/merged_v2_sft1"
                    merge_adapter_dir_into_safetensors_copy(V2_SFT1_CKPT_DIR, base_model_dir, merged_sft1)
                    srv1 = SGLangServer(model_path=merged_sft1, tag="v2_repair_mine")
                    srv1.start()
                    try:
                        think_prompts = [
                            _apply_chat_template_safe(
                                tok,
                                [
                                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                                    {"role": "user", "content": str(p["prompt"]).strip()},
                                ],
                                add_generation_prompt=True,
                                enable_thinking=True,
                            )
                            for p in sft_algo_rows
                        ]
                        fast_prompts = [
                            _apply_chat_template_safe(
                                tok,
                                [
                                    {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                                    {"role": "user", "content": str(p["prompt"]).strip()},
                                ],
                                add_generation_prompt=True,
                                enable_thinking=False,
                            )
                            for p in sft_algo_rows
                        ]
                        t_m0 = time.perf_counter()
                        outs_think = asyncio.run(
                            _async_sglang_generate(
                                srv1.base_url,
                                think_prompts,
                                temperature=0.6,
                                top_p=0.95,
                                max_new_tokens=2048,
                                n_samples=1,
                                concurrency=40,
                            )
                        )
                        outs_fast = asyncio.run(
                            _async_sglang_generate(
                                srv1.base_url,
                                fast_prompts,
                                temperature=0.6,
                                top_p=0.95,
                                max_new_tokens=2048,
                                n_samples=1,
                                concurrency=40,
                            )
                        )
                        mine_gen_sec = round(time.perf_counter() - t_m0, 2)
                    finally:
                        srv1.stop()
                        shutil.rmtree(merged_sft1, ignore_errors=True)

                    flat_mine_items: list[tuple[str, dict[str, Any]]] = []
                    flat_mine_meta: list[tuple[str, str]] = []
                    for i, p in enumerate(sft_algo_rows):
                        flat_mine_items.append((outs_think[i][0]["text"], p))
                        flat_mine_meta.append((str(p["id"]), "think"))
                        flat_mine_items.append((outs_fast[i][0]["text"], p))
                        flat_mine_meta.append((str(p["id"]), "fast"))

                    t_mg0 = time.monotonic()
                    mine_grades = [
                        apply_v2_reward_to_grade(g.to_dict())
                        for g in grade_batch_parallel(
                            flat_mine_items,
                            tc=tc,
                            rl_verify_mode="trial",
                            max_workers=16,
                            verify_concurrency=4,
                            verify_threads=4,
                            verify_timeout_sec=35,
                        )
                    ]
                    mine_grade_sec = round(time.monotonic() - t_mg0, 2)

                    mined_failures: list[dict[str, Any]] = []
                    for (raw_out, _p), (pid, mode_tag), g in zip(flat_mine_items, flat_mine_meta, mine_grades):
                        if not g.get("verified_pass"):
                            mined_failures.append(
                                {
                                    "problem_id": pid,
                                    "mode": mode_tag,
                                    "raw_output": raw_out,
                                    "grade": g,
                                }
                            )

                    n_roll = len(mine_grades)
                    mine_summary = {
                        "total_rollouts": n_roll,
                        "compile_pct": round(100.0 * sum(1 for g in mine_grades if g["compile_ok"]) / max(n_roll, 1), 1),
                        "io_pct": round(100.0 * sum(1 for g in mine_grades if g["io_pass"]) / max(n_roll, 1), 1),
                        "verified_pct": round(100.0 * sum(1 for g in mine_grades if g["verified_pass"]) / max(n_roll, 1), 1),
                        "total_failures_mined": len(mined_failures),
                        "gen_sec": mine_gen_sec,
                        "grade_sec": mine_grade_sec,
                    }
                    print(f"[REPAIR_MINE] {json.dumps(mine_summary)}", flush=True)
                    results["repair_mining"] = mine_summary

                    repair_items, repair_counts = build_repair_sft_corpus(
                        mined_failures=mined_failures,
                        sft_algo_rows=sft_algo_rows,
                        sft_rattle_jsonl="/app/data/sft_rattle.jsonl",
                        max_repair_examples=500,
                        sft_rattle_subsample=500,
                        seed=seed,
                    )
                    print(f"[REPAIR_SFT] Corpus counts: {repair_counts}", flush=True)
                    rep_items_file = Path("/tmp/v2_repair_sft_items.jsonl")
                    rep_items_file.write_text(
                        "\n".join(json.dumps(x) for x in repair_items) + "\n", encoding="utf-8"
                    )
                    rep_metrics_file = Path("/tmp/v2_repair_sft_metrics.json")
                    _run_v2_worker(
                        "sft",
                        {
                            "stage_tag": "V2_REPAIR_SFT",
                            "seed": seed + 1,
                            "base_model_dir": base_model_dir,
                            "init_adapter_dir": V2_SFT1_CKPT_DIR,
                            "items_jsonl": str(rep_items_file),
                            "out_adapter_dir": V2_SFT_REPAIR_CKPT_DIR,
                            "metrics_json": str(rep_metrics_file),
                            "epochs": 1,
                            "lr": 6e-5,
                            "max_seq_len": 4608,
                            "micro_batch_size": 4,
                            "grad_accum": 4,
                            "lora_r": LORA_R,
                            "lora_alpha": LORA_ALPHA,
                        },
                    )
                    mr = json.loads(rep_metrics_file.read_text(encoding="utf-8"))
                    mr["corpus_counts"] = repair_counts
                    results["sft_repair"] = mr
                    _save_v2_results(results, _total_elapsed())
            else:
                print("[SKIP] Stage 1.5 Repair SFT already complete.", flush=True)

            # Mid-Check: Evaluate `v2_sft_repair` on Rattle-100 (Fast Pass@1 + Thinking Pass@1)
            need_mid_nt = not (resume and "v2_sft_repair_nothink" in results.get("arms", {}))
            need_mid_th = not (resume and "v2_sft_repair_think" in results.get("arms", {}))
            if Path(V2_SFT_REPAIR_CKPT_DIR, "adapter_model.safetensors").exists() and (need_mid_nt or need_mid_th):
                bg = check_v2_budget_guard(_total_elapsed(), est_next_sec=420)
                if bg["within_budget"]:
                    merged_rep = "/tmp/merged_v2_sft_repair"
                    merge_adapter_dir_into_safetensors_copy(V2_SFT_REPAIR_CKPT_DIR, base_model_dir, merged_rep)
                    srv_mid = SGLangServer(model_path=merged_rep, tag="v2_midcheck")
                    srv_mid.start()
                    try:
                        if need_mid_nt:
                            rec_nt, _, _ = _eval_v2_regime_on_server(
                                arm_name="v2_sft_repair_nothink",
                                base_url=srv_mid.base_url,
                                eval_problems=eval_problems,
                                tok=tok,
                                tc=tc,
                                enable_thinking=False,
                                max_new_tokens=2048,
                                pass_k=1,
                                eval_verify_mode=eval_verify_mode,
                            )
                            results["arms"]["v2_sft_repair_nothink"] = rec_nt
                            _save_v2_results(results, _total_elapsed())
                        if need_mid_th:
                            rec_th, _, _ = _eval_v2_regime_on_server(
                                arm_name="v2_sft_repair_think",
                                base_url=srv_mid.base_url,
                                eval_problems=eval_problems,
                                tok=tok,
                                tc=tc,
                                enable_thinking=True,
                                max_new_tokens=4096,
                                pass_k=1,
                                eval_verify_mode=eval_verify_mode,
                            )
                            results["arms"]["v2_sft_repair_think"] = rec_th
                            _save_v2_results(results, _total_elapsed())
                    finally:
                        srv_mid.stop()
                        shutil.rmtree(merged_rep, ignore_errors=True)

        # ------------------------------------------------------------------
        # Stage 1.75: Synthetic Real-Stderr Compiler/AnTT Repair Boost (`sft_algo` ONLY)
        # ------------------------------------------------------------------
        if want_repair_boost:
            if not Path(V2_SFT_REPAIR_CKPT_DIR, "adapter_model.safetensors").exists():
                raise RuntimeError(f"Missing Stage 1.5 checkpoint at {V2_SFT_REPAIR_CKPT_DIR}")

            boost_done = (
                resume
                and Path(V2_SFT_REPAIR_V2_CKPT_DIR, "adapter_model.safetensors").exists()
                and bool(results.get("sft_repair_v2"))
            )
            if not boost_done:
                bg_b = check_v2_budget_guard(_total_elapsed(), est_next_sec=600)
                if not bg_b["within_budget"]:
                    print(f"[BUDGET_V2] Stopping before Stage 1.75 Repair Boost: {bg_b}", flush=True)
                else:
                    syn_cands = generate_synthetic_repair_candidates(
                        sft_algo_rows=sft_algo_rows,
                        target_count=320,
                        seed=seed,
                    )
                    print(
                        f"[REPAIR_BOOST] Generated {len(syn_cands)} synthetic perturbed `sft_algo` "
                        f"candidates; grading live with `rattle` + `rattle theorem --trial`...",
                        flush=True,
                    )
                    t_sg0 = time.monotonic()
                    syn_grades = [
                        apply_v2_reward_to_grade(g.to_dict())
                        for g in grade_batch_parallel(
                            [(c["raw_output"], c["problem"]) for c in syn_cands],
                            tc=tc,
                            rl_verify_mode="trial",
                            max_workers=16,
                            verify_concurrency=4,
                            verify_threads=4,
                            verify_timeout_sec=30,
                        )
                    ]
                    syn_grade_sec = round(time.monotonic() - t_sg0, 2)

                    graded_syn_failures: list[dict[str, Any]] = []
                    for cand, g in zip(syn_cands, syn_grades):
                        if g.get("audit_ok") and not g.get("verified_pass"):
                            graded_syn_failures.append(
                                {
                                    "problem_id": cand["problem_id"],
                                    "perturbation_kind": cand["perturbation_kind"],
                                    "raw_output": cand["raw_output"],
                                    "repair_hint": cand["repair_hint"],
                                    "grade": g,
                                }
                            )
                    print(
                        f"[REPAIR_BOOST] Graded {len(syn_cands)} perturbations in {syn_grade_sec}s -> "
                        f"{len(graded_syn_failures)} genuine real-stderr failures!",
                        flush=True,
                    )

                    boost_items, boost_counts = build_synthetic_repair_boost_corpus(
                        graded_failures=graded_syn_failures,
                        sft_algo_rows=sft_algo_rows,
                        sft_rattle_jsonl="/app/data/sft_rattle.jsonl",
                        max_repair_examples=300,
                        algo_think_refresh=200,
                        algo_fast_refresh=200,
                        sft_rattle_refresh=250,
                        seed=seed + 7,
                    )
                    boost_counts["grade_sec"] = syn_grade_sec
                    print(f"[REPAIR_BOOST] Corpus counts: {boost_counts}", flush=True)

                    boost_items_file = Path("/tmp/v2_repair_boost_items.jsonl")
                    boost_items_file.write_text(
                        "\n".join(json.dumps(x) for x in boost_items) + "\n", encoding="utf-8"
                    )
                    boost_metrics_file = Path("/tmp/v2_repair_boost_metrics.json")
                    _run_v2_worker(
                        "sft",
                        {
                            "stage_tag": "V2_REPAIR_BOOST",
                            "seed": seed + 2,
                            "base_model_dir": base_model_dir,
                            "init_adapter_dir": V2_SFT_REPAIR_CKPT_DIR,
                            "items_jsonl": str(boost_items_file),
                            "out_adapter_dir": V2_SFT_REPAIR_V2_CKPT_DIR,
                            "metrics_json": str(boost_metrics_file),
                            "epochs": 1,
                            "lr": 5e-5,
                            "max_seq_len": 4608,
                            "micro_batch_size": 4,
                            "grad_accum": 4,
                            "lora_r": LORA_R,
                            "lora_alpha": LORA_ALPHA,
                        },
                    )
                    mb = json.loads(boost_metrics_file.read_text(encoding="utf-8"))
                    mb["corpus_counts"] = boost_counts
                    results["sft_repair_v2"] = mb
                    _save_v2_results(results, _total_elapsed())
            else:
                print("[SKIP] Stage 1.75 Synthetic Repair Boost already complete.", flush=True)

        # ------------------------------------------------------------------
        # Stage 2: Deep Online Compiler-in-the-Loop GRPO on 224 Unseen Tasks
        # ------------------------------------------------------------------
        if want_grpo:
            sft_ref_ckpt = (
                V2_SFT_REPAIR_V2_CKPT_DIR
                if Path(V2_SFT_REPAIR_V2_CKPT_DIR, "adapter_model.safetensors").exists()
                else V2_SFT_REPAIR_CKPT_DIR
            )
            if not Path(sft_ref_ckpt, "adapter_model.safetensors").exists():
                raise RuntimeError(f"Missing SFT Repair checkpoint at {sft_ref_ckpt}")
            print(f"[GRPO_V2] Using SFT base & frozen reference adapter: {sft_ref_ckpt}", flush=True)

            grpo_state = results.setdefault("grpo", {"rounds": [], "prob_stats": {}, "grpo_max_new_tokens": 2048})
            grpo_state["sft_ref_ckpt"] = sft_ref_ckpt
            prob_stats: dict[str, dict[str, float]] = grpo_state.setdefault("prob_stats", {})
            completed_rounds = len(grpo_state.get("rounds", []))

            for r_idx in range(completed_rounds, grpo_rounds):
                bg_now = check_v2_budget_guard(_total_elapsed(), est_next_sec=750)
                if bg_now["spent_usd"] >= GRPO_BUDGET_STOP_USD or not bg_now["within_budget"]:
                    print(
                        f"[BUDGET_V2] Gracefully stopping GRPO before Round {r_idx + 1} "
                        f"(spent=${bg_now['spent_usd']:.2f} >= ${GRPO_BUDGET_STOP_USD:.2f} reserve for Stage 3/4).",
                        flush=True,
                    )
                    break

                round_prompts_data = select_grpo_round_prompts(
                    grpo_problems=grpo_unseen_rows,
                    round_idx=r_idx,
                    prob_stats=prob_stats,
                    seed=seed,
                    sweep_sizes=(75, 75, 74),
                    curriculum_size=80,
                )
                cur_adapter = (
                    V2_GRPO_FINAL_CKPT_DIR
                    if Path(V2_GRPO_FINAL_CKPT_DIR, "adapter_model.safetensors").exists()
                    else sft_ref_ckpt
                )
                cur_max_toks = int(grpo_state.get("grpo_max_new_tokens", 2048))
                merged_rl = f"/tmp/merged_v2_rl_r{r_idx + 1}"
                merge_adapter_dir_into_safetensors_copy(cur_adapter, base_model_dir, merged_rl)

                prompt_texts = [
                    _apply_chat_template_safe(
                        tok,
                        [
                            {"role": "system", "content": MINIMAL_RATTLE_SYSTEM_PROMPT},
                            {"role": "user", "content": str(p["prompt"]).strip()},
                        ],
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                    for p in round_prompts_data
                ]

                rollouts_raw, gen_stats = generate_with_sglang(
                    model_path=merged_rl,
                    prompts=prompt_texts,
                    tag=f"v2_grpo_r{r_idx + 1}",
                    temperature=0.85,
                    top_p=0.95,
                    max_new_tokens=cur_max_toks,
                    n_samples=grpo_g,
                    concurrency=40,
                )
                shutil.rmtree(merged_rl, ignore_errors=True)

                total_gens = sum(len(grp) for grp in rollouts_raw)
                trunc_gens = sum(
                    1
                    for grp in rollouts_raw
                    for rec in grp
                    if is_length_truncated(rec.get("finish_reason"))
                )
                trunc_rate = round(trunc_gens / max(total_gens, 1), 4)
                if r_idx == 0 and trunc_rate > 0.15 and cur_max_toks < 2560:
                    grpo_state["grpo_max_new_tokens"] = 2560
                    print(
                        f"[GRPO_V2:R1] Truncation rate={trunc_rate:.1%} > 15% at {cur_max_toks} tok -> "
                        f"raising grpo_max_new_tokens to 2560 for Rounds 2..5!",
                        flush=True,
                    )

                flat_items = [
                    (rollouts_raw[i][j]["text"], round_prompts_data[i])
                    for i in range(len(round_prompts_data))
                    for j in range(grpo_g)
                ]
                t_gr0 = time.monotonic()
                flat_grades = [
                    apply_v2_reward_to_grade(g.to_dict())
                    for g in grade_batch_parallel(
                        flat_items,
                        tc=tc,
                        rl_verify_mode=rl_verify_mode,
                        max_workers=16,
                        verify_concurrency=4,
                        verify_threads=4,
                        verify_timeout_sec=35,
                    )
                ]
                grade_sec = round(time.monotonic() - t_gr0, 2)

                rollouts_jsonl = Path(f"/tmp/v2_grpo_rollouts_r{r_idx + 1}.jsonl")
                group_records: list[dict[str, Any]] = []
                all_rewards: list[float] = []
                active_count = 0
                for i, prob in enumerate(round_prompts_data):
                    grp_grades = flat_grades[i * grpo_g : (i + 1) * grpo_g]
                    rewards = [float(g["reward"]) for g in grp_grades]
                    all_rewards.extend(rewards)
                    prob_stats[str(prob["id"])] = {
                        "mean_reward": round(statistics.mean(rewards), 4),
                        "compile_rate": round(sum(1 for g in grp_grades if g["compile_ok"]) / grpo_g, 4),
                        "io_rate": round(sum(1 for g in grp_grades if g["io_pass"]) / grpo_g, 4),
                        "verified_rate": round(sum(1 for g in grp_grades if g["verified_pass"]) / grpo_g, 4),
                    }
                    advs, active = compute_grpo_advantages(rewards)
                    if active:
                        active_count += 1
                    group_records.append(
                        {
                            "problem_id": prob["id"],
                            "slug": prob["slug"],
                            "prompt_text": prompt_texts[i],
                            "active": active,
                            "mean_reward": prob_stats[str(prob["id"])]["mean_reward"],
                            "rollouts": [
                                {
                                    "text": rollouts_raw[i][j]["text"],
                                    "reward": rewards[j],
                                    "advantage": advs[j],
                                    "compile_ok": grp_grades[j]["compile_ok"],
                                    "io_pass": grp_grades[j]["io_pass"],
                                    "verified_pass": grp_grades[j]["verified_pass"],
                                }
                                for j in range(grpo_g)
                            ],
                        }
                    )
                rollouts_jsonl.write_text(
                    "\n".join(json.dumps(g) for g in group_records) + "\n", encoding="utf-8"
                )

                mean_r = round(statistics.mean(all_rewards), 4) if all_rewards else 0.0
                comp_rate = round(100.0 * sum(1 for g in flat_grades if g["compile_ok"]) / max(len(flat_grades), 1), 1)
                io_rate = round(100.0 * sum(1 for g in flat_grades if g["io_pass"]) / max(len(flat_grades), 1), 1)
                ver_rate = round(100.0 * sum(1 for g in flat_grades if g["verified_pass"]) / max(len(flat_grades), 1), 1)
                print(
                    f"[GRPO_V2:R{r_idx + 1}] Graded {len(flat_grades)} rollouts in {grade_sec}s "
                    f"(max_tok={cur_max_toks}, trunc={trunc_rate:.1%}): mean_reward={mean_r} "
                    f"active={active_count}/{len(round_prompts_data)} "
                    f"compile={comp_rate}% io={io_rate}% verified={ver_rate}%",
                    flush=True,
                )

                round_ckpt = f"{CACHE_V2_ROOT}/checkpoints/v2_grpo_r{r_idx + 1}"
                round_metrics_file = Path(f"/tmp/v2_grpo_metrics_r{r_idx + 1}.json")
                _run_v2_worker(
                    "grpo_round",
                    {
                        "round_idx": r_idx,
                        "base_model_dir": base_model_dir,
                        "sft_adapter_dir": sft_ref_ckpt,
                        "cur_adapter_dir": cur_adapter,
                        "round_ckpt_dir": round_ckpt,
                        "out_adapter_dir": V2_GRPO_FINAL_CKPT_DIR,
                        "rollouts_jsonl": str(rollouts_jsonl),
                        "metrics_json": str(round_metrics_file),
                        "kl_beta": 0.025,
                        "eps_low": 0.20,
                        "eps_high": 0.28,
                        "lr": 6e-6,
                        "warmup_steps": 3,
                        "prompts_per_step": 4,
                        "max_seq_len": 4096,
                        "step_kl_abort": 0.15,
                        "max_grad_norm": 0.5,
                    },
                )
                rm = json.loads(round_metrics_file.read_text(encoding="utf-8"))
                rm.update(
                    {
                        "prompts_count": len(round_prompts_data),
                        "max_new_tokens": cur_max_toks,
                        "truncation_rate": trunc_rate,
                        "mean_reward": mean_r,
                        "rollout_compile_pct": comp_rate,
                        "rollout_io_pct": io_rate,
                        "rollout_verified_pct": ver_rate,
                        "gen_sec": gen_stats["gen_sec"],
                        "grade_sec": grade_sec,
                        "checkpoint_dir": round_ckpt,
                    }
                )
                grpo_state["rounds"].append(rm)
                _save_v2_results(results, _total_elapsed())

            if Path(V2_GRPO_FINAL_CKPT_DIR, "adapter_model.safetensors").exists():
                bf16_mb = cast_adapter_to_bfloat16(V2_GRPO_FINAL_CKPT_DIR)
                grpo_state["adapter_size_mb"] = bf16_mb
                print(f"[GRPO_V2] Exported final BF16 adapter ({bf16_mb} MB) at {V2_GRPO_FINAL_CKPT_DIR}", flush=True)
                _save_v2_results(results, _total_elapsed())

        # ------------------------------------------------------------------
        # Stage 3: Full Comprehensive Evaluation on Rattle-100 (`full` AnTT)
        # ------------------------------------------------------------------
        if want_eval:
            eval_ckpt = (
                V2_GRPO_FINAL_CKPT_DIR
                if Path(V2_GRPO_FINAL_CKPT_DIR, "adapter_model.safetensors").exists()
                else V2_SFT_REPAIR_CKPT_DIR
            )
            need_nt = not (resume and "v2_grpo_nothink" in results.get("arms", {}))
            need_th = not (resume and "v2_grpo_think" in results.get("arms", {}))
            need_rep3 = not (resume and bool(results.get("repair3", {}).get("turns")))

            if Path(eval_ckpt, "adapter_model.safetensors").exists() and (need_nt or need_th or need_rep3):
                bg_e = check_v2_budget_guard(_total_elapsed(), est_next_sec=300)
                if not bg_e["within_budget"]:
                    print(f"[BUDGET_V2] Skipping Stage 3 Eval due to budget: {bg_e}", flush=True)
                else:
                    merged_eval = "/tmp/merged_v2_grpo_final"
                    merge_adapter_dir_into_safetensors_copy(eval_ckpt, base_model_dir, merged_eval)
                    srv_eval = SGLangServer(model_path=merged_eval, tag="v2_final_eval")
                    srv_eval.start()
                    try:
                        if need_nt:
                            bg_nt = check_v2_budget_guard(_total_elapsed(), est_next_sec=300)
                            nt_k = 4 if bg_nt["spent_usd"] < 19.5 else 1
                            rec_nt, _, _ = _eval_v2_regime_on_server(
                                arm_name="v2_grpo_nothink",
                                base_url=srv_eval.base_url,
                                eval_problems=eval_problems,
                                tok=tok,
                                tc=tc,
                                enable_thinking=False,
                                max_new_tokens=2048,
                                pass_k=nt_k,
                                eval_verify_mode=eval_verify_mode,
                            )
                            results["arms"]["v2_grpo_nothink"] = rec_nt
                            _save_v2_results(results, _total_elapsed())

                        turn1_texts: Optional[list[str]] = None
                        turn1_grades: Optional[list[dict[str, Any]]] = None
                        if need_th or need_rep3:
                            bg_th = check_v2_budget_guard(_total_elapsed(), est_next_sec=300)
                            th_k = 4 if (need_th and bg_th["spent_usd"] < THINK_PASS4_BUDGET_CAP_USD) else 1
                            rec_th, turn1_texts, turn1_grades = _eval_v2_regime_on_server(
                                arm_name="v2_grpo_think",
                                base_url=srv_eval.base_url,
                                eval_problems=eval_problems,
                                tok=tok,
                                tc=tc,
                                enable_thinking=True,
                                max_new_tokens=4096,
                                pass_k=th_k,
                                eval_verify_mode=eval_verify_mode,
                            )
                            results["arms"]["v2_grpo_think"] = rec_th
                            _save_v2_results(results, _total_elapsed())

                        if need_rep3 and turn1_texts is not None and turn1_grades is not None:
                            bg_r3 = check_v2_budget_guard(_total_elapsed(), est_next_sec=400)
                            if bg_r3["within_budget"]:
                                results["repair3"] = _run_repair3_on_server(
                                    base_url=srv_eval.base_url,
                                    eval_problems=eval_problems,
                                    tok=tok,
                                    tc=tc,
                                    turn1_texts=turn1_texts,
                                    turn1_grades=turn1_grades,
                                    max_new_tokens=4096,
                                    eval_verify_mode=eval_verify_mode,
                                )
                                _save_v2_results(results, _total_elapsed())
                            else:
                                print(f"[BUDGET_V2] Skipping Repair@3 due to budget: {bg_r3}", flush=True)
                    finally:
                        srv_eval.stop()
                        shutil.rmtree(merged_eval, ignore_errors=True)

        winner_label, winner_ckpt, winner_rel = select_winning_v2_adapter(results)
        # Ensure winning adapter is compact BF16 before final download/forgetting
        if Path(winner_ckpt, "adapter_model.safetensors").exists():
            win_mb = cast_adapter_to_bfloat16(winner_ckpt)
        else:
            win_mb = 0.0
        results["winning_adapter"] = {
            "label": winner_label,
            "remote_ckpt_dir": winner_ckpt,
            "volume_rel_path": winner_rel,
            "adapter_size_mb": win_mb,
        }
        print(f"[V2_WINNER] Selected winning v2 adapter: {winner_label} ({winner_ckpt}, {win_mb} MB)", flush=True)

        # ------------------------------------------------------------------
        # Stage 4: Forgetting Audit (50 Python + IFEval tasks)
        # ------------------------------------------------------------------
        if want_forgetting and not (resume and results.get("forgetting", {}).get("done")):
            bg_f = check_v2_budget_guard(_total_elapsed(), est_next_sec=240)
            if bg_f["within_budget"]:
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

                base_f = _eval_forgetting_model(base_model_dir, "v2_forgetting_base")
                lora_f = None
                if Path(winner_ckpt, "adapter_model.safetensors").exists():
                    merged_f = "/tmp/merged_v2_forgetting"
                    merge_adapter_dir_into_safetensors_copy(winner_ckpt, base_model_dir, merged_f)
                    lora_f = _eval_forgetting_model(merged_f, "v2_forgetting_lora")
                    shutil.rmtree(merged_f, ignore_errors=True)

                results["forgetting"] = {
                    "done": True,
                    "adapter_used": winner_ckpt,
                    "adapter_label": winner_label,
                    "base": base_f,
                    "lora_plugged_in": lora_f,
                    "lora_unplugged_delta_pct": 0.0,
                    "plugged_in_delta_pct": (
                        round(lora_f["overall_pct"] - base_f["overall_pct"], 1) if lora_f else None
                    ),
                }
                _save_v2_results(results, _total_elapsed())
            else:
                print(f"[BUDGET_V2] Skipping Stage 4 Forgetting due to budget: {bg_f}", flush=True)

        _save_v2_results(results, _total_elapsed())
        print(format_v2_scoreboard_table(results), flush=True)
        print(f"[BUDGET_V2] Final: {json.dumps(results.get('budget', {}))}", flush=True)
        return results

    def _download_v2_adapter(remote_ckpt_rel: str, local_dst_dir: Path) -> list[str]:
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
        prior_elapsed_override: float = 0.0,
        rl_verify_mode: str = "trial",
        eval_verify_mode: str = "full",
        grpo_rounds: int = 5,
        grpo_g: int = 8,
        seed: int = 42,
    ) -> None:
        results = run_rattle_lora_v2_pipeline.remote(
            stage=stage,
            resume=resume,
            prior_elapsed_override=prior_elapsed_override,
            rl_verify_mode=rl_verify_mode,
            eval_verify_mode=eval_verify_mode,
            grpo_rounds=grpo_rounds,
            grpo_g=grpo_g,
            seed=seed,
        )
        out_path = REPO_ROOT / "results" / "rattle_lora_v2_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved verbatim v2 results to {out_path}")
        print(format_v2_scoreboard_table(results))

        if stage in ("grpo", "eval", "forgetting", "all"):
            winner = results.get("winning_adapter") or {}
            rel = str(winner.get("volume_rel_path") or "rattle_lora_v2/checkpoints/v2_grpo_final")
            v2_art_dir = REPO_ROOT / "artifacts" / "rattle-lora-v2-qwen3.5-9b"
            files = _download_v2_adapter(rel, v2_art_dir)
            if files:
                print(f"Downloaded winning v2 adapter ({winner.get('label', 'v2')}) to: {files}")
                arms = results.get("arms", {})
                best_io = max(
                    float(arms.get("v2_grpo_think", {}).get("scoreboard", {}).get("io_pass_at_1", 0.0)),
                    float(arms.get("v2_grpo_nothink", {}).get("scoreboard", {}).get("io_pass_at_1", 0.0)),
                    float(arms.get("v2_sft_repair_think", {}).get("scoreboard", {}).get("io_pass_at_1", 0.0)),
                )
                best_ver = max(
                    float(arms.get("v2_grpo_think", {}).get("scoreboard", {}).get("verified_at_1", 0.0)),
                    float(arms.get("v2_grpo_nothink", {}).get("scoreboard", {}).get("verified_at_1", 0.0)),
                    float(arms.get("v2_sft_repair_think", {}).get("scoreboard", {}).get("verified_at_1", 0.0)),
                )
                if best_io > 50.0 or best_ver > 6.0:
                    flagship_dir = REPO_ROOT / "artifacts" / "rattle-lora-qwen3.5-9b"
                    flagship_dir.mkdir(parents=True, exist_ok=True)
                    for fname in ("adapter_config.json", "adapter_model.safetensors"):
                        src_f = v2_art_dir / fname
                        if src_f.exists():
                            shutil.copy2(src_f, flagship_dir / fname)
                    print(
                        f"Promoted v2 adapter (best_io={best_io:.1f}%, best_ver={best_ver:.1f}%) "
                        f"to flagship {flagship_dir}"
                    )


def _cli_worker_main() -> None:
    parser = argparse.ArgumentParser(description="Rattle-LoRA v2 GPU Subprocess Worker")
    parser.add_argument("--worker", choices=("sft", "grpo_round"), required=True)
    parser.add_argument("--worker-cfg", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.worker_cfg).read_text(encoding="utf-8"))
    if args.worker == "sft":
        _worker_sft_v2(cfg)
    elif args.worker == "grpo_round":
        _worker_grpo_round_v2(cfg)


if __name__ == "__main__":
    _cli_worker_main()
