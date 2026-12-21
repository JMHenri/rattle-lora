"""Generate Rattle-Train-v2: 560 verified algorithmic Rattle tasks across 20 families.

Architecture:
- 20 families x 28 tasks = 560 tasks total:
  * 10 proven v1 families (280 tasks) imported cleanly from `rattle_train.py`
  * 10 brand-new algorithmic families (280 tasks) covering binary search,
    two-pointers, 1D DP, rolling 2D DP, monotonic/VM stacks, greedy schedules,
    prefix/sliding windows, sorting/partitioning, dense/edge-list graphs,
    and verified byte/bit codecs.
- Clean disjoint train/RL split:
  * `sft_algo`    (12 families = 336 tasks): rl_affine, rl_filter, rl_window,
      rl_vecop, rl_poly, rl_table, rl2_bsearch, rl2_dp1d, rl2_stack,
      rl2_prefix, rl2_codec, rl2_sortpart
  * `grpo_unseen` (8 families = 224 tasks): rl_bitfield, rl_fold, rl_fsm,
      rl_pred, rl2_twoptr, rl2_dp2d_roll, rl2_greedy, rl2_graph
- Strictly disjoint from ALL 100 problems in `Rattle-100` (0 slug overlap,
  0 signature overlap, 0 description 5-gram overlap) AND 0 overlap between
  `sft_algo` and `grpo_unseen`.
- Every task includes a concise 3-6 bullet `gold_reasoning_plan` for `<think>` SFT.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .problems import (
    DEFAULT_PROOFS_LIB,
    ELEMENTS_PROOFS_LIB,
    MUL_ELEMENTS_PROOFS_LIB,
    RattleProblem,
    make_hidden_test_main,
    make_invariants_file,
    make_prompt,
)
from .rattle100 import build_rattle100
from .rattle_train import build_rattle_train_rl

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "rattle_train_v2.jsonl"
DEFAULT_EVAL_JSONL = Path(__file__).resolve().parents[2] / "data" / "rattle100_eval.jsonl"

SFT_ALGO_FAMILIES: tuple[str, ...] = (
    "rl_affine",
    "rl_filter",
    "rl_window",
    "rl_vecop",
    "rl_poly",
    "rl_table",
    "rl2_bsearch",
    "rl2_dp1d",
    "rl2_stack",
    "rl2_prefix",
    "rl2_codec",
    "rl2_sortpart",
)

GRPO_UNSEEN_FAMILIES: tuple[str, ...] = (
    "rl_bitfield",
    "rl_fold",
    "rl_fsm",
    "rl_pred",
    "rl2_twoptr",
    "rl2_dp2d_roll",
    "rl2_greedy",
    "rl2_graph",
)

ALL_V2_FAMILIES: tuple[str, ...] = SFT_ALGO_FAMILIES + GRPO_UNSEEN_FAMILIES

FAMILY_TO_SPLIT: dict[str, str] = {
    **{fam: "sft_algo" for fam in SFT_ALGO_FAMILIES},
    **{fam: "grpo_unseen" for fam in GRPO_UNSEEN_FAMILIES},
}


@dataclass
class RattleTrainV2Task:
    problem: RattleProblem
    family: str
    split: str
    gold_reasoning_plan: str

    def to_record(self) -> dict[str, Any]:
        p = self.problem
        prompt = make_prompt(
            title=p.title,
            difficulty=p.difficulty,
            description=p.description,
            signature_and_contract=p.signature_and_contract,
            specs_antt=p.specs_antt,
        )
        return {
            "id": p.id,
            "slug": p.slug,
            "family": self.family,
            "category": self.family,
            "split": self.split,
            "difficulty": p.difficulty,
            "title": p.title,
            "description": p.description.strip(),
            "prompt": prompt,
            "signature_and_contract": p.signature_and_contract.strip(),
            "specs_antt": p.specs_antt.strip(),
            "hidden_tests_rt": p.hidden_tests_rt.strip(),
            "reference_solution_rt": p.reference_solution_rt.strip(),
            "reference_invariants_antt": p.reference_invariants_antt.strip(),
            "reference_proofs_antt": p.reference_proofs_antt.strip(),
            "gold_reasoning_plan": self.gold_reasoning_plan.strip(),
        }


def _fmt_slice(vals: list[int]) -> str:
    return "&[" + ", ".join(str(v) for v in vals) + "]"


def _fmt_pairs(vals: list[tuple[int, int]]) -> str:
    return "&[" + ", ".join(f"({a}, {b})" for a, b in vals) + "]"


def _fmt_triples(vals: list[tuple[int, int, int]]) -> str:
    return "&[" + ", ".join(f"({a}, {b}, {c})" for a, b, c in vals) + "]"


def _mk_task(
    idx: int,
    slug: str,
    family: str,
    difficulty: str,
    title: str,
    description: str,
    header: str,
    body: str,
    checks: list[str],
    plan_bullets: list[str],
    specs_antt: str = "",
    invariants_antt: str = "",
    proofs_antt: str = ELEMENTS_PROOFS_LIB,
) -> RattleTrainV2Task:
    ref_rt = f"{header.strip()}\n{body.strip()}\n"
    prob = RattleProblem(
        id=f"rattle_v2_{idx:03d}",
        slug=slug,
        difficulty=difficulty,
        category=family,
        title=title,
        description=description,
        signature_and_contract=header.strip(),
        specs_antt=specs_antt.strip(),
        hidden_tests_rt=make_hidden_test_main(checks),
        reference_solution_rt=ref_rt,
        reference_invariants_antt=invariants_antt.strip(),
        reference_proofs_antt=proofs_antt.strip(),
    )
    plan = "\n".join(f"- {b}" for b in plan_bullets)
    return RattleTrainV2Task(
        problem=prob,
        family=family,
        split=FAMILY_TO_SPLIT[family],
        gold_reasoning_plan=plan,
    )


def _v1_reasoning_plan(p: RattleProblem) -> str:
    fam = p.category
    has_inv = bool(p.reference_invariants_antt.strip())
    has_spec = bool(p.specs_antt.strip())
    if "with_elements" in p.reference_proofs_antt:
        ruleset = "ELEMENTS_PROOFS_LIB (`with_elements`, `elements`, `at_bound`, `append-nil`, `append_assoc`)"
    elif "bit_and-two-pow-sub-one" in p.reference_proofs_antt:
        ruleset = "BITS_PROOFS_LIB (`auto`, bitmask/XOR lemmas)"
    else:
        ruleset = "DEFAULT_PROOFS_LIB (`auto`)"

    bullets_by_family: dict[str, list[str]] = {
        "rl_affine": [
            f"Implement direct closed-form arithmetic for `{p.slug}` matching the `ensures` equation.",
            "Rely on the `requires` upper bounds so intermediate multiplications and additions stay well below `u64::MAX`.",
            "Constant positive divisor/modulus ensures division/modulo cannot trap.",
            f"No loops needed; discharge all arithmetic proof obligations automatically with {ruleset}.",
        ],
        "rl_poly": [
            f"Evaluate the polynomial in `{p.slug}` directly (or via Horner form for cubics).",
            "Input domain cap in `requires` prevents intermediate `u64` multiplication and addition overflow.",
            "Exact polynomial equivalence holds directly by algebraic simplification.",
            f"No loop invariants needed; verify cleanly with {ruleset}.",
        ],
        "rl_bitfield": [
            f"Isolate or replace the target bitfield in `{p.slug}` using overflow-safe shift and mask/arithmetic operations.",
            "Keep shift offsets within `< 64` and enforce the field upper bound from `requires`.",
            "Preserve untouched bits while matching the postcondition on the extracted/replaced bits.",
            f"Discharge bitwise and division/modulo obligations using {ruleset}.",
        ],
        "rl_filter": [
            f"Iterate across `vals` with a `for &v in vals` iterator loop in `{p.slug}`.",
            "Update the counter or output `Vec<u64>` when the element predicate holds.",
            "Link accumulated progress plus the recursive `specs` function on `now.v-iterator` to the full slice spec.",
            f"Verify loop preservation and return goal using {ruleset}.",
        ],
        "rl_fold": [
            f"Scan `vals` with index `i < vals.len()` accumulating the weighted or clipped element contribution in `{p.slug}`.",
            "Use `requires` length (`<= 512`) and element bounds (or explicit clipping) to guarantee overflow-free `u64` accumulation.",
            "Maintain `now.i ≤ length now.vals.now` and linear accumulator bound `now.acc ≤ now.i * step_max` with measure `length now.vals - now.i`.",
            f"Discharge slice indexing and bound obligations with {ruleset}.",
        ],
        "rl_window": [
            f"Handle short slices (`len < 2` or `len < 3`) immediately by returning `0` in `{p.slug}`.",
            "Slide index `i` over adjacent 2- or 3-element windows using safe non-underflowing difference or weighted sum.",
            "Maintain `now.i + k ≤ length now.vals.now` and bound the counter/best score with measure `length now.vals - now.i`.",
            f"Verify all slice accesses and postcondition bounds via {ruleset}.",
        ],
        "rl_fsm": [
            f"Process byte stream `{p.slug}` sequentially while checking remaining slice length before reading header or 2-byte markers.",
            "Advance index by 2 on non-overlapping marker match or by 1 otherwise (or validate header magic + payload length).",
            "When looping, maintain `now.i ≤ now.n` and `now.cnt ≤ now.i` with decreasing measure `now.n - now.i`."
            if has_inv
            else "Check `pkt.len() >= 2` and `2 + payload_len <= pkt.len()` before constructing `Some(payload_len)`.",
            f"Prove safety and postcondition directly with {ruleset}.",
        ],
        "rl_vecop": [
            f"Allocate `Vec::with_capacity(n)` and iterate `i < n` pushing one transformed output element per input in `{p.slug}`.",
            "Clamp shifted values or track monotonic running maximum from the baseline floor.",
            "Maintain `now.i ≤ now.n`, `length now.out ≡ now.i`, and (for prefix max) monotonicity across `0..now.i` with measure `now.n - now.i`.",
            f"Verify vector length equality and quantified monotonicity using {ruleset}.",
        ],
        "rl_pred": [
            f"Scan `vals` from left to right in `{p.slug}`, returning early on the first threshold hit or step violation.",
            "Guard element additions using `requires` bounds so `vals[i] + step` cannot overflow `u64`.",
            "Maintain a universally quantified invariant over `j < now.i` proving all prior positions satisfied the condition, with measure `length now.vals - now.i`.",
            f"Verify early-return witness and loop-exit quantifier using {ruleset}.",
        ],
        "rl_table": [
            f"Iterate over `vals` or `pts` in `{p.slug}` updating a fixed-size histogram or accumulating non-underflowing Manhattan distance.",
            "Ensure bucket indices stay `< buckets` via `%` and coordinate differences use ordered subtraction.",
            "Maintain `length now.hist ≡ buckets` (or linear distance bound `now.total ≤ now.i * 20000`) with measure `length - now.i`.",
            f"Discharge bounds and indexing obligations using {ruleset}.",
        ],
    }
    bullets = bullets_by_family.get(
        fam,
        [
            f"Implement `{p.slug}` cleanly in plain verified Rattle matching the pinned signature and contract.",
            "Respect all `requires` bounds to keep arithmetic and slice indexing total.",
            f"{'Provide loop invariants and decreasing measures' if has_inv else 'Direct non-loop implementation'}"
            f"{' linked to specs/Lib.antt' if has_spec else ''}.",
            f"Verify all proof obligations via {ruleset}.",
        ],
    )
    return "\n".join(f"- {b}" for b in bullets)


# ---------------------------------------------------------------------------
# 10 Brand-New Algorithmic Families (280 tasks = 10 x 28)
# ---------------------------------------------------------------------------


def _build_rl2_bsearch(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_bsearch_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Monotone cubic threshold search a*r^3 + b*r <= x
            a = rng.randint(1, 4)
            b = rng.randint(2, 19)
            hi_cap = 1001
            max_x = a * 1000 * 1000 * 1000 + b * 1000
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(x: u64) -> u64
    requires {{ x ≤ {max_x} }}
    ensures lower {{ {a} * result * result * result + {b} * result ≤ x }}
    ensures upper {{ x < {a} * (result + 1) * (result + 1) * (result + 1) + {b} * (result + 1) }}"""
            body = f"""{{
    let mut lo: u64 = 0;
    let mut hi: u64 = {hi_cap};
    while lo + 1 < hi {{
        let mid = lo + (hi - lo) / 2;
        if {a} * mid * mid * mid + {b} * mid <= x {{
            lo = mid;
        }} else {{
            hi = mid;
        }}
    }}
    lo
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-lo = λ now. (now.lo < now.hi) × (now.hi ≤ {hi_cap})\n"
                f"    × ({a} * now.lo * now.lo * now.lo + {b} * now.lo ≤ now.args.x)\n"
                f"    × (now.args.x < {a} * now.hi * now.hi * now.hi + {b} * now.hi);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            )

            def _solve_cubic(xv: int, aa: int = a, bb: int = b) -> int:
                lo, hi = 0, hi_cap
                while lo + 1 < hi:
                    mid = lo + (hi - lo) // 2
                    if aa * mid * mid * mid + bb * mid <= xv:
                        lo = mid
                    else:
                        hi = mid
                return lo

            xs = [0, 1, a + b - 1, a + b, 8 * a + 2 * b, 1000 * a + 10 * b, max_x - 1, max_x]
            checks = [f"solution::{slug}({xv}) == {_solve_cubic(xv)}" for xv in xs]
            desc = (
                f"Locate the greatest integer `r` obeying `{a} * r^3 + {b} * r <= x` "
                f"via integer bisection over `x <= {max_x}`."
            )
            plan = [
                f"Bisect `[lo, hi)` initialized to `[0, {hi_cap})` where `f(lo) <= x < f(hi)` for `f(r) = {a}*r^3 + {b}*r`.",
                f"Since `mid < {hi_cap}`, `{a}*mid^3 + {b}*mid` stays far below `u64::MAX` with zero overflow risk.",
                "Maintain `lo < hi`, `hi ≤ 1001`, `f(lo) ≤ x`, and `x < f(hi)` with strictly decreasing measure `hi - lo`.",
                "At exit `hi = lo + 1`, directly discharging both `lower` and `upper` via `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_bsearch", "medium", f"Cubic Bisection Threshold #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Sorted slice affine-threshold binary search (first index with c*vals[i]+d >= thresh)
            c = rng.randint(2, 9)
            d = rng.randint(1, 35)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], thresh: u64) -> usize
    requires sorted {{ (i : ℕ) (j : ℕ) → i < j → j < length vals.now → get_or vals.now i 0 ≤ get_or vals.now j 0 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000000 }}
    ensures bound {{ result ≤ length vals.now }}
    ensures left {{ (i : ℕ) → i < result → {c} * get_or vals.now i 0 + {d} < thresh }}
    ensures right {{ (i : ℕ) → result ≤ i → i < length vals.now → thresh ≤ {c} * get_or vals.now i 0 + {d} }}"""
            body = f"""{{
    let mut lo: usize = 0;
    let mut hi: usize = vals.len();
    while lo < hi {{
        let mid = lo + (hi - lo) / 2;
        let scaled = {c} * vals[mid] + {d};
        if scaled < thresh {{
            lo = mid + 1;
        }} else {{
            hi = mid;
        }}
    }}
    lo
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi ≤ length now.vals.now)\n"
                f"    × ((j : ℕ) → j < now.lo → {c} * get_or now.vals.now j 0 + {d} < now.args.thresh)\n"
                f"    × ((j : ℕ) → now.hi ≤ j → j < length now.vals.now → now.args.thresh ≤ {c} * get_or now.vals.now j 0 + {d});\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            )
            proofs = f"""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌<◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.core.specs.Lemmas.Unsafe.Elements use at_bound
from Rattle.solution.crate.needs use {slug}-loop-lo-preserved-goal
from native.List use elements, get_elem?-eq-none
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ◌≡◌

pub ruleset default_tactic = (with_elements, elements, at_bound, get_elem?-eq-none)

pub {slug}-loop-lo-preserved {{𝓁}} : {slug}-loop-lo-preserved-goal {{𝓁}}
{slug}-loop-lo-preserved known =
    elim known.if-scaled-thresh.branch [
      | inl way ↦
          ( omega,
            omega,
            (λ j jlt.
              let c : (j < known.mid.result) ⊎ (j ≡ known.mid.result) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted j known.mid.result lt)
                | inr eq ↦ grind (with_elements, elements)
              ]),
            (λ j jge jlt. known.loop-lo.invariant.3 j omega jlt) )
      | inr way ↦
          ( omega,
            omega,
            (λ j jlt. known.loop-lo.invariant.2 j omega),
            (λ j jge jlt.
              let c : (known.mid.result < j) ⊎ (known.mid.result ≡ j) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted known.mid.result j lt)
                | inr eq ↦ grind (with_elements, elements)
              ]) )
    ]
"""

            def _solve_aff(arr: list[int], tv: int, cc: int = c, dd: int = d) -> int:
                for i, v in enumerate(arr):
                    if cc * v + dd >= tv:
                        return i
                return len(arr)

            cases = [
                ([], d),
                ([0, 2, 5, 9], d),
                ([0, 2, 5, 9], c * 5 + d),
                ([0, 2, 5, 9], c * 5 + d + 1),
                ([1, 4, 4, 4, 8], c * 4 + d),
                ([1, 2, 3], c * 10 + d),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {tv}) == {_solve_aff(arr, tv)}"
                for arr, tv in cases
            ]
            desc = (
                f"On an ascending `vals` slice, identify the earliest slot `pos` fulfilling "
                f"`{c} * vals[pos] + {d} >= thresh` (or `vals.len()` when none qualifies)."
            )
            plan = [
                f"Run half-open binary search `[lo, hi)` computing `scaled = {c} * vals[mid] + {d}`.",
                "Element cap `100_000_000` guarantees `{c} * vals[mid] + {d}` cannot overflow `u64`.",
                "Invariant tracks `lo ≤ hi ≤ len`, prefix `< thresh`, and suffix `≥ thresh` with measure `hi - lo`.",
                "Provide a concise branch-split AnTT proof for `loop-lo-preserved` invoking `known.requires.sorted`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_bsearch", "hard", f"Scaled Monotone Bisection #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=proofs,
                )
            )
        elif variant == 2:
            # Variant C: Dual binary search counting elements inside shifted closed band [base_v, base_v + span_v]
            span_v = rng.randint(5, 60)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], base_v: u64) -> usize
    requires shapes {{ (length vals.now ≤ 1024) × (base_v ≤ 1000000000) }}
    requires sorted {{ (i : ℕ) (j : ℕ) → i < j → j < length vals.now → get_or vals.now i 0 ≤ get_or vals.now j 0 }}
    ensures {{ result ≤ length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    let hi_bound = base_v + {span_v};
    let mut l1: usize = 0;
    let mut r1: usize = n;
    while l1 < r1 {{
        let m1 = l1 + (r1 - l1) / 2;
        if vals[m1] < base_v {{
            l1 = m1 + 1;
        }} else {{
            r1 = m1;
        }}
    }}
    let mut l2: usize = 0;
    let mut r2: usize = n;
    while l2 < r2 {{
        let m2 = l2 + (r2 - l2) / 2;
        if vals[m2] <= hi_bound {{
            l2 = m2 + 1;
        }} else {{
            r2 = m2;
        }}
    }}
    if l2 >= l1 {{ l2 - l1 }} else {{ 0 }}
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-l1 = λ now. (now.l1 ≤ now.r1) × (now.r1 ≤ now.n);\n"
                "  loop-l1-measure = λ now. now.r1 - now.l1;\n"
                "  loop-l2 = λ now. (now.l2 ≤ now.r2) × (now.r2 ≤ now.n);\n"
                "  loop-l2-measure = λ now. now.r2 - now.l2;",
            )
            cases = [
                ([], 10),
                ([10], 10),
                ([0, 5, 10, 10 + span_v, 10 + span_v + 1], 10),
                ([1, 2, 3, 4], 100),
                ([50, 50, 50 + span_v // 2, 50 + span_v, 50 + span_v, 200], 50),
                ([0, 1, 2, 3, 4, 5], 0),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {bv}) == {sum(1 for x in arr if bv <= x <= bv + span_v)}"
                for arr, bv in cases
            ]
            desc = (
                f"Count entries inside sorted slice `vals` lying in `[base_v, base_v + {span_v}]` "
                "using two binary searches."
            )
            plan = [
                f"Compute `hi_bound = base_v + {span_v}` safely using `base_v ≤ 1_000_000_000`.",
                "Run first bisection `l1..r1` for first index `>= base_v`, second bisection `l2..r2` for first index `> hi_bound`.",
                "Maintain `l1 ≤ r1 ≤ n` (measure `r1 - l1`) and `l2 ≤ r2 ≤ n` (measure `r2 - l2`).",
                "Guard subtraction `l2 >= l1` and discharge `result ≤ n` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_bsearch", "medium", f"Dual-Bisection Band Count #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Descending slice last-position binary search >= cutoff + offset
            off = rng.randint(3, 45)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], cutoff: u64) -> Option<usize>
    requires desc {{ (i : ℕ) (j : ℕ) → i < j → j < length vals.now → get_or vals.now j 0 ≤ get_or vals.now i 0 }}
    requires cap {{ cutoff ≤ 1000000000 }}
    ensures hit {{ (idx : ℕ) → result ≡ Some idx → (idx < length vals.now) × (cutoff + {off} ≤ get_or vals.now idx 0) }}"""
            body = f"""{{
    let n = vals.len();
    let target = cutoff + {off};
    if n == 0 || vals[0] < target {{
        return None;
    }}
    let mut lo: usize = 0;
    let mut hi: usize = n;
    while lo + 1 < hi {{
        let mid = lo + (hi - lo) / 2;
        if vals[mid] >= target {{
            lo = mid;
        }} else {{
            hi = mid;
        }}
    }}
    Some(lo)
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-lo = λ now. (now.lo < now.hi) × (now.hi ≤ now.n) × (now.target ≤ get_or now.vals.now now.lo 0);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            )

            def _solve_desc(arr: list[int], cut: int, oo: int = off) -> str:
                tgt = cut + oo
                ans = None
                for i, v in enumerate(arr):
                    if v >= tgt:
                        ans = i
                return "None" if ans is None else f"Some({ans})"

            cases = [
                ([], 10),
                ([off - 1], 0),
                ([off], 0),
                ([100 + off, 50 + off, 10 + off, 10 + off - 1, 0], 10),
                ([500, 400, 300, 200], 50),
                ([off + 5, off + 5, off + 5], 5),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {cut}) == {_solve_desc(arr, cut)}"
                for arr, cut in cases
            ]
            desc = (
                f"On a non-increasing `vals` slice, locate the rightmost position `idx` meeting "
                f"`vals[idx] >= cutoff + {off}`, returning `Some(idx)` or `None`."
            )
            plan = [
                f"Set `target = cutoff + {off}` and return `None` early when `vals` is empty or `vals[0] < target`.",
                "Bisect `[lo, hi)` starting at `[0, n)` keeping `vals[lo] >= target` invariant.",
                "Track `(lo < hi) × (hi ≤ n) × (target ≤ vals[lo])` with measure `hi - lo`.",
                "At exit `lo < n` and `target ≤ vals[lo]`, automatically proving `hit` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_bsearch", "medium", f"Descending Cutoff Bisection #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_twoptr(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_twoptr_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Sorted pair count with sum < limit + bias
            bias = rng.randint(5, 50)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], limit: u64) -> usize
    requires len_bound {{ (length vals.now ≤ 1024) × (limit ≤ 100000000) }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000000 }}
    ensures {{ result ≤ length vals.now * length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    if n < 2 {{
        return 0;
    }}
    let cap = limit + {bias};
    let mut lo: usize = 0;
    let mut hi: usize = n - 1;
    let mut cnt: usize = 0;
    while lo < hi {{
        if vals[lo] + vals[hi] < cap {{
            cnt += hi - lo;
            lo += 1;
        }} else {{
            hi -= 1;
        }}
    }}
    cnt
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < now.n) × (now.cnt ≤ now.lo * now.n);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            )

            def _count_pairs(arr: list[int], lim: int, bb: int = bias) -> int:
                cap = lim + bb
                lo, hi, c = 0, len(arr) - 1, 0
                while lo < hi:
                    if arr[lo] + arr[hi] < cap:
                        c += hi - lo
                        lo += 1
                    else:
                        hi -= 1
                return c

            cases = [
                ([], 10),
                ([5], 10),
                ([1, 2, 3, 4, 5], 0),
                ([0, 10, 20, 30, 40], 20),
                ([5, 5, 5, 5], 10),
                ([100, 200, 300], 10),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {lim}) == {_count_pairs(arr, lim)}"
                for arr, lim in cases
            ]
            desc = (
                f"Count index pairs `lo < hi` in ascending `vals` whose sum stays strictly below "
                f"`limit + {bias}` using inward pointers."
            )
            plan = [
                f"Initialize `lo = 0`, `hi = n - 1`, `cap = limit + {bias}` after guarding `n < 2`.",
                "When `vals[lo] + vals[hi] < cap`, all `hi - lo` pairs with `lo` qualify, so add `hi - lo` and increment `lo`; otherwise decrement `hi`.",
                "Maintain `lo ≤ hi < n` and `cnt ≤ lo * n` with strictly decreasing measure `hi - lo`.",
                "Prove overflow-freedom and `result ≤ n * n` with `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_twoptr", "medium", f"Sorted Pair-Sum Counter #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Weighted converging pair max w1*vals[lo] + w2*vals[hi] + gap_w*(hi - lo)
            w1 = rng.randint(2, 7)
            w2 = rng.randint(2, 7)
            gap_w = rng.randint(3, 15)
            cap_score = (w1 + w2) * 100000
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000 }}
    ensures {{ result ≤ {cap_score} + length vals.now * {gap_w} }}"""
            body = f"""{{
    let n = vals.len();
    if n < 2 {{
        return 0;
    }}
    let mut lo: usize = 0;
    let mut hi: usize = n - 1;
    let mut best: u64 = 0;
    while lo < hi {{
        let score = {w1} * vals[lo] + {w2} * vals[hi] + ((hi - lo) as u64) * {gap_w};
        if score > best {{
            best = score;
        }}
        if vals[lo] <= vals[hi] {{
            lo += 1;
        }} else {{
            hi -= 1;
        }}
    }}
    best
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < now.n) × (now.best ≤ {cap_score} + now.n * {gap_w});\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            )

            def _weighted_tp(arr: list[int], a1: int = w1, a2: int = w2, gw: int = gap_w) -> int:
                if len(arr) < 2:
                    return 0
                lo, hi, best = 0, len(arr) - 1, 0
                while lo < hi:
                    sc = a1 * arr[lo] + a2 * arr[hi] + (hi - lo) * gw
                    if sc > best:
                        best = sc
                    if arr[lo] <= arr[hi]:
                        lo += 1
                    else:
                        hi -= 1
                return best

            sample_lists = [
                [],
                [9],
                [1, 5],
                [4, 1, 9, 2, 7, 3],
                [10, 20, 30, 25, 15],
                [0, 0, 0, 0],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_weighted_tp(arr)}" for arr in sample_lists]
            desc = (
                f"Sweep inward pointers `(lo, hi)` stepping whichever endpoint holds the smaller value, "
                f"tracking peak `{w1} * vals[lo] + {w2} * vals[hi] + {gap_w} * (hi - lo)`."
            )
            plan = [
                "Return `0` when `n < 2`; otherwise start `lo = 0`, `hi = n - 1`, `best = 0`.",
                f"Compute `score = {w1} * vals[lo] + {w2} * vals[hi] + (hi - lo) * {gap_w}` safely via `vals[i] <= 100_000` and `n <= 512`.",
                "Advance `lo` when `vals[lo] <= vals[hi]`, else decrement `hi`, preserving `lo ≤ hi < n` and measure `hi - lo`.",
                "Discharge postcondition bound directly using `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_twoptr", "medium", f"Weighted Inward Pointer Max #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Symmetric mirror scaled absolute difference sum
            m_scale = rng.randint(2, 11)
            step_cap = m_scale * 50000
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 50000 }}
    ensures {{ result ≤ length vals.now * {step_cap} }}"""
            body = f"""{{
    let n = vals.len();
    if n < 2 {{
        return 0;
    }}
    let mut lo: usize = 0;
    let mut hi: usize = n - 1;
    let mut total: u64 = 0;
    while lo < hi {{
        let diff = if vals[lo] >= vals[hi] {{ vals[lo] - vals[hi] }} else {{ vals[hi] - vals[lo] }};
        total += {m_scale} * diff;
        if lo + 1 >= hi {{
            break;
        }}
        lo += 1;
        hi -= 1;
    }}
    total
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < now.n) × (now.total ≤ now.lo * {step_cap});\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            )

            def _mirror_diff(arr: list[int], ms: int = m_scale) -> int:
                lo, hi, tot = 0, len(arr) - 1, 0
                while lo < hi:
                    tot += ms * abs(arr[lo] - arr[hi])
                    lo += 1
                    hi -= 1
                return tot

            sample_lists = [
                [],
                [7],
                [10, 25],
                [1, 5, 9],
                [2, 8, 4, 10],
                [50, 50, 50, 50],
                [0, 100, 200, 300, 50],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_mirror_diff(arr)}" for arr in sample_lists]
            desc = (
                f"Accumulate `{m_scale} * |vals[lo] - vals[hi]|` across mirrored endpoint pairs "
                "converging toward the center of `vals`."
            )
            plan = [
                "Use mirrored pointers `lo = 0`, `hi = n - 1` and break cleanly when `lo + 1 >= hi` so `lo <= hi` always holds.",
                f"Each step adds `{m_scale} * |vals[lo] - vals[hi]| <= {step_cap}` without underflow or overflow.",
                f"Maintain `lo ≤ hi < n` and `total ≤ lo * {step_cap}` with decreasing measure `hi - lo`.",
                "Verify termination and final bound via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_twoptr", "medium", f"Symmetric Mirror Deviation #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Same-direction two-pointer exact difference finder vals[r] - vals[l] == target_gap
            extra = rng.randint(1, 25)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], base_gap: u64) -> Option<(usize, usize)>
    requires shapes {{ (length vals.now ≤ 1024) × (base_gap ≤ 1000000000) }}
    requires sorted {{ (i : ℕ) (j : ℕ) → i < j → j < length vals.now → get_or vals.now i 0 ≤ get_or vals.now j 0 }}
    ensures hit {{ (l : ℕ) (r : ℕ) → result ≡ Some (l, r) → (l < r) × (r < length vals.now) × (get_or vals.now r 0 - get_or vals.now l 0 ≡ base_gap + {extra}) }}"""
            body = f"""{{
    let n = vals.len();
    if n < 2 {{
        return None;
    }}
    let want = base_gap + {extra};
    let mut l: usize = 0;
    let mut r: usize = 1;
    while r < n {{
        if l == r {{
            r += 1;
        }} else if vals[r] < vals[l] {{
            return None;
        }} else {{
            let diff = vals[r] - vals[l];
            if diff == want {{
                return Some((l, r));
            }} else if diff < want {{
                r += 1;
            }} else {{
                l += 1;
            }}
        }}
    }}
    None
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-r = λ now. (now.l ≤ now.r) × (now.r ≤ now.n);\n"
                "  loop-r-measure = λ now. 2 * now.n - (now.l + now.r);",
            )

            def _find_gap(arr: list[int], bg: int, ex: int = extra) -> str:
                want = bg + ex
                l, r = 0, 1
                while r < len(arr):
                    if l == r:
                        r += 1
                    else:
                        d = arr[r] - arr[l]
                        if d == want:
                            return f"Some(({l}, {r}))"
                        elif d < want:
                            r += 1
                        else:
                            l += 1
                return "None"

            cases = [
                ([], 5),
                ([10], 5),
                ([0, extra, 100], 0),
                ([1, 4, 4 + extra + 3, 20 + extra], 3),
                ([2, 3, 5, 5 + extra + 7, 100], 7),
                ([1, 2, 3, 4], 50),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {bg}) == {_find_gap(arr, bg)}"
                for arr, bg in cases
            ]
            desc = (
                f"Given ascending `vals`, seek two indices `l < r` satisfying `vals[r] - vals[l] == base_gap + {extra}` "
                "using chasing pointers, returning `Some((l, r))` or `None`."
            )
            plan = [
                f"Advance two chasing indices `l = 0, r = 1` until `r == n` searching for `want = base_gap + {extra}`.",
                "Sortedness of `vals` and `l < r` guarantee `vals[r] >= vals[l]`, making subtraction underflow-free.",
                "Maintain `l ≤ r ≤ n` with combined strictly decreasing measure `2 * n - (l + r)`.",
                "Verify exact difference witness on `Some((l, r))` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_twoptr", "hard", f"Chasing-Pointer Gap Finder #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_dp1d(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_dp1d_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Stride-3 min-cost path Vec<u64> DP with penalty on 3-step jump
            pen = rng.randint(5, 45)
            step_max = 10000 + pen
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(costs: &[u64]) -> u64
    requires len_bound {{ (0 < length costs.now) × (length costs.now ≤ 512) }}
    requires elem_bound {{ (i : ℕ) → i < length costs.now → get_or costs.now i 0 ≤ 10000 }}
    ensures {{ result ≤ length costs.now * {step_max} }}"""
            body = f"""{{
    let n = costs.len();
    let mut dp = vec![0u64; n];
    dp[0] = costs[0];
    let mut i: usize = 1;
    while i < n {{
        let mut best = dp[i - 1];
        if i >= 2 && dp[i - 2] < best {{
            best = dp[i - 2];
        }}
        if i >= 3 && dp[i - 3] + {pen} < best {{
            best = dp[i - 3] + {pen};
        }}
        dp[i] = best + costs[i];
        i += 1;
    }}
    dp[n - 1]
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (length now.dp ≡ now.n)\n"
                f"    × ((j : ℕ) → j < now.i → get_or now.dp j 0 ≤ (j + 1) * {step_max});\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )

            def _stride3(arr: list[int], pp: int = pen) -> int:
                dp = [0] * len(arr)
                dp[0] = arr[0]
                for i in range(1, len(arr)):
                    best = dp[i - 1]
                    if i >= 2 and dp[i - 2] < best:
                        best = dp[i - 2]
                    if i >= 3 and dp[i - 3] + pp < best:
                        best = dp[i - 3] + pp
                    dp[i] = best + arr[i]
                return dp[-1]

            sample_lists = [
                [7],
                [3, 8],
                [1, 100, 100, 1],
                [10, 50, 50, 5, 50, 50, 2],
                [5, 2, 4, 1, 3],
                [0, 0, 0, 0, 0],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_stride3(arr)}" for arr in sample_lists]
            desc = (
                f"Compute lowest travel cost from index `0` to `n - 1` across `costs` allowing steps of "
                f"`1`, `2`, or `3` (with extra surcharge `{pen}` on stride-3 hops)."
            )
            plan = [
                f"Allocate `dp` of length `n` with `dp[0] = costs[0]` and iterate `i = 1..n` picking `min(dp[i-1], dp[i-2], dp[i-3] + {pen}) + costs[i]`.",
                f"Element cap `10_000` and length cap `512` keep `dp[j] ≤ (j + 1) * {step_max}` safely below `u64::MAX`.",
                f"Maintain quantified invariant `(j < i) → dp[j] ≤ (j + 1) * {step_max}` with measure `n - i`.",
                "Discharge all indexing and final upper bound via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp1d", "medium", f"Stride-3 Surcharge Path DP #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: 2-step cooldown rolling-register gain DP
            bonus = rng.randint(1, 30)
            step_max = 50000 + bonus
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 50000 }}
    ensures {{ result ≤ length vals.now * {step_max} }}"""
            body = f"""{{
    let mut ready: u64 = 0;
    let mut cool1: u64 = 0;
    let mut cool2: u64 = 0;
    let mut i: usize = 0;
    while i < vals.len() {{
        let pick = ready + vals[i] + {bonus};
        let next_ready = if cool2 > ready {{ cool2 }} else {{ ready }};
        let next_cool2 = cool1;
        let next_cool1 = pick;
        ready = next_ready;
        cool1 = next_cool1;
        cool2 = next_cool2;
        i += 1;
    }}
    let m1 = if ready > cool1 {{ ready }} else {{ cool1 }};
    if m1 > cool2 {{ m1 }} else {{ cool2 }}
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ length now.vals.now) × (now.ready ≤ now.i * {step_max})\n"
                f"    × (now.cool1 ≤ now.i * {step_max}) × (now.cool2 ≤ now.i * {step_max});\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )

            def _cool2(arr: list[int], bn: int = bonus) -> int:
                ready = cool1 = cool2 = 0
                for v in arr:
                    pick = ready + v + bn
                    ready, cool1, cool2 = max(ready, cool2), pick, cool1
                return max(ready, cool1, cool2)

            sample_lists = [
                [],
                [10],
                [5, 20],
                [10, 1, 1, 10],
                [1, 100, 1, 1, 100, 1],
                [3, 4, 5, 6, 7, 8],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_cool2(arr)}" for arr in sample_lists]
            desc = (
                f"Maximize total reward selecting entries from `vals` (each pick adds `vals[i] + {bonus}`) "
                "subject to a mandatory 2-index cooldown after every selection."
            )
            plan = [
                "Track 3 rolling DP states: `ready` (eligible now), `cool1` (just picked), `cool2` (1 step left in cooldown).",
                f"Transition `pick = ready + vals[i] + {bonus}`, `ready' = max(ready, cool2)`, `cool2' = cool1`, `cool1' = pick`.",
                f"Bound all three registers by `now.i * {step_max}` with decreasing measure `length now.vals - now.i`.",
                "Prove overflow safety and final maximum bound via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp1d", "medium", f"Two-Step Cooldown Gain DP #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Modular 3rd-order linear recurrence DP
            c1 = rng.randint(1, 5)
            c2 = rng.randint(1, 5)
            c3 = rng.randint(1, 5)
            bias = rng.randint(1, 17)
            mod_m = rng.choice([101, 131, 197, 251, 307, 401, 503, 701, 997])
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(n: usize) -> u64
    requires {{ n ≤ 2000 }}
    ensures {{ result < {mod_m} }}"""
            body = f"""{{
    if n == 0 {{
        return 1 % {mod_m};
    }}
    if n == 1 {{
        return 2 % {mod_m};
    }}
    if n == 2 {{
        return 3 % {mod_m};
    }}
    let mut a: u64 = 1 % {mod_m};
    let mut b: u64 = 2 % {mod_m};
    let mut c: u64 = 3 % {mod_m};
    let mut i: usize = 2;
    while i < n {{
        let next = ({c1} * c + {c2} * b + {c3} * a + {bias}) % {mod_m};
        a = b;
        b = c;
        c = next;
        i += 1;
    }}
    c
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (2 ≤ now.i) × (now.i ≤ now.args.n) × (now.a < {mod_m}) × (now.b < {mod_m}) × (now.c < {mod_m});\n"
                "  loop-i-measure = λ now. now.args.n - now.i;",
            )

            def _rec3(nv: int, a1: int = c1, a2: int = c2, a3: int = c3, bb: int = bias, mm: int = mod_m) -> int:
                if nv == 0:
                    return 1 % mm
                if nv == 1:
                    return 2 % mm
                if nv == 2:
                    return 3 % mm
                a, b, c = 1 % mm, 2 % mm, 3 % mm
                for _ in range(2, nv):
                    a, b, c = b, c, (a1 * c + a2 * b + a3 * a + bb) % mm
                return c

            ns = [0, 1, 2, 3, 4, 10, 50, 200]
            checks = [f"solution::{slug}({nv}) == {_rec3(nv)}" for nv in ns]
            desc = (
                f"Evaluate the 3rd-order modular sequence `S(0)=1, S(1)=2, S(2)=3`, "
                f"`S(k) = ({c1}*S(k-1) + {c2}*S(k-2) + {c3}*S(k-3) + {bias}) % {mod_m}` for `n <= 2000`."
            )
            plan = [
                "Handle base indices `0, 1, 2` directly and roll three registers `(a, b, c)` from `i = 2` to `n`.",
                f"Since `a, b, c < {mod_m}`, the linear combination fits easily in `u64` before reducing modulo `{mod_m}`.",
                f"Maintain `(2 ≤ i ≤ n) × (a < {mod_m}) × (b < {mod_m}) × (c < {mod_m})` with measure `n - i`.",
                "Verify termination and `< {mod_m}` postcondition automatically with `DEFAULT_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp1d", "medium", f"Modular Order-3 Recurrence DP #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=DEFAULT_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Pair-synergy partition DP (single vs paired adjacent boost)
            w_pair = rng.randint(3, 5)
            step_cap = w_pair * 10000
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 10000 }}
    ensures {{ result ≤ length vals.now * {step_cap} }}"""
            body = f"""{{
    let n = vals.len();
    let mut dp = vec![0u64; n + 1];
    let mut i: usize = 1;
    while i <= n {{
        let single = dp[i - 1] + vals[i - 1];
        let mut best = single;
        if i >= 2 {{
            let paired = dp[i - 2] + ({w_pair} * (vals[i - 2] + vals[i - 1])) / 2;
            if paired > best {{
                best = paired;
            }}
        }}
        dp[i] = best;
        i += 1;
    }}
    dp[n]
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n + 1) × (length now.dp ≡ now.n + 1)\n"
                f"    × ((j : ℕ) → j < now.i → get_or now.dp j 0 ≤ j * {step_cap});\n"
                "  loop-i-measure = λ now. now.n + 1 - now.i;",
            )

            def _pair_dp(arr: list[int], wp: int = w_pair) -> int:
                n = len(arr)
                dp = [0] * (n + 1)
                for i in range(1, n + 1):
                    best = dp[i - 1] + arr[i - 1]
                    if i >= 2:
                        cand = dp[i - 2] + (wp * (arr[i - 2] + arr[i - 1])) // 2
                        if cand > best:
                            best = cand
                    dp[i] = best
                return dp[n]

            sample_lists = [
                [],
                [10],
                [4, 6],
                [3, 5, 2],
                [1, 10, 10, 1],
                [7, 2, 9, 4, 8],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_pair_dp(arr)}" for arr in sample_lists]
            desc = (
                f"Partition `vals` into singles (worth `vals[i]`) and adjacent pairs "
                f"(worth `{w_pair} * (vals[i-1] + vals[i]) / 2`) to maximize total score."
            )
            plan = [
                "Use a `Vec<u64>` DP table `dp` of length `n + 1` with `dp[0] = 0`.",
                f"For `i = 1..=n`, take `max(dp[i-1] + vals[i-1], dp[i-2] + ({w_pair} * (vals[i-2] + vals[i-1])) / 2)`.",
                f"Invariant bounds every filled entry `dp[j] ≤ j * {step_cap}`, proving overflow-safety and final postcondition.",
                "Verify via `ELEMENTS_PROOFS_LIB` with decreasing measure `n + 1 - i`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp1d", "hard", f"Adjacent Pair-Synergy DP #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_dp2d_roll(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_dp2d_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Rolling 1D-row min-cost grid traversal with down-move surcharge
            step_c = rng.randint(2, 25)
            cell_max = 10000 + step_c
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(grid: &[u64], rows: usize, cols: usize) -> u64
    requires shapes {{ (1 ≤ rows) × (rows ≤ 32) × (1 ≤ cols) × (cols ≤ 32) × (length grid.now ≡ rows * cols) }}
    requires elem_bound {{ (i : ℕ) → i < length grid.now → get_or grid.now i 0 ≤ 10000 }}
    ensures {{ result ≤ (rows + cols) * {cell_max} }}"""
            body = f"""{{
    let mut dp = vec![0u64; cols];
    dp[0] = grid[0];
    let mut c0: usize = 1;
    while c0 < cols {{
        dp[c0] = dp[c0 - 1] + grid[c0];
        c0 += 1;
    }}
    let mut r: usize = 1;
    while r < rows {{
        dp[0] = dp[0] + {step_c} + grid[r * cols];
        let mut c: usize = 1;
        while c < cols {{
            let from_up = dp[c] + {step_c};
            let from_left = dp[c - 1];
            let best_prev = if from_up < from_left {{ from_up }} else {{ from_left }};
            dp[c] = best_prev + grid[r * cols + c];
            c += 1;
        }}
        r += 1;
    }}
    dp[cols - 1]
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-c0 = λ now. (1 ≤ now.c0) × (now.c0 ≤ now.args.cols) × (length now.dp ≡ now.args.cols)\n"
                f"    × ((j : ℕ) → j < now.c0 → get_or now.dp j 0 ≤ (j + 1) * {cell_max});\n"
                "  loop-c0-measure = λ now. now.args.cols - now.c0;\n"
                f"  loop-r = λ now. (1 ≤ now.r) × (now.r ≤ now.args.rows) × (length now.dp ≡ now.args.cols)\n"
                f"    × ((j : ℕ) → j < now.args.cols → get_or now.dp j 0 ≤ (now.r + j) * {cell_max});\n"
                "  loop-r-measure = λ now. now.args.rows - now.r;\n"
                f"  loop-c = λ now. (1 ≤ now.c) × (now.c ≤ now.args.cols) × (length now.dp ≡ now.args.cols)\n"
                f"    × ((j : ℕ) → j < now.c → get_or now.dp j 0 ≤ (now.r + 1 + j) * {cell_max})\n"
                f"    × ((j : ℕ) → now.c ≤ j → j < now.args.cols → get_or now.dp j 0 ≤ (now.r + j) * {cell_max});\n"
                "  loop-c-measure = λ now. now.args.cols - now.c;",
            )

            def _grid_min(g: list[int], rr: int, cc: int, sc: int = step_c) -> int:
                dp = [0] * cc
                dp[0] = g[0]
                for c0 in range(1, cc):
                    dp[c0] = dp[c0 - 1] + g[c0]
                for r in range(1, rr):
                    dp[0] = dp[0] + sc + g[r * cc]
                    for c in range(1, cc):
                        dp[c] = min(dp[c] + sc, dp[c - 1]) + g[r * cc + c]
                return dp[cc - 1]

            cases = [
                ([5], 1, 1),
                ([1, 2, 3], 1, 3),
                ([1, 2, 3], 3, 1),
                ([1, 3, 1, 1, 5, 1, 4, 2, 1], 3, 3),
                ([2, 1, 10, 1, 1, 1], 2, 3),
                ([0, 0, 0, 0], 2, 2),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(g)}, {rr}, {cc}) == {_grid_min(g, rr, cc)}"
                for g, rr, cc in cases
            ]
            desc = (
                f"Traverse row-major `rows x cols` cost table `grid` moving only right or down "
                f"(adding vertical surcharge `{step_c}` per downward step) to minimize arrival cost."
            )
            plan = [
                "Use a single rolling row `dp` of length `cols`, initializing row 0 with prefix sums.",
                f"For each row `r = 1..rows`, update `dp[0] += {step_c} + grid[r*cols]` and `dp[c] = min(dp[c]+{step_c}, dp[c-1]) + grid[r*cols+c]`.",
                f"Split the inner invariant at `now.c`: updated prefix bounded by `(r+1+j)*{cell_max}`, untouched suffix by `(r+j)*{cell_max}`.",
                "Verify 2D index arithmetic and upper bound via `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp2d_roll", "medium", f"Rolling-Row Grid Path Cost #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Rolling 2-row weighted near-match byte alignment score
            match_w = rng.randint(4, 9)
            near_w = rng.randint(1, 3)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(a: &[u8], b: &[u8]) -> u64
    requires {{ (length a.now ≤ 64) × (length b.now ≤ 64) }}
    ensures {{ result ≤ length a.now * {match_w} }}"""
            body = f"""{{
    let n = a.len();
    let m = b.len();
    let mut prev = vec![0u64; m + 1];
    let mut i: usize = 0;
    while i < n {{
        let mut curr = vec![0u64; m + 1];
        let mut j: usize = 0;
        while j < m {{
            let mut best = prev[j + 1];
            if curr[j] > best {{
                best = curr[j];
            }}
            let d = if a[i] >= b[j] {{ a[i] - b[j] }} else {{ b[j] - a[i] }};
            let bonus: u64 = if d == 0 {{ {match_w} }} else if d == 1 {{ {near_w} }} else {{ 0 }};
            let diag = prev[j] + bonus;
            if diag > best {{
                best = diag;
            }}
            curr[j + 1] = best;
            j += 1;
        }}
        prev = curr;
        i += 1;
    }}
    prev[m]
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (length now.prev ≡ now.m + 1)\n"
                f"    × ((q : ℕ) → q ≤ now.m → get_or now.prev q 0 ≤ now.i * {match_w});\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                f"  loop-j = λ now. (now.j ≤ now.m) × (length now.prev ≡ now.m + 1) × (length now.curr ≡ now.m + 1)\n"
                f"    × ((q : ℕ) → q ≤ now.m → get_or now.prev q 0 ≤ now.i * {match_w})\n"
                f"    × ((q : ℕ) → q ≤ now.m → get_or now.curr q 0 ≤ (now.i + 1) * {match_w});\n"
                "  loop-j-measure = λ now. now.m - now.j;",
            )

            def _near_align(sa: bytes, sb: bytes, mw: int = match_w, nw: int = near_w) -> int:
                prev = [0] * (len(sb) + 1)
                for ca in sa:
                    curr = [0] * (len(sb) + 1)
                    for j, cb in enumerate(sb):
                        d = abs(ca - cb)
                        bn = mw if d == 0 else (nw if d == 1 else 0)
                        curr[j + 1] = max(prev[j + 1], curr[j], prev[j] + bn)
                    prev = curr
                return prev[len(sb)]

            cases = [
                (b"", b"abc"),
                (b"abc", b""),
                (b"abc", b"abc"),
                (b"ace", b"bdf"),
                (b"abxz", b"aczz"),
                (b"aaaa", b"bbbb"),
            ]
            checks = [
                f'solution::{slug}(b"{sa.decode()}", b"{sb.decode()}") == {_near_align(sa, sb)}'
                for sa, sb in cases
            ]
            desc = (
                f"Score optimal order-preserving alignment between `a` and `b` where identical bytes "
                f"earn `{match_w}` and adjacent byte values (gap `1`) earn `{near_w}`."
            )
            plan = [
                "Maintain two rolling rows `prev` and `curr` of length `m + 1` over `i < n` and `j < m`.",
                f"Compute `bonus` (`{match_w}` if `d == 0`, `{near_w}` if `d == 1`, else `0`) and take `max(prev[j+1], curr[j], prev[j] + bonus)`.",
                f"Bound `prev[q] ≤ i * {match_w}` and `curr[q] ≤ (i + 1) * {match_w}` across `q ≤ m`.",
                "Discharge all bounds and final `prev[m] ≤ n * match_w` using `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp2d_roll", "hard", f"Rolling-Row Near-Match Alignment #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Rolling-row blocked-cell monotone route counter modulo prime M
            mod_m = rng.choice([101, 137, 199, 257, 311, 509, 997])
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(blocked: &[u8], rows: usize, cols: usize) -> u64
    requires {{ (1 ≤ rows) × (rows ≤ 32) × (1 ≤ cols) × (cols ≤ 32) × (length blocked.now ≡ rows * cols) }}
    ensures {{ result < {mod_m} }}"""
            body = f"""{{
    let mut dp = vec![0u64; cols];
    if blocked[0] == 0 {{
        dp[0] = 1;
    }}
    let mut r: usize = 0;
    while r < rows {{
        let mut c: usize = 0;
        while c < cols {{
            if blocked[r * cols + c] != 0 {{
                dp[c] = 0;
            }} else if r == 0 && c == 0 {{
                dp[0] = 1;
            }} else {{
                let from_up = if r > 0 {{ dp[c] }} else {{ 0 }};
                let from_left = if c > 0 {{ dp[c - 1] }} else {{ 0 }};
                dp[c] = (from_up + from_left) % {mod_m};
            }}
            c += 1;
        }}
        r += 1;
    }}
    dp[cols - 1]
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-r = λ now. (now.r ≤ now.args.rows) × (length now.dp ≡ now.args.cols)\n"
                f"    × ((q : ℕ) → q < now.args.cols → get_or now.dp q 0 < {mod_m});\n"
                "  loop-r-measure = λ now. now.args.rows - now.r;\n"
                f"  loop-c = λ now. (now.c ≤ now.args.cols) × (length now.dp ≡ now.args.cols)\n"
                f"    × ((q : ℕ) → q < now.args.cols → get_or now.dp q 0 < {mod_m});\n"
                "  loop-c-measure = λ now. now.args.cols - now.c;",
            )

            def _blocked_paths(b: list[int], rr: int, cc: int, mm: int = mod_m) -> int:
                dp = [0] * cc
                for r in range(rr):
                    for c in range(cc):
                        if b[r * cc + c] != 0:
                            dp[c] = 0
                        elif r == 0 and c == 0:
                            dp[0] = 1
                        else:
                            up = dp[c] if r > 0 else 0
                            lf = dp[c - 1] if c > 0 else 0
                            dp[c] = (up + lf) % mm
                return dp[cc - 1]

            cases = [
                ([0], 1, 1),
                ([1], 1, 1),
                ([0, 0, 0, 0, 1, 0, 0, 0, 0], 3, 3),
                ([0, 1, 0, 0], 2, 2),
                ([0, 0, 0, 0, 0, 0], 2, 3),
                ([0, 0, 1, 1, 0, 0], 2, 3),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(b)}, {rr}, {cc}) == {_blocked_paths(b, rr, cc)}"
                for b, rr, cc in cases
            ]
            desc = (
                f"Tally right/down lattice routes modulo `{mod_m}` across `rows x cols` obstacle map "
                "`blocked` (`0` open, non-zero impassable)."
            )
            plan = [
                "Maintain a rolling 1D array `dp` of length `cols` storing route counts modulo `{mod_m}`.",
                "Zero `dp[c]` whenever `blocked[r*cols + c] != 0`; otherwise combine top and left neighbors modulo `{mod_m}`.",
                f"Quantified invariant keeps every `dp[q] < {mod_m}`, guaranteeing overflow-free `from_up + from_left`.",
                "Verify 2D bounds and `< {mod_m}` postcondition via `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp2d_roll", "medium", f"Obstacle Lattice Routes Mod M #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Rolling 2-row exact subset-sum count modulo prime M
            mod_m = rng.choice([107, 149, 211, 263, 331, 521, 991])
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(weights: &[usize], cap: usize) -> u64
    requires shapes {{ (length weights.now ≤ 48) × (cap ≤ 64) }}
    requires w_bound {{ (i : ℕ) → i < length weights.now → get_or weights.now i 0 ≤ 64 }}
    ensures {{ result < {mod_m} }}"""
            body = f"""{{
    let n = weights.len();
    let mut prev = vec![0u64; cap + 1];
    prev[0] = 1;
    let mut i: usize = 0;
    while i < n {{
        let w = weights[i];
        let mut curr = vec![0u64; cap + 1];
        let mut s: usize = 0;
        while s <= cap {{
            let mut ways = prev[s];
            if s >= w {{
                ways = (ways + prev[s - w]) % {mod_m};
            }}
            curr[s] = ways;
            s += 1;
        }}
        prev = curr;
        i += 1;
    }}
    prev[cap]
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (length now.prev ≡ now.args.cap + 1)\n"
                f"    × ((q : ℕ) → q ≤ now.args.cap → get_or now.prev q 0 < {mod_m});\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                f"  loop-s = λ now. (now.s ≤ now.args.cap + 1) × (length now.prev ≡ now.args.cap + 1) × (length now.curr ≡ now.args.cap + 1)\n"
                f"    × ((q : ℕ) → q ≤ now.args.cap → get_or now.prev q 0 < {mod_m})\n"
                f"    × ((q : ℕ) → q ≤ now.args.cap → get_or now.curr q 0 < {mod_m});\n"
                "  loop-s-measure = λ now. now.args.cap + 1 - now.s;",
            )

            def _subsum(ws: list[int], cp: int, mm: int = mod_m) -> int:
                prev = [0] * (cp + 1)
                prev[0] = 1
                for w in ws:
                    curr = [0] * (cp + 1)
                    for s in range(cp + 1):
                        ways = prev[s]
                        if s >= w:
                            ways = (ways + prev[s - w]) % mm
                        curr[s] = ways
                    prev = curr
                return prev[cp]

            cases = [
                ([], 0),
                ([], 5),
                ([1, 2, 3], 3),
                ([2, 2, 2, 2], 4),
                ([1, 1, 2, 3, 5], 6),
                ([10, 20], 5),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(ws)}, {cp}) == {_subsum(ws, cp)}"
                for ws, cp in cases
            ]
            desc = (
                f"Count subsets of `weights` summing exactly to `cap` modulo `{mod_m}` "
                "using a two-row rolling DP table."
            )
            plan = [
                f"Initialize `prev[0] = 1` over `0..=cap` and build `curr` row per item `w = weights[i]`.",
                f"For each `s <= cap`, set `curr[s] = (prev[s] + prev[s - w]) % {mod_m}` when `s >= w`, else `prev[s]`.",
                f"Keep every entry in `prev` and `curr` strictly below `{mod_m}` so sums cannot overflow.",
                "Verify termination and final bound `prev[cap] < {mod_m}` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_dp2d_roll", "hard", f"Rolling-Row Subset Count Mod M #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_stack(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_stack_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Monotonic decreasing stack stock-span total with weight w
            w = rng.randint(1, 5)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[u64]) -> usize
    requires {{ length vals.now ≤ 512 }}
    ensures {{ result ≤ {w} * length vals.now * length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    let mut stack: Vec<usize> = Vec::new();
    let mut total: usize = 0;
    let mut i: usize = 0;
    while i < n {{
        while !stack.is_empty() {{
            let top = stack[stack.len() - 1];
            if vals[top] <= vals[i] {{
                let _ = stack.pop();
            }} else {{
                break;
            }}
        }}
        let span = if stack.is_empty() {{
            i + 1
        }} else {{
            i - stack[stack.len() - 1]
        }};
        total += {w} * span;
        stack.push(i);
        i += 1;
    }}
    total
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (now.total ≤ now.i * ({w} * now.n))\n"
                "    × ((q : ℕ) → q < length now.stack → get_or now.stack q 0 < now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-stack = λ now. (q : ℕ) → q < length now.stack → get_or now.stack q 0 < now.i;\n"
                "  loop-stack-measure = λ now. length now.stack;",
            )

            def _span_sum(arr: list[int], ww: int = w) -> int:
                st: list[int] = []
                tot = 0
                for i, v in enumerate(arr):
                    while st and arr[st[-1]] <= v:
                        st.pop()
                    sp = i + 1 if not st else i - st[-1]
                    tot += ww * sp
                    st.append(i)
                return tot

            sample_lists = [
                [],
                [5],
                [10, 20, 30, 40],
                [40, 30, 20, 10],
                [100, 80, 60, 70, 60, 75, 85],
                [5, 5, 5, 5],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_span_sum(arr)}" for arr in sample_lists]
            desc = (
                f"Using a monotonic decreasing index stack, sum `{w} * span(i)` across `vals`, "
                "where `span(i)` counts consecutive elements up to `i` not exceeding `vals[i]`."
            )
            plan = [
                "Pop indices `top` from `stack` while `vals[top] <= vals[i]` so `stack` holds strictly taller left blockers.",
                f"Compute `span = i + 1` (if empty) else `i - top`, accumulate `{w} * span`, and push `i`.",
                "Invariant guarantees all stacked indices are `< i` (safe indexing & subtraction) and `total ≤ i * (w * n)`.",
                "Inner loop measure is `length now.stack`; verify via `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_stack", "medium", f"Monotonic Stack Span Sum #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Monotonic increasing value stack — sum of nearest strictly smaller left values (or fallback)
            fallback = rng.randint(1, 50)
            step_cap = 100000 + fallback
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000 }}
    ensures {{ result ≤ length vals.now * {step_cap} }}"""
            body = f"""{{
    let n = vals.len();
    let mut stack: Vec<u64> = Vec::new();
    let mut total: u64 = 0;
    let mut i: usize = 0;
    while i < n {{
        let v = vals[i];
        while !stack.is_empty() {{
            if stack[stack.len() - 1] >= v {{
                let _ = stack.pop();
            }} else {{
                break;
            }}
        }}
        if stack.is_empty() {{
            total += {fallback};
        }} else {{
            total += stack[stack.len() - 1];
        }}
        stack.push(v);
        i += 1;
    }}
    total
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (now.total ≤ now.i * {step_cap})\n"
                "    × ((q : ℕ) → q < length now.stack → get_or now.stack q 0 ≤ 100000);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-stack = λ now. (q : ℕ) → q < length now.stack → get_or now.stack q 0 ≤ 100000;\n"
                "  loop-stack-measure = λ now. length now.stack;",
            )

            def _prev_smaller(arr: list[int], fb: int = fallback) -> int:
                st: list[int] = []
                tot = 0
                for v in arr:
                    while st and st[-1] >= v:
                        st.pop()
                    tot += fb if not st else st[-1]
                    st.append(v)
                return tot

            sample_lists = [
                [],
                [10],
                [1, 2, 3, 4],
                [4, 3, 2, 1],
                [4, 5, 2, 10, 8],
                [7, 7, 7],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_prev_smaller(arr)}" for arr in sample_lists]
            desc = (
                f"For each item in `vals`, find the nearest strictly smaller value to its left "
                f"(substituting `{fallback}` when none exists) via a monotonic stack and sum them."
            )
            plan = [
                "Maintain an ascending value stack `Vec<u64>`, popping all elements `>= vals[i]` before reading the top.",
                f"Add `stack.top` (or `{fallback}` if empty) to `total`, then push `vals[i]`.",
                f"Invariant bounds every stack element `≤ 100_000` and `total ≤ i * {step_cap}`.",
                "Inner pop loop shrinks `length now.stack`; verify cleanly with `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_stack", "medium", f"Nearest Smaller Left Sum #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Nested delimiter depth scorer using explicit Vec<usize> stack
            cap_d = rng.randint(4, 12)
            open_c, close_c, tok_c = rng.choice([("<", ">", "*"), ("{", "}", "#"), ("[", "]", "+"), ("(", ")", "@")])
            open_b, close_b, tok_b = ord(open_c), ord(close_c), ord(tok_c)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(s: &[u8]) -> usize
    requires {{ length s.now ≤ 512 }}
    ensures {{ result ≤ length s.now * {cap_d} }}"""
            body = f"""{{
    let n = s.len();
    let mut stack: Vec<usize> = Vec::new();
    let mut score: usize = 0;
    let mut i: usize = 0;
    while i < n {{
        let ch = s[i];
        if ch == {open_b} {{
            stack.push(i);
        }} else if ch == {close_b} {{
            let _ = stack.pop();
        }} else if ch == {tok_b} {{
            let depth = stack.len() + 1;
            let pts = if depth > {cap_d} {{ {cap_d} }} else {{ depth }};
            score += pts;
        }}
        i += 1;
    }}
    score
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (length now.stack ≤ now.i) × (now.score ≤ now.i * {cap_d});\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )

            def _depth_score(bs: str, oc: str = open_c, cc: str = close_c, tc: str = tok_c, cd: int = cap_d) -> int:
                d = 0
                sc = 0
                for ch in bs:
                    if ch == oc:
                        d += 1
                    elif ch == cc:
                        if d > 0:
                            d -= 1
                    elif ch == tc:
                        sc += min(d + 1, cd)
                return sc

            test_strs = [
                "",
                f"{tok_c}",
                f"{open_c}{tok_c}{close_c}",
                f"{open_c}{open_c}{tok_c}{close_c}{tok_c}{close_c}",
                f"{close_c}{close_c}{open_c}{tok_c}{tok_c}{close_c}",
                f"{open_c * (cap_d + 2)}{tok_c}{close_c * (cap_d + 2)}",
            ]
            checks = [f'solution::{slug}(b"{st}") == {_depth_score(st)}' for st in test_strs]
            desc = (
                f"Track explicit nesting stack for `{open_c}` / `{close_c}` across byte slice `s`, "
                f"awarding `min(depth + 1, {cap_d})` points for every `{tok_c}` byte encountered."
            )
            plan = [
                f"Push on `{open_c}` (byte {open_b}), pop safely on `{close_c}` (byte {close_b}), and score capped `stack.len() + 1` on `{tok_c}`.",
                f"Clamp each token score to `{cap_d}` and track `length now.stack ≤ i` so `stack.len() + 1` never overflows.",
                f"Maintain `(i ≤ n) × (length stack ≤ i) × (score ≤ i * {cap_d})` with measure `n - i`.",
                "Verify total execution and score cap via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_stack", "medium", f"Nested Delimiter Depth Scorer #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Bounded Stack VM (0=push clamped, 1=pop, 2=dup, 3=add-top-two clamped) -> final sum
            cap_v = rng.randint(50, 500)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(ops: &[(u8, u64)]) -> u64
    requires {{ length ops.now ≤ 256 }}
    ensures {{ result ≤ length ops.now * {cap_v} }}"""
            body = f"""{{
    let n = ops.len();
    let mut stack: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < n {{
        let (tag, arg) = ops[i];
        if tag == 0 {{
            let v = if arg > {cap_v} {{ {cap_v} }} else {{ arg }};
            stack.push(v);
        }} else if tag == 1 {{
            let _ = stack.pop();
        }} else if tag == 2 {{
            if !stack.is_empty() {{
                let top = stack[stack.len() - 1];
                stack.push(top);
            }}
        }} else if tag == 3 {{
            if stack.len() >= 2 {{
                let b = stack[stack.len() - 1];
                let a = stack[stack.len() - 2];
                let _ = stack.pop();
                let _ = stack.pop();
                let s = a + b;
                let clamped = if s > {cap_v} {{ {cap_v} }} else {{ s }};
                stack.push(clamped);
            }}
        }}
        i += 1;
    }}
    let mut total: u64 = 0;
    let mut k: usize = 0;
    while k < stack.len() {{
        total += stack[k];
        k += 1;
    }}
    total
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (length now.stack ≤ now.i)\n"
                f"    × ((q : ℕ) → q < length now.stack → get_or now.stack q 0 ≤ {cap_v});\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                f"  loop-k = λ now. (now.k ≤ length now.stack) × (now.total ≤ now.k * {cap_v});\n"
                "  loop-k-measure = λ now. length now.stack - now.k;",
            )

            def _vm_sim(ops: list[tuple[int, int]], cv: int = cap_v) -> int:
                st: list[int] = []
                for tag, arg in ops:
                    if tag == 0:
                        st.append(min(arg, cv))
                    elif tag == 1:
                        if st:
                            st.pop()
                    elif tag == 2:
                        if st:
                            st.append(st[-1])
                    elif tag == 3:
                        if len(st) >= 2:
                            b = st.pop()
                            a = st.pop()
                            st.append(min(a + b, cv))
                return sum(st)

            cases = [
                [],
                [(1, 0), (2, 0), (3, 0)],
                [(0, 10), (2, 0), (3, 0)],
                [(0, cap_v + 50), (0, 20), (3, 0)],
                [(0, 5), (0, 7), (0, 9), (1, 0), (2, 0)],
                [(0, 12), (0, 15), (3, 0), (0, 3), (3, 0)],
            ]
            checks = [
                f"solution::{slug}({_fmt_pairs(op_list)}) == {_vm_sim(op_list)}"
                for op_list in cases
            ]
            desc = (
                f"Execute bounded stack VM bytecode `ops` (`0`=push clamped to `{cap_v}`, `1`=pop, "
                f"`2`=dup top, `3`=pop two and push sum clamped to `{cap_v}`), returning final stack sum."
            )
            plan = [
                f"Simulate each opcode on `stack: Vec<u64>`, clamping every pushed value to `{cap_v}`.",
                f"Each opcode grows `stack` by at most 1 (`length stack ≤ i ≤ n`) and preserves `elem ≤ {cap_v}`, making `a + b` overflow-free.",
                f"Second loop sums `stack[k]` with invariant `total ≤ k * {cap_v}` and measure `length stack - k`.",
                "Verify both loops and final bound via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_stack", "hard", f"Bounded Stack VM Aggregator #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_greedy(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_greedy_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Sequential greedy bin-packer with fixed overhead per bin
            overhead = rng.randint(1, 15)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(sizes: &[u64], cap: u64) -> usize
    requires shapes {{ (length sizes.now ≤ 1024) × ({overhead + 1} ≤ cap) × (cap ≤ 1000000) }}
    requires item_bound {{ (i : ℕ) → i < length sizes.now → get_or sizes.now i 0 + {overhead} ≤ cap }}
    ensures {{ result ≤ length sizes.now }}"""
            body = f"""{{
    let n = sizes.len();
    if n == 0 {{
        return 0;
    }}
    let mut bins: usize = 1;
    let mut used: u64 = {overhead};
    let mut i: usize = 0;
    while i < n {{
        let sz = sizes[i];
        if used + sz <= cap {{
            used += sz;
        }} else {{
            bins += 1;
            used = {overhead} + sz;
        }}
        i += 1;
    }}
    bins
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (now.bins ≤ now.i + 1) × (now.used ≤ now.args.cap)\n"
                "    × (now.i ≡ 0 → now.bins ≡ 1);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )

            def _pack(arr: list[int], cp: int, ov: int = overhead) -> int:
                if not arr:
                    return 0
                bins = 1
                used = ov
                for s in arr:
                    if used + s <= cp:
                        used += s
                    else:
                        bins += 1
                        used = ov + s
                return bins

            cp1 = overhead + 20
            cases = [
                ([], cp1),
                ([5], cp1),
                ([10, 10, 10], cp1),
                ([4, 4, 4, 4, 4], cp1),
                ([20, 20, 20], cp1),
                ([0, 0, 15, 5, 1], cp1),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {cp}) == {_pack(arr, cp)}"
                for arr, cp in cases
            ]
            desc = (
                f"Sequentially pack `sizes` into containers of capacity `cap` (each container starts with "
                f"header overhead `{overhead}`), opening a fresh container whenever the next item overflows."
            )
            plan = [
                f"Return `0` if empty; otherwise start with `bins = 1`, `used = {overhead}`.",
                f"Add `sizes[i]` to current bin if `used + sizes[i] <= cap`, else open a new bin with `used = {overhead} + sizes[i]`.",
                "Track `(i ≤ n) × (bins ≤ i + 1) × (used ≤ cap)` and handle `i == 0` where first item always fits since `overhead + sizes[0] <= cap`.",
                "Verify `bins <= n` via `ELEMENTS_PROOFS_LIB`.",
            ]
            # Wait: check `bins <= n` at exit! At `i = 0`, `used = overhead` and `used + sizes[0] <= cap` ALWAYS takes the `if` branch,
            # so at `i = 1`, `bins == 1 == i`! Let's encode `(0 < now.i → now.bins ≤ now.i)` in the invariant so `bins ≤ n` follows directly!
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (now.used ≤ now.args.cap)\n"
                f"    × (now.i ≡ 0 → (now.bins ≡ 1) × (now.used ≡ {overhead}))\n"
                "    × (0 < now.i → now.bins ≤ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_greedy", "medium", f"Greedy Overhead Bin Packer #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Greedy budget collector with per-step capped recharge
            refill = rng.randint(2, 20)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(costs: &[u64], budget: u64) -> usize
    requires {{ (length costs.now ≤ 1024) × (budget ≤ 1000000) }}
    ensures {{ result ≤ length costs.now }}"""
            body = f"""{{
    let n = costs.len();
    let mut rem = budget;
    let mut taken: usize = 0;
    let mut i: usize = 0;
    while i < n {{
        if rem >= costs[i] {{
            rem -= costs[i];
            taken += 1;
        }}
        let next_rem = rem + {refill};
        rem = if next_rem > budget {{ budget }} else {{ next_rem }};
        i += 1;
    }}
    taken
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (now.taken ≤ now.i) × (now.rem ≤ now.args.budget);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )

            def _collect(arr: list[int], bg: int, rf: int = refill) -> int:
                rem = bg
                tk = 0
                for c in arr:
                    if rem >= c:
                        rem -= c
                        tk += 1
                    rem = min(rem + rf, bg)
                return tk

            cases = [
                ([], 10),
                ([5, 5, 5], 10),
                ([100, 100], 10),
                ([10, refill, refill, refill], 10),
                ([0, 0, 0], 0),
                ([20, 5, 15, 10, 30], 25),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {bg}) == {_collect(arr, bg)}"
                for arr, bg in cases
            ]
            desc = (
                f"Walk `costs` with rechargeable energy `budget`: accept `costs[i]` whenever affordable, "
                f"then recharge by `{refill}` (capped at `budget`), returning accepted count."
            )
            plan = [
                f"Maintain remaining energy `rem <= budget` and counter `taken <= i` across `i < n`.",
                f"Spend `costs[i]` when `rem >= costs[i]`, increment `taken`, then clamp `rem + {refill}` to `budget`.",
                "Budget bound `1_000_000` guarantees `rem + refill` never overflows `u64`.",
                "Discharge `taken ≤ n` cleanly with `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_greedy", "medium", f"Rechargeable Budget Collector #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Greedy non-overlapping task scheduler with cooldown gap (sort by end time)
            gap = rng.randint(1, 10)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(jobs: &[(u64, u64)]) -> usize
    requires shapes {{ length jobs.now ≤ 256 }}
    requires valid {{ (i : ℕ) → i < length jobs.now → ((get_or jobs.now i (0, 0)).0 ≤ (get_or jobs.now i (0, 0)).1) × ((get_or jobs.now i (0, 0)).1 ≤ 1000000) }}
    ensures {{ result ≤ length jobs.now }}"""
            body = f"""{{
    let n = jobs.len();
    if n == 0 {{
        return 0;
    }}
    let mut copy: Vec<(u64, u64)> = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n {{
        copy.push(jobs[idx]);
        idx += 1;
    }}
    let mut i: usize = 1;
    while i < n {{
        let key = copy[i];
        let mut j = i;
        while j > 0 && (copy[j - 1].1 > key.1 || (copy[j - 1].1 == key.1 && copy[j - 1].0 > key.0)) {{
            copy[j] = copy[j - 1];
            j -= 1;
        }}
        copy[j] = key;
        i += 1;
    }}
    let mut picked: usize = 1;
    let mut last_end: u64 = copy[0].1;
    let mut k: usize = 1;
    while k < n {{
        if copy[k].0 >= last_end + {gap} {{
            picked += 1;
            last_end = copy[k].1;
        }}
        k += 1;
    }}
    picked
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-idx = λ now. (now.idx ≤ now.n) × (length now.copy ≡ now.idx)\n"
                "    × ((q : ℕ) → q < now.idx → (get_or now.copy q (0, 0)).1 ≤ 1000000);\n"
                "  loop-idx-measure = λ now. now.n - now.idx;\n"
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (length now.copy ≡ now.n)\n"
                "    × ((q : ℕ) → q < now.n → (get_or now.copy q (0, 0)).1 ≤ 1000000);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (length now.copy ≡ now.n)\n"
                "    × ((q : ℕ) → q < now.n → (get_or now.copy q (0, 0)).1 ≤ 1000000);\n"
                "  loop-j-measure = λ now. now.j;\n"
                "  loop-k = λ now. (1 ≤ now.k) × (now.k ≤ now.n) × (now.picked ≤ now.k) × (now.last_end ≤ 1000000);\n"
                "  loop-k-measure = λ now. now.n - now.k;",
            )

            def _sched(js: list[tuple[int, int]], gp: int = gap) -> int:
                if not js:
                    return 0
                sjs = sorted(js, key=lambda x: (x[1], x[0]))
                pk = 1
                le = sjs[0][1]
                for st, en in sjs[1:]:
                    if st >= le + gp:
                        pk += 1
                        le = en
                return pk

            cases = [
                [],
                [(0, 5)],
                [(0, 4), (4 + gap, 10), (2, 8)],
                [(10, 20), (0, 5), (5 + gap - 1, 9), (5 + gap, 12)],
                [(1, 3), (1, 3), (1, 3)],
                [(20, 25), (0, 2), (2 + gap, 8), (8 + gap, 15)],
            ]
            checks = [
                f"solution::{slug}({_fmt_pairs(js)}) == {_sched(js)}"
                for js in cases
            ]
            desc = (
                f"Select the maximum cardinality subset of `(start, finish)` jobs where consecutive "
                f"chosen jobs obey `next_start >= prev_finish + {gap}`."
            )
            plan = [
                "Copy `jobs` into a mutable `Vec<(u64, u64)>` and insertion-sort by `(finish, start)` ascending.",
                f"Greedily pick the earliest-finishing job first, then accept `copy[k]` whenever `copy[k].0 >= last_end + {gap}`.",
                "Preserve `finish ≤ 1_000_000` through copy and sort so `last_end + gap` cannot overflow `u64`.",
                "Track `picked ≤ k` across the greedy scan and verify via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_greedy", "hard", f"Cooldown Job Scheduler #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Multi-step greedy rise harvest with per-step fee
            fee = rng.randint(1, 18)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(quotes: &[u64]) -> u64
    requires len_bound {{ length quotes.now ≤ 1024 }}
    requires elem_bound {{ (i : ℕ) → i < length quotes.now → get_or quotes.now i 0 ≤ 100000 }}
    ensures {{ result ≤ length quotes.now * 100000 }}"""
            body = f"""{{
    let n = quotes.len();
    if n < 2 {{
        return 0;
    }}
    let mut gain: u64 = 0;
    let mut i: usize = 1;
    while i < n {{
        if quotes[i] > quotes[i - 1] + {fee} {{
            gain += quotes[i] - quotes[i - 1] - {fee};
        }}
        i += 1;
    }}
    gain
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (now.gain ≤ now.i * 100000);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )

            def _harvest(arr: list[int], ff: int = fee) -> int:
                return sum(arr[j] - arr[j - 1] - ff for j in range(1, len(arr)) if arr[j] > arr[j - 1] + ff)

            sample_lists = [
                [],
                [50],
                [10, 10 + fee, 10 + 2 * fee + 5],
                [100, 50, 20, 5],
                [0, 50, 20, 90, 85, 120],
                [fee, 2 * fee, 3 * fee],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_harvest(arr)}" for arr in sample_lists]
            desc = (
                f"Sum every positive adjacent step gain `(quotes[i] - quotes[i-1]) - {fee}` "
                f"whenever `quotes[i] > quotes[i-1] + {fee}` across `quotes`."
            )
            plan = [
                "Return `0` if `n < 2`; otherwise scan `i = 1..n` comparing `quotes[i]` against `quotes[i-1] + fee`.",
                "Element cap `100_000` prevents addition overflow and the branch guard prevents subtraction underflow.",
                "Maintain `(1 ≤ i ≤ n) × (gain ≤ i * 100_000)` with measure `n - i`.",
                "Verify cleanly with `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_greedy", "medium", f"Fee-Adjusted Step Harvest #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_prefix(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_prefix_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Suffix-max margin dominance counter (right-to-left scan)
            margin = rng.randint(2, 25)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> usize
    requires len_bound {{ length vals.now ≤ 1024 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000 }}
    ensures {{ result ≤ length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    if n == 0 {{
        return 0;
    }}
    let mut cnt: usize = 0;
    let mut suf_max: u64 = vals[n - 1];
    if suf_max >= {margin} {{
        cnt = 1;
    }}
    let mut j: usize = n - 1;
    while j > 0 {{
        j -= 1;
        let v = vals[j];
        if v >= suf_max + {margin} {{
            cnt += 1;
        }}
        if v > suf_max {{
            suf_max = v;
        }}
    }}
    cnt
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-j = λ now. (now.j < now.n) × (now.cnt ≤ now.n - now.j) × (now.suf_max ≤ 1000000);\n"
                "  loop-j-measure = λ now. now.j;",
            )

            def _suf_dom(arr: list[int], mg: int = margin) -> int:
                if not arr:
                    return 0
                cnt = 1 if arr[-1] >= mg else 0
                sm = arr[-1]
                for v in reversed(arr[:-1]):
                    if v >= sm + mg:
                        cnt += 1
                    if v > sm:
                        sm = v
                return cnt

            sample_lists = [
                [],
                [0],
                [margin],
                [100, 50, 10, 0],
                [1, 2, 3, 4],
                [margin + 30, margin + 5, margin + 10, margin],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_suf_dom(arr)}" for arr in sample_lists]
            desc = (
                f"Scan `vals` right-to-left counting positions exceeding every trailing element by at least "
                f"`{margin}` (counting the final entry iff `vals[n-1] >= {margin}`)."
            )
            plan = [
                f"Initialize `suf_max = vals[n-1]` and `cnt = 1` iff `vals[n-1] >= {margin}`, then step `j` down from `n - 1` to `0`.",
                f"Keeping `suf_max ≤ 1_000_000` guarantees `suf_max + {margin}` cannot overflow `u64`.",
                "Maintain `(j < n) × (cnt ≤ n - j) × (suf_max ≤ 1_000_000)` with strictly decreasing measure `j`.",
                "Verify `cnt ≤ n` at exit via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_prefix", "medium", f"Suffix-Max Margin Dominance #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Variable-length sliding window count (all contiguous subarrays with sum <= budget)
            bonus_b = rng.randint(5, 40)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], budget: u64) -> usize
    requires shapes {{ (length vals.now ≤ 512) × (budget ≤ 100000000) }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000 }}
    ensures {{ result ≤ length vals.now * length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    let cap = budget + {bonus_b};
    let mut left: usize = 0;
    let mut win_sum: u64 = 0;
    let mut total: usize = 0;
    let mut right: usize = 0;
    while right < n {{
        win_sum += vals[right];
        while left <= right && win_sum > cap {{
            if win_sum >= vals[left] {{
                win_sum -= vals[left];
            }} else {{
                win_sum = 0;
            }}
            left += 1;
        }}
        total += right + 1 - left;
        right += 1;
    }}
    total
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-right = λ now. (now.left ≤ now.right) × (now.right ≤ now.n)\n"
                "    × (now.win_sum ≤ now.right * 100000) × (now.total ≤ now.right * now.n);\n"
                "  loop-right-measure = λ now. now.n - now.right;\n"
                "  loop-left = λ now. (now.left ≤ now.right + 1) × (now.win_sum ≤ (now.right + 1) * 100000);\n"
                "  loop-left-measure = λ now. now.right + 1 - now.left;",
            )

            def _win_count(arr: list[int], bg: int, bb: int = bonus_b) -> int:
                cap = bg + bb
                l = 0
                ws = 0
                tot = 0
                for r, v in enumerate(arr):
                    ws += v
                    while l <= r and ws > cap:
                        ws -= arr[l]
                        l += 1
                    tot += r + 1 - l
                return tot

            cases = [
                ([], 10),
                ([5], 0),
                ([1, 2, 3, 4], 0),
                ([10, 20, 30, 10], 10),
                ([500, 500, 500], 0),
                ([0, 0, 0, 0], 0),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {bg}) == {_win_count(arr, bg)}"
                for arr, bg in cases
            ]
            desc = (
                f"Count contiguous segments of non-negative `vals` whose segment total does not exceed "
                f"`budget + {bonus_b}` via a two-index expanding/shrinking window."
            )
            plan = [
                f"Expand `right = 0..n` adding `vals[right]` to `win_sum`, then advance `left` while `win_sum > budget + {bonus_b}`.",
                "Guard subtraction with `win_sum >= vals[left]` and add `right + 1 - left` valid segments ending at `right`.",
                "Maintain `left ≤ right ≤ n`, `win_sum ≤ right * 100_000`, and `total ≤ right * n`.",
                "Verify nested window measures and quadratic count bound with `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_prefix", "medium", f"Sliding Window Budget Counter #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Prefix-sum batched range query sum mod M
            mod_m = rng.choice([97, 131, 193, 251, 307, 409, 503])
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64], qs: &[(usize, usize)]) -> u64
    requires shapes {{ (length vals.now ≤ 512) × (length qs.now ≤ 512) }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000 }}
    requires q_valid {{ (i : ℕ) → i < length qs.now → ((get_or qs.now i (0, 0)).0 ≤ (get_or qs.now i (0, 0)).1) × ((get_or qs.now i (0, 0)).1 ≤ length vals.now) }}
    ensures {{ result ≤ length qs.now * {mod_m} }}"""
            body = f"""{{
    let n = vals.len();
    let mut pref = vec![0u64; n + 1];
    let mut p: usize = 0;
    while p < n {{
        pref[p + 1] = pref[p] + vals[p];
        p += 1;
    }}
    let mut acc: u64 = 0;
    let mut qi: usize = 0;
    while qi < qs.len() {{
        let (l, r) = qs[qi];
        let seg = pref[r] - pref[l];
        acc += seg % {mod_m};
        qi += 1;
    }}
    acc
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-p = λ now. (now.p ≤ now.n) × (length now.pref ≡ now.n + 1)\n"
                "    × ((idx : ℕ) → idx ≤ now.p → get_or now.pref idx 0 ≤ idx * 100000)\n"
                "    × ((a : ℕ) (b : ℕ) → a ≤ b → b ≤ now.p → get_or now.pref a 0 ≤ get_or now.pref b 0);\n"
                "  loop-p-measure = λ now. now.n - now.p;\n"
                f"  loop-qi = λ now. (now.qi ≤ length now.qs.now) × (now.acc ≤ now.qi * {mod_m});\n"
                "  loop-qi-measure = λ now. length now.qs - now.qi;",
            )

            def _pref_qs(arr: list[int], qlist: list[tuple[int, int]], mm: int = mod_m) -> int:
                pf = [0]
                for v in arr:
                    pf.append(pf[-1] + v)
                return sum((pf[r] - pf[l]) % mm for l, r in qlist)

            cases = [
                ([], []),
                ([10, 20, 30], [(0, 3), (1, 2), (2, 2)]),
                ([5, 15, 25, 35, 45], [(0, 5), (1, 4), (0, 2), (3, 5)]),
                ([1000, 2000, 3000], [(0, 1), (1, 3)]),
                ([7, 7, 7, 7], [(0, 4), (0, 4)]),
                ([1, 2, 3], []),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {_fmt_pairs(ql)}) == {_pref_qs(arr, ql)}"
                for arr, ql in cases
            ]
            desc = (
                f"Construct prefix sums over `vals`, then answer half-open range queries `(l, r)` in `qs` "
                f"by summing `(sum(vals[l..r]) % {mod_m})` across every query."
            )
            plan = [
                "Build prefix array `pref` of length `n + 1` with `pref[p+1] = pref[p] + vals[p]`.",
                "Prove monotonicity `(a ≤ b ≤ p) → pref[a] ≤ pref[b]` in `loop-p` so `pref[r] - pref[l]` never underflows.",
                f"Sum `(pref[r] - pref[l]) % {mod_m}` across queries with invariant `acc ≤ qi * {mod_m}`.",
                "Verify both loops and query-bounded postcondition with `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_prefix", "medium", f"Prefix-Sum Modular Range Batch #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Fixed-width W sliding window peak spread (window_max - window_min)
            win_w = rng.randint(3, 7)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000 }}
    ensures {{ result ≤ 1000000 }}"""
            body = f"""{{
    let n = vals.len();
    if n < {win_w} {{
        return 0;
    }}
    let mut best: u64 = 0;
    let mut i: usize = 0;
    while i + {win_w} <= n {{
        let mut lo_v = vals[i];
        let mut hi_v = vals[i];
        let mut off: usize = 1;
        while off < {win_w} {{
            let v = vals[i + off];
            if v < lo_v {{
                lo_v = v;
            }}
            if v > hi_v {{
                hi_v = v;
            }}
            off += 1;
        }}
        let spread = hi_v - lo_v;
        if spread > best {{
            best = spread;
        }}
        i += 1;
    }}
    best
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i + {win_w} ≤ now.n + 1) × (now.best ≤ 1000000);\n"
                "  loop-i-measure = λ now. now.n + 1 - now.i;\n"
                f"  loop-off = λ now. (1 ≤ now.off) × (now.off ≤ {win_w}) × (now.lo_v ≤ now.hi_v) × (now.hi_v ≤ 1000000);\n"
                f"  loop-off-measure = λ now. {win_w} - now.off;",
            )

            def _max_spread(arr: list[int], ww: int = win_w) -> int:
                if len(arr) < ww:
                    return 0
                return max(max(arr[j : j + ww]) - min(arr[j : j + ww]) for j in range(len(arr) - ww + 1))

            sample_lists = [
                [],
                [5, 10],
                [1] * win_w,
                list(range(1, win_w + 4)),
                [100, 10, 50, 90, 20, 80, 30, 70],
                [5, 5, 50, 5, 5, 5, 200, 5],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_max_spread(arr)}" for arr in sample_lists]
            desc = (
                f"Across all contiguous length-`{win_w}` slices inside `vals`, return the largest "
                "peak-to-trough spread `max(window) - min(window)` (or `0` when shorter)."
            )
            plan = [
                f"Return `0` if `n < {win_w}`; slide `i` while `i + {win_w} <= n`.",
                f"Inner loop over `off = 1..{win_w}` tracks `lo_v <= hi_v <= 1_000_000` so `hi_v - lo_v` cannot underflow.",
                "Update `best <= 1_000_000` from each window spread.",
                "Discharge indexing, underflow-freedom, and final bound via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_prefix", "hard", f"Fixed-Window Peak Spread #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_sortpart(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_sortpart_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Stable 3-way pivot partition into Vec<u64>
            p1 = rng.randint(10, 45)
            p2 = p1 + rng.randint(15, 60)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[u64]) -> Vec<u64>
    requires {{ length vals.now ≤ 512 }}
    ensures {{ length result ≡ length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    let mut lo_v: Vec<u64> = Vec::new();
    let mut mid_v: Vec<u64> = Vec::new();
    let mut hi_v: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < n {{
        let v = vals[i];
        if v < {p1} {{
            lo_v.push(v);
        }} else if v <= {p2} {{
            mid_v.push(v);
        }} else {{
            hi_v.push(v);
        }}
        i += 1;
    }}
    let mut m: usize = 0;
    while m < mid_v.len() {{
        lo_v.push(mid_v[m]);
        m += 1;
    }}
    let mut h: usize = 0;
    while h < hi_v.len() {{
        lo_v.push(hi_v[h]);
        h += 1;
    }}
    lo_v
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.lo_v + length now.mid_v + length now.hi_v ≡ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-m = λ now. (now.m ≤ length now.mid_v) × (length now.lo_v + (length now.mid_v - now.m) + length now.hi_v ≡ now.n);\n"
                "  loop-m-measure = λ now. length now.mid_v - now.m;\n"
                "  loop-h = λ now. (now.h ≤ length now.hi_v) × (length now.lo_v + (length now.hi_v - now.h) ≡ now.n);\n"
                "  loop-h-measure = λ now. length now.hi_v - now.h;",
            )

            def _part3(arr: list[int], a1: int = p1, a2: int = p2) -> list[int]:
                return [x for x in arr if x < a1] + [x for x in arr if a1 <= x <= a2] + [x for x in arr if x > a2]

            sample_lists = [
                [],
                [p1],
                [p2 + 5, p1, 0, p2, p1 - 1, p2 + 1],
                [1000, 500, 200],
                [0, 1, 2],
                [p2 + 1, p1 + 1, p1 - 1, p2, 0],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice(_part3(arr))}"
                for arr in sample_lists
            ]
            desc = (
                f"Stably partition `vals` into a `Vec<u64>` grouping values `< {p1}`, "
                f"then values inside `[{p1}, {p2}]`, then values `> {p2}`."
            )
            plan = [
                f"Classify each element of `vals` into three order-preserving vectors `lo_v`, `mid_v`, `hi_v` around pivots `{p1}` and `{p2}`.",
                "Maintain exact conservation `length lo_v + length mid_v + length hi_v ≡ i` in the classification loop.",
                "Append `mid_v` then `hi_v` onto `lo_v`, preserving total remaining count equal to `n`.",
                "Discharge `length result ≡ length vals.now` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_sortpart", "medium", f"Stable Three-Way Partition #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Bounded counting-sort k-th smallest order statistic
            buckets = rng.choice([16, 24, 32, 48, 64])
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[usize], rank: usize) -> usize
    requires shapes {{ (0 < length vals.now) × (length vals.now ≤ 512) × (rank < length vals.now) }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 < {buckets} }}
    ensures {{ result < {buckets} }}"""
            body = f"""{{
    let n = vals.len();
    let mut freq = vec![0usize; {buckets}];
    let mut i: usize = 0;
    while i < n {{
        let v = vals[i];
        freq[v] += 1;
        i += 1;
    }}
    let mut seen: usize = 0;
    let mut b: usize = 0;
    while b < {buckets} {{
        seen += freq[b];
        if seen > rank {{
            return b;
        }}
        b += 1;
    }}
    {buckets - 1}
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ now.n) × (length now.freq ≡ {buckets})\n"
                f"    × ((q : ℕ) → q < {buckets} → get_or now.freq q 0 ≤ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                f"  loop-b = λ now. (now.b ≤ {buckets}) × (now.seen ≤ now.b * now.n);\n"
                f"  loop-b-measure = λ now. {buckets} - now.b;",
            )

            def _kth_small(arr: list[int], rk: int) -> int:
                return sorted(arr)[rk]

            cases = [
                ([5], 0),
                ([9, 1, 5, 3, 7], 0),
                ([9, 1, 5, 3, 7], 2),
                ([9, 1, 5, 3, 7], 4),
                ([4, 4, 2, 2, 0, 0], 3),
                ([buckets - 1, 0, buckets - 1], 2),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}, {rk}) == {_kth_small(arr, rk)}"
                for arr, rk in cases
            ]
            desc = (
                f"Using `{buckets}`-bucket frequency counting over values `< {buckets}`, "
                "determine the `0`-indexed `rank`-th smallest element in `vals`."
            )
            plan = [
                f"Tally frequencies into `freq = vec![0usize; {buckets}]` using `vals[i] < {buckets}`.",
                f"Track `freq[q] ≤ i` so cumulative scan `seen += freq[b]` satisfies `seen ≤ b * n` without overflow.",
                f"Return the first bucket `b < {buckets}` where `seen > rank` (fallback `{buckets - 1}`).",
                "Verify array bounds and `result < {buckets}` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_sortpart", "medium", f"Counting-Bucket Order Statistic #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Pairwise slack-inversion counter (vals[i] > vals[j] + slack)
            slack = rng.randint(1, 20)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> usize
    requires len_bound {{ length vals.now ≤ 256 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000 }}
    ensures {{ result ≤ length vals.now * length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    let mut invs: usize = 0;
    let mut i: usize = 0;
    while i < n {{
        let mut j = i + 1;
        while j < n {{
            if vals[i] > vals[j] + {slack} {{
                invs += 1;
            }}
            j += 1;
        }}
        i += 1;
    }}
    invs
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (now.invs ≤ now.i * now.n);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.i < now.j) × (now.j ≤ now.n) × (now.invs ≤ now.i * now.n + now.j);\n"
                "  loop-j-measure = λ now. now.n - now.j;",
            )

            def _invs(arr: list[int], sl: int = slack) -> int:
                return sum(1 for i in range(len(arr)) for j in range(i + 1, len(arr)) if arr[i] > arr[j] + sl)

            sample_lists = [
                [],
                [10],
                [1, 2, 3, 4],
                [100, 50, 20, 0],
                [slack + 5, 5, slack + 4, 4],
                [30, 30, 10, 10, 0],
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_invs(arr)}" for arr in sample_lists]
            desc = (
                f"Tally index pairs `(lo, hi)` (`lo < hi`) exhibiting a significant drop "
                f"`vals[lo] > vals[hi] + {slack}`."
            )
            plan = [
                "Iterate outer index `i < n` and inner index `j = i + 1 .. n` checking `vals[i] > vals[j] + slack`.",
                "Element cap `1_000_000` guarantees `vals[j] + slack` stays safely within `u64`.",
                "Track `invs ≤ i * n` (outer) and `invs ≤ i * n + j` (inner) with measures `n - i` and `n - j`.",
                "Discharge quadratic count bound using `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_sortpart", "medium", f"Slack-Inversion Pair Counter #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Sorted deduplicated union of two sorted slices with minimum spacing delta
            gap_d = rng.randint(1, 5)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(a: &[u64], b: &[u64]) -> Vec<u64>
    requires shapes {{ (length a.now ≤ 256) × (length b.now ≤ 256) }}
    requires bound_a {{ (i : ℕ) → i < length a.now → get_or a.now i 0 ≤ 100000000 }}
    requires bound_b {{ (i : ℕ) → i < length b.now → get_or b.now i 0 ≤ 100000000 }}
    ensures {{ length result ≤ length a.now + length b.now }}"""
            body = f"""{{
    let na = a.len();
    let nb = b.len();
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    let mut j: usize = 0;
    while i < na || j < nb {{
        let cand = if i < na && (j >= nb || a[i] <= b[j]) {{
            let v = a[i];
            i += 1;
            v
        }} else {{
            let v = b[j];
            j += 1;
            v
        }};
        if out.is_empty() {{
            out.push(cand);
        }} else {{
            let last = out[out.len() - 1];
            if cand >= last + {gap_d} {{
                out.push(cand);
            }}
        }}
    }}
    out
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.na) × (now.j ≤ now.nb) × (length now.out ≤ now.i + now.j)\n"
                "    × ((q : ℕ) → q < length now.out → get_or now.out q 0 ≤ 100000000);\n"
                "  loop-i-measure = λ now. (now.na - now.i) + (now.nb - now.j);",
            )

            def _spaced_union(aa: list[int], bb: list[int], gd: int = gap_d) -> list[int]:
                i = j = 0
                out: list[int] = []
                while i < len(aa) or j < len(bb):
                    if i < len(aa) and (j >= len(bb) or aa[i] <= bb[j]):
                        c = aa[i]
                        i += 1
                    else:
                        c = bb[j]
                        j += 1
                    if not out or c >= out[-1] + gd:
                        out.append(c)
                return out

            cases = [
                ([], []),
                ([1, 2, 10], []),
                ([], [0, 5, 10]),
                ([1, 3, 8, 20], [2, 3, 9, 25]),
                ([5, 5, 5], [5, 5]),
                ([0, 10, 20], [gap_d, 10 + gap_d, 30]),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(aa)}, {_fmt_slice(bb)}).as_slice() == {_fmt_slice(_spaced_union(aa, bb))}"
                for aa, bb in cases
            ]
            desc = (
                f"Merge two ascending slices `a` and `b` into a single `Vec<u64>`, retaining each "
                f"next candidate only if empty or at least `{gap_d}` above the previous retained value."
            )
            plan = [
                "Merge `a` and `b` in ascending order using two cursors `i < na`, `j < nb`.",
                f"Append `cand` only when `out` is empty or `cand >= out.last + {gap_d}`.",
                "Track `length out ≤ i + j` and `out[q] ≤ 100_000_000` (so `last + gap_d` cannot overflow) with measure `(na - i) + (nb - j)`.",
                "Verify termination and merged length bound via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_sortpart", "hard", f"Spaced Sorted Union Merge #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_graph(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_graph_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Dense n x n matrix maximum thresholded weighted out-degree
            min_edge = rng.randint(1, 20)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(adj: &[u64], n: usize) -> u64
    requires shapes {{ (n ≤ 32) × (length adj.now ≡ n * n) }}
    requires elem_bound {{ (i : ℕ) → i < length adj.now → get_or adj.now i 0 ≤ 10000 }}
    ensures {{ result ≤ n * 10000 }}"""
            body = f"""{{
    let mut best: u64 = 0;
    let mut u: usize = 0;
    while u < n {{
        let mut deg: u64 = 0;
        let mut v: usize = 0;
        while v < n {{
            let w = adj[u * n + v];
            if w >= {min_edge} {{
                deg += w;
            }}
            v += 1;
        }}
        if deg > best {{
            best = deg;
        }}
        u += 1;
    }}
    best
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-u = λ now. (now.u ≤ now.args.n) × (now.best ≤ now.args.n * 10000);\n"
                "  loop-u-measure = λ now. now.args.n - now.u;\n"
                "  loop-v = λ now. (now.v ≤ now.args.n) × (now.deg ≤ now.v * 10000);\n"
                "  loop-v-measure = λ now. now.args.n - now.v;",
            )

            def _max_outdeg(mat: list[int], nv: int, me: int = min_edge) -> int:
                best = 0
                for u in range(nv):
                    s = sum(mat[u * nv + v] for v in range(nv) if mat[u * nv + v] >= me)
                    if s > best:
                        best = s
                return best

            cases = [
                ([], 0),
                ([min_edge], 1),
                ([min_edge - 1], 1),
                ([0, min_edge + 5, min_edge, 0], 2),
                ([0, 100, 200, 0, 0, 50, 0, 0, 0], 3),
                ([1, 2, 3, 4, 5, 6, 7, 8, 9], 3),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(mat)}, {nv}) == {_max_outdeg(mat, nv)}"
                for mat, nv in cases
            ]
            desc = (
                f"Over a square `n x n` weight matrix `adj`, compute the peak vertex out-degree summing "
                f"only outgoing edges with weight `>= {min_edge}`."
            )
            plan = [
                f"Scan each vertex row `u < n` and column `v < n`, accumulating `adj[u*n + v]` when `>= {min_edge}`.",
                "Bound `deg ≤ v * 10_000` inside the inner loop and `best ≤ n * 10_000` in the outer loop.",
                "Use `n ≤ 32` and `length adj == n * n` to ensure `u * n + v < length adj`.",
                "Verify matrix indexing and final bound via `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_graph", "medium", f"Dense Graph Heavy Out-Degree #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Dense n x n matrix minimum 2-hop relay path cost (with relay toll)
            toll = rng.randint(1, 50)
            max_2hop = 20000 + toll
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(adj: &[u64], n: usize, src: usize, dst: usize) -> Option<u64>
    requires shapes {{ (1 ≤ n) × (n ≤ 32) × (length adj.now ≡ n * n) × (src < n) × (dst < n) }}
    requires elem_bound {{ (i : ℕ) → i < length adj.now → get_or adj.now i 0 ≤ 10000 }}
    ensures {{ (w : ℕ) → result ≡ Some w → w ≤ {max_2hop} }}"""
            body = f"""{{
    let mut found = false;
    let mut best: u64 = 0;
    let mut mid: usize = 0;
    while mid < n {{
        let w1 = adj[src * n + mid];
        let w2 = adj[mid * n + dst];
        if w1 > 0 && w2 > 0 {{
            let cost = w1 + w2 + {toll};
            if !found || cost < best {{
                best = cost;
                found = true;
            }}
        }}
        mid += 1;
    }}
    if found {{ Some(best) }} else {{ None }}
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-mid = λ now. (now.mid ≤ now.args.n) × (now.best ≤ {max_2hop});\n"
                "  loop-mid-measure = λ now. now.args.n - now.mid;",
            )

            def _best_2hop(mat: list[int], nv: int, s: int, d: int, tl: int = toll) -> str:
                ans = None
                for m in range(nv):
                    w1 = mat[s * nv + m]
                    w2 = mat[m * nv + d]
                    if w1 > 0 and w2 > 0:
                        c = w1 + w2 + tl
                        if ans is None or c < ans:
                            ans = c
                return "None" if ans is None else f"Some({ans})"

            cases = [
                ([0], 1, 0, 0),
                ([5], 1, 0, 0),
                ([0, 4, 0, 0, 0, 6, 0, 0, 0], 3, 0, 2),
                ([0, 10, 2, 0, 0, 1, 0, 3, 0], 3, 0, 1),
                ([0, 5, 1, 0, 0, 10, 0, 2, 0], 3, 0, 2),
                ([0, 1, 0, 0], 2, 0, 1),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(mat)}, {nv}, {s}, {d}) == {_best_2hop(mat, nv, s, d)}"
                for mat, nv, s, d in cases
            ]
            desc = (
                f"Given dense `n x n` directed weights `adj` (`0` means absent), locate the cheapest "
                f"two-hop route `src -> mid -> dst` adding relay fee `{toll}`, returning `Some(cost)` or `None`."
            )
            plan = [
                f"Enumerate every intermediate relay `mid < n`, checking both `adj[src*n + mid] > 0` and `adj[mid*n + dst] > 0`.",
                f"Compute `cost = w1 + w2 + {toll} ≤ {max_2hop}` and track the smallest valid candidate with boolean flag `found`.",
                f"Maintain `(mid ≤ n) × (best ≤ {max_2hop})` with measure `n - mid`.",
                "Verify 2D indices and `Some` upper bound with `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_graph", "medium", f"Dense Two-Hop Relay Path #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Dense n x n binary adjacency BFS reachable count (thresholded edge weight)
            min_b = rng.randint(1, 5)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(adj: &[u8], n: usize, src: usize) -> usize
    requires {{ (1 ≤ n) × (n ≤ 32) × (length adj.now ≡ n * n) × (src < n) }}
    ensures {{ (1 ≤ result) × (result ≤ n) }}"""
            body = f"""{{
    let mut vis = vec![false; n];
    let mut queue: Vec<usize> = Vec::new();
    vis[src] = true;
    queue.push(src);
    let mut head: usize = 0;
    while head < queue.len() && head < n {{
        let cur = queue[head];
        head += 1;
        let mut nxt: usize = 0;
        while nxt < n {{
            if !vis[nxt] && adj[cur * n + nxt] >= {min_b} && queue.len() < n {{
                vis[nxt] = true;
                queue.push(nxt);
            }}
            nxt += 1;
        }}
    }}
    queue.len()
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-head = λ now. (now.head ≤ now.args.n) × (1 ≤ length now.queue) × (length now.queue ≤ now.args.n)\n"
                "    × (length now.vis ≡ now.args.n) × ((q : ℕ) → q < length now.queue → get_or now.queue q 0 < now.args.n);\n"
                "  loop-head-measure = λ now. now.args.n - now.head;\n"
                "  loop-nxt = λ now. (now.nxt ≤ now.args.n) × (1 ≤ length now.queue) × (length now.queue ≤ now.args.n)\n"
                "    × (length now.vis ≡ now.args.n) × ((q : ℕ) → q < length now.queue → get_or now.queue q 0 < now.args.n);\n"
                "  loop-nxt-measure = λ now. now.args.n - now.nxt;",
            )

            def _bfs_cnt(mat: list[int], nv: int, s: int, mb: int = min_b) -> int:
                vis = [False] * nv
                q = [s]
                vis[s] = True
                h = 0
                while h < len(q):
                    u = q[h]
                    h += 1
                    for v in range(nv):
                        if not vis[v] and mat[u * nv + v] >= mb:
                            vis[v] = True
                            q.append(v)
                return len(q)

            mb = min_b
            cases = [
                ([0], 1, 0),
                ([0, mb, 0, 0], 2, 0),
                ([0, mb, 0, 0], 2, 1),
                ([0, mb, 0, 0, 0, mb, mb, 0, 0], 3, 0),
                ([0, mb - 1, mb, 0, 0, 0, 0, mb, 0], 3, 0),
                ([0, mb, 0, 0, 0, 0, 0, 0, 0, 0, 0, mb, 0, 0, 0, 0], 4, 0),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(mat)}, {nv}, {s}) == {_bfs_cnt(mat, nv, s)}"
                for mat, nv, s in cases
            ]
            desc = (
                f"Run breadth-first exploration from `src` over `n x n` byte matrix `adj` traversing "
                f"directed edges `>= {min_b}`, returning total reachable vertex count."
            )
            plan = [
                "Initialize `vis[src] = true`, `queue = [src]`, and BFS cursor `head = 0`.",
                f"Dequeue `cur = queue[head]`, scan neighbors `nxt < n`, and enqueue unvisited neighbors with `adj[cur*n + nxt] >= {min_b}`.",
                "Maintain `1 ≤ length queue ≤ n`, `length vis ≡ n`, and every queued vertex `< n` with measures `n - head` and `n - nxt`.",
                "Verify 2D bounds and `1 ≤ result ≤ n` via `MUL_ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_graph", "hard", f"Dense Threshold BFS Reachability #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Bounded K-hop edge-list shortest walk relaxation (rolling prev/curr dist)
            hops = rng.randint(2, 5)
            max_d = hops * 10000
            inf_v = max_d + 1
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(n: usize, edges: &[(usize, usize, u64)], src: usize, dst: usize) -> Option<u64>
    requires shapes {{ (1 ≤ n) × (n ≤ 32) × (length edges.now ≤ 128) × (src < n) × (dst < n) }}
    requires valid_edges {{ (i : ℕ) → i < length edges.now → ((get_or edges.now i (0, 0, 0)).0 < n) × ((get_or edges.now i (0, 0, 0)).1 < n) × ((get_or edges.now i (0, 0, 0)).2 ≤ 10000) }}
    ensures {{ (d : ℕ) → result ≡ Some d → d ≤ {max_d} }}"""
            body = f"""{{
    let inf: u64 = {inf_v};
    let mut prev = vec![inf; n];
    prev[src] = 0;
    let mut step: usize = 0;
    while step < {hops} {{
        let mut curr = vec![inf; n];
        let mut cp: usize = 0;
        while cp < n {{
            curr[cp] = prev[cp];
            cp += 1;
        }}
        let mut ei: usize = 0;
        while ei < edges.len() {{
            let (u, v, w) = edges[ei];
            if prev[u] < inf {{
                let cand = prev[u] + w;
                if cand < curr[v] {{
                    curr[v] = cand;
                }}
            }}
            ei += 1;
        }}
        prev = curr;
        step += 1;
    }}
    if prev[dst] >= inf {{
        None
    }} else {{
        Some(prev[dst])
    }}
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-step = λ now. (now.step ≤ {hops}) × (length now.prev ≡ now.args.n)\n"
                f"    × ((q : ℕ) → q < now.args.n → get_or now.prev q 0 ≤ {inf_v});\n"
                f"  loop-step-measure = λ now. {hops} - now.step;\n"
                f"  loop-cp = λ now. (now.cp ≤ now.args.n) × (length now.prev ≡ now.args.n) × (length now.curr ≡ now.args.n)\n"
                f"    × ((q : ℕ) → q < now.args.n → get_or now.prev q 0 ≤ {inf_v})\n"
                f"    × ((q : ℕ) → q < now.args.n → get_or now.curr q 0 ≤ {inf_v});\n"
                "  loop-cp-measure = λ now. now.args.n - now.cp;\n"
                f"  loop-ei = λ now. (now.ei ≤ length now.edges.now) × (length now.prev ≡ now.args.n) × (length now.curr ≡ now.args.n)\n"
                f"    × ((q : ℕ) → q < now.args.n → get_or now.prev q 0 ≤ {inf_v})\n"
                f"    × ((q : ℕ) → q < now.args.n → get_or now.curr q 0 ≤ {inf_v});\n"
                "  loop-ei-measure = λ now. length now.edges - now.ei;",
            )

            def _khop(nv: int, ed: list[tuple[int, int, int]], s: int, d: int, hp: int = hops) -> str:
                inf = hp * 10000 + 1
                prev = [inf] * nv
                prev[s] = 0
                for _ in range(hp):
                    curr = list(prev)
                    for u, v, w in ed:
                        if prev[u] < inf and prev[u] + w < curr[v]:
                            curr[v] = prev[u] + w
                    prev = curr
                return "None" if prev[d] >= inf else f"Some({prev[d]})"

            cases = [
                (1, [], 0, 0),
                (3, [(0, 1, 5), (1, 2, 7)], 0, 2),
                (4, [(0, 1, 2), (1, 2, 2), (2, 3, 2), (0, 3, 50)], 0, 3),
                (3, [(0, 1, 4)], 0, 2),
                (4, [(0, 1, 3), (0, 2, 10), (1, 2, 4), (2, 3, 5)], 0, 3),
                (2, [(0, 1, 9), (0, 1, 3)], 0, 1),
            ]
            checks = [
                f"solution::{slug}({nv}, {_fmt_triples(ed)}, {s}, {d}) == {_khop(nv, ed, s, d)}"
                for nv, ed, s, d in cases
            ]
            desc = (
                f"Relax directed edge list `edges` for exactly `{hops}` Bellman-style rounds using rolling "
                "distance arrays to find the minimum-weight walk from `src` to `dst` using at most "
                f"`{hops}` edges."
            )
            plan = [
                f"Set sentinel `inf = {inf_v}` with `prev[src] = 0` and execute `{hops}` relaxation rounds.",
                "Copy `prev` into `curr` each round, then relax `(u, v, w)` strictly from `prev[u]` into `curr[v]`.",
                f"Keep every distance entry `≤ {inf_v}` so `prev[u] + w` cannot overflow and any `Some(d)` satisfies `d ≤ {max_d}`.",
                "Verify all three loops cleanly with `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_graph", "hard", f"Bounded K-Hop Walk Relaxation #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def _build_rl2_codec(rng: random.Random, start_idx: int) -> list[RattleTrainV2Task]:
    tasks: list[RattleTrainV2Task] = []
    idx = start_idx
    for k in range(1, 29):
        slug = f"rl2_codec_op_{k:02d}"
        variant = (k - 1) % 4
        if variant == 0:
            # Variant A: Salted Fletcher-16 style dual modular checksum
            mod_m = rng.choice([223, 227, 229, 233, 239, 241, 251])
            salt = rng.randint(1, 37)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(data: &[u8]) -> u32
    requires {{ length data.now ≤ 1024 }}
    ensures {{ result < 65536 }}"""
            body = f"""{{
    let mut s1: u32 = {salt} % {mod_m};
    let mut s2: u32 = 0;
    let mut i: usize = 0;
    while i < data.len() {{
        s1 = (s1 + (data[i] as u32)) % {mod_m};
        s2 = (s2 + s1) % {mod_m};
        i += 1;
    }}
    s2 * 256 + s1
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ length now.data.now) × (now.s1 < {mod_m}) × (now.s2 < {mod_m});\n"
                "  loop-i-measure = λ now. length now.data - now.i;",
            )

            def _fletcher(bs: bytes, mm: int = mod_m, sl: int = salt) -> int:
                s1 = sl % mm
                s2 = 0
                for b in bs:
                    s1 = (s1 + b) % mm
                    s2 = (s2 + s1) % mm
                return s2 * 256 + s1

            test_inputs = [b"", b"a", b"abc", b"rattle", b"0123456789", b"\xff\xff\x01"]
            checks = [
                f"solution::{slug}({_fmt_slice(list(bs))}) == {_fletcher(bs)}"
                for bs in test_inputs
            ]
            desc = (
                f"Compute a 16-bit dual-accumulator checksum over `data` with modulus `{mod_m}` "
                f"and initial seed `s1 = {salt} % {mod_m}`, returning `s2 * 256 + s1`."
            )
            plan = [
                f"Initialize `s1 = {salt} % {mod_m}`, `s2 = 0` and fold every byte `data[i]` modulo `{mod_m}`.",
                f"Keep `s1 < {mod_m} < 256` and `s2 < {mod_m} < 256` in `loop-i` so additions never overflow and `s2 * 256 + s1 < 65536`.",
                "Use decreasing measure `length now.data - now.i`.",
                "Verify automatically with `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_codec", "medium", f"Dual-Sum Byte Checksum #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 1:
            # Variant B: Reversible delta-XOR byte encoder
            mask = rng.randint(0x11, 0xEE)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(data: &[u8]) -> Vec<u8>
    requires {{ length data.now ≤ 512 }}
    ensures {{ length result ≡ length data.now }}"""
            body = f"""{{
    let n = data.len();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let mut prev: u8 = 0;
    let mut i: usize = 0;
    while i < n {{
        let cur = data[i];
        let delta = cur.wrapping_sub(prev);
        out.push(delta ^ {mask});
        prev = cur;
        i += 1;
    }}
    out
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.out ≡ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )

            def _delta_enc(bs: list[int], mk: int = mask) -> list[int]:
                prev = 0
                out = []
                for b in bs:
                    out.append(((b - prev) & 0xFF) ^ mk)
                    prev = b
                return out

            cases = [
                [],
                [0],
                [10, 15, 12, 255, 0],
                [1, 1, 1, 1],
                [0xAA, 0x55, 0xFF, 0x00],
                [42, 100, 200],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice(_delta_enc(arr))}"
                for arr in cases
            ]
            desc = (
                f"Encode byte buffer `data` via sequential wrapping delta followed by XOR mask `0x{mask:02X}`, "
                "emitting a same-length `Vec<u8>`."
            )
            plan = [
                "Pre-allocate `out` of capacity `n` and track previous raw byte `prev = 0`.",
                f"For each `i < n`, compute `cur.wrapping_sub(prev) ^ {mask}`, push onto `out`, and update `prev = cur`.",
                "Maintain `(i ≤ n) × (length out ≡ i)` with decreasing measure `n - i`.",
                "Verify exact length preservation via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_codec", "medium", f"Delta-XOR Stream Encoder #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        elif variant == 2:
            # Variant C: Nibble-pair byte packer ((n + 1) / 2 output bytes)
            pad_nib = rng.randint(0, 15)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(data: &[u8]) -> Vec<u8>
    requires {{ length data.now ≤ 512 }}
    ensures {{ length result ≡ (length data.now + 1) / 2 }}"""
            body = f"""{{
    let n = data.len();
    let pairs = n / 2;
    let mut out: Vec<u8> = Vec::with_capacity((n + 1) / 2);
    let mut p: usize = 0;
    while p < pairs {{
        let hi = data[2 * p] & 0x0F;
        let lo = data[2 * p + 1] & 0x0F;
        out.push((hi << 4) | lo);
        p += 1;
    }}
    if n % 2 == 1 {{
        let hi = data[n - 1] & 0x0F;
        out.push((hi << 4) | {pad_nib});
    }}
    out
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-p = λ now. (now.p ≤ now.pairs) × (length now.out ≡ now.p);\n"
                "  loop-p-measure = λ now. now.pairs - now.p;",
            )

            def _nib_pack(arr: list[int], pn: int = pad_nib) -> list[int]:
                out = []
                for p in range(len(arr) // 2):
                    out.append(((arr[2 * p] & 0x0F) << 4) | (arr[2 * p + 1] & 0x0F))
                if len(arr) % 2 == 1:
                    out.append(((arr[-1] & 0x0F) << 4) | pn)
                return out

            cases = [
                [],
                [0x05],
                [0x0A, 0x0B],
                [0x11, 0x22, 0x33],
                [0xFF, 0x00, 0xAB, 0xCD],
                [0x01, 0x02, 0x03, 0x04, 0x05],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice(_nib_pack(arr))}"
                for arr in cases
            ]
            desc = (
                f"Pack the low 4-bit nibbles of adjacent byte pairs in `data` into `(hi << 4) | lo` bytes, "
                f"padding an odd trailing nibble with low nibble `0x{pad_nib:X}`."
            )
            plan = [
                "Split into `pairs = n / 2` full pairs plus an optional trailing odd byte.",
                "Loop `p < pairs` reading `data[2*p]` and `data[2*p + 1]` safely (`2*p + 1 < n`) with `length out ≡ p`.",
                f"If `n % 2 == 1`, pack `data[n - 1] & 0x0F` with low pad `{pad_nib}`, yielding length `(n + 1) / 2`.",
                "Verify exact packed length postcondition via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_codec", "medium", f"Nibble-Pair Stream Packer #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        else:
            # Variant D: Deterministic TLV frame stream parser & tag-filtered payload aggregator
            target_tag = 0x20 + (k % 25)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(buf: &[u8]) -> Option<u64>
    requires {{ length buf.now ≤ 512 }}
    ensures {{ (s : ℕ) → result ≡ Some s → s ≤ length buf.now * 255 }}"""
            body = f"""{{
    let n = buf.len();
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < n {{
        if i + 2 > n {{
            return None;
        }}
        let tag = buf[i];
        let flen = buf[i + 1] as usize;
        if i + 2 + flen > n {{
            return None;
        }}
        if tag == {target_tag} {{
            let mut j: usize = 0;
            while j < flen {{
                acc += buf[i + 2 + j] as u64;
                j += 1;
            }}
        }}
        i += 2 + flen;
    }}
    Some(acc)
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (now.acc ≤ now.i * 255);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.flen) × (now.acc ≤ (now.i + 2 + now.j) * 255);\n"
                "  loop-j-measure = λ now. now.flen - now.j;",
            )

            def _tlv_sum(arr: list[int], tg: int = target_tag) -> str:
                i = 0
                acc = 0
                n = len(arr)
                while i < n:
                    if i + 2 > n:
                        return "None"
                    tag = arr[i]
                    fl = arr[i + 1]
                    if i + 2 + fl > n:
                        return "None"
                    if tag == tg:
                        acc += sum(arr[i + 2 : i + 2 + fl])
                    i += 2 + fl
                return f"Some({acc})"

            tt = target_tag
            other = tt ^ 1
            cases = [
                [],
                [tt],
                [tt, 0],
                [tt, 3, 10, 20, 30],
                [tt, 3, 10, 20],
                [other, 2, 99, 99, tt, 2, 5, 7, tt, 1, 8],
                [other, 1, 50, tt, 0],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}) == {_tlv_sum(arr)}"
                for arr in cases
            ]
            desc = (
                f"Parse concatenated `[tag, len, payload...]` TLV frames from `buf`, returning `None` on "
                f"truncation or `Some(sum)` totaling payload bytes inside frames tagged `0x{target_tag:02X}`."
            )
            plan = [
                "Scan frames with cursor `i < n`, rejecting truncated headers (`i + 2 > n`) or payloads (`i + 2 + flen > n`) with `None`.",
                f"When `tag == 0x{target_tag:02X}`, sum the `flen` payload bytes in inner loop `j < flen`.",
                "Maintain `acc ≤ i * 255` (outer) and `acc ≤ (i + 2 + j) * 255` (inner), advancing `i += 2 + flen`.",
                "Verify termination, safe indexing, and `Some(s) → s ≤ n * 255` via `ELEMENTS_PROOFS_LIB`.",
            ]
            tasks.append(
                _mk_task(
                    idx, slug, "rl2_codec", "hard", f"TLV Frame Payload Aggregator #{k}",
                    desc, header, body, checks, plan, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB,
                )
            )
        idx += 1
    return tasks


def build_rattle_train_v2(seed: int = 20261220) -> list[RattleTrainV2Task]:
    """Build all 560 tasks (20 families x 28 tasks) with clean `sft_algo` vs `grpo_unseen` split."""
    rng = random.Random(seed)
    tasks: list[RattleTrainV2Task] = []

    # 1. Import all 280 proven v1 tasks (10 families x 28) with v2 IDs, split tags, and gold reasoning plans
    v1_problems = build_rattle_train_rl()
    idx = 1
    for p in v1_problems:
        fam = p.category
        if fam not in FAMILY_TO_SPLIT:
            raise ValueError(f"Unexpected v1 family: {fam}")
        v2_prob = RattleProblem(
            id=f"rattle_v2_{idx:03d}",
            slug=p.slug,
            difficulty=p.difficulty,
            category=fam,
            title=p.title,
            description=p.description,
            signature_and_contract=p.signature_and_contract,
            specs_antt=p.specs_antt,
            hidden_tests_rt=p.hidden_tests_rt,
            reference_solution_rt=p.reference_solution_rt,
            reference_invariants_antt=p.reference_invariants_antt,
            reference_proofs_antt=p.reference_proofs_antt,
        )
        tasks.append(
            RattleTrainV2Task(
                problem=v2_prob,
                family=fam,
                split=FAMILY_TO_SPLIT[fam],
                gold_reasoning_plan=_v1_reasoning_plan(p),
            )
        )
        idx += 1

    # 2. Append all 10 brand-new algorithmic families (280 tasks = 10 x 28)
    builders = [
        _build_rl2_bsearch,
        _build_rl2_twoptr,
        _build_rl2_dp1d,
        _build_rl2_dp2d_roll,
        _build_rl2_stack,
        _build_rl2_greedy,
        _build_rl2_prefix,
        _build_rl2_sortpart,
        _build_rl2_graph,
        _build_rl2_codec,
    ]
    for fn in builders:
        batch = fn(rng, idx)
        assert len(batch) == 28, f"{fn.__name__} returned {len(batch)} tasks, expected 28"
        tasks.extend(batch)
        idx += len(batch)

    assert len(tasks) == 560, f"Expected 560 total tasks, got {len(tasks)}"
    return tasks


def _extract_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_fn_sig(header: str) -> str:
    m = re.search(r"pub\s+fn\s+[^{]+", header)
    return re.sub(r"\s+", " ", m.group(0)).strip() if m else header.strip()


def _extract_description_from_eval_record(rec: dict[str, Any]) -> str:
    if rec.get("description"):
        return str(rec["description"])
    prompt = str(rec.get("prompt", ""))
    # Format from make_prompt: "## Title (Diff)\n\n<description>\n\n### Required..."
    parts = prompt.split("### Required Rattle Signature", 1)[0].strip().split("\n\n", 1)
    return parts[1].strip() if len(parts) > 1 else prompt


def audit_disjointness_v2(
    train_tasks: list[RattleTrainV2Task],
    eval_jsonl_path: Path = DEFAULT_EVAL_JSONL,
    ngram_size: int = 5,
) -> dict[str, Any]:
    """Verify strict 0% overlap with Rattle-100 AND 0% overlap between sft_algo & grpo_unseen."""
    # Load eval problems from BOTH build_rattle100() and data/rattle100_eval.jsonl (if present)
    eval_probs = build_rattle100()
    eval_slugs = {p.slug for p in eval_probs}
    eval_sigs = {_extract_fn_sig(p.signature_and_contract) for p in eval_probs}
    eval_ngrams: set[tuple[str, ...]] = set()
    for p in eval_probs:
        eval_ngrams |= _extract_ngrams(p.description, ngram_size)

    eval_jsonl_count = 0
    if eval_jsonl_path.exists():
        eval_rows = [
            json.loads(ln)
            for ln in eval_jsonl_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        eval_jsonl_count = len(eval_rows)
        for r in eval_rows:
            eval_slugs.add(r["slug"])
            eval_sigs.add(_extract_fn_sig(r["signature_and_contract"]))
            eval_ngrams |= _extract_ngrams(_extract_description_from_eval_record(r), ngram_size)

    train_slugs = {t.problem.slug for t in train_tasks}
    train_sigs = {_extract_fn_sig(t.problem.signature_and_contract) for t in train_tasks}

    slug_overlap = sorted(eval_slugs & train_slugs)
    sig_overlap = sorted(eval_sigs & train_sigs)

    ngram_hits: list[dict[str, Any]] = []
    for t in train_tasks:
        shared = _extract_ngrams(t.problem.description, ngram_size) & eval_ngrams
        if shared:
            ngram_hits.append(
                {
                    "slug": t.problem.slug,
                    "family": t.family,
                    "shared_5grams": [" ".join(g) for g in sorted(shared)[:5]],
                }
            )

    # Split disjointness (sft_algo vs grpo_unseen)
    sft_tasks = [t for t in train_tasks if t.split == "sft_algo"]
    grpo_tasks = [t for t in train_tasks if t.split == "grpo_unseen"]
    split_family_overlap = sorted({t.family for t in sft_tasks} & {t.family for t in grpo_tasks})
    split_slug_overlap = sorted({t.problem.slug for t in sft_tasks} & {t.problem.slug for t in grpo_tasks})
    split_sig_overlap = sorted(
        {_extract_fn_sig(t.problem.signature_and_contract) for t in sft_tasks}
        & {_extract_fn_sig(t.problem.signature_and_contract) for t in grpo_tasks}
    )

    # Trivial top-contract check (`⊤` anywhere in signature_and_contract)
    trivial_top_slugs = [
        t.problem.slug for t in train_tasks if "⊤" in t.problem.signature_and_contract
    ]

    is_disjoint = (
        len(slug_overlap) == 0
        and len(sig_overlap) == 0
        and len(ngram_hits) == 0
        and len(split_family_overlap) == 0
        and len(split_slug_overlap) == 0
        and len(split_sig_overlap) == 0
        and len(trivial_top_slugs) == 0
    )

    return {
        "train_count": len(train_tasks),
        "sft_algo_count": len(sft_tasks),
        "grpo_unseen_count": len(grpo_tasks),
        "eval_count": len(eval_probs),
        "eval_jsonl_count": eval_jsonl_count,
        "slug_overlap": slug_overlap,
        "signature_overlap": sig_overlap,
        "description_5gram_overlap_count": len(ngram_hits),
        "description_5gram_samples": ngram_hits[:10],
        "split_family_overlap": split_family_overlap,
        "split_slug_overlap": split_slug_overlap,
        "split_signature_overlap": split_sig_overlap,
        "trivial_top_contract_slugs": trivial_top_slugs,
        "is_strictly_disjoint": is_disjoint,
    }


def emit_rattle_train_v2(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    eval_jsonl_path: Path = DEFAULT_EVAL_JSONL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tasks = build_rattle_train_v2()
    audit = audit_disjointness_v2(tasks, eval_jsonl_path=eval_jsonl_path)
    if not audit["is_strictly_disjoint"]:
        raise RuntimeError(f"Rattle-Train-v2 disjointness audit FAILED:\n{json.dumps(audit, indent=2)}")

    records = [t.to_record() for t in tasks]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate data/rattle_train_v2.jsonl (20 families x 28 = 560 tasks)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    records, audit = emit_rattle_train_v2(args.output)
    print(f"Wrote {len(records)} Rattle-Train-v2 tasks to {args.output}")
    print(f"Disjointness audit: {json.dumps(audit, indent=2)}")


if __name__ == "__main__":
    main()
