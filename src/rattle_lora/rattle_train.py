"""Generate Rattle-Train-RL: 280 strictly disjoint procedural & algorithmic Rattle tasks for GRPO RL.

All 280 tasks span 10 families (28 tasks each) and are audited for 0% overlap
with Rattle-100 (slugs, function signatures, and core prompt n-grams).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .problems import (
    BITS_PROOFS_LIB,
    DEFAULT_PROOFS_LIB,
    ELEMENTS_PROOFS_LIB,
    RattleProblem,
    make_hidden_test_main,
    make_invariants_file,
    make_specs_file,
)
from .rattle100 import build_rattle100

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "rattle_train_rl.jsonl"


def _t(
    idx: int,
    slug: str,
    family: str,
    difficulty: str,
    title: str,
    description: str,
    header: str,
    body: str,
    checks: list[str],
    specs_antt: str = "",
    invariants_antt: str = "",
    proofs_antt: str = DEFAULT_PROOFS_LIB,
) -> RattleProblem:
    ref_rt = f"{header.strip()}\n{body.strip()}\n"
    return RattleProblem(
        id=f"rattle_rl_{idx:03d}",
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


def _fmt_slice(vals: list[int]) -> str:
    return "&[" + ", ".join(str(v) for v in vals) + "]"


def build_rattle_train_rl(seed: int = 20260417) -> list[RattleProblem]:
    rng = random.Random(seed)
    tasks: list[RattleProblem] = []
    idx = 1

    # Family 1 (28): Affine & Weighted Blend Arithmetic (rl_affine_01..28)
    for k in range(1, 29):
        a = rng.randint(2, 19)
        b = rng.randint(1, 97)
        m = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 53, 61, 97, 101])
        slug = f"rl_affine_eval_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(x: u64) -> u64
    requires {{ x ≤ 1000000 }}
    ensures {{ result ≡ ({a} * x + {b}) % {m} }}"""
            body = f"""{{
    ({a} * x + {b}) % {m}
}}"""
            test_xs = [0, 1, 2, 7, 42, 1000, 999999]
            checks = [f"solution::{slug}({x}) == {(a * x + b) % m}" for x in test_xs]
            desc = f"Compute `({a} * x + {b}) % {m}` for bounded `x <= 1_000_000` without overflow."
        else:
            w1 = rng.randint(1, 9)
            w2 = rng.randint(1, 9)
            denom = w1 + w2
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(x: u64, y: u64) -> u64
    requires {{ (x ≤ 10000000) × (y ≤ 10000000) }}
    ensures {{ result ≡ ({w1} * x + {w2} * y) / {denom} }}"""
            body = f"""{{
    ({w1} * x + {w2} * y) / {denom}
}}"""
            pairs = [(0, 0), (10, 20), (100, 0), (0, 100), (77, 33), (12345, 67890), (10000000, 10000000)]
            checks = [f"solution::{slug}({x}, {y}) == {(w1 * x + w2 * y) // denom}" for x, y in pairs]
            desc = f"Compute the integer weighted average `({w1} * x + {w2} * y) / {denom}` for `x, y <= 10_000_000`."
        tasks.append(_t(idx, slug, "rl_affine", "easy", f"Affine Arithmetic #{k}", desc, header, body, checks))
        idx += 1

    # Family 2 (28): Quadratic & Cubic Polynomial Evaluation (rl_poly_01..28)
    for k in range(1, 29):
        c2 = rng.randint(1, 11)
        c1 = rng.randint(0, 25)
        c0 = rng.randint(1, 50)
        slug = f"rl_poly_eval_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(x: u64) -> u64
    requires {{ x ≤ 10000 }}
    ensures {{ result ≡ {c2} * x * x + {c1} * x + {c0} }}"""
            body = f"""{{
    {c2} * x * x + {c1} * x + {c0}
}}"""
            xs = [0, 1, 2, 5, 13, 100, 10000]
            checks = [f"solution::{slug}({x}) == {c2 * x * x + c1 * x + c0}" for x in xs]
            desc = f"Evaluate the quadratic polynomial `{c2} * x^2 + {c1} * x + {c0}` for `x <= 10_000`."
        else:
            c3 = rng.randint(1, 5)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(x: u64) -> u64
    requires {{ x ≤ 500 }}
    ensures {{ result ≡ {c3} * x * x * x + {c2} * x * x + {c1} * x + {c0} }}"""
            body = f"""{{
    (({c3} * x + {c2}) * x + {c1}) * x + {c0}
}}"""
            xs = [0, 1, 2, 4, 10, 50, 500]
            checks = [f"solution::{slug}({x}) == {c3 * x**3 + c2 * x**2 + c1 * x + c0}" for x in xs]
            desc = f"Evaluate the cubic polynomial `{c3} * x^3 + {c2} * x^2 + {c1} * x + {c0}` via Horner's form for `x <= 500`."
        tasks.append(_t(idx, slug, "rl_poly", "easy", f"Polynomial Evaluation #{k}", desc, header, body, checks))
        idx += 1

    # Family 3 (28): Bitfield Extraction & Packing (rl_bitfield_01..28)
    for k in range(1, 29):
        shift = rng.randint(1, 24)
        width = rng.randint(3, 10)
        mask = (1 << width) - 1
        slug = f"rl_bitfield_op_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(word: u64) -> u64
    ensures {{ result ≤ {mask} }}"""
            body = f"""{{
    (word >> {shift}) & {mask}
}}"""
            ws = [0, mask << shift, (mask << shift) | 0xFFFF_FFFF_0000_0001, 0x1234_5678_9ABC_DEF0, 0xAAAA_AAAA_AAAA_AAAA, (1 << 63) - 1]
            checks = [f"solution::{slug}({w}) == {(w >> shift) & mask}" for w in ws]
            desc = f"Extract the {width}-bit unsigned field starting at bit offset `{shift}` from `word`."
        else:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(word: u64, field: u64) -> u64
    requires {{ field ≤ {mask} }}
    ensures {{ (result / 2 ^ {shift}) % 2 ^ {width} ≡ field }}"""
            body = f"""{{
    let old_field: u64 = (word >> {shift}) % {1 << width};
    (word - old_field * {1 << shift}) + field * {1 << shift}
}}"""
            clear_mask = ((1 << 64) - 1) ^ (mask << shift)
            cases = [
                (0, 0),
                (0, mask),
                (0xFFFF_FFFF_FFFF_FFFF, 0),
                (0x1234_5678_9ABC_DEF0, mask // 2),
                (0x5555_5555_5555_5555, 3 % (mask + 1)),
                (0xAAAA_AAAA_AAAA_AAAA, mask),
            ]
            checks = [f"solution::{slug}({w}, {f}) == {(w & clear_mask) | (f << shift)}" for w, f in cases]
            desc = f"Replace bits `{shift}..{shift + width}` of `word` with `field` (`field <= {mask}`) while preserving all other bits."
        tasks.append(
            _t(
                idx,
                slug,
                "rl_bitfield",
                "easy",
                f"Bitfield Manipulation #{k}",
                desc,
                header,
                body,
                checks,
                proofs_antt=DEFAULT_PROOFS_LIB if k % 2 == 1 else BITS_PROOFS_LIB,
            )
        )
        idx += 1

    # Family 4 (28): Parameterized Slice Filtering & Counting with Specs (rl_filter_01..28)
    for k in range(1, 29):
        lo = rng.randint(5, 40)
        hi = lo + rng.randint(15, 80)
        div = rng.choice([3, 4, 5, 6, 7, 8, 9, 11])
        rem = rng.randint(0, div - 1)
        slug = f"rl_filter_slice_{k:02d}"
        if k % 2 == 1:
            spec_fn = f"in_band_{k:02d}"
            specs_antt = make_specs_file(
                f"abbrev pub {spec_fn} : List ℕ → ℕ\n"
                f"{spec_fn} [] = 0\n"
                f"{spec_fn} (x ∷ rest) = cond (leb {lo} x && leb x {hi}) 1 0 + {spec_fn} rest"
            )
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[u64]) -> usize
    ensures {{ result ≡ specs.{spec_fn} vals.now }}"""
            body = f"""{{
    let mut cnt: usize = 0;
    for &v in vals {{
        if v >= {lo} && v <= {hi} {{
            cnt += 1;
        }}
    }}
    cnt
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-v = λ now. (now.cnt + {spec_fn} now.v-iterator ≡ {spec_fn} now.vals.now) × (now.cnt + length now.v-iterator ≤ length now.vals.now);",
                extra_imports=f"from Rattle.solution.specs use {spec_fn}",
            )
            sample_lists = [
                [],
                [lo],
                [hi],
                [lo - 1, lo, (lo + hi) // 2, hi, hi + 1],
                [0, 1, 2, 1000],
                [lo, lo, hi, hi, lo + 1],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}) == {sum(1 for x in arr if lo <= x <= hi)}"
                for arr in sample_lists
            ]
            desc = f"Count how many elements in `vals` fall inside the closed interval `[{lo}, {hi}]`."
        else:
            spec_fn = f"keep_mod_{k:02d}"
            specs_antt = make_specs_file(
                f"abbrev pub {spec_fn} : List ℕ → List ℕ\n"
                f"{spec_fn} [] = []\n"
                f"{spec_fn} (x ∷ rest) = cond (eqb (x % {div}) {rem}) [ x ] [] ++ {spec_fn} rest"
            )
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[u64]) -> Vec<u64>
    ensures {{ result ≡ specs.{spec_fn} vals.now }}"""
            body = f"""{{
    let mut kept: Vec<u64> = Vec::new();
    for &v in vals {{
        if v % {div} == {rem} {{
            kept.push(v);
        }}
    }}
    kept
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-v = λ now. now.kept ++ {spec_fn} now.v-iterator ≡ {spec_fn} now.vals.now;",
                extra_imports=f"from Rattle.solution.specs use {spec_fn}",
            )
            sample_lists = [
                [],
                [rem],
                [rem + 1],
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                [rem, div + rem, 2 * div + rem, 2 * div + rem + 1],
                [100, 101, 102, 103, 104],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice([x for x in arr if x % div == rem])}"
                for arr in sample_lists
            ]
            desc = f"Collect into a `Vec<u64>` (preserving order) all elements `v` in `vals` satisfying `v % {div} == {rem}`."
        tasks.append(
            _t(
                idx,
                slug,
                "rl_filter",
                "easy",
                f"Slice Filter/Count #{k}",
                desc,
                header,
                body,
                checks,
                specs_antt=specs_antt,
                invariants_antt=inv,
                proofs_antt=DEFAULT_PROOFS_LIB if k % 2 == 1 else ELEMENTS_PROOFS_LIB,
            )
        )
        idx += 1

    # Family 5 (28): Weighted & Capped Slice Folds (rl_fold_01..28)
    for k in range(1, 29):
        mult = rng.randint(2, 9)
        bias = rng.randint(1, 20)
        cap_val = rng.randint(50, 500)
        slug = f"rl_fold_acc_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 100000 }}
    ensures {{ result ≤ length vals.now * ({mult} * 100000 + {bias}) }}"""
            body = f"""{{
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < vals.len() {{
        acc += {mult} * vals[i] + {bias};
        i += 1;
    }}
    acc
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ length now.vals.now) × (now.acc ≤ now.i * ({mult} * 100000 + {bias}));\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )
            sample_lists = [[], [0], [1, 2, 3], [10, 20, 30, 40], [100, 0, 50], [7, 7, 7]]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}) == {sum(mult * x + bias for x in arr)}"
                for arr in sample_lists
            ]
            desc = f"Fold over `vals` summing `{mult} * vals[i] + {bias}` for `len <= 512` and elements `<= 100_000`."
        else:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires {{ length vals.now ≤ 512 }}
    ensures {{ result ≤ length vals.now * {cap_val} }}"""
            body = f"""{{
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < vals.len() {{
        let clipped = if vals[i] > {cap_val} {{ {cap_val} }} else {{ vals[i] }};
        acc += clipped;
        i += 1;
    }}
    acc
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ length now.vals.now) × (now.acc ≤ now.i * {cap_val});\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )
            sample_lists = [
                [],
                [0],
                [cap_val + 100],
                [1, cap_val, cap_val + 50, 10],
                [9999, 8888, 7777],
                [cap_val - 1, cap_val, cap_val + 1],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}) == {sum(min(x, cap_val) for x in arr)}"
                for arr in sample_lists
            ]
            desc = f"Sum `min(vals[i], {cap_val})` across all elements of `vals` (`len <= 512`)."
        tasks.append(
            _t(idx, slug, "rl_fold", "easy", f"Parameterized Slice Fold #{k}", desc, header, body, checks, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB)
        )
        idx += 1

    # Family 6 (28): Local Window & Adjacent Step Statistics (rl_window_01..28)
    for k in range(1, 29):
        delta = rng.randint(2, 15)
        slug = f"rl_window_stat_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[u64]) -> usize
    requires {{ length vals.now ≤ 1024 }}
    ensures {{ result ≤ length vals.now }}"""
            body = f"""{{
    if vals.len() < 2 {{
        return 0;
    }}
    let mut cnt: usize = 0;
    let mut i: usize = 0;
    while i + 1 < vals.len() {{
        let diff = if vals[i + 1] >= vals[i] {{ vals[i + 1] - vals[i] }} else {{ vals[i] - vals[i + 1] }};
        if diff <= {delta} {{
            cnt += 1;
        }}
        i += 1;
    }}
    cnt
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i + 1 ≤ length now.vals.now) × (now.cnt ≤ now.i);\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )
            sample_lists = [
                [],
                [5],
                [10, 10 + delta, 10 + 2 * delta + 5, 10 + 2 * delta + 5],
                [0, 100, 0, 100],
                [50, 51, 52, 50, 49],
                [delta, 0, delta + 1, 0],
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}) == {sum(1 for a, b in zip(arr, arr[1:]) if abs(a - b) <= delta)}"
                for arr in sample_lists
            ]
            desc = f"Count adjacent pairs `(vals[i], vals[i+1])` whose absolute difference is at most `{delta}`."
        else:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000 }}
    ensures {{ result ≤ 3000000 }}"""
            body = """{
    if vals.len() < 3 {
        return 0;
    }
    let mut best: u64 = 0;
    let mut i: usize = 0;
    while i + 2 < vals.len() {
        let s = vals[i] + vals[i + 1] + vals[i + 2];
        if s > best {
            best = s;
        }
        i += 1;
    }
    best
}"""
            # Parameterize by requiring minimum jump or multiplying middle term by weight w
            w_mid = rng.randint(2, 5)
            max_bound = (2 + w_mid) * 1000000
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> u64
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000 }}
    ensures {{ result ≤ {max_bound} }}"""
            body = f"""{{
    if vals.len() < 3 {{
        return 0;
    }}
    let mut best: u64 = 0;
    let mut i: usize = 0;
    while i + 2 < vals.len() {{
        let s = vals[i] + {w_mid} * vals[i + 1] + vals[i + 2];
        if s > best {{
            best = s;
        }}
        i += 1;
    }}
    best
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i + 2 ≤ length now.vals.now) × (now.best ≤ {max_bound});\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )
            sample_lists = [
                [],
                [5, 6],
                [1, 2, 3],
                [10, 2, 10, 20, 1],
                [0, 0, 0, 0],
                [3, 9, 4, 8, 5, 7],
            ]

            def _tri(a: list[int], wm: int = w_mid) -> int:
                return max((a[j] + wm * a[j + 1] + a[j + 2] for j in range(len(a) - 2)), default=0)

            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {_tri(arr)}" for arr in sample_lists]
            desc = f"Return the maximum weighted 3-element window score `vals[i] + {w_mid} * vals[i+1] + vals[i+2]` (or `0` if `vals.len() < 3`)."
        tasks.append(
            _t(idx, slug, "rl_window", "medium", f"Window Statistic #{k}", desc, header, body, checks, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB)
        )
        idx += 1

    # Family 7 (28): Byte-Stream FSM & Protocol Framing (rl_fsm_01..28)
    for k in range(1, 29):
        tag_a = ord("A") + (k % 20)
        tag_b = ord("a") + ((k * 3) % 20)
        slug = f"rl_stream_fsm_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(buf: &[u8]) -> usize
    requires {{ length buf.now ≤ 1024 }}
    ensures {{ result ≤ length buf.now }}"""
            body = f"""{{
    let n = buf.len();
    let mut cnt: usize = 0;
    let mut i: usize = 0;
    while i + 1 < n {{
        if buf[i] == {tag_a} && buf[i + 1] == {tag_b} {{
            cnt += 1;
            i += 2;
        }} else {{
            i += 1;
        }}
    }}
    cnt
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (now.cnt ≤ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )
            a_c, b_c = chr(tag_a), chr(tag_b)
            test_strs = [
                "",
                f"{a_c}",
                f"{a_c}{b_c}",
                f"{a_c}{b_c}{a_c}{b_c}{a_c}",
                f"xx{a_c}{a_c}{b_c}yy{a_c}{b_c}zz",
                f"{b_c}{a_c}{b_c}{a_c}",
            ]

            def _non_overlap(s: str, pa: str = a_c, pb: str = b_c) -> int:
                i = 0
                c = 0
                while i + 1 < len(s):
                    if s[i] == pa and s[i + 1] == pb:
                        c += 1
                        i += 2
                    else:
                        i += 1
                return c

            checks = [f'solution::{slug}(b"{s}") == {_non_overlap(s)}' for s in test_strs]
            desc = f"Count non-overlapping occurrences of the 2-byte marker `[{tag_a}, {tag_b}]` (`{a_c}{b_c}`) in `buf`."
        else:
            magic = 0xA0 + (k % 15)
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(pkt: &[u8]) -> Option<usize>
    requires {{ length pkt.now ≤ 512 }}
    ensures {{ (sz : ℕ) → result ≡ Some sz → sz + 2 ≤ length pkt.now }}"""
            body = f"""{{
    if pkt.len() < 2 {{
        return None;
    }}
    if pkt[0] != {magic} {{
        return None;
    }}
    let payload_len = pkt[1] as usize;
    if 2 + payload_len <= pkt.len() {{
        Some(payload_len)
    }} else {{
        None
    }}
}}"""
            test_pkts = [
                ([], "None"),
                ([magic], "None"),
                ([magic, 0], "Some(0)"),
                ([magic, 3, 1, 2, 3], "Some(3)"),
                ([magic, 3, 1, 2], "None"),
                ([magic ^ 1, 1, 9], "None"),
                ([magic, 2, 7, 8, 9, 10], "Some(2)"),
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {exp}" for arr, exp in test_pkts]
            inv = ""
            desc = f"Validate a framed packet: byte 0 must equal magic `0x{magic:02X}`, byte 1 gives `payload_len`, and `2 + payload_len <= pkt.len()`. Return `Some(payload_len)` or `None`."
        tasks.append(
            _t(idx, slug, "rl_fsm", "medium", f"Byte-Stream Protocol #{k}", desc, header, body, checks, invariants_antt=inv)
        )
        idx += 1

    # Family 8 (28): Verified Vector & In-Place Elementwise Transforms (rl_vecop_01..28)
    for k in range(1, 29):
        add_k = rng.randint(1, 30)
        cap_k = add_k + rng.randint(20, 120)
        slug = f"rl_vec_xform_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> Vec<u64>
    requires len_bound {{ length vals.now ≤ 512 }}
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000 }}
    ensures {{ length result ≡ length vals.now }}"""
            body = f"""{{
    let n = vals.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    let mut i: usize = 0;
    while i < n {{
        let bumped = vals[i] + {add_k};
        let clamped = if bumped > {cap_k} {{ {cap_k} }} else {{ bumped }};
        out.push(clamped);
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
            sample_lists = [[], [0], [cap_k], [0, 5, cap_k - add_k, cap_k + 10], [1000, 1, 2]]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice([min(x + add_k, cap_k) for x in arr])}"
                for arr in sample_lists
            ]
            desc = f"Transform each element of `vals` to `min(vals[i] + {add_k}, {cap_k})` and return the resulting `Vec<u64>`."
        else:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> Vec<u64>
    requires {{ length vals.now ≤ 512 }}
    ensures len_eq {{ length result ≡ length vals.now }}
    ensures mono {{ (i : ℕ) → i + 1 < length result → get_or result i 0 ≤ get_or result (i + 1) 0 }}"""
            body = """{
    let n = vals.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut cur_max = vals[0];
    out.push(cur_max);
    let mut i: usize = 1;
    while i < n {
        if vals[i] > cur_max {
            cur_max = vals[i];
        }
        out.push(cur_max);
        i += 1;
    }
    out
}"""
            # Parameterize with a floor baseline so each task in family is unique
            floor_v = rng.randint(5, 95)
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> Vec<u64>
    requires {{ length vals.now ≤ 512 }}
    ensures len_eq {{ length result ≡ length vals.now }}
    ensures mono {{ (i : ℕ) → i + 1 < length result → get_or result i 0 ≤ get_or result (i + 1) 0 }}"""
            body = f"""{{
    let n = vals.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    let mut cur_max: u64 = {floor_v};
    let mut i: usize = 0;
    while i < n {{
        if vals[i] > cur_max {{
            cur_max = vals[i];
        }}
        out.push(cur_max);
        i += 1;
    }}
    out
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.out ≡ now.i)\n"
                "    × ((j : ℕ) → j < now.i → get_or now.out j 0 ≤ now.cur_max)\n"
                "    × ((j : ℕ) → j + 1 < now.i → get_or now.out j 0 ≤ get_or now.out (j + 1) 0);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            )
            sample_lists = [[], [0], [floor_v + 10], [1, floor_v + 5, 2, floor_v + 20, 3], [floor_v, floor_v - 1, floor_v + 1]]

            def _pmax(arr: list[int], fl: int = floor_v) -> list[int]:
                cur = fl
                res = []
                for x in arr:
                    if x > cur:
                        cur = x
                    res.append(cur)
                return res

            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice(_pmax(arr))}"
                for arr in sample_lists
            ]
            desc = f"Compute the running prefix maximum of `vals` initialized with baseline floor `{floor_v}`."
        tasks.append(
            _t(idx, slug, "rl_vecop", "medium", f"Vector Transform #{k}", desc, header, body, checks, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB)
        )
        idx += 1

    # Family 9 (28): Quantified Slice Predicates & First-Violation Finders (rl_pred_01..28)
    for k in range(1, 29):
        thresh = rng.randint(10, 200)
        step = rng.randint(1, 9)
        slug = f"rl_slice_pred_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> Option<usize>
    ensures hit {{ (idx : ℕ) → result ≡ Some idx → (idx < length vals.now) × ({thresh} < get_or vals.now idx 0) }}
    ensures miss {{ result ≡ None → (idx : ℕ) → idx < length vals.now → get_or vals.now idx 0 ≤ {thresh} }}"""
            body = f"""{{
    let mut i: usize = 0;
    while i < vals.len() {{
        if vals[i] > {thresh} {{
            return Some(i);
        }}
        i += 1;
    }}
    None
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ length now.vals.now) × ((j : ℕ) → j < now.i → get_or now.vals.now j 0 ≤ {thresh});\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )
            sample_lists = [
                ([], "None"),
                ([thresh], "None"),
                ([thresh + 1], "Some(0)"),
                ([0, thresh, thresh + 5, thresh + 9], "Some(2)"),
                ([1, 2, 3, 4], "None"),
                ([thresh, thresh, thresh, thresh + 1], "Some(3)"),
            ]
            checks = [f"solution::{slug}({_fmt_slice(arr)}) == {exp}" for arr, exp in sample_lists]
            desc = f"Locate the earliest position `pos` in `vals` exceeding `{thresh}` (`vals[pos] > {thresh}`), yielding `Some(pos)` or `None` when bounded above by `{thresh}`."
        else:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(vals: &[u64]) -> bool
    requires elem_bound {{ (i : ℕ) → i < length vals.now → get_or vals.now i 0 ≤ 1000000000 }}
    ensures {{ (result ≡ true) ↔ ((i : ℕ) → i + 1 < length vals.now → get_or vals.now i 0 + {step} ≤ get_or vals.now (i + 1) 0) }}"""
            body = f"""{{
    if vals.len() < 2 {{
        return true;
    }}
    let mut i: usize = 0;
    while i + 1 < vals.len() {{
        if vals[i + 1] < vals[i] + {step} {{
            return false;
        }}
        i += 1;
    }}
    true
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i + 1 ≤ length now.vals.now) × ((j : ℕ) → j < now.i → get_or now.vals.now j 0 + {step} ≤ get_or now.vals.now (j + 1) 0);\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )
            sample_lists = [
                [],
                [10],
                [0, step, 2 * step, 3 * step],
                [0, step, 2 * step - 1],
                [5, 5 + step + 3, 5 + 2 * step + 10],
                [10, 5],
            ]

            def _ok(arr: list[int], st: int = step) -> bool:
                return all(arr[j] + st <= arr[j + 1] for j in range(len(arr) - 1))

            checks = [
                (f"solution::{slug}({_fmt_slice(arr)})" if _ok(arr) else f"!solution::{slug}({_fmt_slice(arr)})")
                for arr in sample_lists
            ]
            desc = f"Return `true` iff every adjacent pair in `vals` increases by at least `{step}` (`vals[i] + {step} <= vals[i+1]`)."
        tasks.append(
            _t(idx, slug, "rl_pred", "medium", f"Quantified Slice Predicate #{k}", desc, header, body, checks, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB)
        )
        idx += 1

    # Family 10 (28): Fixed-Stride Tables, Anchored Distances & Bucket Histograms (rl_table_01..28)
    for k in range(1, 29):
        buckets = rng.choice([4, 5, 6, 8, 10, 12, 16])
        ax = rng.randint(1, 50)
        ay = rng.randint(1, 50)
        slug = f"rl_table_op_{k:02d}"
        if k % 2 == 1:
            header = f"""#![targets("x86_64-linux")]

#[total]
pub fn {slug}(vals: &[usize]) -> Vec<usize>
    requires {{ length vals.now ≤ 1024 }}
    ensures {{ length result ≡ {buckets} }}"""
            body = f"""{{
    let mut hist = vec![0usize; {buckets}];
    let mut i: usize = 0;
    while i < vals.len() {{
        let b = vals[i] % {buckets};
        hist[b] += 1;
        i += 1;
    }}
    hist
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                f"  loop-i = λ now. (now.i ≤ length now.vals.now) × (length now.hist ≡ {buckets})\n"
                f"    × ((j : ℕ) → j < {buckets} → get_or now.hist j 0 ≤ now.i);\n"
                "  loop-i-measure = λ now. length now.vals - now.i;",
            )

            def _hist(arr: list[int], b: int = buckets) -> list[int]:
                h = [0] * b
                for v in arr:
                    h[v % b] += 1
                return h

            sample_lists = [
                [],
                [0],
                [0, 1, 2, 3, buckets, buckets + 1],
                [buckets - 1, 2 * buckets - 1, 0],
                list(range(buckets * 2)),
            ]
            checks = [
                f"solution::{slug}({_fmt_slice(arr)}).as_slice() == {_fmt_slice(_hist(arr))}"
                for arr in sample_lists
            ]
            desc = f"Build a `{buckets}`-bucket modulo histogram (`hist[v % {buckets}] += 1`) over `vals` (`len <= 1024`)."
        else:
            header = f"""#![targets("x86_64-linux")]
ghost {{ from native.List use get_or }};

#[total]
pub fn {slug}(pts: &[(u64, u64)]) -> u64
    requires len_bound {{ length pts.now ≤ 512 }}
    requires coord_bound {{ (i : ℕ) → i < length pts.now → ((get_or pts.now i (0, 0)).0 ≤ 10000) × ((get_or pts.now i (0, 0)).1 ≤ 10000) }}
    ensures {{ result ≤ length pts.now * 20000 }}"""
            body = f"""{{
    let mut total: u64 = 0;
    let mut i: usize = 0;
    while i < pts.len() {{
        let (px, py) = pts[i];
        let dx = if px >= {ax} {{ px - {ax} }} else {{ {ax} - px }};
        let dy = if py >= {ay} {{ py - {ay} }} else {{ {ay} - py }};
        total += dx + dy;
        i += 1;
    }}
    total
}}"""
            inv = make_invariants_file(
                "solution",
                slug,
                "  loop-i = λ now. (now.i ≤ length now.pts.now) × (now.total ≤ now.i * 20000);\n"
                "  loop-i-measure = λ now. length now.pts - now.i;",
            )
            sample_pts = [
                [],
                [(ax, ay)],
                [(0, 0), (ax, ay), (100, 200)],
                [(ax + 10, ay), (ax, ay + 15)],
                [(1000, 2000), (500, 500)],
            ]

            def _fmt_pts(arr: list[tuple[int, int]]) -> str:
                return "&[" + ", ".join(f"({x}, {y})" for x, y in arr) + "]"

            checks = [
                f"solution::{slug}({_fmt_pts(arr)}) == {sum(abs(x - ax) + abs(y - ay) for x, y in arr)}"
                for arr in sample_pts
            ]
            desc = f"Sum the Manhattan distances `|x - {ax}| + |y - {ay}|` from every point in `pts` to anchor `({ax}, {ay})`."
        tasks.append(
            _t(idx, slug, "rl_table", "medium", f"Table & Coordinate Metric #{k}", desc, header, body, checks, invariants_antt=inv, proofs_antt=ELEMENTS_PROOFS_LIB)
        )
        idx += 1

    assert len(tasks) == 280
    return tasks


def _extract_core_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def audit_disjointness(
    train_tasks: list[RattleProblem],
    eval_tasks: list[RattleProblem],
    ngram_size: int = 5,
) -> dict:
    eval_slugs = {p.slug for p in eval_tasks}
    train_slugs = {p.slug for p in train_tasks}
    slug_overlap = sorted(eval_slugs & train_slugs)

    def _fn_sig(header: str) -> str:
        m = re.search(r"pub\s+fn\s+[^{]+", header)
        return re.sub(r"\s+", " ", m.group(0)).strip() if m else header.strip()

    eval_sigs = {_fn_sig(p.signature_and_contract) for p in eval_tasks}
    train_sigs = {_fn_sig(p.signature_and_contract) for p in train_tasks}
    sig_overlap = sorted(eval_sigs & train_sigs)

    eval_ngrams: set[tuple[str, ...]] = set()
    for p in eval_tasks:
        eval_ngrams |= _extract_core_ngrams(p.description, ngram_size)

    ngram_hits: list[dict] = []
    for p in train_tasks:
        t_ngrams = _extract_core_ngrams(p.description, ngram_size)
        shared = t_ngrams & eval_ngrams
        if shared:
            ngram_hits.append({"slug": p.slug, "shared_5grams": [" ".join(g) for g in sorted(shared)[:5]]})

    return {
        "train_count": len(train_tasks),
        "eval_count": len(eval_tasks),
        "slug_overlap": slug_overlap,
        "signature_overlap": sig_overlap,
        "description_5gram_overlap_count": len(ngram_hits),
        "description_5gram_samples": ngram_hits[:10],
        "is_strictly_disjoint": (
            len(slug_overlap) == 0 and len(sig_overlap) == 0 and len(ngram_hits) == 0
        ),
    }


def emit_rattle_train_rl(output_path: Path = DEFAULT_OUTPUT_PATH) -> tuple[list[dict], dict]:
    train_tasks = build_rattle_train_rl()
    eval_tasks = build_rattle100()
    audit = audit_disjointness(train_tasks, eval_tasks)
    if not audit["is_strictly_disjoint"]:
        raise RuntimeError(f"Disjointness audit FAILED: {json.dumps(audit, indent=2)}")

    records = [p.to_record() for p in train_tasks]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate data/rattle_train_rl.jsonl with disjointness audit")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    records, audit = emit_rattle_train_rl(args.output)
    print(f"Wrote {len(records)} Rattle-Train-RL tasks to {args.output}")
    print(f"Disjointness audit: {json.dumps(audit, indent=2)}")


if __name__ == "__main__":
    main()
