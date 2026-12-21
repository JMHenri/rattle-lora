"""Cross-language Python-100 & Rust-100 mirrors of Rattle-100 plus parallel graders.

Builds 100%-faithful 1:1 native Python 3 and native Rust (edition 2021) versions of every
problem in `data/rattle100_eval.jsonl`:
  - Exact same 100 slugs, titles, categories, difficulties (35 Easy, 40 Medium, 25 Hard)
  - Exact same algorithmic specification (with Rattle/AnTT contract boilerplate stripped)
  - Exact same function names, parameter semantics, and 6-10 hidden test cases
  - Verified 100/100 gold reference solutions in both `python3` and `rustc`
  - Clean code-block extraction (fenced + raw fallback, `<think>` stripping)
  - Parallel CPU grading with strict compile (15s) and runtime (5s) timeouts
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .toolchain import strip_think_wrapper

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RATTLE100_PATH = REPO_ROOT / "data" / "rattle100_eval.jsonl"
DEFAULT_PYTHON100_PATH = REPO_ROOT / "data" / "python100_eval.jsonl"
DEFAULT_RUST100_PATH = REPO_ROOT / "data" / "rust100_eval.jsonl"

PYTHON_SYSTEM_PROMPT = (
    "You are an expert Python 3 software engineer. Write clean, correct, idiomatic Python 3 "
    "solutions using only the Python standard library. Return your implementation inside a "
    "single ```python code block matching the exact requested function name and signature."
)

RUST_SYSTEM_PROMPT = (
    "You are an expert Rust systems programmer. Write clean, safe, idiomatic Rust "
    "(edition 2021, std only) solutions. Return your implementation inside a single ```rust "
    "code block matching the exact requested `pub fn` name and signature."
)

# Slugs where Rust `&[u8]` / `&mut [u8]` represents small integers (0/1 or 0/1/2), not ASCII bytes.
INT_LIST_U8_SLUGS: frozenset[str] = frozenset(
    {
        "sort_colors_dutch_flag",
        "maximal_square_area",
    }
)

# Slugs where Python parameter names avoid shadowing builtins (`bytes`, `hex`).
PYTHON_PARAM_RENAMES: dict[str, dict[str, str]] = {
    "rle_encode_pairs": {"bytes": "data"},
    "varint_decode_u64": {"bytes": "data"},
    "hex_encode_bytes": {"bytes": "data"},
    "hex_decode_bytes": {"hex": "hex_data"},
    "crc8_checksum": {"bytes": "data"},
}

# Slugs whose Python return value is `bytes` (or `Optional[bytes]`) rather than `list[int]`.
BYTES_RETURN_SLUGS: frozenset[str] = frozenset(
    {
        "rle_decode_pairs",
        "varint_encode_u64",
        "hex_encode_bytes",
        "hex_decode_bytes",
    }
)

# Slugs whose Python parameter type for `&[u8]` is `bytes`.
BYTES_ARG_SLUGS: frozenset[str] = frozenset(
    {
        "longest_common_subseq_len",
        "edit_distance",
        "valid_parentheses_bytes",
        "rle_encode_pairs",
        "longest_valid_parens",
        "wildcard_match_bytes",
        "kmp_find_substring",
        "z_function_max",
        "manacher_longest_palin_len",
        "distinct_subsequences",
        "varint_decode_u64",
        "hex_encode_bytes",
        "hex_decode_bytes",
        "crc8_checksum",
        "mini_expr_eval",
    }
)


# ---------------------------------------------------------------------------
# Rust-100 Conversion Helpers
# ---------------------------------------------------------------------------

def extract_plain_description(rattle_prompt: str) -> tuple[str, str]:
    """Return `(header_line, body_text)` from a Rattle-100 prompt before Rattle boilerplate."""
    before = rattle_prompt.split("### Required Rattle Signature")[0].strip()
    lines = before.splitlines()
    header = lines[0].strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    return header, body


def extract_rust_signature(signature_and_contract: str) -> str:
    """Extract the clean `pub fn ...` Rust signature line from a Rattle contract block."""
    for ln in signature_and_contract.splitlines():
        s = ln.strip()
        if s.startswith("pub fn "):
            return s
    raise ValueError(f"No `pub fn` found in:\n{signature_and_contract}")


def rattle_solution_to_rust(rt_code: str) -> str:
    """Strip Rattle attributes, ghost imports, and requires/ensures clauses to get standard Rust."""
    lines = rt_code.splitlines()
    out: list[str] = []
    skip_contract = False
    for ln in lines:
        s = ln.strip()
        if (
            s.startswith("#![targets(")
            or s.startswith("ghost ")
            or s.startswith("#[total]")
            or s.startswith("#[unconfined]")
            or s.startswith("#[never_panics]")
        ):
            continue
        if (
            s.startswith("requires ")
            or s.startswith("ensures ")
            or s.startswith("requires{")
            or s.startswith("ensures{")
        ):
            if s.count("{") > s.count("}"):
                skip_contract = True
            continue
        if skip_contract:
            if "}" in s:
                skip_contract = False
            continue
        out.append(ln)
    return "\n".join(out).strip() + "\n"


def rattle_tests_to_rust(hidden_tests_rt: str) -> str:
    """Convert Rattle-100 `hidden_tests_rt` into a standard Rust `fn main()` test harness."""
    lines = hidden_tests_rt.splitlines()
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("#![targets(") or s.startswith("#[unconfined]"):
            continue
        if s == "fn main() -> u8 {":
            out.append("fn main() {")
            continue
        if s == "0":
            continue
        ln2 = re.sub(
            r"\{\s*return\s+(\d+);\s*\}",
            r'{ eprintln!("FAIL case \1"); std::process::exit(\1); }',
            ln,
        )
        out.append(ln2)
    return "\n".join(out).strip() + "\n"


def build_rust_prompt(problem: dict[str, Any], rust_sig: str) -> str:
    """Build a clean, idiomatic native Rust LeetCode-style prompt."""
    header, body = extract_plain_description(problem["prompt"])
    return (
        f"{header}\n\n"
        f"{body}\n\n"
        f"### Required Rust Signature\n"
        f"```rust\n"
        f"{rust_sig} {{\n"
        f"    // implement\n"
        f"}}\n"
        f"```\n\n"
        f"Implement the function in standard Rust (edition 2021, `std` only). "
        f"Return your complete solution inside a ```rust code block."
    )


# ---------------------------------------------------------------------------
# Python-100 Conversion Helpers
# ---------------------------------------------------------------------------

def _rust_type_to_python(rust_type: str, slug: str, is_return: bool = False) -> str:
    t = rust_type.strip()
    if t == "":
        return "None"
    if t == "bool":
        return "bool"
    if t in ("u64", "u32", "usize", "i64", "u8"):
        return "int"
    if t in ("&[u8]", "&mut [u8]"):
        if slug in INT_LIST_U8_SLUGS:
            return "list[int]"
        return "bytes"
    if t == "Vec<u8>":
        return "bytes" if slug in BYTES_RETURN_SLUGS else "list[int]"
    if t in ("&[u64]", "&[i64]", "&[usize]", "&mut [u64]", "Vec<u64>", "Vec<i64>", "Vec<usize>"):
        return "list[int]"
    if t in ("&[(u8, i64)]", "&[(u8, usize)]", "&[(u8, u64)]", "&[(u64, u64)]", "&[(usize, usize)]", "Vec<(u8, usize)>"):
        return "list[tuple[int, int]]"
    if t in ("&[(usize, usize, i64)]", "&[(usize, usize, u64)]"):
        return "list[tuple[int, int, int]]"
    if t.startswith("Option<") and t.endswith(">"):
        inner = t[len("Option<") : -1].strip()
        return f"Optional[{_rust_type_to_python(inner, slug, is_return=is_return)}]"
    if t.startswith("(") and t.endswith(")"):
        parts = [p.strip() for p in t[1:-1].split(",")]
        py_parts = [_rust_type_to_python(p, slug, is_return=is_return) for p in parts]
        return f"tuple[{', '.join(py_parts)}]"
    raise ValueError(f"Unsupported Rust type {t!r} for slug={slug!r}")


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def rust_sig_to_python_sig(rust_sig: str, slug: str) -> str:
    """Translate a Rust `pub fn ...` signature into an idiomatic Python 3 signature."""
    m = re.match(r"^pub fn\s+([a-zA-Z0-9_]+)\((.*?)\)(?:\s*->\s*(.+))?$", rust_sig.strip())
    if not m:
        raise ValueError(f"Cannot parse Rust signature: {rust_sig!r}")
    fn_name, params_str, ret_str = m.group(1), m.group(2).strip(), (m.group(3) or "").strip()
    renames = PYTHON_PARAM_RENAMES.get(slug, {})

    py_params: list[str] = []
    if params_str:
        for param in _split_top_level_commas(params_str):
            pname, ptype = [x.strip() for x in param.split(":", 1)]
            pname = renames.get(pname, pname)
            py_t = _rust_type_to_python(ptype, slug, is_return=False)
            py_params.append(f"{pname}: {py_t}")
    py_ret = _rust_type_to_python(ret_str, slug, is_return=True)
    return f"def {fn_name}({', '.join(py_params)}) -> {py_ret}:"


def _adapt_description_for_python(body: str, slug: str) -> str:
    """Adapt Rust-isms in the plain-English description into clean Python 3 phrasing."""
    s = body

    # Specific clean rewrites for byte/Option/wrapping phrasing
    custom_overrides: dict[str, str] = {
        "rle_encode_pairs": (
            "Run-length encode byte string `data` (`len <= 1024`) into a `list[tuple[int, int]]` "
            "of maximal contiguous `(byte_value, count)` runs (each `byte_value` is an `int` in `0..255`)."
        ),
        "rle_decode_pairs": (
            "Decode a list of `(byte_value, count)` pairs (`len <= 256`, each `byte_value` in `0..255`, "
            "`count <= 64`) into the expanded `bytes`."
        ),
        "varint_encode_u64": (
            "Encode an unsigned 64-bit integer `val` into standard unsigned LEB128 varint `bytes` "
            "(7 data bits per byte, MSB continuation flag `0x80` set on all bytes except the last). "
            "Returns `bytes` of length `1..10`."
        ),
        "varint_decode_u64": (
            "Decode one unsigned LEB128 varint from the front of `data` (`len <= 64`). "
            "Return `(value, consumed_bytes)`, or `None` if truncated or overflowing 64 bits."
        ),
        "hex_encode_bytes": (
            "Encode each byte of `data` (`len <= 512`) into two lowercase ASCII hex digits "
            "(`b'0'..b'9'`, `b'a'..b'f'`). Returns `bytes` of length `2 * len(data)`."
        ),
        "hex_decode_bytes": (
            "Decode an ASCII hex `bytes` input `hex_data` (`len <= 1024`, accepting `0-9`, `a-f`, `A-F`) "
            "into `bytes` of length `len(hex_data) // 2`, or `None` if odd-length or invalid."
        ),
        "crc8_checksum": (
            "Compute the standard CRC-8 checksum (`0..255`) over `data` (`len <= 1024`) with initial "
            "value `0x00`, polynomial `0x07`, MSB-first, no final XOR."
        ),
        "eval_rpn_tokens": (
            "Evaluate an RPN token stream encoded as `list[int]`: values `>= -1000` are literal integers, "
            "`-1001` is `+`, `-1002` is `-`, `-1003` is `*`, `-1004` is `/` (truncated toward zero; "
            "division by zero returns `None`). Return the integer result iff valid, or `None`."
        ),
        "mini_expr_eval": (
            "Evaluate an ASCII arithmetic expression `expr` (`bytes`, `len <= 512`) containing "
            "non-negative integers, whitespace, and `+`, `-`, `*`, `/` with standard operator precedence "
            "(`*`, `/` before `+`, `-`; integer division truncating toward zero; division by zero or "
            "invalid bytes returns `None`)."
        ),
        "distinct_subsequences": (
            "Count the number of distinct subsequences of `src` (`bytes`) that equal `tgt` (`bytes`, `len <= 32`)."
        ),
        "move_zeroes_count": (
            "Move all non-zero elements of `xs` to the front in-place in their original relative order, "
            "fill the trailing slots with `0`, and return the count of non-zero elements."
        ),
        "remove_duplicates_sorted_len": (
            "Given a sorted list `xs`, compact the unique elements in-place at the front of `xs` "
            "and return the number of unique elements `k`."
        ),
        "sort_colors_dutch_flag": (
            "Given a list `colors` containing only values `0`, `1`, or `2`, sort it in-place in non-decreasing order."
        ),
        "insertion_sort_vec": (
            "Sort a list `xs` (`len <= 512`) in-place in non-decreasing order using insertion sort."
        ),
    }
    if slug in custom_overrides:
        return custom_overrides[slug]

    # General Rust -> Python phrasing cleanup
    s = re.sub(r"`Some\(([^`]+)\)`", r"`\1`", s)
    s = s.replace("`true`", "`True`").replace("`false`", "`False`")
    s = s.replace("`Vec<u64>`", "`list[int]`").replace("`Vec<usize>`", "`list[int]`").replace("`Vec<i64>`", "`list[int]`")
    s = s.replace("`u64`", "`int`").replace("`i64`", "`int`")
    s = re.sub(r"([a-zA-Z_][a-zA-Z0-9_]*)\.len\(\)", r"len(\1)", s)
    s = s.replace("byte slices", "`bytes`").replace("byte slice", "`bytes`")
    s = s.replace("mutable slice", "list").replace("empty slice", "empty list")
    s = s.replace("slices", "lists").replace("slice", "list")
    return s


def build_python_prompt(problem: dict[str, Any], py_sig: str) -> str:
    """Build a clean, idiomatic native Python 3 LeetCode-style prompt."""
    header, body = extract_plain_description(problem["prompt"])
    py_body = _adapt_description_for_python(body, problem["slug"])
    import_line = "from typing import Optional\n\n" if "Optional[" in py_sig else ""
    return (
        f"{header}\n\n"
        f"{py_body}\n\n"
        f"### Required Python Signature\n"
        f"```python\n"
        f"{import_line}{py_sig}\n"
        f"    ...\n"
        f"```\n\n"
        f"Implement the function in standard Python 3 (standard library only). "
        f"Return your complete solution inside a ```python code block."
    )


def _rust_expr_to_python(expr: str, slug: str) -> str:
    """Convert a Rust test assertion expression from Rattle-100 into exact Python 3."""
    s = expr.strip()
    # Replace Rust constants & literals
    s = s.replace("u64::MAX", "18446744073709551615")
    s = s.replace("1u64 << 63", "(1 << 63)")
    s = s.replace("Some(Vec::new())", 'b""' if slug in BYTES_RETURN_SLUGS else "[]")
    s = s.replace("Vec::new()", 'b""' if slug in BYTES_RETURN_SLUGS else "[]")
    s = s.replace(".unwrap().as_slice()", "")
    s = s.replace(".as_slice()", "")
    s = s.replace("solution::", "")

    # Replace Rust byte char literals `b'x'` -> `ord('x')`
    s = re.sub(r"b'([^'\\])'", r"ord('\1')", s)

    # Unwrap `Some(...)` (handles nested tuples like `Some((0, 1))`)
    while "Some(" in s:
        idx = s.index("Some(")
        depth = 0
        end = -1
        for i in range(idx + 4, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            break
        inner = s[idx + 5 : end]
        s = s[:idx] + inner + s[end + 1 :]

    # For slugs taking or returning `bytes`, convert `&[0x00, ...]` slices to `bytes([0x00, ...])`
    if slug in BYTES_ARG_SLUGS or slug in BYTES_RETURN_SLUGS:
        def _repl_byte_slice(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            # Keep tuple lists like `&[(b'a', 3)]` or `&[(0, 10)]` as Python lists
            if inner.startswith("("):
                return f"[{inner}]"
            # Special case: `rle_encode_pairs` returns `list[tuple[int, int]]`, so `&[]` on RHS is `[]`
            if slug == "rle_encode_pairs" and inner == "":
                return "[]"
            if slug == "rle_decode_pairs" and inner == "":
                return "[]"
            if inner == "":
                return 'b""'
            return f"bytes([{inner}])"

        s = re.sub(r"&\[([^\[\]]*)\]", _repl_byte_slice, s)
    else:
        s = s.replace("&[", "[")

    # Logical operators (handle leading `!fn(...)` and `&&` / `||`)
    s = s.replace(" && ", " and ").replace(" || ", " or ")
    if s.startswith("!") and not s.startswith("!="):
        s = "not (" + s[1:] + ")"
    s = s.replace(".is_empty()", " == []")
    return s


def rattle_tests_to_python(hidden_tests_rt: str, slug: str) -> str:
    """Convert Rattle-100 `hidden_tests_rt` into exact 1:1 Python 3 `assert` statements."""
    py_lines: list[str] = []
    case_idx = 0

    for raw_ln in hidden_tests_rt.splitlines():
        s = raw_ln.strip()
        m = re.match(r"^if !\((.+)\)\s*\{\s*return\s+(\d+);\s*\}$", s)
        if not m:
            continue
        case_idx = int(m.group(2))
        cond = m.group(1).strip()

        # Block expressions: `{ let mut a...; ... }` or `{ let a = ...; let p = ...; ... }`
        if cond.startswith("{") and cond.endswith("}"):
            inner = cond[1:-1].strip()
            # Strip Rust array type annotations like `: [u64; 0]` before splitting statements on `;`
            inner = re.sub(r":\s*\[[^\]]+\]\s*=", " =", inner)
            stmts = [st.strip() for st in inner.split(";") if st.strip()]
            block_setup: list[str] = []
            for st in stmts[:-1]:
                st_py = re.sub(r"^let\s+mut\s+(\w+)\s*=\s*", r"\1 = ", st)
                st_py = re.sub(r"^let\s+(\w+)\s*=\s*", r"\1 = ", st_py)
                st_py = st_py.replace("solution::", "").replace("&mut ", "")
                st_py = re.sub(r"&(?=\w|\[)", "", st_py)
                block_setup.append(st_py)
            final_expr = stmts[-1].replace("&mut ", "")
            final_expr = re.sub(r"&(?=\w|\[)", "", final_expr)
            final_py = _rust_expr_to_python(final_expr, slug)
            for setup_ln in block_setup:
                py_lines.append(setup_ln)
            py_lines.append(f"assert ({final_py}), 'FAIL case {case_idx}'")
        else:
            py_cond = _rust_expr_to_python(cond, slug)
            py_lines.append(f"assert ({py_cond}), 'FAIL case {case_idx}'")

    py_lines.append('print("PASS")')
    return "\n".join(py_lines) + "\n"


# ---------------------------------------------------------------------------
# 100 Verified Gold Python 3 Reference Solutions (1:1 with Rattle-100)
# ---------------------------------------------------------------------------

PYTHON_GOLD_SOLUTIONS: dict[str, str] = {
    "max_of_two": """def max_of_two(a: int, b: int) -> int:
    return b if a < b else a
""",
    "min_of_three": """def min_of_three(a: int, b: int, c: int) -> int:
    return min(a, b, c)
""",
    "clamp_u64": """def clamp_u64(x: int, lo: int, hi: int) -> int:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
""",
    "abs_diff_u64": """def abs_diff_u64(a: int, b: int) -> int:
    return b - a if a < b else a - b
""",
    "is_even": """def is_even(n: int) -> bool:
    return n % 2 == 0
""",
    "is_power_of_two": """def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0
""",
    "count_set_bits": """def count_set_bits(n: int) -> int:
    return n.bit_count()
""",
    "reverse_bits_u32": """def reverse_bits_u32(n: int) -> int:
    acc = 0
    x = n
    for _ in range(32):
        acc = (acc << 1) | (x & 1)
        x >>= 1
    return acc
""",
    "gcd_u64": """def gcd_u64(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a
""",
    "lcm_u64": """def lcm_u64(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    x, y = a, b
    while y != 0:
        x, y = y, x % y
    return (a // x) * b
""",
    "fibonacci_iter": """def fibonacci_iter(n: int) -> int:
    if n == 0:
        return 0
    prev, curr = 0, 1
    for _ in range(1, n):
        prev, curr = curr, prev + curr
    return curr
""",
    "climbing_stairs": """def climbing_stairs(n: int) -> int:
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a
""",
    "tribonacci": """def tribonacci(n: int) -> int:
    if n == 0:
        return 0
    if n <= 2:
        return 1
    a, b, c = 0, 1, 1
    for _ in range(2, n):
        a, b, c = b, c, a + b + c
    return c
""",
    "is_prime": """def is_prime(n: int) -> bool:
    if n < 2:
        return False
    d = 2
    while d * d <= n:
        if n % d == 0:
            return False
        d += 1
    return True
""",
    "int_sqrt": """def int_sqrt(x: int) -> int:
    lo, hi = 0, x
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid * mid <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo
""",
    "pow_u64": """def pow_u64(base: int, exp: int) -> int:
    res = 1
    b = base
    e = exp
    while e > 0:
        if e & 1:
            res *= b
        b *= b
        e >>= 1
    return res
""",
    "mod_pow": """def mod_pow(base: int, exp: int, modulus: int) -> int:
    return pow(base, exp, modulus)
""",
    "sum_slice": """def sum_slice(xs: list[int]) -> int:
    return sum(xs)
""",
    "max_in_slice": """def max_in_slice(xs: list[int]) -> int:
    return max(xs)
""",
    "min_in_slice": """def min_in_slice(xs: list[int]) -> int:
    return min(xs)
""",
    "count_occurrences": """def count_occurrences(xs: list[int], target: int) -> int:
    return sum(1 for x in xs if x == target)
""",
    "linear_search": """from typing import Optional

def linear_search(xs: list[int], key: int) -> Optional[int]:
    for i, x in enumerate(xs):
        if x == key:
            return i
    return None
""",
    "binary_search": """from typing import Optional

def binary_search(xs: list[int], target: int) -> Optional[int]:
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] == target:
            return mid
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return None
""",
    "lower_bound": """def lower_bound(xs: list[int], target: int) -> int:
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
    "upper_bound": """def upper_bound(xs: list[int], target: int) -> int:
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
    "is_sorted": """def is_sorted(xs: list[int]) -> bool:
    return all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))
""",
    "is_palindrome_slice": """def is_palindrome_slice(xs: list[int]) -> bool:
    return xs == xs[::-1]
""",
    "two_sum_sorted": """from typing import Optional

def two_sum_sorted(xs: list[int], target: int) -> Optional[tuple[int, int]]:
    lo, hi = 0, len(xs) - 1
    while lo < hi:
        s = xs[lo] + xs[hi]
        if s == target:
            return (lo, hi)
        if s < target:
            lo += 1
        else:
            hi -= 1
    return None
""",
    "best_time_buy_sell_stock": """def best_time_buy_sell_stock(prices: list[int]) -> int:
    if not prices:
        return 0
    min_p = prices[0]
    best = 0
    for p in prices[1:]:
        if p < min_p:
            min_p = p
        elif p - min_p > best:
            best = p - min_p
    return best
""",
    "single_number_xor": """def single_number_xor(xs: list[int]) -> int:
    acc = 0
    for x in xs:
        acc ^= x
    return acc
""",
    "missing_number": """def missing_number(xs: list[int]) -> int:
    n = len(xs)
    return n * (n + 1) // 2 - sum(xs)
""",
    "majority_element": """def majority_element(xs: list[int]) -> int:
    cand = xs[0]
    cnt = 0
    for x in xs:
        if cnt == 0:
            cand = x
            cnt = 1
        elif x == cand:
            cnt += 1
        else:
            cnt -= 1
    return cand
""",
    "move_zeroes_count": """def move_zeroes_count(xs: list[int]) -> int:
    w = 0
    for x in xs:
        if x != 0:
            xs[w] = x
            w += 1
    for i in range(w, len(xs)):
        xs[i] = 0
    return w
""",
    "remove_duplicates_sorted_len": """def remove_duplicates_sorted_len(xs: list[int]) -> int:
    if not xs:
        return 0
    w = 1
    for i in range(1, len(xs)):
        if xs[i] != xs[w - 1]:
            xs[w] = xs[i]
            w += 1
    return w
""",
    "valid_mountain_array": """def valid_mountain_array(xs: list[int]) -> bool:
    n = len(xs)
    if n < 3:
        return False
    i = 0
    while i + 1 < n and xs[i] < xs[i + 1]:
        i += 1
    if i == 0 or i == n - 1:
        return False
    while i + 1 < n and xs[i] > xs[i + 1]:
        i += 1
    return i == n - 1
""",
    "two_sum_unsorted": """from typing import Optional

def two_sum_unsorted(nums: list[int], target: int) -> Optional[tuple[int, int]]:
    seen: dict[int, int] = {}
    for j, x in enumerate(nums):
        comp = target - x
        if comp in seen:
            return (seen[comp], j)
        if x not in seen:
            seen[x] = j
    return None
""",
    "max_subarray_kadane": """def max_subarray_kadane(nums: list[int]) -> int:
    best = cur = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)
        if cur > best:
            best = cur
    return best
""",
    "max_product_subarray_nonneg": """def max_product_subarray_nonneg(nums: list[int]) -> int:
    best = nums[0]
    n = len(nums)
    for i in range(n):
        prod = 1
        for j in range(i, n):
            prod *= nums[j]
            if prod > best:
                best = prod
    return best
""",
    "container_with_most_water": """def container_with_most_water(heights: list[int]) -> int:
    lo, hi = 0, len(heights) - 1
    best = 0
    while lo < hi:
        area = (hi - lo) * min(heights[lo], heights[hi])
        if area > best:
            best = area
        if heights[lo] < heights[hi]:
            lo += 1
        else:
            hi -= 1
    return best
""",
    "trapping_rain_water": """def trapping_rain_water(heights: list[int]) -> int:
    if len(heights) < 3:
        return 0
    lo, hi = 0, len(heights) - 1
    lmax = rmax = 0
    total = 0
    while lo < hi:
        if heights[lo] <= heights[hi]:
            if heights[lo] >= lmax:
                lmax = heights[lo]
            else:
                total += lmax - heights[lo]
            lo += 1
        else:
            if heights[hi] >= rmax:
                rmax = heights[hi]
            else:
                total += rmax - heights[hi]
            hi -= 1
    return total
""",
    "jump_game_can_reach": """def jump_game_can_reach(jumps: list[int]) -> bool:
    reach = 0
    for i, j in enumerate(jumps):
        if i > reach:
            return False
        if i + j > reach:
            reach = i + j
    return True
""",
    "jump_game_min_jumps": """from typing import Optional

def jump_game_min_jumps(jumps: list[int]) -> Optional[int]:
    n = len(jumps)
    if n <= 1:
        return 0
    steps = 0
    cur_end = 0
    farthest = 0
    for i in range(n - 1):
        if i > farthest:
            return None
        farthest = max(farthest, i + jumps[i])
        if i == cur_end:
            if farthest <= cur_end:
                return None
            steps += 1
            cur_end = farthest
            if cur_end >= n - 1:
                return steps
    return steps if cur_end >= n - 1 else None
""",
    "house_robber": """def house_robber(houses: list[int]) -> int:
    prev2 = prev1 = 0
    for h in houses:
        prev2, prev1 = prev1, max(prev1, prev2 + h)
    return prev1
""",
    "house_robber_circular": """def house_robber_circular(houses: list[int]) -> int:
    if not houses:
        return 0
    if len(houses) == 1:
        return houses[0]

    def rob_linear(arr: list[int]) -> int:
        p2 = p1 = 0
        for v in arr:
            p2, p1 = p1, max(p1, p2 + v)
        return p1

    return max(rob_linear(houses[:-1]), rob_linear(houses[1:]))
""",
    "coin_change_min": """from typing import Optional

def coin_change_min(coins: list[int], amount: int) -> Optional[int]:
    inf = amount + 1
    dp = [inf] * (amount + 1)
    dp[0] = 0
    for c in coins:
        for a in range(c, amount + 1):
            if dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return None if dp[amount] > amount else dp[amount]
""",
    "coin_change_ways": """def coin_change_ways(coins: list[int], amount: int) -> int:
    dp = [0] * (amount + 1)
    dp[0] = 1
    for c in coins:
        for a in range(c, amount + 1):
            dp[a] += dp[a - c]
    return dp[amount]
""",
    "longest_increasing_subseq_len": """from bisect import bisect_left

def longest_increasing_subseq_len(nums: list[int]) -> int:
    tails: list[int] = []
    for x in nums:
        idx = bisect_left(tails, x)
        if idx == len(tails):
            tails.append(x)
        else:
            tails[idx] = x
    return len(tails)
""",
    "longest_common_subseq_len": """def longest_common_subseq_len(a: bytes, b: bytes) -> int:
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(m):
        prev = 0
        for j in range(n):
            tmp = dp[j + 1]
            if a[i] == b[j]:
                dp[j + 1] = prev + 1
            elif dp[j] > dp[j + 1]:
                dp[j + 1] = dp[j]
            prev = tmp
    return dp[n]
""",
    "edit_distance": """def edit_distance(a: bytes, b: bytes) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = tmp
    return dp[n]
""",
    "knapsack_01": """def knapsack_01(weights: list[int], values: list[int], cap: int) -> int:
    dp = [0] * (cap + 1)
    for w, v in zip(weights, values):
        for c in range(cap, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c]:
                dp[c] = cand
    return dp[cap]
""",
    "partition_equal_subset_sum": """def partition_equal_subset_sum(nums: list[int]) -> bool:
    total = sum(nums)
    if total % 2 != 0:
        return False
    target = total // 2
    dp = [False] * (target + 1)
    dp[0] = True
    for x in nums:
        for s in range(target, x - 1, -1):
            if dp[s - x]:
                dp[s] = True
    return dp[target]
""",
    "product_except_self": """def product_except_self(nums: list[int]) -> list[int]:
    n = len(nums)
    out = [1] * n
    pref = 1
    for i in range(n):
        out[i] = pref
        pref *= nums[i]
    suff = 1
    for i in range(n - 1, -1, -1):
        out[i] *= suff
        suff *= nums[i]
    return out
""",
    "subarray_sum_equals_k": """def subarray_sum_equals_k(nums: list[int], k: int) -> int:
    counts = {0: 1}
    prefix = 0
    ans = 0
    for x in nums:
        prefix += x
        ans += counts.get(prefix - k, 0)
        counts[prefix] = counts.get(prefix, 0) + 1
    return ans
""",
    "longest_subarray_sum_at_most_k": """def longest_subarray_sum_at_most_k(nums: list[int], k: int) -> int:
    left = 0
    cur = 0
    best = 0
    for right, x in enumerate(nums):
        cur += x
        while cur > k and left <= right:
            cur -= nums[left]
            left += 1
        if right - left + 1 > best:
            best = right - left + 1
    return best
""",
    "sliding_window_max": """from collections import deque

def sliding_window_max(nums: list[int], k: int) -> list[int]:
    dq: deque[int] = deque()
    out: list[int] = []
    for i, x in enumerate(nums):
        while dq and dq[0] <= i - k:
            dq.popleft()
        while dq and nums[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out
""",
    "merge_sorted_vecs": """def merge_sorted_vecs(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out
""",
    "sort_colors_dutch_flag": """def sort_colors_dutch_flag(colors: list[int]) -> None:
    lo, mid, hi = 0, 0, len(colors) - 1
    while mid <= hi:
        if colors[mid] == 0:
            colors[lo], colors[mid] = colors[mid], colors[lo]
            lo += 1
            mid += 1
        elif colors[mid] == 1:
            mid += 1
        else:
            colors[mid], colors[hi] = colors[hi], colors[mid]
            hi -= 1
""",
    "insertion_sort_vec": """def insertion_sort_vec(xs: list[int]) -> None:
    for i in range(1, len(xs)):
        key = xs[i]
        j = i - 1
        while j >= 0 and xs[j] > key:
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key
""",
    "kth_largest_element": """def kth_largest_element(nums: list[int], k: int) -> int:
    return sorted(nums, reverse=True)[k - 1]
""",
    "rotate_slice_right": """def rotate_slice_right(xs: list[int], k: int) -> list[int]:
    n = len(xs)
    if n == 0:
        return []
    shift = k % n
    return xs[-shift:] + xs[:-shift] if shift else list(xs)
""",
    "find_peak_element": """def find_peak_element(nums: list[int]) -> int:
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < nums[mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
    "search_rotated_sorted": """from typing import Optional

def search_rotated_sorted(nums: list[int], target: int) -> Optional[int]:
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return None
""",
    "find_min_rotated_sorted": """def find_min_rotated_sorted(nums: list[int]) -> int:
    lo, hi = 0, len(nums) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] > nums[hi]:
            lo = mid + 1
        else:
            hi = mid
    return nums[lo]
""",
    "valid_parentheses_bytes": """def valid_parentheses_bytes(s: bytes) -> bool:
    pairs = {ord(")"): ord("("), ord("]"): ord("["), ord("}"): ord("{")}
    stack: list[int] = []
    for ch in s:
        if ch in (ord("("), ord("["), ord("{")):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        else:
            return False
    return not stack
""",
    "eval_rpn_tokens": """from typing import Optional

def eval_rpn_tokens(tokens: list[int]) -> Optional[int]:
    stack: list[int] = []
    for tok in tokens:
        if tok >= -1000:
            stack.append(tok)
        elif tok in (-1001, -1002, -1003, -1004):
            if len(stack) < 2:
                return None
            b = stack.pop()
            a = stack.pop()
            if tok == -1001:
                stack.append(a + b)
            elif tok == -1002:
                stack.append(a - b)
            elif tok == -1003:
                stack.append(a * b)
            else:
                if b == 0:
                    return None
                stack.append(int(a / b))
        else:
            return None
    return stack[0] if len(stack) == 1 else None
""",
    "daily_temperatures": """def daily_temperatures(temps: list[int]) -> list[int]:
    n = len(temps)
    ans = [0] * n
    stack: list[int] = []
    for i, t in enumerate(temps):
        while stack and temps[stack[-1]] < t:
            prev = stack.pop()
            ans[prev] = i - prev
        stack.append(i)
    return ans
""",
    "min_stack_ops": """def min_stack_ops(ops: list[tuple[int, int]]) -> list[int]:
    vals: list[int] = []
    mins: list[int] = []
    out: list[int] = []
    for op, x in ops:
        if op == 0:
            vals.append(x)
            mins.append(x if not mins else min(x, mins[-1]))
        elif op == 1:
            if vals:
                vals.pop()
                mins.pop()
        elif op == 2:
            if mins:
                out.append(mins[-1])
    return out
""",
    "gas_station_circuit": """from typing import Optional

def gas_station_circuit(gas: list[int], cost: list[int]) -> Optional[int]:
    if not gas or len(gas) != len(cost):
        return None
    total = 0
    tank = 0
    start = 0
    for i, (g, c) in enumerate(zip(gas, cost)):
        diff = g - c
        total += diff
        tank += diff
        if tank < 0:
            start = i + 1
            tank = 0
    return start if total >= 0 else None
""",
    "candy_distribution": """def candy_distribution(ratings: list[int]) -> int:
    n = len(ratings)
    if n == 0:
        return 0
    candies = [1] * n
    for i in range(1, n):
        if ratings[i] > ratings[i - 1]:
            candies[i] = candies[i - 1] + 1
    for i in range(n - 2, -1, -1):
        if ratings[i] > ratings[i + 1]:
            candies[i] = max(candies[i], candies[i + 1] + 1)
    return sum(candies)
""",
    "longest_consecutive_run": """def longest_consecutive_run(nums: list[int]) -> int:
    s = set(nums)
    best = 0
    for x in s:
        if x - 1 not in s:
            cur = x
            while cur + 1 in s:
                cur += 1
            best = max(best, cur - x + 1)
    return best
""",
    "rle_encode_pairs": """def rle_encode_pairs(data: bytes) -> list[tuple[int, int]]:
    if not data:
        return []
    out: list[tuple[int, int]] = []
    cur = data[0]
    cnt = 1
    for b in data[1:]:
        if b == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur = b
            cnt = 1
    out.append((cur, cnt))
    return out
""",
    "rle_decode_pairs": """def rle_decode_pairs(pairs: list[tuple[int, int]]) -> bytes:
    out = bytearray()
    for b, cnt in pairs:
        out.extend([b] * cnt)
    return bytes(out)
""",
    "merge_intervals_count": """def merge_intervals_count(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    count = 1
    cur_end = ordered[0][1]
    for s, e in ordered[1:]:
        if s <= cur_end:
            if e > cur_end:
                cur_end = e
        else:
            count += 1
            cur_end = e
    return count
""",
    "matrix_diagonal_sum": """def matrix_diagonal_sum(mat: list[int], n: int) -> int:
    total = 0
    for i in range(n):
        total += mat[i * n + i]
        j = n - 1 - i
        if j != i:
            total += mat[i * n + j]
    return total
""",
    "unique_paths_grid": """def unique_paths_grid(rows: int, cols: int) -> int:
    dp = [1] * cols
    for _ in range(1, rows):
        for c in range(1, cols):
            dp[c] += dp[c - 1]
    return dp[-1]
""",
    "longest_valid_parens": """def longest_valid_parens(s: bytes) -> int:
    stack = [-1]
    best = 0
    for i, ch in enumerate(s):
        if ch == ord("("):
            stack.append(i)
        else:
            stack.pop()
            if not stack:
                stack.append(i)
            else:
                best = max(best, i - stack[-1])
    return best
""",
    "largest_rect_histogram": """def largest_rect_histogram(heights: list[int]) -> int:
    stack: list[int] = []
    best = 0
    n = len(heights)
    for i in range(n + 1):
        h = heights[i] if i < n else 0
        while stack and heights[stack[-1]] > h:
            height = heights[stack.pop()]
            width = i if not stack else i - stack[-1] - 1
            best = max(best, height * width)
        stack.append(i)
    return best
""",
    "maximal_square_area": """def maximal_square_area(grid: list[int], rows: int, cols: int) -> int:
    if rows == 0 or cols == 0:
        return 0
    dp = [0] * (cols + 1)
    best = 0
    for r in range(rows):
        prev = 0
        for c in range(1, cols + 1):
            tmp = dp[c]
            if grid[r * cols + (c - 1)] == 1:
                dp[c] = 1 + min(dp[c], dp[c - 1], prev)
                if dp[c] > best:
                    best = dp[c]
            else:
                dp[c] = 0
            prev = tmp
    return best * best
""",
    "wildcard_match_bytes": """def wildcard_match_bytes(txt: bytes, pat: bytes) -> bool:
    m, n = len(txt), len(pat)
    dp = [False] * (n + 1)
    dp[0] = True
    for j in range(1, n + 1):
        dp[j] = dp[j - 1] and pat[j - 1] == ord("*")
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = False
        for j in range(1, n + 1):
            tmp = dp[j]
            if pat[j - 1] == ord("*"):
                dp[j] = dp[j] or dp[j - 1]
            elif pat[j - 1] == ord("?") or pat[j - 1] == txt[i - 1]:
                dp[j] = prev
            else:
                dp[j] = False
            prev = tmp
    return dp[n]
""",
    "kmp_find_substring": """from typing import Optional

def kmp_find_substring(haystack: bytes, needle: bytes) -> Optional[int]:
    if not needle:
        return 0
    idx = haystack.find(needle)
    return idx if idx != -1 else None
""",
    "z_function_max": """def z_function_max(s: bytes) -> int:
    n = len(s)
    if n < 2:
        return 0
    z = [0] * n
    l = r = 0
    best = 0
    for i in range(1, n):
        if i <= r:
            z[i] = min(r - i + 1, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] - 1 > r:
            l, r = i, i + z[i] - 1
        if z[i] > best:
            best = z[i]
    return best
""",
    "manacher_longest_palin_len": """def manacher_longest_palin_len(s: bytes) -> int:
    n = len(s)
    if n == 0:
        return 0
    best = 1
    for center in range(n):
        for lo, hi in ((center, center), (center, center + 1)):
            while lo >= 0 and hi < n and s[lo] == s[hi]:
                if hi - lo + 1 > best:
                    best = hi - lo + 1
                lo -= 1
                hi += 1
    return best
""",
    "median_two_sorted_merged": """def median_two_sorted_merged(a: list[int], b: list[int]) -> int:
    merged = sorted(a + b)
    n = len(merged)
    if n % 2 == 1:
        return 2 * merged[n // 2]
    return merged[n // 2 - 1] + merged[n // 2]
""",
    "burst_balloons_score": """def burst_balloons_score(nums: list[int]) -> int:
    arr = [1] + nums + [1]
    n = len(arr)
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n):
        for left in range(0, n - length):
            right = left + length
            best = 0
            for k in range(left + 1, right):
                val = dp[left][k] + dp[k][right] + arr[left] * arr[k] * arr[right]
                if val > best:
                    best = val
            dp[left][right] = best
    return dp[0][n - 1]
""",
    "distinct_subsequences": """def distinct_subsequences(src: bytes, tgt: bytes) -> int:
    n = len(tgt)
    dp = [0] * (n + 1)
    dp[0] = 1
    for ch in src:
        for j in range(n, 0, -1):
            if ch == tgt[j - 1]:
                dp[j] += dp[j - 1]
    return dp[n]
""",
    "min_window_subarray_sum": """from typing import Optional

def min_window_subarray_sum(nums: list[int], target: int) -> Optional[int]:
    left = 0
    cur = 0
    best: Optional[int] = None
    for right, x in enumerate(nums):
        cur += x
        while cur >= target:
            cand = right - left + 1
            if best is None or cand < best:
                best = cand
            cur -= nums[left]
            left += 1
    return best
""",
    "egg_drop_min_moves": """def egg_drop_min_moves(eggs: int, floors: int) -> int:
    if floors == 0:
        return 0
    dp = [0] * (eggs + 1)
    moves = 0
    while dp[eggs] < floors:
        moves += 1
        for e in range(eggs, 0, -1):
            dp[e] = dp[e] + dp[e - 1] + 1
    return moves
""",
    "stone_game_optimal_diff": """def stone_game_optimal_diff(piles: list[int]) -> int:
    n = len(piles)
    if n == 0:
        return 0
    dp = list(piles)
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i] = max(piles[i] - dp[i + 1], piles[j] - dp[i])
    return dp[0]
""",
    "dijkstra_shortest_path_dense": """import heapq
from typing import Optional

def dijkstra_shortest_path_dense(adj: list[int], n: int, src: int, dst: int) -> Optional[int]:
    dist = [None] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        if u == dst:
            return d
        row = u * n
        for v in range(n):
            w = adj[row + v]
            if w > 0:
                nd = d + w
                if dist[v] is None or nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
    return dist[dst]
""",
    "bellman_ford_shortest": """from typing import Optional

def bellman_ford_shortest(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> Optional[int]:
    dist: list[Optional[int]] = [None] * n
    dist[src] = 0
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            du = dist[u]
            if du is not None:
                nd = du + w
                if dist[v] is None or nd < dist[v]:
                    dist[v] = nd
                    changed = True
        if not changed:
            break
    for u, v, w in edges:
        du = dist[u]
        if du is not None and (dist[v] is None or du + w < dist[v]):
            return None
    return dist[dst]
""",
    "topological_sort_check": """from collections import deque

def topological_sort_check(n: int, edges: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == n
""",
    "union_find_components": """def union_find_components(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            comps -= 1
    return comps
""",
    "kruskal_mst_weight": """from typing import Optional

def kruskal_mst_weight(n: int, edges: list[tuple[int, int, int]]) -> Optional[int]:
    if n <= 1:
        return 0
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0
    used = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
            used += 1
            if used == n - 1:
                return total
    return None
""",
    "varint_encode_u64": """def varint_encode_u64(val: int) -> bytes:
    out = bytearray()
    x = val
    while True:
        byte = x & 0x7F
        x >>= 7
        if x:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)
""",
    "varint_decode_u64": """from typing import Optional

def varint_decode_u64(data: bytes) -> Optional[tuple[int, int]]:
    val = 0
    shift = 0
    for i, b in enumerate(data):
        if i == 9 and b > 1:
            return None
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return (val, i + 1)
        shift += 7
    return None
""",
    "hex_encode_bytes": """def hex_encode_bytes(data: bytes) -> bytes:
    return data.hex().encode("ascii")
""",
    "hex_decode_bytes": """from typing import Optional

def hex_decode_bytes(hex_data: bytes) -> Optional[bytes]:
    if len(hex_data) % 2 != 0:
        return None
    out = bytearray()
    for i in range(0, len(hex_data), 2):
        hi_c, lo_c = hex_data[i], hex_data[i + 1]
        vals = []
        for c in (hi_c, lo_c):
            if 48 <= c <= 57:
                vals.append(c - 48)
            elif 97 <= c <= 102:
                vals.append(c - 97 + 10)
            elif 65 <= c <= 70:
                vals.append(c - 65 + 10)
            else:
                return None
        out.append((vals[0] << 4) | vals[1])
    return bytes(out)
""",
    "crc8_checksum": """def crc8_checksum(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc
""",
    "ring_buffer_sim": """from collections import deque

def ring_buffer_sim(cap: int, ops: list[tuple[int, int]]) -> list[int]:
    buf: deque[int] = deque()
    out: list[int] = []
    for op, x in ops:
        if op == 0:
            if len(buf) < cap:
                buf.append(x)
        elif op == 1:
            if buf:
                out.append(buf.popleft())
    return out
""",
    "mini_expr_eval": """from typing import Optional

def mini_expr_eval(expr: bytes) -> Optional[int]:
    n = len(expr)
    i = 0
    nums: list[int] = []
    op = ord("+")
    saw_num = False
    expect_num = True

    while i < n:
        ch = expr[i]
        if ch in (ord(" "), ord("\\t"), ord("\\n"), ord("\\r")):
            i += 1
            continue
        if 48 <= ch <= 57:
            if not expect_num:
                return None
            val = 0
            while i < n and 48 <= expr[i] <= 57:
                val = val * 10 + (expr[i] - 48)
                i += 1
            if op == ord("+"):
                nums.append(val)
            elif op == ord("-"):
                nums.append(-val)
            elif op == ord("*"):
                nums[-1] = nums[-1] * val
            elif op == ord("/"):
                if val == 0:
                    return None
                nums[-1] = int(nums[-1] / val)
            saw_num = True
            expect_num = False
        elif ch in (ord("+"), ord("-"), ord("*"), ord("/")):
            if expect_num:
                return None
            op = ch
            expect_num = True
            i += 1
        else:
            return None

    if not saw_num or expect_num:
        return None
    return sum(nums)
""",
}


# ---------------------------------------------------------------------------
# Dataset Builders
# ---------------------------------------------------------------------------

def load_rattle100(path: str | Path = DEFAULT_RATTLE100_PATH) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def build_rust100_dataset(rattle100_path: str | Path = DEFAULT_RATTLE100_PATH) -> list[dict[str, Any]]:
    """Build all 100 exact Rust-100 mirror tasks from `data/rattle100_eval.jsonl`."""
    rows = load_rattle100(rattle100_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        rust_sig = extract_rust_signature(r["signature_and_contract"])
        out.append(
            {
                "id": f"rust100_{idx:03d}",
                "rattle_id": r["id"],
                "slug": r["slug"],
                "difficulty": r["difficulty"],
                "category": r["category"],
                "title": r["title"],
                "language": "rust",
                "signature": rust_sig,
                "prompt": build_rust_prompt(r, rust_sig),
                "hidden_tests_rs": rattle_tests_to_rust(r["hidden_tests_rt"]),
                "reference_solution_rs": rattle_solution_to_rust(r["reference_solution_rt"]),
            }
        )
    return out


def build_python100_dataset(rattle100_path: str | Path = DEFAULT_RATTLE100_PATH) -> list[dict[str, Any]]:
    """Build all 100 exact Python-100 mirror tasks from `data/rattle100_eval.jsonl`."""
    rows = load_rattle100(rattle100_path)
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows, start=1):
        slug = r["slug"]
        if slug not in PYTHON_GOLD_SOLUTIONS:
            raise KeyError(f"Missing Python gold reference solution for slug={slug!r}")
        rust_sig = extract_rust_signature(r["signature_and_contract"])
        py_sig = rust_sig_to_python_sig(rust_sig, slug)
        out.append(
            {
                "id": f"python100_{idx:03d}",
                "rattle_id": r["id"],
                "slug": slug,
                "difficulty": r["difficulty"],
                "category": r["category"],
                "title": r["title"],
                "language": "python",
                "signature": py_sig,
                "prompt": build_python_prompt(r, py_sig),
                "hidden_tests_py": rattle_tests_to_python(r["hidden_tests_rt"], slug),
                "reference_solution_py": PYTHON_GOLD_SOLUTIONS[slug],
            }
        )
    return out


def write_cross_lang_datasets(
    rattle100_path: str | Path = DEFAULT_RATTLE100_PATH,
    python_out: str | Path = DEFAULT_PYTHON100_PATH,
    rust_out: str | Path = DEFAULT_RUST100_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    py_rows = build_python100_dataset(rattle100_path)
    rs_rows = build_rust100_dataset(rattle100_path)
    Path(python_out).parent.mkdir(parents=True, exist_ok=True)
    Path(rust_out).parent.mkdir(parents=True, exist_ok=True)
    Path(python_out).write_text("\n".join(json.dumps(r) for r in py_rows) + "\n", encoding="utf-8")
    Path(rust_out).write_text("\n".join(json.dumps(r) for r in rs_rows) + "\n", encoding="utf-8")
    return py_rows, rs_rows


# ---------------------------------------------------------------------------
# Code-Block Extraction (Fenced & Raw Fallback, Think-Tag Stripping)
# ---------------------------------------------------------------------------

_FENCED_BLOCK_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)


def extract_python_code(raw_output: str, expected_slug: Optional[str] = None) -> str:
    """Extract Python source code from a model completion (handling `<think>`, fences, and raw code)."""
    cleaned = strip_think_wrapper(raw_output).strip()
    if not cleaned:
        return ""

    blocks: list[tuple[str, str]] = []
    for m in _FENCED_BLOCK_RE.finditer(cleaned):
        lang = m.group(1).strip().split()[0].lower() if m.group(1).strip() else ""
        body = m.group(2).strip()
        if body:
            blocks.append((lang, body))

    if blocks:
        # Priority 1: python/py block defining expected_slug
        if expected_slug:
            for lang, body in reversed(blocks):
                if lang in ("python", "py", "python3") and f"def {expected_slug}" in body:
                    return body
            for _, body in reversed(blocks):
                if f"def {expected_slug}" in body:
                    return body
        # Priority 2: python/py block containing any `def `
        for lang, body in reversed(blocks):
            if lang in ("python", "py", "python3") and "def " in body:
                return body
        # Priority 3: any python/py block
        for lang, body in reversed(blocks):
            if lang in ("python", "py", "python3"):
                return body
        # Priority 4: any block containing `def `
        for _, body in reversed(blocks):
            if "def " in body:
                return body
        return blocks[-1][1]

    # Raw fallback (unclosed fence or raw code without markdown fences)
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:]).strip()
    m_start = re.search(r"^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+|@\w+)", cleaned, re.MULTILINE)
    if m_start:
        return cleaned[m_start.start() :].strip()
    return cleaned


def extract_rust_code(raw_output: str, expected_slug: Optional[str] = None) -> str:
    """Extract Rust source code from a model completion (handling `<think>`, fences, and raw code)."""
    cleaned = strip_think_wrapper(raw_output).strip()
    if not cleaned:
        return ""

    blocks: list[tuple[str, str]] = []
    for m in _FENCED_BLOCK_RE.finditer(cleaned):
        lang = m.group(1).strip().split()[0].lower() if m.group(1).strip() else ""
        body = m.group(2).strip()
        if body:
            blocks.append((lang, body))

    if blocks:
        if expected_slug:
            for lang, body in reversed(blocks):
                if lang in ("rust", "rs") and f"fn {expected_slug}" in body:
                    return body
            for _, body in reversed(blocks):
                if f"fn {expected_slug}" in body:
                    return body
        for lang, body in reversed(blocks):
            if lang in ("rust", "rs") and "fn " in body:
                return body
        for lang, body in reversed(blocks):
            if lang in ("rust", "rs"):
                return body
        for _, body in reversed(blocks):
            if "fn " in body:
                return body
        return blocks[-1][1]

    # Raw fallback (unclosed fence or raw code without markdown fences)
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:]).strip()
    m_start = re.search(r"^(?:#!\[|use\s+|pub\s+fn\s+|fn\s+|struct\s+|enum\s+|const\s+|type\s+)", cleaned, re.MULTILINE)
    if m_start:
        return cleaned[m_start.start() :].strip()
    return cleaned


# ---------------------------------------------------------------------------
# Message Builders
# ---------------------------------------------------------------------------

def build_cross_lang_messages(problem: dict[str, Any]) -> list[dict[str, str]]:
    lang = problem.get("language", "")
    if lang == "python":
        sys_prompt = PYTHON_SYSTEM_PROMPT
    elif lang == "rust":
        sys_prompt = RUST_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unknown language={lang!r}")
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": str(problem["prompt"]).strip()},
    ]


# ---------------------------------------------------------------------------
# Parallel Graders (Python & Rust)
# ---------------------------------------------------------------------------

@dataclass
class CrossLangGrade:
    problem_id: str
    rattle_id: str
    slug: str
    difficulty: str
    language: str
    compile_ok: bool = False
    io_pass: bool = False
    timed_out: bool = False
    compile_ms: float = 0.0
    runtime_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "rattle_id": self.rattle_id,
            "slug": self.slug,
            "difficulty": self.difficulty,
            "language": self.language,
            "compile_ok": self.compile_ok,
            "io_pass": self.io_pass,
            "timed_out": self.timed_out,
            "compile_ms": round(self.compile_ms, 2),
            "runtime_ms": round(self.runtime_ms, 2),
            "error": self.error,
        }


def _inject_typing_imports(code: str) -> str:
    """Safely ensure common typing symbols (`Optional`, `List`, etc.) are available after `__future__` imports."""
    lines = code.splitlines()
    insert_at = 0
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            insert_at = idx + 1
            continue
        if stripped.startswith("from __future__ import"):
            insert_at = idx + 1
            continue
        break
    inject = "from typing import Any, Dict, List, Optional, Set, Tuple"
    lines.insert(insert_at, inject)
    return "\n".join(lines)


def grade_python_candidate(
    raw_output: str,
    problem: dict[str, Any],
    run_timeout_sec: int = 5,
    python_exe: Optional[str] = None,
) -> CrossLangGrade:
    """Grade one Python-100 completion against the exact hidden assertions."""
    slug = str(problem["slug"])
    grade = CrossLangGrade(
        problem_id=str(problem["id"]),
        rattle_id=str(problem.get("rattle_id", "")),
        slug=slug,
        difficulty=str(problem["difficulty"]),
        language="python",
    )
    code = extract_python_code(raw_output, expected_slug=slug)
    if not code.strip():
        grade.error = "Empty Python output"
        return grade

    prepared = _inject_typing_imports(code)
    t_c0 = time.perf_counter()
    try:
        compile(prepared, "<candidate>", "exec")
    except SyntaxError as exc:
        grade.compile_ms = (time.perf_counter() - t_c0) * 1000.0
        grade.error = f"SyntaxError: {exc}"[:400]
        return grade
    grade.compile_ms = (time.perf_counter() - t_c0) * 1000.0
    grade.compile_ok = True

    script = f"{prepared}\n\n{problem['hidden_tests_py']}"
    exe = python_exe or sys.executable
    t_r0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [exe, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=run_timeout_sec,
        )
        grade.runtime_ms = (time.perf_counter() - t_r0) * 1000.0
        if proc.returncode == 0 and "PASS" in proc.stdout.splitlines():
            grade.io_pass = True
        else:
            err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
            grade.error = err[-400:]
    except subprocess.TimeoutExpired:
        grade.runtime_ms = (time.perf_counter() - t_r0) * 1000.0
        grade.timed_out = True
        grade.error = f"Timeout after {run_timeout_sec}s"
    except Exception as exc:
        grade.runtime_ms = (time.perf_counter() - t_r0) * 1000.0
        grade.error = f"Execution error: {exc}"[:400]
    return grade


def grade_rust_candidate(
    raw_output: str,
    problem: dict[str, Any],
    compile_timeout_sec: int = 15,
    run_timeout_sec: int = 5,
    rustc_bin: str = "rustc",
) -> CrossLangGrade:
    """Grade one Rust-100 completion by compiling `solution` lib + hidden `main.rs` and executing."""
    slug = str(problem["slug"])
    grade = CrossLangGrade(
        problem_id=str(problem["id"]),
        rattle_id=str(problem.get("rattle_id", "")),
        slug=slug,
        difficulty=str(problem["difficulty"]),
        language="rust",
    )
    code = extract_rust_code(raw_output, expected_slug=slug)
    if not code.strip():
        grade.error = "Empty Rust output"
        return grade

    with tempfile.TemporaryDirectory(prefix=f"rs100_{slug}_") as td:
        tdp = Path(td)
        lib_rs = tdp / "lib.rs"
        main_rs = tdp / "main.rs"
        rlib = tdp / "libsolution.rlib"
        bin_path = tdp / "test_bin"

        lib_rs.write_text(code + "\n", encoding="utf-8")
        main_rs.write_text("extern crate solution;\n" + str(problem["hidden_tests_rs"]), encoding="utf-8")

        t_c0 = time.perf_counter()
        try:
            c1 = subprocess.run(
                [
                    rustc_bin,
                    "--edition=2021",
                    "--crate-type=lib",
                    "--crate-name=solution",
                    "-A",
                    "warnings",
                    str(lib_rs),
                    "-o",
                    str(rlib),
                ],
                capture_output=True,
                text=True,
                timeout=compile_timeout_sec,
            )
            if c1.returncode != 0:
                grade.compile_ms = (time.perf_counter() - t_c0) * 1000.0
                grade.error = f"lib compile error: {(c1.stderr or c1.stdout).strip()}"[:400]
                return grade

            c2 = subprocess.run(
                [
                    rustc_bin,
                    "--edition=2021",
                    "-A",
                    "warnings",
                    str(main_rs),
                    "--extern",
                    f"solution={rlib}",
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
                timeout=compile_timeout_sec,
            )
            grade.compile_ms = (time.perf_counter() - t_c0) * 1000.0
            if c2.returncode != 0:
                grade.error = f"harness link error: {(c2.stderr or c2.stdout).strip()}"[:400]
                return grade
        except subprocess.TimeoutExpired:
            grade.compile_ms = (time.perf_counter() - t_c0) * 1000.0
            grade.timed_out = True
            grade.error = f"Compile timeout after {compile_timeout_sec}s"
            return grade
        except Exception as exc:
            grade.compile_ms = (time.perf_counter() - t_c0) * 1000.0
            grade.error = f"Compile exception: {exc}"[:400]
            return grade

        grade.compile_ok = True

        t_r0 = time.perf_counter()
        try:
            run = subprocess.run(
                [str(bin_path)],
                capture_output=True,
                text=True,
                timeout=run_timeout_sec,
            )
            grade.runtime_ms = (time.perf_counter() - t_r0) * 1000.0
            if run.returncode == 0 and "PASS" in run.stdout.splitlines():
                grade.io_pass = True
            else:
                err = (run.stderr or run.stdout or f"exit_code={run.returncode}").strip()
                grade.error = err[-400:]
        except subprocess.TimeoutExpired:
            grade.runtime_ms = (time.perf_counter() - t_r0) * 1000.0
            grade.timed_out = True
            grade.error = f"Runtime timeout after {run_timeout_sec}s"
        except Exception as exc:
            grade.runtime_ms = (time.perf_counter() - t_r0) * 1000.0
            grade.error = f"Runtime exception: {exc}"[:400]

    return grade


def grade_cross_lang_batch(
    items: list[tuple[str, dict[str, Any]]],
    max_workers: int = 16,
    compile_timeout_sec: int = 15,
    run_timeout_sec: int = 5,
    rustc_bin: str = "rustc",
    python_exe: Optional[str] = None,
) -> list[CrossLangGrade]:
    """Grade a batch of `(raw_output, problem)` pairs in parallel, preserving order."""
    if not items:
        return []
    workers = max(1, min(int(max_workers), len(items)))
    results: list[Optional[CrossLangGrade]] = [None] * len(items)

    def _one(raw_out: str, prob: dict[str, Any]) -> CrossLangGrade:
        lang = prob.get("language", "")
        if lang == "python":
            return grade_python_candidate(raw_out, prob, run_timeout_sec=run_timeout_sec, python_exe=python_exe)
        if lang == "rust":
            return grade_rust_candidate(
                raw_out,
                prob,
                compile_timeout_sec=compile_timeout_sec,
                run_timeout_sec=run_timeout_sec,
                rustc_bin=rustc_bin,
            )
        raise ValueError(f"Unknown problem language={lang!r}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_one, raw, prob): idx for idx, (raw, prob) in enumerate(items)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()

    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Scoreboard & Formatting
# ---------------------------------------------------------------------------

def compute_cross_lang_scoreboard(
    grades: list[dict[str, Any]],
    pass_k_groups: Optional[list[list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """Compute Compile@1, Pass@1 (+ optional Compile@K, Pass@K) overall and by Easy/Medium/Hard."""
    n = len(grades)
    if n == 0:
        return {"total": 0, "compile_at_1": 0.0, "pass_at_1": 0.0, "by_difficulty": {}}

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(rows)
        comp = sum(1 for r in rows if r.get("compile_ok"))
        passed = sum(1 for r in rows if r.get("io_pass"))
        timeouts = sum(1 for r in rows if r.get("timed_out"))
        return {
            "n": m,
            "compile_n": comp,
            "pass_n": passed,
            "timeout_n": timeouts,
            "compile_pct": round(100.0 * comp / max(m, 1), 2),
            "pass_pct": round(100.0 * passed / max(m, 1), 2),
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
        "pass_at_1": overall["pass_pct"],
        "counts": {
            "compile": overall["compile_n"],
            "pass": overall["pass_n"],
            "timeout": overall["timeout_n"],
        },
        "by_difficulty": by_diff,
    }

    if pass_k_groups:
        k = len(pass_k_groups[0]) if pass_k_groups else 0
        if k > 1:
            comp_k = sum(1 for grp in pass_k_groups if any(g.get("compile_ok") for g in grp))
            pass_k = sum(1 for grp in pass_k_groups if any(g.get("io_pass") for g in grp))
            board[f"compile_at_{k}"] = round(100.0 * comp_k / len(pass_k_groups), 2)
            board[f"pass_at_{k}"] = round(100.0 * pass_k / len(pass_k_groups), 2)
            for diff in ("easy", "medium", "hard"):
                sub_grps = [grp for grp in pass_k_groups if grp and grp[0].get("difficulty") == diff]
                if sub_grps and diff in by_diff:
                    by_diff[diff][f"compile_at_{k}_pct"] = round(
                        100.0 * sum(1 for grp in sub_grps if any(g.get("compile_ok") for g in grp)) / len(sub_grps), 2
                    )
                    by_diff[diff][f"pass_at_{k}_pct"] = round(
                        100.0 * sum(1 for grp in sub_grps if any(g.get("io_pass") for g in grp)) / len(sub_grps), 2
                    )

    return board


def format_cross_lang_table(results: dict[str, Any]) -> str:
    """Format a compact console scoreboard comparing all 4 stock Python/Rust regimes."""
    lines = [
        "",
        "=" * 110,
        "  CROSS-LANGUAGE PARITY CEILING SCOREBOARD (Stock Qwen/Qwen3.5-9B, No LoRA, Exact Rattle-100 Problems)",
        "=" * 110,
        f"  {'Regime':<18} {'PromptTok':>9} {'CompTok':>8} {'Compile@1':>10} {'Pass@1':>8} {'Comp@4':>8} {'Pass@4':>8} {'E/M/H Pass@1%':>20}",
        "-" * 110,
    ]
    regimes = results.get("regimes", {})
    for name in ("python_nothink", "python_think", "rust_nothink", "rust_think"):
        if name not in regimes:
            continue
        rec = regimes[name]
        sb = rec.get("scoreboard", {})
        bd = sb.get("by_difficulty", {})
        emh = "/".join(f"{bd.get(d, {}).get('pass_pct', 0.0):.1f}" for d in ("easy", "medium", "hard"))
        c4 = f"{sb['compile_at_4']:.1f}%" if "compile_at_4" in sb else "—"
        p4 = f"{sb['pass_at_4']:.1f}%" if "pass_at_4" in sb else "—"
        lines.append(
            f"  {name:<18} {rec.get('avg_prompt_tokens', 0.0):>9.1f} {rec.get('avg_completion_tokens', 0.0):>8.1f} "
            f"{sb.get('compile_at_1', 0.0):>9.1f}% {sb.get('pass_at_1', 0.0):>7.1f}% {c4:>8} {p4:>8} {emh:>20}"
        )
    lines.append("=" * 110)
    return "\n".join(lines)


if __name__ == "__main__":
    py_rows, rs_rows = write_cross_lang_datasets()
    print(f"Wrote {len(py_rows)} Python-100 tasks -> {DEFAULT_PYTHON100_PATH}")
    print(f"Wrote {len(rs_rows)} Rust-100 tasks   -> {DEFAULT_RUST100_PATH}")
