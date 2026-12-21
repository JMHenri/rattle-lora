"""Unit tests for Cross-Language Python-100 & Rust-100 mirrors, code extraction, and graders."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rattle_lora.cross_lang import (
    DEFAULT_PYTHON100_PATH,
    DEFAULT_RATTLE100_PATH,
    DEFAULT_RUST100_PATH,
    build_cross_lang_messages,
    build_python100_dataset,
    build_rust100_dataset,
    compute_cross_lang_scoreboard,
    extract_python_code,
    extract_rust_code,
    format_cross_lang_table,
    grade_cross_lang_batch,
    grade_python_candidate,
    grade_rust_candidate,
    load_rattle100,
    write_cross_lang_datasets,
)

HAS_RUSTC = shutil.which("rustc") is not None


def test_datasets_match_rattle100_one_to_one() -> None:
    rattle_rows = load_rattle100(DEFAULT_RATTLE100_PATH)
    py_rows = build_python100_dataset(DEFAULT_RATTLE100_PATH)
    rs_rows = build_rust100_dataset(DEFAULT_RATTLE100_PATH)

    assert len(rattle_rows) == 100
    assert len(py_rows) == 100
    assert len(rs_rows) == 100

    # Verify JSONL artifacts on disk exist and match freshly built datasets
    assert DEFAULT_PYTHON100_PATH.exists()
    assert DEFAULT_RUST100_PATH.exists()
    disk_py = [json.loads(ln) for ln in DEFAULT_PYTHON100_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    disk_rs = [json.loads(ln) for ln in DEFAULT_RUST100_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(disk_py) == 100
    assert len(disk_rs) == 100

    diffs = {"easy": 0, "medium": 0, "hard": 0}
    for rt, py, rs, dpy, drs in zip(rattle_rows, py_rows, rs_rows, disk_py, disk_rs):
        assert py["rattle_id"] == rt["id"]
        assert rs["rattle_id"] == rt["id"]
        assert py["slug"] == rt["slug"] == rs["slug"] == dpy["slug"] == drs["slug"]
        assert py["difficulty"] == rt["difficulty"] == rs["difficulty"] == dpy["difficulty"] == drs["difficulty"]
        assert py["title"] == rt["title"] == rs["title"]
        assert py["language"] == "python"
        assert rs["language"] == "rust"
        diffs[rt["difficulty"]] += 1

        # Verify zero Rattle/AnTT leakage in native prompts
        for banned in ("#![targets", "#[total]", "AnTT", "proofs/Lib.antt", "specs/Lib.antt", "requires {", "ensures {"):
            assert banned not in py["prompt"], f"Rattle leak {banned!r} in Python prompt {py['slug']}"
            assert banned not in rs["prompt"], f"Rattle leak {banned!r} in Rust prompt {rs['slug']}"

        # Verify message builder works cleanly
        py_msgs = build_cross_lang_messages(py)
        rs_msgs = build_cross_lang_messages(rs)
        assert len(py_msgs) == 2 and py_msgs[0]["role"] == "system" and py_msgs[1]["role"] == "user"
        assert len(rs_msgs) == 2 and rs_msgs[0]["role"] == "system" and rs_msgs[1]["role"] == "user"

    assert diffs == {"easy": 35, "medium": 40, "hard": 25}


def test_python100_gold_passes_100_of_100() -> None:
    py_rows = build_python100_dataset(DEFAULT_RATTLE100_PATH)
    items = [(f"```python\n{r['reference_solution_py']}\n```", r) for r in py_rows]
    grades = grade_cross_lang_batch(items, max_workers=8, run_timeout_sec=5)
    failed = [(g.problem_id, g.slug, g.error) for g in grades if not g.io_pass]
    assert len(grades) == 100
    assert failed == [], f"Python gold failures: {failed}"
    assert all(g.compile_ok and g.io_pass and not g.timed_out for g in grades)


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not available in PATH")
def test_rust100_gold_passes_100_of_100() -> None:
    rs_rows = build_rust100_dataset(DEFAULT_RATTLE100_PATH)
    items = [(f"```rust\n{r['reference_solution_rs']}\n```", r) for r in rs_rows]
    grades = grade_cross_lang_batch(items, max_workers=8, compile_timeout_sec=15, run_timeout_sec=5)
    failed = [(g.problem_id, g.slug, g.error) for g in grades if not g.io_pass]
    assert len(grades) == 100
    assert failed == [], f"Rust gold failures: {failed}"
    assert all(g.compile_ok and g.io_pass and not g.timed_out for g in grades)


def test_code_extractors_fenced_raw_and_thinking() -> None:
    # Fenced Python with <think> trace
    py_think = (
        "<think>Let me solve max_of_two.\n```python\ndef wrong(): pass\n```\nDone.</think>\n"
        "Here is the solution:\n```python\ndef max_of_two(a: int, b: int) -> int:\n    return a if a >= b else b\n```\n"
    )
    assert "def max_of_two" in extract_python_code(py_think, expected_slug="max_of_two")
    assert "def wrong" not in extract_python_code(py_think, expected_slug="max_of_two")

    # Raw unfenced Python with leading prose
    py_raw = "Sure, here is the implementation:\n\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n"
    assert extract_python_code(py_raw, expected_slug="is_even").startswith("def is_even")

    # Fenced Rust with <think> trace
    rs_think = (
        "<think>Thinking about Rust...</think>\n"
        "```rust\npub fn max_of_two(a: u64, b: u64) -> u64 {\n    if a < b { b } else { a }\n}\n```"
    )
    assert "pub fn max_of_two" in extract_rust_code(rs_think, expected_slug="max_of_two")

    # Raw unfenced Rust with leading prose
    rs_raw = "Here you go:\n\npub fn is_even(n: u64) -> bool { n % 2 == 0 }\n"
    assert extract_rust_code(rs_raw, expected_slug="is_even").startswith("pub fn is_even")


def test_error_and_timeout_handling() -> None:
    py_prob = build_python100_dataset(DEFAULT_RATTLE100_PATH)[0]  # max_of_two

    # Syntax error
    g_syn = grade_python_candidate("```python\ndef max_of_two(a, b:\n    return a\n```", py_prob)
    assert not g_syn.compile_ok and not g_syn.io_pass and "SyntaxError" in g_syn.error

    # Wrong answer
    g_wa = grade_python_candidate("```python\ndef max_of_two(a: int, b: int) -> int:\n    return 0\n```", py_prob)
    assert g_wa.compile_ok and not g_wa.io_pass and not g_wa.timed_out

    # Timeout
    g_to = grade_python_candidate(
        "```python\ndef max_of_two(a: int, b: int) -> int:\n    while True: pass\n```",
        py_prob,
        run_timeout_sec=1,
    )
    assert g_to.compile_ok and not g_to.io_pass and g_to.timed_out

    # Future annotations + Optional typing compatibility
    py_opt = next(r for r in build_python100_dataset(DEFAULT_RATTLE100_PATH) if r["slug"] == "linear_search")
    g_fut = grade_python_candidate(
        "```python\nfrom __future__ import annotations\ndef linear_search(xs: list[int], key: int) -> Optional[int]:\n"
        "    for i, x in enumerate(xs):\n        if x == key: return i\n    return None\n```",
        py_opt,
    )
    assert g_fut.compile_ok and g_fut.io_pass

    if HAS_RUSTC:
        rs_prob = build_rust100_dataset(DEFAULT_RATTLE100_PATH)[0]  # max_of_two
        # Compile error
        g_rc = grade_rust_candidate("```rust\npub fn max_of_two(a: u64, b: u64) -> u64 { nope }\n```", rs_prob)
        assert not g_rc.compile_ok and not g_rc.io_pass
        # Wrong answer
        g_rwa = grade_rust_candidate("```rust\npub fn max_of_two(_a: u64, _b: u64) -> u64 { 0 }\n```", rs_prob)
        assert g_rwa.compile_ok and not g_rwa.io_pass and not g_rwa.timed_out
        # Runtime timeout
        g_rto = grade_rust_candidate(
            "```rust\npub fn max_of_two(_a: u64, _b: u64) -> u64 { loop {} }\n```",
            rs_prob,
            run_timeout_sec=1,
        )
        assert g_rto.compile_ok and not g_rto.io_pass and g_rto.timed_out


def test_scoreboard_and_table_formatting() -> None:
    grades = [
        {"difficulty": "easy", "compile_ok": True, "io_pass": True, "timed_out": False},
        {"difficulty": "medium", "compile_ok": True, "io_pass": False, "timed_out": False},
        {"difficulty": "hard", "compile_ok": False, "io_pass": False, "timed_out": False},
    ]
    k_groups = [
        [{"difficulty": "easy", "compile_ok": True, "io_pass": True}],
        [
            {"difficulty": "medium", "compile_ok": True, "io_pass": False},
            {"difficulty": "medium", "compile_ok": True, "io_pass": True},
        ],
        [
            {"difficulty": "hard", "compile_ok": False, "io_pass": False},
            {"difficulty": "hard", "compile_ok": True, "io_pass": False},
        ],
    ]
    sb = compute_cross_lang_scoreboard(grades, pass_k_groups=[g * 2 if len(g) == 1 else g for g in k_groups])
    assert sb["compile_at_1"] == 66.67
    assert sb["pass_at_1"] == 33.33
    assert sb["compile_at_2"] == 100.0
    assert sb["pass_at_2"] == 66.67

    tbl = format_cross_lang_table(
        {"regimes": {"python_nothink": {"avg_prompt_tokens": 180.0, "avg_completion_tokens": 120.0, "scoreboard": sb}}}
    )
    assert "python_nothink" in tbl and "CROSS-LANGUAGE PARITY" in tbl
