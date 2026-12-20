"""Assemble and emit the Rattle-100 benchmark (`data/rattle100_eval.jsonl`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .problems import RattleProblem
from .problems.easy import build_easy_problems
from .problems.hard import build_hard_problems
from .problems.medium import build_medium_problems

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[2] / "data" / "rattle100_eval.jsonl"


def build_rattle100() -> list[RattleProblem]:
    easy = build_easy_problems()
    medium = build_medium_problems()
    hard = build_hard_problems()
    all_problems = easy + medium + hard

    if len(all_problems) != 100:
        raise ValueError(f"Expected exactly 100 problems, got {len(all_problems)}")

    slugs = [p.slug for p in all_problems]
    if len(set(slugs)) != 100:
        raise ValueError("Duplicate problem slugs detected in Rattle-100")

    ids = [p.id for p in all_problems]
    if len(set(ids)) != 100:
        raise ValueError("Duplicate problem IDs detected in Rattle-100")

    for p in all_problems:
        if "#![dialect(Rust)]" in p.reference_solution_rt or "#![dialect(Rust)]" in p.signature_and_contract:
            raise ValueError(f"Problem {p.slug} must use plain verified Rattle, not dialect(Rust)")
        if '#![targets("x86_64-linux")]' not in p.signature_and_contract:
            raise ValueError(f"Problem {p.slug} missing x86_64-linux target attribute")
        if f"pub fn {p.slug}" not in p.signature_and_contract:
            raise ValueError(f"Problem {p.slug} signature must define `pub fn {p.slug}`")
        if f"solution::{p.slug}" not in p.hidden_tests_rt:
            raise ValueError(f"Problem {p.slug} hidden tests must call `solution::{p.slug}`")

    return all_problems


def emit_rattle100(output_path: Path = DEFAULT_OUTPUT_PATH) -> list[dict]:
    problems = build_rattle100()
    records = [p.to_record() for p in problems]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate data/rattle100_eval.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    records = emit_rattle100(args.output)
    counts: dict[str, int] = {}
    for r in records:
        counts[r["difficulty"]] = counts.get(r["difficulty"], 0) + 1
    print(f"Wrote {len(records)} Rattle-100 problems to {args.output}")
    for diff in ("easy", "medium", "hard"):
        print(f"  {diff:10s}: {counts.get(diff, 0)}")


if __name__ == "__main__":
    main()
