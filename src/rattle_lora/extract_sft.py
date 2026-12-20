"""Extract a clean, zero-leakage SFT dataset from Anthropic's Apache-2.0 Rattle repository.

Produces `data/sft_rattle.jsonl` with chat-format examples covering:
1. Verified Rattle `.rt` implementation + contract authoring from specs/signatures,
2. AnTT `specs/*.antt`, `proofs/Invariants.antt`, and `proofs/*.antt` synthesis,
3. Rattle/AnTT syntax, overflow guards, loop invariants, and proof-tactic Q&A
   distilled from official docs and skills.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RATTLE_ROOT = REPO_ROOT / "third_party" / "rattle"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "sft_rattle.jsonl"

SYSTEM_PROMPT = (
    "You are an expert in Rattle (a formally verified Rust-like systems language) "
    "and AnTT (a cubical dependent type theory proof assistant). "
    "Write accurate, idiomatic plain Rattle (.rt) code with formal contracts "
    "(requires/ensures/#[total]/#[never_panics]) and valid AnTT (.antt) specs, "
    "loop invariants, and proofs. Never use #![dialect(Rust)], unsafe cheats, "
    "admit, sorry, or proof holes unless explicitly asked."
)

MAX_SNIPPET_CHARS = 6000
MIN_SNIPPET_CHARS = 80


@dataclass
class SFTExample:
    id: str
    category: str
    source: str
    instruction: str
    response: str

    def to_record(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "source": self.source,
            "instruction": self.instruction,
            "response": self.response,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.instruction},
                {"role": "assistant", "content": self.response},
            ],
        }


def strip_license_header(text: str) -> str:
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if (
            stripped.startswith("// Copyright")
            or stripped.startswith("// SPDX-License-Identifier")
            or stripped.startswith("// Modified by")
            or stripped.startswith("-- Copyright")
            or stripped.startswith("-- SPDX-License-Identifier")
            or stripped.startswith("-- Modified by")
            or stripped.startswith("# Copyright")
            or stripped.startswith("# SPDX-License-Identifier")
            or stripped == ""
        ):
            idx += 1
        else:
            break
    return "\n".join(lines[idx:]).strip()


def extract_rt_signatures(rt_code: str) -> str:
    """Extract module header, imports, type declarations, and function signatures+contracts without bodies."""
    out_lines: list[str] = []
    lines = rt_code.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith(("#![", "use ", "ghost ", "pub use ", "mod ", "pub mod ", "const ", "pub const ")):
            out_lines.append(line)
            i += 1
            continue
        if re.match(r"^(pub(\([^)]*\))?\s+)?(async\s+)?(const\s+)?(unsafe\s+)?fn\s+\w+", stripped) or stripped.startswith("#["):
            # Capture attributes + full signature + contract clauses up to the opening body `{`
            block: list[str] = []
            while i < n and lines[i].strip().startswith("#["):
                block.append(lines[i])
                i += 1
            if i < n and re.match(
                r"^(pub(\([^)]*\))?\s+)?(async\s+)?(const\s+)?(unsafe\s+)?fn\s+\w+",
                lines[i].strip(),
            ):
                # Read until standalone `{` that starts the function body (not clause `{ ... }`)
                while i < n:
                    cur = lines[i]
                    cur_s = cur.strip()
                    if cur_s == "{" or (cur_s.endswith("{") and not re.search(r"\b(requires|ensures|total_if|panics_only_if|spec|canceled|always|ghost)\b", cur_s)):
                        if cur_s != "{":
                            block.append(cur[:-1].rstrip())
                        block.append("{ /* implement body */ }")
                        # Skip balanced body braces
                        depth = cur.count("{") - cur.count("}")
                        i += 1
                        while i < n and depth > 0:
                            depth += lines[i].count("{") - lines[i].count("}")
                            i += 1
                        break
                    block.append(cur)
                    i += 1
                out_lines.extend(block)
                out_lines.append("")
                continue
        i += 1
    return "\n".join(out_lines).strip()


def has_verified_contracts(rt_code: str) -> bool:
    return any(
        tok in rt_code
        for tok in ("requires", "ensures", "#[total]", "#[never_panics]", "total_if", "panics_only_if", "impl Model")
    )


def is_rust_dialect(rt_code: str) -> bool:
    return "#![dialect(Rust)]" in rt_code


def make_id(category: str, source: str, salt: str = "") -> str:
    h = hashlib.sha256(f"{category}:{source}:{salt}".encode("utf-8")).hexdigest()[:12]
    return f"sft_{category}_{h}"


def collect_crate_dirs(rattle_root: Path) -> list[Path]:
    """Find crate directories containing BUILD.bazel and src/."""
    crates: list[Path] = []
    search_roots = [
        rattle_root / "rattle/tests/programs",
        rattle_root / "rattle/examples",
        rattle_root / "rattle/library",
    ]
    for sroot in search_roots:
        if not sroot.exists():
            continue
        for build_file in sorted(sroot.rglob("BUILD.bazel")):
            crate_dir = build_file.parent
            if (crate_dir / "src").is_dir():
                crates.append(crate_dir)
    return crates


def extract_crate_examples(rattle_root: Path) -> list[SFTExample]:
    examples: list[SFTExample] = []
    crates = collect_crate_dirs(rattle_root)

    for crate_dir in crates:
        rel_crate = crate_dir.relative_to(rattle_root).as_posix()
        crate_name = crate_dir.name
        rt_files = sorted((crate_dir / "src").rglob("*.rt"))
        spec_files = sorted((crate_dir / "specs").rglob("*.antt")) if (crate_dir / "specs").is_dir() else []
        proof_files = sorted((crate_dir / "proofs").rglob("*.antt")) if (crate_dir / "proofs").is_dir() else []

        # Read root .rt file if small enough for context
        root_rt_path = crate_dir / "src/lib.rt"
        if not root_rt_path.exists():
            root_rt_path = crate_dir / "src/main.rt"
        root_rt_text = strip_license_header(root_rt_path.read_text(errors="ignore")) if root_rt_path.exists() else ""

        root_spec_path = crate_dir / "specs/Lib.antt"
        root_spec_text = (
            strip_license_header(root_spec_path.read_text(errors="ignore")) if root_spec_path.exists() else ""
        )

        # 1. Verified .rt files -> signature/contract to full implementation
        for rt_path in rt_files:
            raw = strip_license_header(rt_path.read_text(errors="ignore"))
            if not raw or len(raw) < MIN_SNIPPET_CHARS or len(raw) > MAX_SNIPPET_CHARS:
                continue
            if is_rust_dialect(raw):
                continue
            if not has_verified_contracts(raw):
                continue
            rel_src = rt_path.relative_to(rattle_root).as_posix()
            sigs = extract_rt_signatures(raw)
            if len(sigs) < 40 or "fn " not in sigs:
                continue

            spec_ctx = ""
            if root_spec_text and len(root_spec_text) <= 2200 and "specs." in raw:
                spec_ctx = f"\n\nRelevant `specs/Lib.antt`:\n```antt\n{root_spec_text}\n```"

            instruction = (
                f"Implement the verified plain Rattle module `{rt_path.relative_to(crate_dir).as_posix()}` "
                f"for crate `{crate_name}`, satisfying all listed signatures, attributes, and formal contracts."
                f"\n\nTarget signatures & contracts:\n```rattle\n{sigs}\n```{spec_ctx}"
            )
            response = f"```rattle // {rt_path.relative_to(crate_dir).as_posix()}\n{raw}\n```"
            examples.append(
                SFTExample(
                    id=make_id("rt_impl", rel_src),
                    category="rt_implementation",
                    source=rel_src,
                    instruction=instruction,
                    response=response,
                )
            )

        # 2. Spec files -> write AnTT spec from .rt contracts (or spec explanation)
        for sp_path in spec_files:
            sp_text = strip_license_header(sp_path.read_text(errors="ignore"))
            if not sp_text or len(sp_text) < MIN_SNIPPET_CHARS or len(sp_text) > MAX_SNIPPET_CHARS:
                continue
            rel_sp = sp_path.relative_to(rattle_root).as_posix()
            rel_in_crate = sp_path.relative_to(crate_dir).as_posix()

            # Match with corresponding .rt file if possible
            stem = sp_path.stem.lower()
            matching_rt = root_rt_text
            for candidate in rt_files:
                if candidate.stem.lower() == stem:
                    matching_rt = strip_license_header(candidate.read_text(errors="ignore"))
                    break

            if matching_rt and len(matching_rt) <= 4500 and not is_rust_dialect(matching_rt):
                instruction = (
                    f"Write the AnTT specification file `{rel_in_crate}` for the Rattle crate `{crate_name}` "
                    f"to support the contracts in the following Rattle module:\n\n"
                    f"```rattle\n{matching_rt}\n```"
                )
            else:
                # Extract pub signatures from the spec file as prompt
                decl_lines = [
                    ln
                    for ln in sp_text.splitlines()
                    if re.match(r"^\s*(abbrev|unfoldable|pub|data|record|instance)\b", ln) and ":" in ln
                ]
                if len(decl_lines) < 2:
                    continue
                decl_summary = "\n".join(decl_lines[:20])
                instruction = (
                    f"Write the AnTT specification module `{rel_in_crate}` for Rattle crate `{crate_name}` "
                    f"implementing these definitions and imports:\n\n```antt\n{decl_summary}\n```"
                )
            response = f"```antt // {rel_in_crate}\n{sp_text}\n```"
            examples.append(
                SFTExample(
                    id=make_id("antt_spec", rel_sp),
                    category="antt_spec",
                    source=rel_sp,
                    instruction=instruction,
                    response=response,
                )
            )

        # 3. Proof & Invariants files -> write proofs/Invariants.antt and proofs/*.antt
        for pr_path in proof_files:
            pr_text = strip_license_header(pr_path.read_text(errors="ignore"))
            if not pr_text or len(pr_text) < 60 or len(pr_text) > MAX_SNIPPET_CHARS:
                continue
            if "axiom " in pr_text or "admit" in pr_text or "sorry" in pr_text:
                continue
            rel_pr = pr_path.relative_to(rattle_root).as_posix()
            rel_in_crate = pr_path.relative_to(crate_dir).as_posix()
            is_inv = pr_path.name == "Invariants.antt"

            # Find matching .rt file
            stem = pr_path.stem.lower()
            matching_rt = root_rt_text
            for candidate in rt_files:
                if candidate.stem.lower() == stem:
                    matching_rt = strip_license_header(candidate.read_text(errors="ignore"))
                    break

            if not matching_rt or len(matching_rt) > 4800 or is_rust_dialect(matching_rt):
                # Use proof declaration headers as prompt for lemma/proof modules
                decl_lines = [
                    ln
                    for ln in pr_text.splitlines()
                    if re.match(r"^\s*(pub|abbrev|unfoldable)\b", ln) and ":" in ln
                ]
                if len(decl_lines) < 1:
                    continue
                decl_summary = "\n".join(decl_lines[:18])
                kind = "loop invariants / termination measures" if is_inv else "AnTT proof lemmas and goal answers"
                instruction = (
                    f"Write `{rel_in_crate}` ({kind}) for Rattle crate `{crate_name}` "
                    f"proving the following declarations:\n\n```antt\n{decl_summary}\n```"
                )
            else:
                spec_ctx = ""
                if root_spec_text and len(root_spec_text) <= 2000:
                    spec_ctx = f"\n\n`specs/Lib.antt`:\n```antt\n{root_spec_text}\n```"
                kind = (
                    "loop invariants and termination measures (`proofs/Invariants.antt`)"
                    if is_inv
                    else f"AnTT verification proofs (`{rel_in_crate}`)"
                )
                instruction = (
                    f"Write the {kind} for Rattle crate `{crate_name}` to verify this Rattle code:\n\n"
                    f"```rattle\n{matching_rt}\n```{spec_ctx}"
                )
            response = f"```antt // {rel_in_crate}\n{pr_text}\n```"
            cat = "antt_invariants" if is_inv else "antt_proof"
            examples.append(
                SFTExample(
                    id=make_id(cat, rel_pr),
                    category=cat,
                    source=rel_pr,
                    instruction=instruction,
                    response=response,
                )
            )

    return examples


def chunk_markdown_by_heading(md_text: str, max_chars: int = 4200) -> list[tuple[str, str]]:
    """Split a Markdown document into (heading, body) sections cleanly bounded by max_chars."""
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if len(body) < 120:
            return
        if len(body) <= max_chars:
            sections.append((current_heading, body))
        else:
            # Split on paragraph boundaries
            paras = body.split("\n\n")
            buf: list[str] = []
            part = 1
            for p in paras:
                candidate = "\n\n".join(buf + [p])
                if len(candidate) > max_chars and buf:
                    sections.append((f"{current_heading} (Part {part})", "\n\n".join(buf)))
                    part += 1
                    buf = [p]
                else:
                    buf.append(p)
            if buf:
                title = f"{current_heading} (Part {part})" if part > 1 else current_heading
                sections.append((title, "\n\n".join(buf)))

    for line in md_text.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            flush()
            current_heading = re.sub(r"^#+\s+", "", line).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()
    return sections


def extract_doc_examples(rattle_root: Path) -> list[SFTExample]:
    """Distill crisp technical Q&A examples from Rattle/AnTT guides, references, and skills."""
    examples: list[SFTExample] = []
    doc_paths = [
        ("Rattle Guide", rattle_root / "rattle/docs/GUIDE.md"),
        ("Rattle Reference", rattle_root / "rattle/docs/REFERENCE.md"),
        ("Rattle Hand Proofs", rattle_root / "rattle/docs/BY_HAND.md"),
        ("Rattle Skill", rattle_root / "skills/rattle/SKILL.md"),
        ("Rattle Lemmas Reference", rattle_root / "skills/rattle/references/lemmas.md"),
        ("Rattle Error Fixes", rattle_root / "skills/rattle/references/errors.md"),
        ("Rattle Large Crates", rattle_root / "skills/rattle/references/large.md"),
        ("AnTT Skill", rattle_root / "skills/antt/SKILL.md"),
        ("AnTT Primer", rattle_root / "antt/docs/primer.md"),
        ("AnTT Tactics", rattle_root / "antt/docs/primer-tactics.md"),
        ("AnTT Pitfalls", rattle_root / "antt/docs/primer-pitfalls.md"),
        ("AnTT Goals", rattle_root / "antt/docs/primer-goals.md"),
    ]
    for doc_title, path in doc_paths:
        if not path.exists():
            continue
        text = path.read_text(errors="ignore")
        if text.startswith("---\n"):
            parts = text.split("\n---\n", 1)
            if len(parts) == 2:
                text = parts[1]
        rel = path.relative_to(rattle_root).as_posix()
        for idx, (heading, body) in enumerate(chunk_markdown_by_heading(text)):
            instruction = (
                f"Explain '{heading}' in {doc_title}, including exact Rattle/AnTT syntax, "
                f"common pitfalls, and idiomatic examples."
            )
            examples.append(
                SFTExample(
                    id=make_id("docs_qa", rel, str(idx)),
                    category="docs_qa",
                    source=f"{rel}#{heading}",
                    instruction=instruction,
                    response=body,
                )
            )
    return examples


def extract_all_sft(
    rattle_root: Path = DEFAULT_RATTLE_ROOT,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_examples: int = 1800,
) -> list[dict]:
    crate_examples = extract_crate_examples(rattle_root)
    doc_examples = extract_doc_examples(rattle_root)

    # Deduplicate by response hash while preserving deterministic category balance
    seen_hashes: set[str] = set()
    by_cat: dict[str, list[SFTExample]] = {
        "rt_implementation": [],
        "antt_invariants": [],
        "antt_proof": [],
        "antt_spec": [],
        "docs_qa": [],
    }
    for ex in crate_examples + doc_examples:
        h = hashlib.sha256(ex.response.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        by_cat.setdefault(ex.category, []).append(ex)

    # Prioritize core verified programs/examples over bulk library internals
    def priority_key(ex: SFTExample) -> tuple[int, str]:
        if "rattle/tests/programs/" in ex.source:
            return (0, ex.source)
        if "rattle/examples/" in ex.source:
            return (1, ex.source)
        if "skills/" in ex.source or "rattle/docs/" in ex.source:
            return (0, ex.source)
        return (2, ex.source)

    for cat in by_cat:
        by_cat[cat].sort(key=priority_key)

    # Balanced cap per category so the total lands crisply in ~1,200–1,800 high-signal examples
    caps = {
        "rt_implementation": 450,
        "antt_invariants": 250,
        "antt_proof": 500,
        "antt_spec": 350,
        "docs_qa": 250,
    }
    selected: list[SFTExample] = []
    for cat, cap in caps.items():
        selected.extend(by_cat.get(cat, [])[:cap])

    selected = selected[:max_examples]
    records = [ex.to_record() for ex in selected]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SFT dataset from third_party/rattle")
    parser.add_argument("--rattle-root", type=Path, default=DEFAULT_RATTLE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-examples", type=int, default=1800)
    args = parser.parse_args()

    records = extract_all_sft(args.rattle_root, args.output, args.max_examples)
    counts: dict[str, int] = {}
    for r in records:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(f"Wrote {len(records)} SFT examples to {args.output}")
    for k, v in sorted(counts.items()):
        print(f"  {k:20s}: {v}")


if __name__ == "__main__":
    main()
