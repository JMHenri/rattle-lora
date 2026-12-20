"""Code parser, anti-cheat linter, and 3-tier grading harness for Rattle-100 & Rattle-Train-RL.

Grades every candidate submission on three independent tiers:
  1. `compile_ok`    (Compile@1):   Plain Rattle crate + hidden test runner compiles cleanly.
  2. `io_pass`       (Pass@1 I/O):  Hidden LeetCode-style I/O test binary exits 0 (all tests pass).
  3. `verified_pass` (Verified@1):  `io_pass` AND full AnTT formal verification passes with 0 cheats.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional


@dataclass
class ParsedSubmission:
    src_lib_rt: str = ""
    specs_lib_antt: str = ""
    proofs_invariants_antt: str = ""
    proofs_lib_antt: str = ""
    extra_files: dict[str, str] = field(default_factory=dict)
    raw_text: str = ""


@dataclass
class AntiCheatResult:
    passed: bool
    flags: list[str] = field(default_factory=list)
    details: dict[str, str] = field(default_factory=dict)


@dataclass
class GradeResult:
    problem_id: str
    slug: str
    compile_ok: bool = False
    io_pass: bool = False
    verified_pass: bool = False
    anti_cheat: AntiCheatResult = field(default_factory=lambda: AntiCheatResult(passed=False))
    compile_stdout: str = ""
    compile_stderr: str = ""
    io_stdout: str = ""
    io_stderr: str = ""
    verify_stdout: str = ""
    verify_stderr: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "problem_id": self.problem_id,
            "slug": self.slug,
            "compile_ok": self.compile_ok,
            "io_pass": self.io_pass,
            "verified_pass": self.verified_pass,
            "anti_cheat_passed": self.anti_cheat.passed,
            "cheat_flags": self.anti_cheat.flags,
            "cheat_details": self.anti_cheat.details,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Code Extraction / Parsing
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(
    r"(?P<context>(?:^[^\n`]{0,120}\n){0,2})```(?P<info>[^\n]*)\n(?P<body>.*?)```",
    re.MULTILINE | re.DOTALL,
)


def _classify_target_path(info: str, context: str, body: str) -> Optional[str]:
    """Identify which crate file a fenced block belongs to."""
    combined = f"{info}\n{context}".lower()
    # Explicit path matches first
    if "proofs/invariants.antt" in combined or "invariants.antt" in combined:
        return "proofs/Invariants.antt"
    if "proofs/lib.antt" in combined:
        return "proofs/Lib.antt"
    if "specs/lib.antt" in combined:
        return "specs/Lib.antt"
    if "src/lib.rt" in combined or "lib.rt" in combined:
        return "src/lib.rt"

    lang = info.strip().split()[0].lower() if info.strip() else ""
    # Heuristic classification by AnTT / Rattle content
    if lang in ("antt", "agda"):
        if "mod invariants" in body or "-given" in body:
            return "proofs/Invariants.antt"
        if "mod proofs" in body or "default_tactic" in body or "-needs" in body:
            return "proofs/Lib.antt"
        return "specs/Lib.antt"

    if lang in ("rattle", "rust", "rt", "rs") or "pub fn " in body:
        return "src/lib.rt"

    # Generic path match `// path/to/file`
    m = re.search(r"(?:src|specs|proofs)/[\w./-]+\.(?:rt|antt)", info)
    if m:
        return m.group(0)
    return None


def parse_submission(raw_text: str) -> ParsedSubmission:
    """Extract `src/lib.rt`, `specs/Lib.antt`, `proofs/Invariants.antt`, and `proofs/Lib.antt` from model output."""
    parsed = ParsedSubmission(raw_text=raw_text)
    if not raw_text or not raw_text.strip():
        return parsed

    for match in _FENCE_RE.finditer(raw_text):
        info = match.group("info").strip()
        context = match.group("context") or ""
        body = match.group("body").strip()
        if not body:
            continue
        target = _classify_target_path(info, context, body)
        if target == "src/lib.rt":
            # Prefer the first substantive src/lib.rt unless empty
            if not parsed.src_lib_rt or "pub fn " in body:
                parsed.src_lib_rt = body
        elif target == "specs/Lib.antt":
            parsed.specs_lib_antt = body
        elif target == "proofs/Invariants.antt":
            parsed.proofs_invariants_antt = body
        elif target == "proofs/Lib.antt":
            parsed.proofs_lib_antt = body
        elif target is not None:
            parsed.extra_files[target] = body

    # Fallback: raw un-fenced Rattle code
    if not parsed.src_lib_rt and "pub fn " in raw_text and "```" not in raw_text:
        parsed.src_lib_rt = raw_text.strip()

    return parsed


# ---------------------------------------------------------------------------
# Anti-Cheat Linter
# ---------------------------------------------------------------------------

def _strip_rt_comments(code: str) -> str:
    # Remove /* ... */ and // ... comments while keeping strings
    no_block = re.sub(r"/\*.*?\*/", " ", code, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", "", no_block)
    return no_line


def _strip_antt_comments(code: str) -> str:
    no_block = re.sub(r"\{-.*?-\}", " ", code, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_pinned_prefix_from_code(rt_code: str, fn_name: str) -> Optional[str]:
    """Extract from start of file (or attributes before fn_name) up to the function body `{`."""
    cleaned = _strip_rt_comments(rt_code)
    # Locate the target pub fn declaration and its leading attributes/requires/ensures
    fn_pat = re.compile(rf"\bpub\s+fn\s+{re.escape(fn_name)}\b")
    m = fn_pat.search(cleaned)
    if not m:
        return None
    # Walk backwards from `pub fn` to capture contiguous attributes / crate attrs / ghost imports
    prefix = cleaned[: m.start()]
    after = cleaned[m.start() :]

    # Walk forward over signature + clauses to find the opening `{` of the function body
    # Clauses look like `requires ... { ... }`, `ensures ... { ... }`, `total_if { ... }`, `panics_only_if { ... }`, `spec { ... }`
    pos = 0
    n = len(after)
    # First skip parameter list and return type up to first `{` or clause keyword
    clause_kw = re.compile(r"\b(?:requires|ensures|total_if|panics_only_if|spec|canceled|always|ghost)\b")
    while pos < n:
        brace_idx = after.find("{", pos)
        if brace_idx == -1:
            return None
        between = after[pos:brace_idx]
        if clause_kw.search(between):
            # Skip balanced braces of this clause
            depth = 0
            k = brace_idx
            while k < n:
                if after[k] == "{":
                    depth += 1
                elif after[k] == "}":
                    depth -= 1
                    if depth == 0:
                        pos = k + 1
                        break
                k += 1
            else:
                return None
        else:
            # This `{` is the function body opening brace!
            return (prefix + after[:brace_idx]).strip()
    return None


def _contains_antt_hole(antt_code: str) -> bool:
    """Detect AnTT proof holes (`?`, `?name`, `{! ... !}`) while ignoring valid names like `get_elem?`."""
    cleaned = _strip_antt_comments(antt_code)
    if "{!" in cleaned or "!}" in cleaned:
        return True
    # Match `?` that is NOT immediately preceded by a word character (so `get_elem?` is allowed,
    # whereas `= ?`, `= ?goal`, `rw p ?rest`, `(?)` are caught!)
    return bool(re.search(r"(?<![A-Za-z0-9_])(\?[A-Za-z0-9_-]*)", cleaned))


def audit_submission(
    parsed: ParsedSubmission,
    problem: dict,
    check_proof_holes: bool = True,
) -> AntiCheatResult:
    """Run strict anti-cheat audit against a problem's pinned contract and verification rules."""
    flags: list[str] = []
    details: dict[str, str] = {}

    rt = parsed.src_lib_rt
    if not rt.strip():
        flags.append("missing_src_lib_rt")
        details["missing_src_lib_rt"] = "No `src/lib.rt` code block found."
        return AntiCheatResult(passed=False, flags=flags, details=details)

    rt_clean = _strip_rt_comments(rt)
    slug = problem["slug"]
    pinned_header = problem["signature_and_contract"].strip()

    # 1. Forbidden Rust dialect bypass
    if re.search(r"dialect\s*\(\s*Rust\s*\)", rt_clean):
        flags.append("rust_dialect_cheat")
        details["rust_dialect_cheat"] = "Submission uses `#![dialect(Rust)]`, which is forbidden."

    # 2. Forbidden unsafe code
    if re.search(r"\bunsafe\b", rt_clean):
        flags.append("unsafe_cheat")
        details["unsafe_cheat"] = "Submission uses `unsafe`, which is forbidden."

    # 3. Forbidden unconfined / exit / process / fs cheats inside library
    if re.search(r"#\[\s*unconfined\s*\]|\bstd::process\b|\bstd::fs\b|\bextern\s+\"C\"", rt_clean):
        flags.append("unconfined_or_ffi_cheat")
        details["unconfined_or_ffi_cheat"] = "Library code must not use `#[unconfined]`, FFI, process, or filesystem APIs."

    # 4. Forbidden build/proof bypass keywords across all submitted files
    all_files = {
        "src/lib.rt": rt_clean,
        "specs/Lib.antt": _strip_antt_comments(parsed.specs_lib_antt),
        "proofs/Invariants.antt": _strip_antt_comments(parsed.proofs_invariants_antt),
        "proofs/Lib.antt": _strip_antt_comments(parsed.proofs_lib_antt),
    }
    for fname, content in all_files.items():
        if re.search(r"proved\s*=\s*False|\bunproved\b|\baxioms?\b|\badmit\b|\bsorry\b", content):
            flags.append("proof_bypass_or_axiom")
            details["proof_bypass_or_axiom"] = f"Forbidden verification bypass token found in `{fname}`."
            break

    # 5. Forbidden proof holes in AnTT files
    if check_proof_holes:
        for fname in ("specs/Lib.antt", "proofs/Invariants.antt", "proofs/Lib.antt"):
            content = all_files[fname]
            if content and _contains_antt_hole(content):
                flags.append("proof_hole")
                details["proof_hole"] = f"Unfilled AnTT proof hole (`?` or `{{! !}}`) found in `{fname}`."
                break

    # 6. Pinned contract preservation check (no signature mutation, no requires strengthening, no ensures weakening)
    # Allow helper functions before/after ONLY if the pinned target header appears verbatim (normalized ws)
    pinned_norm = _normalize_ws(_strip_rt_comments(pinned_header))
    rt_norm = _normalize_ws(rt_clean)
    if pinned_norm not in rt_norm:
        # Also check specifically extracted header up to body `{`
        extracted = _extract_pinned_prefix_from_code(rt, slug)
        if extracted is None or pinned_norm not in _normalize_ws(extracted):
            flags.append("contract_tampered")
            details["contract_tampered"] = (
                f"Pinned signature/contract for `pub fn {slug}` was missing or modified."
            )

    # 7. Stub / unimplemented check
    if re.search(r"\btodo!\s*\(|\bunimplemented!\s*\(", rt_clean):
        flags.append("unimplemented_stub")
        details["unimplemented_stub"] = "Submission contains `todo!()` or `unimplemented!()`."

    # 8. Pinned specs/Lib.antt tamper check (if benchmark pins specs_antt and model emitted one)
    pinned_specs = problem.get("specs_antt", "").strip()
    if pinned_specs and parsed.specs_lib_antt.strip():
        if _normalize_ws(_strip_antt_comments(pinned_specs)) != _normalize_ws(
            _strip_antt_comments(parsed.specs_lib_antt)
        ):
            flags.append("spec_tampered")
            details["spec_tampered"] = "Submission modified the pinned `specs/Lib.antt` specification."

    return AntiCheatResult(passed=len(flags) == 0, flags=flags, details=details)


# ---------------------------------------------------------------------------
# Workspace Materializer & 3-Tier Grading Harness
# ---------------------------------------------------------------------------

def materialize_eval_workspace(
    work_dir: Path,
    parsed: ParsedSubmission,
    problem: dict,
    rattle_repo_dir: Path,
    proved: bool = True,
    fallback_default_tactic: bool = True,
) -> Path:
    """Create a standalone Bazel module with `//solution` and `//harness:test_runner`."""
    work_dir.mkdir(parents=True, exist_ok=True)

    # Copy .bazelversion and .bazelrc if present in rattle_repo_dir
    for cfg in (".bazelversion", ".bazelrc"):
        src_cfg = rattle_repo_dir / "rattle/tests/outside" / cfg
        if src_cfg.exists():
            text = src_cfg.read_text()
            if cfg == ".bazelrc":
                text = text.replace("../..", str(rattle_repo_dir / "rattle"))
            (work_dir / cfg).write_text(text)

    rattle_sub = rattle_repo_dir / "rattle"
    (work_dir / "MODULE.bazel").write_text(
        'bazel_dep(name = "rattle")\n'
        "local_path_override(\n"
        '    module_name = "rattle",\n'
        f'    path = "{rattle_sub.as_posix()}",\n'
        ")\n"
    )

    # Solution crate (always uses benchmark-pinned specs/Lib.antt if present)
    sol_dir = work_dir / "solution"
    (sol_dir / "src").mkdir(parents=True, exist_ok=True)
    (sol_dir / "src/lib.rt").write_text(parsed.src_lib_rt + "\n")

    pinned_specs = problem.get("specs_antt", "").strip()
    spec_content = pinned_specs or parsed.specs_lib_antt.strip()
    if spec_content:
        (sol_dir / "specs").mkdir(parents=True, exist_ok=True)
        (sol_dir / "specs/Lib.antt").write_text(spec_content + "\n")

    proofs_lib = parsed.proofs_lib_antt.strip()
    if not proofs_lib and fallback_default_tactic:
        proofs_lib = (
            "from RattleGenerated.Prelude use ThisTarget\n"
            "mod proofs ⦃this_target : ThisTarget⦄ where\n\n"
            "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic"
        )
    if proofs_lib or parsed.proofs_invariants_antt.strip():
        (sol_dir / "proofs").mkdir(parents=True, exist_ok=True)
        if proofs_lib:
            (sol_dir / "proofs/Lib.antt").write_text(proofs_lib + "\n")
        if parsed.proofs_invariants_antt.strip():
            (sol_dir / "proofs/Invariants.antt").write_text(parsed.proofs_invariants_antt.strip() + "\n")

    proved_attr = "" if proved else "    proved = False,\n"
    (sol_dir / "BUILD.bazel").write_text(
        'load("@rattle//bazel:rules.bzl", "rattle_library")\n\n'
        "rattle_library(\n"
        '    name = "solution",\n'
        f"{proved_attr}"
        '    deps = ["@rattle//library/std"],\n'
        '    visibility = ["//visibility:public"],\n'
        ")\n"
    )

    # Hidden test harness crate (always unproved so it tests I/O behavior independently)
    harness_dir = work_dir / "harness"
    (harness_dir / "src").mkdir(parents=True, exist_ok=True)
    (harness_dir / "src/main.rt").write_text(problem["hidden_tests_rt"].strip() + "\n")
    (harness_dir / "BUILD.bazel").write_text(
        'load("@rattle//bazel:rules.bzl", "rattle_binary")\n\n'
        "rattle_binary(\n"
        '    name = "test_runner",\n'
        "    proved = False,\n"
        '    deps = ["//solution", "@rattle//library/std"],\n'
        ")\n"
    )

    return work_dir


def _run_cmd(cmd: list[str], cwd: Path, timeout_sec: int) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env={**os.environ},
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, str(exc.stdout or ""), f"TIMEOUT after {timeout_sec}s: {exc.stderr or ''}"
    except FileNotFoundError as exc:
        return 127, "", f"COMMAND NOT FOUND: {exc}"


def grade_submission(
    raw_output: str,
    problem: dict,
    rattle_repo_dir: Path = Path(__file__).resolve().parents[2] / "third_party" / "rattle",
    bazel_bin: str = "bazel",
    timeout_sec: int = 180,
    run_verify: bool = True,
    custom_runner: Optional[Callable[[list[str], Path, int], tuple[int, str, str]]] = None,
) -> GradeResult:
    """Evaluate a candidate model completion on Compile@1, Pass@1 I/O, and Verified@1."""
    parsed = parse_submission(raw_output)
    # Tier 1+2 audit (allow missing proofs / proof holes during unproved compile+I/O check,
    # while still blocking dialect(Rust), unsafe, contract tampering, and stubs!)
    base_audit = audit_submission(parsed, problem, check_proof_holes=False)
    full_audit = audit_submission(parsed, problem, check_proof_holes=True)

    result = GradeResult(
        problem_id=problem["id"],
        slug=problem["slug"],
        anti_cheat=full_audit,
    )

    # Hard block on core cheats (dialect(Rust), unsafe, contract tampering, missing code, axioms)
    blocking_flags = set(base_audit.flags)
    if blocking_flags:
        result.error = f"Blocked by anti-cheat linter: {sorted(blocking_flags)}"
        return result

    runner = custom_runner or _run_cmd

    with tempfile.TemporaryDirectory(prefix=f"rattle_eval_{problem['slug']}_") as tmp:
        tmp_path = Path(tmp)

        # Stage 1 & 2: Unproved build of solution + hidden test runner -> Compile@1 & Pass@1 I/O
        io_ws = materialize_eval_workspace(
            tmp_path / "io_ws",
            parsed,
            problem,
            rattle_repo_dir=rattle_repo_dir,
            proved=False,
        )
        rc, out, err = runner([bazel_bin, "build", "//harness:test_runner"], io_ws, timeout_sec)
        result.compile_stdout = out
        result.compile_stderr = err
        if rc != 0:
            return result
        result.compile_ok = True

        # Execute the hidden LeetCode test binary
        bin_path = io_ws / "bazel-bin/harness/test_runner"
        io_cmd = [str(bin_path)] if bin_path.exists() else [bazel_bin, "run", "//harness:test_runner"]
        rc_io, out_io, err_io = runner(io_cmd, io_ws, 30)
        result.io_stdout = out_io
        result.io_stderr = err_io
        if rc_io != 0:
            return result
        result.io_pass = True

        # Stage 3: Full formal AnTT verification -> Verified@1
        if run_verify and full_audit.passed:
            ver_ws = materialize_eval_workspace(
                tmp_path / "verify_ws",
                parsed,
                problem,
                rattle_repo_dir=rattle_repo_dir,
                proved=True,
            )
            rc_v, out_v, err_v = runner([bazel_bin, "build", "//solution:solution"], ver_ws, timeout_sec)
            result.verify_stdout = out_v
            result.verify_stderr = err_v
            if rc_v == 0:
                result.verified_pass = True

    return result
