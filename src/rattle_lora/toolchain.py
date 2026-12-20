"""Parallel standalone Rattle compiler + AnTT verifier runner and shaped RL reward.

Reads `/cache/rattle_toolchain/READY.json` (or explicit fallback CLI paths), extracts the
self-contained `toolchain_bundle.tar.zst` to fast local NVMe (`/tmp/rattle_toolchain`),
and runs candidate submissions through:

  1. Fast Path (`compile_and_run_io`):
       `rattle build --unproved` against prebuilt `stdlib/*.rti` (<300ms per candidate)
       + native x86-64 hidden test binary execution with strict 5s timeout.
  2. Verified Path (`verify_formal_proof`):
       Invoked ONLY when `compile_ok` AND `io_pass` AND `audit_ok`.
       Runs real `rattle theorem --trial` (fast proof check) or full `rattle theorem`
       with strict 30s timeout.
  3. Shaped RL Reward (`compute_rattle_reward`):
       - Anti-cheat failure -> 0.0 (strict zero, even if compile/IO mocked true)
       - compile_ok         -> +0.25
       - io_pass            -> +0.45 (cumulative 0.70)
       - verified_pass      -> +0.30 (cumulative 1.00)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .verifier import AntiCheatResult, ParsedSubmission, audit_submission, parse_submission

DEFAULT_CACHE_ROOT = "/cache/rattle_toolchain"
DEFAULT_LOCAL_DIR = "/tmp/rattle_toolchain"
DEFAULT_STDLIB_CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")
DEFAULT_DIRECT_DEPS = ("core", "std")

MALLOC_TUNING_ENV = {
    "GLIBC_TUNABLES": (
        "glibc.malloc.top_pad=67108864:"
        "glibc.malloc.hugetlb=1:"
        "glibc.malloc.tcache_count=1000"
    )
}

DEFAULT_PROOF_FALLBACK = (
    "from RattleGenerated.Prelude use ThisTarget\n"
    "mod proofs ⦃this_target : ThisTarget⦄ where\n\n"
    "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic"
)

VALID_RL_VERIFY_MODES = ("full", "trial", "io_plus_proved_easy", "fast_io")

# Runner callback signature: (cmd, cwd, timeout_sec, env) -> (returncode, stdout, stderr)
RunnerFn = Callable[[list[str], Path, int, dict[str, str]], tuple[int, str, str]]

_EXTRACT_LOCK = threading.Lock()


@dataclass
class ToolchainConfig:
    """Resolved paths and manifest metadata for standalone Rattle + AnTT execution."""

    root_dir: Path
    rattle_bin: Path
    antt_bin: Path
    stdlib_dir: Path
    logic_dir: Path
    stdlib_crates: list[str] = field(default_factory=lambda: list(DEFAULT_STDLIB_CRATES))
    direct_deps: list[str] = field(default_factory=lambda: list(DEFAULT_DIRECT_DEPS))
    logic_libs_order: list[str] = field(default_factory=list)
    linux_logic_libs_order: list[str] = field(default_factory=list)
    theorem_stdlib_interfaces: list[str] = field(default_factory=list)
    theorem_stdlib_contracts: list[str] = field(default_factory=list)
    verdict_stdlib_theorems_order: list[str] = field(default_factory=list)
    ready_json: dict[str, Any] = field(default_factory=dict)

    def env(self) -> dict[str, str]:
        out = os.environ.copy()
        out.update(MALLOC_TUNING_ENV)
        bin_dir = str(self.rattle_bin.parent)
        out["PATH"] = f"{bin_dir}:{out.get('PATH', '')}"
        return out


@dataclass
class CandidateGrade:
    """Full grading record for one candidate completion."""

    problem_id: str
    slug: str
    difficulty: str
    audit_ok: bool
    cheat_flags: list[str] = field(default_factory=list)
    cheat_details: dict[str, str] = field(default_factory=dict)
    compile_ok: bool = False
    io_pass: bool = False
    verified_pass: bool = False
    reward: float = 0.0
    compile_ms: float = 0.0
    io_ms: float = 0.0
    verify_ms: float = 0.0
    verify_skipped: bool = False
    compile_stderr: str = ""
    verify_stderr: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "slug": self.slug,
            "difficulty": self.difficulty,
            "audit_ok": self.audit_ok,
            "cheat_flags": self.cheat_flags,
            "cheat_details": self.cheat_details,
            "compile_ok": self.compile_ok,
            "io_pass": self.io_pass,
            "verified_pass": self.verified_pass,
            "reward": self.reward,
            "compile_ms": round(self.compile_ms, 2),
            "io_ms": round(self.io_ms, 2),
            "verify_ms": round(self.verify_ms, 2),
            "verify_skipped": self.verify_skipped,
            "compile_stderr": self.compile_stderr,
            "verify_stderr": self.verify_stderr,
        }


def _default_subprocess_runner(
    cmd: list[str],
    cwd: Path,
    timeout_sec: int,
    env: dict[str, str],
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out_s, f"TIMEOUT after {timeout_sec}s: {err_s}".strip()
    except FileNotFoundError as exc:
        return 127, "", f"COMMAND NOT FOUND: {exc}"
    except Exception as exc:
        return 1, "", f"SUBPROCESS ERROR: {exc}"


def _truncate_snippet(text: str, max_chars: int = 2400) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[-(max_chars - len(head) - 16) :]
    return f"{head}\n...[truncated]...\n{tail}"


def _extract_bundle_if_needed(bundle_tar: Path, local_dir: Path) -> None:
    """Thread-safe extraction of `toolchain_bundle.tar.zst` to fast local NVMe."""
    marker = local_dir / ".extracted_ok"
    if marker.exists() and (local_dir / "bin" / "rattle").exists() and (local_dir / "manifest.json").exists():
        return
    with _EXTRACT_LOCK:
        if marker.exists() and (local_dir / "bin" / "rattle").exists() and (local_dir / "manifest.json").exists():
            return
        tmp_dir = Path(f"{local_dir}.extracting_{os.getpid()}")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["tar", "-I", "zstd -T0", "-xf", str(bundle_tar), "-C", str(tmp_dir)],
            check=True,
        )
        rattle_bin = tmp_dir / "bin" / "rattle"
        antt_bin = tmp_dir / "bin" / "antt"
        if rattle_bin.exists():
            os.chmod(rattle_bin, 0o755)
        if antt_bin.exists():
            os.chmod(antt_bin, 0o755)
        (tmp_dir / ".extracted_ok").write_text("ok\n")
        if local_dir.exists():
            shutil.rmtree(local_dir)
        tmp_dir.rename(local_dir)


def load_toolchain(
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    local_dir: str | Path = DEFAULT_LOCAL_DIR,
    extract_bundle: bool = True,
) -> ToolchainConfig:
    """Resolve standalone Rattle + AnTT toolchain from READY.json (or fallback paths)."""
    cache_path = Path(cache_root)
    local_path = Path(local_dir)
    ready_path = cache_path / "READY.json"
    ready_data: dict[str, Any] = {}
    if ready_path.exists():
        ready_data = json.loads(ready_path.read_text(encoding="utf-8"))

    artifacts = ready_data.get("artifacts", {}) if isinstance(ready_data, dict) else {}
    bundle_tar = Path(artifacts.get("toolchain_bundle_tar_zst", cache_path / "toolchain_bundle.tar.zst"))

    root_dir = cache_path
    if extract_bundle and bundle_tar.exists():
        _extract_bundle_if_needed(bundle_tar, local_path)
        root_dir = local_path
    elif (local_path / "bin" / "rattle").exists() and (local_path / "manifest.json").exists():
        root_dir = local_path

    # Load manifest.json if present inside extracted bundle
    manifest: dict[str, Any] = {}
    manifest_path = root_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rattle_bin = root_dir / "bin" / "rattle"
    if not rattle_bin.exists() and artifacts.get("rattle_bin"):
        rattle_bin = Path(artifacts["rattle_bin"])

    antt_bin = root_dir / "bin" / "antt"
    if not antt_bin.exists() and artifacts.get("antt_bin"):
        antt_bin = Path(artifacts["antt_bin"])

    stdlib_dir = root_dir / "stdlib"
    if not stdlib_dir.exists():
        fallback_rti = Path(artifacts.get("stdlib_rti_dir", cache_path / "stdlib_rti"))
        if fallback_rti.exists():
            stdlib_dir = fallback_rti

    logic_dir = root_dir / "logic"

    stdlib_crates = list(manifest.get("stdlib_crates") or DEFAULT_STDLIB_CRATES)
    logic_libs_order = list(manifest.get("logic_libs_order") or [])
    linux_logic_libs_order = list(manifest.get("linux_logic_libs_order") or logic_libs_order)
    if not logic_libs_order and (logic_dir / "libs").is_dir():
        logic_libs_order = sorted(p.name for p in (logic_dir / "libs").iterdir() if p.is_dir())
    if not linux_logic_libs_order:
        linux_logic_libs_order = list(logic_libs_order)

    return ToolchainConfig(
        root_dir=root_dir,
        rattle_bin=rattle_bin,
        antt_bin=antt_bin,
        stdlib_dir=stdlib_dir,
        logic_dir=logic_dir,
        stdlib_crates=stdlib_crates,
        direct_deps=list(DEFAULT_DIRECT_DEPS),
        logic_libs_order=logic_libs_order,
        linux_logic_libs_order=linux_logic_libs_order,
        theorem_stdlib_interfaces=list(manifest.get("theorem_stdlib_interfaces") or []),
        theorem_stdlib_contracts=list(manifest.get("theorem_stdlib_contracts") or []),
        verdict_stdlib_theorems_order=list(manifest.get("verdict_stdlib_theorems_order") or []),
        ready_json=ready_data,
    )


# ---------------------------------------------------------------------------
# Command Builders (Pure Python, Unit-Testable on CPU)
# ---------------------------------------------------------------------------

def build_unproved_compile_cmd(
    tc: ToolchainConfig,
    sol_lib_rt: Path,
    harness_main_rt: Path,
    out_bin: Path,
    solution_crate: str = "solution",
    harness_crate: str = "test_runner",
) -> list[str]:
    """Build standalone `rattle build --unproved` command for `solution` lib + hidden `test_runner`."""
    cmd = [
        str(tc.rattle_bin),
        "build",
        "--unproved",
        "--crate-name",
        harness_crate,
        "--output",
        str(out_bin),
        "--library-crates",
        ",".join(tc.stdlib_crates),
    ]
    for crate in tc.stdlib_crates:
        cmd.append(f"{crate}={tc.stdlib_dir / f'{crate}.rti'}")
    deps_csv = ",".join(tc.direct_deps)
    cmd.append(f"{solution_crate}={sol_lib_rt},{deps_csv}")
    cmd.append(f"{harness_crate}={harness_main_rt},{deps_csv},{solution_crate}")
    return cmd


def build_verify_cmd(
    tc: ToolchainConfig,
    crate_dir: Path,
    out_dir: Path,
    crate_name: str = "solution",
    trial: bool = True,
    threads: int = 4,
) -> list[str]:
    """Build standalone `rattle theorem [--trial]` command to formally verify `solution`."""
    ext = "trial" if trial else "theorem"
    out_path = out_dir / f"{crate_name}.{ext}"

    cmd: list[str] = [str(tc.rattle_bin), "theorem"]
    if trial:
        cmd.append("--trial")
    cmd.extend(
        [
            "--crate-name",
            crate_name,
            "--threads",
            str(max(1, int(threads))),
            "--output",
            str(out_path),
            "--logic-hashes",
            str(tc.logic_dir / "logic.hashes"),
            "--checked-logic",
            str(tc.logic_dir / "checked_logic"),
        ]
    )
    for lib_name in tc.logic_libs_order:
        cmd.extend(["--logic", f"{lib_name}={tc.logic_dir / 'libs' / lib_name / 'src'}"])

    # Interfaces for direct dependencies (core + std)
    if tc.theorem_stdlib_interfaces:
        for iface_name in tc.theorem_stdlib_interfaces:
            cmd.extend(["--interface", str(tc.stdlib_dir / iface_name)])
    else:
        for dep in tc.direct_deps:
            cmd.extend(["--interface", str(tc.stdlib_dir / f"{dep}.rti")])

    # Contracts for all stdlib crates
    if tc.theorem_stdlib_contracts:
        for c_name in tc.theorem_stdlib_contracts:
            cmd.extend(["--contracts", str(tc.stdlib_dir / c_name)])
    else:
        for crate in tc.stdlib_crates:
            cmd.extend(["--contracts", str(tc.stdlib_dir / f"{crate}.contracts")])

    # Precomputed contract records speed up `--trial` verification
    if trial:
        for crate in tc.stdlib_crates:
            rec_path = tc.stdlib_dir / f"{crate}.contracts.records"
            if rec_path.exists():
                cmd.extend(["--records", str(rec_path)])

    # Specs, lemmas, and proofs
    specs_dir = crate_dir / "specs"
    if specs_dir.is_dir():
        for f in sorted(specs_dir.rglob("*.antt")):
            rel = f.relative_to(specs_dir).as_posix()
            cmd.extend(["--spec", f"{rel}={f}"])

    lemmas_dir = crate_dir / "lemmas"
    if lemmas_dir.is_dir():
        for f in sorted(lemmas_dir.rglob("*.antt")):
            rel = "Lemmas/" + f.relative_to(lemmas_dir).as_posix()
            cmd.extend(["--spec", f"{rel}={f}"])

    proofs_dir = crate_dir / "proofs"
    if proofs_dir.is_dir():
        for f in sorted(proofs_dir.rglob("*.antt")):
            rel = f.relative_to(proofs_dir).as_posix()
            cmd.extend(["--antt", f"{rel}={f}"])

    cmd.extend(["--untracked", str(crate_dir / "src" / "lib.rt")])
    return cmd


# ---------------------------------------------------------------------------
# Fast Path & Verified Path Execution
# ---------------------------------------------------------------------------

def _write_solution_crate(
    crate_dir: Path,
    parsed: ParsedSubmission,
    problem: dict[str, Any],
    fallback_default_tactic: bool = True,
) -> Path:
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "src" / "lib.rt").write_text(parsed.src_lib_rt.strip() + "\n", encoding="utf-8")

    pinned_specs = (problem.get("specs_antt") or "").strip()
    spec_content = pinned_specs or parsed.specs_lib_antt.strip()
    if spec_content:
        (crate_dir / "specs").mkdir(parents=True, exist_ok=True)
        (crate_dir / "specs" / "Lib.antt").write_text(spec_content + "\n", encoding="utf-8")

    proofs_lib = parsed.proofs_lib_antt.strip()
    if not proofs_lib and fallback_default_tactic:
        proofs_lib = DEFAULT_PROOF_FALLBACK

    invariants = parsed.proofs_invariants_antt.strip()
    if proofs_lib or invariants:
        (crate_dir / "proofs").mkdir(parents=True, exist_ok=True)
        if proofs_lib:
            (crate_dir / "proofs" / "Lib.antt").write_text(proofs_lib + "\n", encoding="utf-8")
        if invariants:
            (crate_dir / "proofs" / "Invariants.antt").write_text(invariants + "\n", encoding="utf-8")

    return crate_dir


def compile_and_run_io(
    parsed: ParsedSubmission,
    problem: dict[str, Any],
    tc: ToolchainConfig,
    compile_timeout_sec: int = 15,
    run_timeout_sec: int = 5,
    runner: Optional[RunnerFn] = None,
) -> tuple[bool, bool, str]:
    """Fast path: compile candidate `src/lib.rt` + hidden `src/main.rt` (`--unproved`) and execute.

    Returns `(compile_ok, io_pass, stderr_snippet)`.
    """
    exec_fn = runner or _default_subprocess_runner
    env = tc.env()

    with tempfile.TemporaryDirectory(prefix=f"rt_io_{problem.get('slug', 'cand')}_") as tmp:
        tmp_path = Path(tmp)
        sol_dir = tmp_path / "solution"
        (sol_dir / "src").mkdir(parents=True)
        sol_lib = sol_dir / "src" / "lib.rt"
        sol_lib.write_text(parsed.src_lib_rt.strip() + "\n", encoding="utf-8")

        harness_dir = tmp_path / "harness"
        (harness_dir / "src").mkdir(parents=True)
        harness_main = harness_dir / "src" / "main.rt"
        harness_main.write_text((problem.get("hidden_tests_rt") or "").strip() + "\n", encoding="utf-8")

        out_bin = tmp_path / "test_runner.unproved"
        compile_cmd = build_unproved_compile_cmd(tc, sol_lib, harness_main, out_bin)
        rc_c, out_c, err_c = exec_fn(compile_cmd, tmp_path, compile_timeout_sec, env)
        if rc_c != 0:
            diag = err_c or out_c or f"rattle build exited with code {rc_c}"
            return False, False, _truncate_snippet(diag)

        if out_bin.exists():
            try:
                os.chmod(out_bin, 0o755)
            except OSError:
                pass

        rc_r, out_r, err_r = exec_fn([str(out_bin)], tmp_path, run_timeout_sec, env)
        if rc_r != 0:
            diag = err_r or out_r or f"test_runner exited with code {rc_r}"
            return True, False, _truncate_snippet(diag)

        return True, True, ""


def verify_formal_proof(
    parsed: ParsedSubmission,
    problem: dict[str, Any],
    tc: ToolchainConfig,
    verify_timeout_sec: int = 30,
    trial: bool = True,
    threads: int = 4,
    runner: Optional[RunnerFn] = None,
) -> tuple[bool, str]:
    """Verified path: formally check `solution` crate via `rattle theorem [--trial]`.

    Returns `(verified_pass, proof_stderr_snippet)`.
    """
    exec_fn = runner or _default_subprocess_runner
    env = tc.env()

    with tempfile.TemporaryDirectory(prefix=f"rt_ver_{problem.get('slug', 'cand')}_") as tmp:
        tmp_path = Path(tmp)
        sol_dir = _write_solution_crate(tmp_path / "solution", parsed, problem, fallback_default_tactic=True)
        out_dir = tmp_path / "out"
        out_dir.mkdir(parents=True)

        verify_cmd = build_verify_cmd(
            tc,
            crate_dir=sol_dir,
            out_dir=out_dir,
            crate_name="solution",
            trial=trial,
            threads=threads,
        )
        rc_v, out_v, err_v = exec_fn(verify_cmd, tmp_path, verify_timeout_sec, env)
        if rc_v != 0:
            diag = err_v or out_v or f"rattle theorem exited with code {rc_v}"
            return False, _truncate_snippet(diag)
        return True, ""


# ---------------------------------------------------------------------------
# Shaped RL Reward & Parallel Batch Grading
# ---------------------------------------------------------------------------

def compute_rattle_reward(
    audit_ok: bool,
    compile_ok: bool,
    io_pass: bool,
    verified_pass: bool,
) -> float:
    """Shaped 3-tier RL reward with strict 0.0 penalty on any anti-cheat violation.

    - Any cheat / contract tamper / proof hole (`not audit_ok`): 0.0
    - `compile_ok`:    +0.25
    - `io_pass`:       +0.45 (cumulative 0.70)
    - `verified_pass`: +0.30 (cumulative 1.00)
    """
    if not audit_ok:
        return 0.0
    reward = 0.0
    if compile_ok:
        reward += 0.25
        if io_pass:
            reward += 0.45
            if verified_pass:
                reward += 0.30
    return round(reward, 4)


def strip_think_wrapper(raw_text: str) -> str:
    """Remove any leading `<think>...</think>` trace so code extraction sees only final output."""
    text = raw_text or ""
    close_tag = "</think>"
    idx = text.rfind(close_tag)
    if idx != -1:
        post = text[idx + len(close_tag) :].strip()
        if post:
            return post
    return text


def format_gold_submission(problem: dict[str, Any]) -> str:
    """Format a benchmark problem's gold reference fields as a standard multi-block submission."""
    blocks = [f"```rattle // src/lib.rt\n{problem['reference_solution_rt'].strip()}\n```"]
    if (problem.get("specs_antt") or "").strip():
        blocks.append(f"```antt // specs/Lib.antt\n{problem['specs_antt'].strip()}\n```")
    if (problem.get("reference_invariants_antt") or "").strip():
        blocks.append(f"```antt // proofs/Invariants.antt\n{problem['reference_invariants_antt'].strip()}\n```")
    if (problem.get("reference_proofs_antt") or "").strip():
        blocks.append(f"```antt // proofs/Lib.antt\n{problem['reference_proofs_antt'].strip()}\n```")
    return "\n\n".join(blocks)


def grade_candidate(
    raw_output: str,
    problem: dict[str, Any],
    tc: ToolchainConfig,
    rl_verify_mode: str = "trial",
    compile_timeout_sec: int = 15,
    run_timeout_sec: int = 5,
    verify_timeout_sec: int = 30,
    verify_threads: int = 4,
    verify_semaphore: Optional[threading.Semaphore] = None,
    runner: Optional[RunnerFn] = None,
) -> CandidateGrade:
    """Grade one candidate submission through anti-cheat -> fast compile+I/O -> formal proof."""
    if rl_verify_mode not in VALID_RL_VERIFY_MODES:
        raise ValueError(f"Unknown rl_verify_mode={rl_verify_mode!r}; expected one of {VALID_RL_VERIFY_MODES}")

    cleaned = strip_think_wrapper(raw_output)
    parsed = parse_submission(cleaned)

    # Full anti-cheat audit (including proof holes, dialect(Rust), unsafe, contract tamper, stubs)
    full_audit: AntiCheatResult = audit_submission(parsed, problem, check_proof_holes=True)

    grade = CandidateGrade(
        problem_id=str(problem.get("id", "")),
        slug=str(problem.get("slug", "")),
        difficulty=str(problem.get("difficulty", "unknown")),
        audit_ok=full_audit.passed,
        cheat_flags=list(full_audit.flags),
        cheat_details=dict(full_audit.details),
    )

    if not full_audit.passed:
        grade.reward = compute_rattle_reward(False, False, False, False)
        grade.compile_stderr = f"Anti-cheat failed: {full_audit.flags}"
        return grade

    # Stage 1 & 2: Fast Path compile + hidden I/O test binary
    t0 = time.perf_counter()
    compile_ok, io_pass, c_err = compile_and_run_io(
        parsed=parsed,
        problem=problem,
        tc=tc,
        compile_timeout_sec=compile_timeout_sec,
        run_timeout_sec=run_timeout_sec,
        runner=runner,
    )
    dt_io = (time.perf_counter() - t0) * 1000.0
    grade.compile_ok = compile_ok
    grade.io_pass = io_pass
    grade.compile_ms = dt_io
    grade.compile_stderr = c_err

    # Stage 3: Verified Path (ONLY invoked if compile_ok AND io_pass AND audit_ok)
    should_verify = False
    use_trial = True
    if compile_ok and io_pass:
        if rl_verify_mode == "full":
            should_verify = True
            use_trial = False
        elif rl_verify_mode == "trial":
            should_verify = True
            use_trial = True
        elif rl_verify_mode == "io_plus_proved_easy":
            should_verify = grade.difficulty == "easy"
            use_trial = True
        elif rl_verify_mode == "fast_io":
            should_verify = False

    if should_verify:
        t1 = time.perf_counter()
        if verify_semaphore is not None:
            with verify_semaphore:
                v_ok, v_err = verify_formal_proof(
                    parsed=parsed,
                    problem=problem,
                    tc=tc,
                    verify_timeout_sec=verify_timeout_sec,
                    trial=use_trial,
                    threads=verify_threads,
                    runner=runner,
                )
        else:
            v_ok, v_err = verify_formal_proof(
                parsed=parsed,
                problem=problem,
                tc=tc,
                verify_timeout_sec=verify_timeout_sec,
                trial=use_trial,
                threads=verify_threads,
                runner=runner,
            )
        grade.verify_ms = (time.perf_counter() - t1) * 1000.0
        grade.verified_pass = v_ok
        grade.verify_stderr = v_err
    else:
        grade.verify_skipped = compile_ok and io_pass

    grade.reward = compute_rattle_reward(
        audit_ok=grade.audit_ok,
        compile_ok=grade.compile_ok,
        io_pass=grade.io_pass,
        verified_pass=grade.verified_pass,
    )
    return grade


def grade_batch_parallel(
    items: list[tuple[str, dict[str, Any]]],
    tc: ToolchainConfig,
    rl_verify_mode: str = "trial",
    max_workers: int = 16,
    verify_concurrency: int = 4,
    verify_threads: int = 4,
    compile_timeout_sec: int = 15,
    run_timeout_sec: int = 5,
    verify_timeout_sec: int = 30,
    runner: Optional[RunnerFn] = None,
) -> list[CandidateGrade]:
    """Grade a batch of `(raw_output, problem)` pairs in parallel, preserving input order."""
    if not items:
        return []

    workers = max(1, min(int(max_workers), len(items)))
    sem = threading.Semaphore(max(1, int(verify_concurrency)))
    results: list[Optional[CandidateGrade]] = [None] * len(items)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {
            pool.submit(
                grade_candidate,
                raw_output,
                problem,
                tc,
                rl_verify_mode,
                compile_timeout_sec,
                run_timeout_sec,
                verify_timeout_sec,
                verify_threads,
                sem,
                runner,
            ): idx
            for idx, (raw_output, problem) in enumerate(items)
        }
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results[idx] = fut.result()

    return [r for r in results if r is not None]
