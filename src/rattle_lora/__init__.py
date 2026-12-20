"""Rattle-100 Benchmark, SFT Corpus, Rattle-Train-RL, and Anti-Cheat Verification Harness."""

from .toolchain import (
    CandidateGrade,
    ToolchainConfig,
    compile_and_run_io,
    compute_rattle_reward,
    format_gold_submission,
    grade_batch_parallel,
    grade_candidate,
    load_toolchain,
    verify_formal_proof,
)
from .verifier import (
    AntiCheatResult,
    GradeResult,
    ParsedSubmission,
    audit_submission,
    grade_submission,
    parse_submission,
)

__all__ = [
    "AntiCheatResult",
    "CandidateGrade",
    "GradeResult",
    "ParsedSubmission",
    "ToolchainConfig",
    "audit_submission",
    "compile_and_run_io",
    "compute_rattle_reward",
    "format_gold_submission",
    "grade_batch_parallel",
    "grade_candidate",
    "grade_submission",
    "load_toolchain",
    "parse_submission",
    "verify_formal_proof",
]
