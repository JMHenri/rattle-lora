"""Verify ALL Rattle-100 and Rattle-Train-RL gold references on Modal CPU (~$0.20).

Mounts `/cache/rattle_toolchain/` from Modal Volume (default `rattle-lora-cache`, override
via `RATTLE_MODAL_VOLUME`), extracts the prebuilt standalone Rattle + AnTT bundle onto fast
local NVMe (`/tmp/rattle_toolchain`), and runs every gold reference through:
  1. Anti-cheat audit (`audit_submission`, 0 cheats / 0 proof holes)
  2. Fast unproved compilation + hidden x86-64 test binary execution (`compile_and_run_io`)
  3. Real AnTT formal proof verification (`rattle theorem` / `rattle theorem --trial`)

Writes a full diagnostic report to:
  results/benchmark_verification.json

Launch (AFTER bootstrap_rattle_modal.py has produced results/bootstrap_report.json):
  uv run --with modal modal run scripts/verify_rattle100_modal.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import modal

    HAS_MODAL = True
except ImportError:
    modal = None  # type: ignore[assignment]
    HAS_MODAL = False

APP_NAME = "rattle-100-gold-verifier-cpu"
VOLUME_NAME = os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")
CACHE_TOOLCHAIN_ROOT = "/cache/rattle_toolchain"
LOCAL_TOOLCHAIN_DIR = "/tmp/rattle_toolchain"

CPU_CORES = 16.0
MEMORY_MIB = 32768  # 32 GiB
# Modal CPU on-demand pricing: $0.04716/core-hr + $0.007992/GiB-hr (~$1.01/hr -> ~$0.17 for 10 min)
EST_USD_PER_HR = CPU_CORES * 0.04716 + (MEMORY_MIB / 1024.0) * 0.007992


def summarize_grades(grades: list[dict[str, Any]], dataset_name: str) -> dict[str, Any]:
    """Compute overall and per-difficulty pass counts, latency stats, and detailed failure list."""
    n = len(grades)
    if n == 0:
        return {
            "dataset": dataset_name,
            "total": 0,
            "audit_pass": 0,
            "compile_pass": 0,
            "io_pass": 0,
            "verified_pass": 0,
            "by_difficulty": {},
            "latency_ms": {
                "compile_io_median": 0.0,
                "compile_io_p95": 0.0,
                "verify_median": 0.0,
                "verify_p95": 0.0,
            },
            "failure_count": 0,
            "failures": [],
        }

    by_diff: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "audit_pass": 0, "compile_pass": 0, "io_pass": 0, "verified_pass": 0}
    )
    compile_ms_list: list[float] = []
    verify_ms_list: list[float] = []
    failures: list[dict[str, Any]] = []

    for g in grades:
        diff = g.get("difficulty", "unknown")
        bucket = by_diff[diff]
        bucket["total"] += 1
        if g["audit_ok"]:
            bucket["audit_pass"] += 1
        if g["compile_ok"]:
            bucket["compile_pass"] += 1
            compile_ms_list.append(float(g.get("compile_ms", 0.0)))
        if g["io_pass"]:
            bucket["io_pass"] += 1
        if g["verified_pass"]:
            bucket["verified_pass"] += 1
        if float(g.get("verify_ms", 0.0)) > 0:
            verify_ms_list.append(float(g["verify_ms"]))

        if not (g["audit_ok"] and g["compile_ok"] and g["io_pass"] and g["verified_pass"]):
            failures.append(
                {
                    "id": g["problem_id"],
                    "slug": g["slug"],
                    "difficulty": diff,
                    "audit_ok": g["audit_ok"],
                    "cheat_flags": g["cheat_flags"],
                    "compile_ok": g["compile_ok"],
                    "io_pass": g["io_pass"],
                    "verified_pass": g["verified_pass"],
                    "compile_stderr": g["compile_stderr"],
                    "verify_stderr": g["verify_stderr"],
                }
            )

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / max(den, 1), 2)

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
        return round(s[idx], 2)

    audit_n = sum(1 for g in grades if g["audit_ok"])
    compile_n = sum(1 for g in grades if g["compile_ok"])
    io_n = sum(1 for g in grades if g["io_pass"])
    ver_n = sum(1 for g in grades if g["verified_pass"])

    return {
        "dataset": dataset_name,
        "total": n,
        "audit_pass": audit_n,
        "compile_pass": compile_n,
        "io_pass": io_n,
        "verified_pass": ver_n,
        "audit_pct": _pct(audit_n, n),
        "compile_pct": _pct(compile_n, n),
        "io_pct": _pct(io_n, n),
        "verified_pct": _pct(ver_n, n),
        "by_difficulty": dict(sorted(by_diff.items())),
        "latency_ms": {
            "compile_io_median": round(statistics.median(compile_ms_list), 2) if compile_ms_list else 0.0,
            "compile_io_p95": _p95(compile_ms_list),
            "verify_median": round(statistics.median(verify_ms_list), 2) if verify_ms_list else 0.0,
            "verify_p95": _p95(verify_ms_list),
        },
        "failure_count": len(failures),
        "failures": failures,
    }


if HAS_MODAL:
    CACHE_VOL = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("zstd", "tar", "binutils", "gcc", "libc6-dev")
        .add_local_dir(str(REPO_ROOT / "src" / "rattle_lora"), remote_path="/app/src/rattle_lora")
        .add_local_file(
            str(REPO_ROOT / "data" / "rattle100_eval.jsonl"),
            remote_path="/app/data/rattle100_eval.jsonl",
        )
        .add_local_file(
            str(REPO_ROOT / "data" / "rattle_train_rl.jsonl"),
            remote_path="/app/data/rattle_train_rl.jsonl",
        )
    )

    app = modal.App(APP_NAME, image=image)

    @app.function(
        cpu=CPU_CORES,
        memory=MEMORY_MIB,
        gpu=None,
        timeout=1800,
        volumes={"/cache": CACHE_VOL},
    )
    def verify_benchmarks_remote(
        eval_verify_mode: str = "full",
        rl_verify_mode: str = "trial",
        rl_limit: int = 280,
        filter_slugs: str = "",
        run_negative_controls: bool = True,
        max_workers: int = 16,
        verify_concurrency: int = 4,
        verify_threads: int = 4,
        verify_timeout_sec: int = 45,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/app/src")
        from rattle_lora.toolchain import (
            format_gold_submission,
            grade_batch_parallel,
            grade_candidate,
            load_toolchain,
            verify_formal_proof,
        )
        from rattle_lora.verifier import parse_submission

        wall_t0 = time.monotonic()
        CACHE_VOL.reload()

        ready_path = Path(CACHE_TOOLCHAIN_ROOT) / "READY.json"
        if not ready_path.exists():
            raise FileNotFoundError(
                f"{ready_path} not found! Run bootstrap_rattle_modal.py first and wait for READY.json."
            )

        t_ext0 = time.monotonic()
        tc = load_toolchain(
            cache_root=CACHE_TOOLCHAIN_ROOT,
            local_dir=LOCAL_TOOLCHAIN_DIR,
            extract_bundle=True,
        )
        extract_sec = round(time.monotonic() - t_ext0, 2)
        print(
            f"[VERIFY] Toolchain ready at {tc.root_dir} (extract={extract_sec}s, "
            f"rattle={tc.rattle_bin}, logic_libs={len(tc.logic_libs_order)})",
            flush=True,
        )

        eval_rows = [
            json.loads(line)
            for line in Path("/app/data/rattle100_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rl_rows = [
            json.loads(line)
            for line in Path("/app/data/rattle_train_rl.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if rl_limit > 0:
            rl_rows = rl_rows[:rl_limit]
        elif rl_limit == 0:
            rl_rows = []

        slug_set = {s.strip() for s in filter_slugs.split(",") if s.strip()}
        if slug_set:
            eval_rows = [r for r in eval_rows if r["slug"] in slug_set]
            rl_rows = [r for r in rl_rows if r["slug"] in slug_set]

        # 1. Verify ALL 100 Rattle-100 gold references
        print(
            f"[VERIFY] Grading {len(eval_rows)} Rattle-100 gold references "
            f"(mode={eval_verify_mode}, workers={max_workers}, verify_conc={verify_concurrency})...",
            flush=True,
        )
        t_ev0 = time.monotonic()
        eval_items = [(format_gold_submission(p), p) for p in eval_rows]
        eval_grades = [
            g.to_dict()
            for g in grade_batch_parallel(
                eval_items,
                tc=tc,
                rl_verify_mode=eval_verify_mode,
                max_workers=max_workers,
                verify_concurrency=verify_concurrency,
                verify_threads=verify_threads,
                verify_timeout_sec=verify_timeout_sec,
            )
        ]
        eval_sec = round(time.monotonic() - t_ev0, 2)
        eval_summary = summarize_grades(eval_grades, "rattle100_eval")
        eval_summary["wall_sec"] = eval_sec
        print(
            f"[VERIFY] Rattle-100 DONE in {eval_sec}s: "
            f"compile={eval_summary['compile_pass']}/{eval_summary['total']} "
            f"io={eval_summary['io_pass']}/{eval_summary['total']} "
            f"verified={eval_summary['verified_pass']}/{eval_summary['total']}",
            flush=True,
        )

        # 2. Verify Rattle-Train-RL gold references
        print(
            f"[VERIFY] Grading {len(rl_rows)} Rattle-Train-RL gold references "
            f"(mode={rl_verify_mode}, workers={max_workers}, verify_conc={verify_concurrency})...",
            flush=True,
        )
        t_rl0 = time.monotonic()
        rl_items = [(format_gold_submission(p), p) for p in rl_rows]
        rl_grades = [
            g.to_dict()
            for g in grade_batch_parallel(
                rl_items,
                tc=tc,
                rl_verify_mode=rl_verify_mode,
                max_workers=max_workers,
                verify_concurrency=verify_concurrency,
                verify_threads=verify_threads,
                verify_timeout_sec=verify_timeout_sec,
            )
        ]
        rl_sec = round(time.monotonic() - t_rl0, 2)
        rl_summary = summarize_grades(rl_grades, "rattle_train_rl")
        rl_summary["wall_sec"] = rl_sec
        print(
            f"[VERIFY] Rattle-Train-RL DONE in {rl_sec}s: "
            f"compile={rl_summary['compile_pass']}/{rl_summary['total']} "
            f"io={rl_summary['io_pass']}/{rl_summary['total']} "
            f"verified={rl_summary['verified_pass']}/{rl_summary['total']}",
            flush=True,
        )

        # 3. Negative Control Sanity Check (5 broken Rattle-100 submissions must fail BOTH I/O and Formal Proof!)
        neg_summary: dict[str, Any] = {"ran": False, "total": 0, "io_pass": 0, "verified_pass": 0, "direct_proof_pass": 0, "cases": []}
        if run_negative_controls and not slug_set:
            neg_specs = [
                ("max_of_two", "{\n    0\n}"),
                ("clamp_u64", "{\n    lo\n}"),
                ("is_even", "{\n    false\n}"),
                ("abs_diff_u64", "{\n    0\n}"),
                ("int_sqrt", "{\n    0\n}"),
            ]
            eval_by_slug = {r["slug"]: r for r in eval_rows}
            neg_cases: list[dict[str, Any]] = []
            for slug, broken_body in neg_specs:
                prob = eval_by_slug.get(slug)
                if not prob:
                    continue
                broken_rt = f"{prob['signature_and_contract'].strip()}\n{broken_body}\n"
                broken_sub = f"```rattle // src/lib.rt\n{broken_rt}\n```\n\n```antt // proofs/Lib.antt\n{prob['reference_proofs_antt']}\n```"
                g = grade_candidate(
                    broken_sub,
                    prob,
                    tc=tc,
                    rl_verify_mode="trial",
                    verify_threads=verify_threads,
                    verify_timeout_sec=verify_timeout_sec,
                )
                # Also independently run formal proof check on the broken submission to confirm theorem prover rejects it
                parsed_broken = parse_submission(broken_sub)
                direct_v_ok, direct_v_err = verify_formal_proof(
                    parsed=parsed_broken,
                    problem=prob,
                    tc=tc,
                    verify_timeout_sec=verify_timeout_sec,
                    trial=True,
                    threads=verify_threads,
                )
                neg_cases.append(
                    {
                        "id": prob["id"],
                        "slug": slug,
                        "audit_ok": g.audit_ok,
                        "compile_ok": g.compile_ok,
                        "io_pass": g.io_pass,
                        "verified_pass": g.verified_pass,
                        "direct_proof_pass": direct_v_ok,
                        "direct_proof_stderr": direct_v_err[:300],
                    }
                )
            neg_summary = {
                "ran": True,
                "total": len(neg_cases),
                "compile_pass": sum(1 for c in neg_cases if c["compile_ok"]),
                "io_pass": sum(1 for c in neg_cases if c["io_pass"]),
                "verified_pass": sum(1 for c in neg_cases if c["verified_pass"]),
                "direct_proof_pass": sum(1 for c in neg_cases if c["direct_proof_pass"]),
                "cases": neg_cases,
            }
            print(
                f"[VERIFY] Negative Control DONE: io_pass={neg_summary['io_pass']}/{neg_summary['total']} "
                f"verified_pass={neg_summary['verified_pass']}/{neg_summary['total']} "
                f"direct_proof_pass={neg_summary['direct_proof_pass']}/{neg_summary['total']}",
                flush=True,
            )

        total_wall_sec = round(time.monotonic() - wall_t0, 2)
        est_cost_usd = round((total_wall_sec / 3600.0) * EST_USD_PER_HR, 4)

        report = {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "toolchain_root": str(tc.root_dir),
            "extract_sec": extract_sec,
            "eval_verify_mode": eval_verify_mode,
            "rl_verify_mode": rl_verify_mode,
            "rattle100_eval": eval_summary,
            "rattle_train_rl": rl_summary,
            "negative_controls": neg_summary,
            "total_wall_sec": total_wall_sec,
            "estimated_modal_cpu_cost_usd": est_cost_usd,
        }

        # Persist a copy onto Modal volume too
        vol_out = Path("/cache/rattle_lora/results/benchmark_verification.json")
        vol_out.parent.mkdir(parents=True, exist_ok=True)
        vol_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        CACHE_VOL.commit()
        return report

    @app.local_entrypoint()
    def main(
        eval_verify_mode: str = "full",
        rl_verify_mode: str = "trial",
        rl_limit: int = 280,
        filter_slugs: str = "",
        run_negative_controls: bool = True,
        max_workers: int = 16,
        verify_concurrency: int = 4,
        verify_threads: int = 4,
        verify_timeout_sec: int = 45,
    ) -> None:
        report = verify_benchmarks_remote.remote(
            eval_verify_mode=eval_verify_mode,
            rl_verify_mode=rl_verify_mode,
            rl_limit=rl_limit,
            filter_slugs=filter_slugs,
            run_negative_controls=run_negative_controls,
            max_workers=max_workers,
            verify_concurrency=verify_concurrency,
            verify_threads=verify_threads,
            verify_timeout_sec=verify_timeout_sec,
        )
        out_path = REPO_ROOT / "results" / "benchmark_verification.json"
        if not filter_slugs:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nSaved benchmark verification report to {out_path}")
        else:
            diag_path = REPO_ROOT / "results" / "benchmark_verification_filtered.json"
            diag_path.parent.mkdir(parents=True, exist_ok=True)
            diag_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nSaved filtered verification report to {diag_path}")
        print(
            json.dumps(
                {
                    "rattle100_eval": {
                        k: report["rattle100_eval"][k]
                        for k in (
                            "total",
                            "compile_pass",
                            "io_pass",
                            "verified_pass",
                            "by_difficulty",
                            "latency_ms",
                            "failure_count",
                        )
                    },
                    "rattle_train_rl": {
                        k: report["rattle_train_rl"][k]
                        for k in (
                            "total",
                            "compile_pass",
                            "io_pass",
                            "verified_pass",
                            "by_difficulty",
                            "latency_ms",
                            "failure_count",
                        )
                    },
                    "negative_controls": {
                        k: report["negative_controls"].get(k)
                        for k in ("ran", "total", "compile_pass", "io_pass", "verified_pass", "direct_proof_pass")
                    },
                    "total_wall_sec": report["total_wall_sec"],
                    "estimated_modal_cpu_cost_usd": report["estimated_modal_cpu_cost_usd"],
                },
                indent=2,
            )
        )
