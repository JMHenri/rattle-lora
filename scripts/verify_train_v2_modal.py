"""Verify ALL Rattle-Train-v2 (560 tasks across 20 families) on CPU-only Modal.

Mounts `/cache/rattle_toolchain/` from Modal Volume (default `rattle-lora-cache`,
override via `RATTLE_MODAL_VOLUME`), extracts the prebuilt standalone Rattle + AnTT
bundle onto fast local NVMe (`/tmp/rattle_toolchain`), and runs every gold reference
through:
  1. Anti-cheat audit (`audit_submission`, 0 cheats / 0 proof holes)
  2. Fast unproved compilation + hidden x86-64 test binary execution (`compile_and_run_io`)
  3. Real AnTT formal proof verification (`rattle theorem --trial` or full `rattle theorem`)

Writes full diagnostic report (with per-family and per-split breakdowns) to:
  results/train_v2_verification.json

Usage:
  RATTLE_MODAL_VOLUME=rattle-lora-cache uv run --with modal modal run scripts/verify_train_v2_modal.py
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

APP_NAME = "rattle-train-v2-verifier-cpu"
VOLUME_NAME = os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")
CACHE_TOOLCHAIN_ROOT = "/cache/rattle_toolchain"
LOCAL_TOOLCHAIN_DIR = "/tmp/rattle_toolchain"

CPU_CORES = 16.0
MEMORY_MIB = 32768  # 32 GiB
# Modal CPU on-demand pricing: $0.04716/core-hr + $0.007992/GiB-hr (~$1.01/hr)
EST_USD_PER_HR = CPU_CORES * 0.04716 + (MEMORY_MIB / 1024.0) * 0.007992


def summarize_v2_grades(
    grades: list[dict[str, Any]],
    meta_by_slug: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute overall, per-family, per-split, and per-difficulty pass stats + failures."""
    n = len(grades)
    if n == 0:
        return {
            "total": 0,
            "audit_pass": 0,
            "compile_pass": 0,
            "io_pass": 0,
            "verified_pass": 0,
            "audit_pct": 0.0,
            "compile_pct": 0.0,
            "io_pct": 0.0,
            "verified_pct": 0.0,
            "by_family": {},
            "by_split": {},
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

    def _empty_bucket() -> dict[str, int]:
        return {"total": 0, "audit_pass": 0, "compile_pass": 0, "io_pass": 0, "verified_pass": 0}

    by_family: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_split: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    by_diff: dict[str, dict[str, int]] = defaultdict(_empty_bucket)
    compile_ms: list[float] = []
    verify_ms: list[float] = []
    failures: list[dict[str, Any]] = []

    for g in grades:
        meta = meta_by_slug.get(g["slug"], {})
        fam = meta.get("family", meta.get("category", "unknown"))
        spl = meta.get("split", "unknown")
        diff = g.get("difficulty", meta.get("difficulty", "unknown"))

        for bucket in (by_family[fam], by_split[spl], by_diff[diff]):
            bucket["total"] += 1
            if g["audit_ok"]:
                bucket["audit_pass"] += 1
            if g["compile_ok"]:
                bucket["compile_pass"] += 1
            if g["io_pass"]:
                bucket["io_pass"] += 1
            if g["verified_pass"]:
                bucket["verified_pass"] += 1

        if g["compile_ok"]:
            compile_ms.append(float(g.get("compile_ms", 0.0)))
        if float(g.get("verify_ms", 0.0)) > 0:
            verify_ms.append(float(g["verify_ms"]))

        if not (g["audit_ok"] and g["compile_ok"] and g["io_pass"] and g["verified_pass"]):
            failures.append(
                {
                    "id": g["problem_id"],
                    "slug": g["slug"],
                    "family": fam,
                    "split": spl,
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
        "total": n,
        "audit_pass": audit_n,
        "compile_pass": compile_n,
        "io_pass": io_n,
        "verified_pass": ver_n,
        "audit_pct": _pct(audit_n, n),
        "compile_pct": _pct(compile_n, n),
        "io_pct": _pct(io_n, n),
        "verified_pct": _pct(ver_n, n),
        "by_family": dict(sorted(by_family.items())),
        "by_split": dict(sorted(by_split.items())),
        "by_difficulty": dict(sorted(by_diff.items())),
        "latency_ms": {
            "compile_io_median": round(statistics.median(compile_ms), 2) if compile_ms else 0.0,
            "compile_io_p95": _p95(compile_ms),
            "verify_median": round(statistics.median(verify_ms), 2) if verify_ms else 0.0,
            "verify_p95": _p95(verify_ms),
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
            str(REPO_ROOT / "data" / "rattle_train_v2.jsonl"),
            remote_path="/app/data/rattle_train_v2.jsonl",
        )
    )

    app = modal.App(APP_NAME, image=image)

    @app.function(
        cpu=CPU_CORES,
        memory=MEMORY_MIB,
        gpu=None,
        timeout=2400,
        volumes={"/cache": CACHE_VOL},
    )
    def verify_train_v2_remote(
        verify_mode: str = "trial",
        only_new: bool = False,
        families: str = "",
        sample_per_family: int = 0,
        filter_slugs: str = "",
        max_workers: int = 16,
        verify_concurrency: int = 4,
        verify_threads: int = 4,
        verify_timeout_sec: int = 45,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/app/src")
        from rattle_lora.toolchain import (
            format_gold_submission,
            grade_batch_parallel,
            load_toolchain,
        )

        wall_t0 = time.monotonic()
        CACHE_VOL.reload()

        ready_path = Path(CACHE_TOOLCHAIN_ROOT) / "READY.json"
        if not ready_path.exists():
            raise FileNotFoundError(
                f"{ready_path} not found! Ensure RATTLE_MODAL_VOLUME points to the volume with the bootstrapped Rattle toolchain."
            )

        t_ext0 = time.monotonic()
        tc = load_toolchain(
            cache_root=CACHE_TOOLCHAIN_ROOT,
            local_dir=LOCAL_TOOLCHAIN_DIR,
            extract_bundle=True,
        )
        extract_sec = round(time.monotonic() - t_ext0, 2)
        print(
            f"[VERIFY-V2] Toolchain ready at {tc.root_dir} (extract={extract_sec}s, "
            f"rattle={tc.rattle_bin}, logic_libs={len(tc.logic_libs_order)})",
            flush=True,
        )

        rows = [
            json.loads(line)
            for line in Path("/app/data/rattle_train_v2.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if only_new:
            rows = [r for r in rows if r.get("family", "").startswith("rl2_")]
        fam_set = {f.strip() for f in families.split(",") if f.strip()}
        if fam_set:
            rows = [r for r in rows if r.get("family") in fam_set]
        slug_set = {s.strip() for s in filter_slugs.split(",") if s.strip()}
        if slug_set:
            rows = [r for r in rows if r["slug"] in slug_set]
        if sample_per_family > 0:
            per_fam: dict[str, int] = defaultdict(int)
            sampled: list[dict[str, Any]] = []
            for r in rows:
                fam = r.get("family", "unknown")
                if per_fam[fam] < sample_per_family:
                    sampled.append(r)
                    per_fam[fam] += 1
            rows = sampled

        meta_by_slug = {r["slug"]: r for r in rows}
        print(
            f"[VERIFY-V2] Grading {len(rows)} Rattle-Train-v2 tasks "
            f"(mode={verify_mode}, workers={max_workers}, verify_conc={verify_concurrency}, threads={verify_threads})...",
            flush=True,
        )

        t_run0 = time.monotonic()
        items = [(format_gold_submission(p), p) for p in rows]
        grades = [
            g.to_dict()
            for g in grade_batch_parallel(
                items,
                tc=tc,
                rl_verify_mode=verify_mode,
                max_workers=max_workers,
                verify_concurrency=verify_concurrency,
                verify_threads=verify_threads,
                verify_timeout_sec=verify_timeout_sec,
            )
        ]
        run_sec = round(time.monotonic() - t_run0, 2)
        summary = summarize_v2_grades(grades, meta_by_slug)
        summary["wall_sec"] = run_sec

        total_wall_sec = round(time.monotonic() - wall_t0, 2)
        est_cost_usd = round((total_wall_sec / 3600.0) * EST_USD_PER_HR, 4)

        print(
            f"[VERIFY-V2] DONE in {run_sec}s (total {total_wall_sec}s, ~${est_cost_usd}): "
            f"audit={summary['audit_pass']}/{summary['total']} "
            f"compile={summary['compile_pass']}/{summary['total']} "
            f"io={summary['io_pass']}/{summary['total']} "
            f"verified={summary['verified_pass']}/{summary['total']}",
            flush=True,
        )

        report = {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "dataset": "rattle_train_v2",
            "verify_mode": verify_mode,
            "only_new": only_new,
            "families_filter": families,
            "sample_per_family": sample_per_family,
            "toolchain_root": str(tc.root_dir),
            "extract_sec": extract_sec,
            "summary": summary,
            "total_wall_sec": total_wall_sec,
            "estimated_modal_cpu_cost_usd": est_cost_usd,
        }

        if not only_new and not families and not filter_slugs and sample_per_family == 0:
            vol_out = Path("/cache/rattle_lora/results/train_v2_verification.json")
            vol_out.parent.mkdir(parents=True, exist_ok=True)
            vol_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
            CACHE_VOL.commit()

        return report

    @app.local_entrypoint()
    def main(
        verify_mode: str = "trial",
        only_new: bool = False,
        families: str = "",
        sample_per_family: int = 0,
        filter_slugs: str = "",
        max_workers: int = 16,
        verify_concurrency: int = 4,
        verify_threads: int = 4,
        verify_timeout_sec: int = 45,
    ) -> None:
        from rattle_lora.rattle_train_v2 import audit_disjointness_v2, build_rattle_train_v2

        disjointness = audit_disjointness_v2(build_rattle_train_v2())
        report = verify_train_v2_remote.remote(
            verify_mode=verify_mode,
            only_new=only_new,
            families=families,
            sample_per_family=sample_per_family,
            filter_slugs=filter_slugs,
            max_workers=max_workers,
            verify_concurrency=verify_concurrency,
            verify_threads=verify_threads,
            verify_timeout_sec=verify_timeout_sec,
        )
        report["disjointness_audit"] = disjointness

        is_full_run = (not only_new) and (not families) and (not filter_slugs) and (sample_per_family == 0)
        if is_full_run:
            out_path = REPO_ROOT / "results" / "train_v2_verification.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nSaved full verification report to {out_path}")
        else:
            print("\n[Filtered/smoke run — skipping overwrite of results/train_v2_verification.json]")

        summ = report["summary"]
        compact = {
            "total": summ["total"],
            "audit_pass": summ["audit_pass"],
            "compile_pass": summ["compile_pass"],
            "io_pass": summ["io_pass"],
            "verified_pass": summ["verified_pass"],
            "verified_pct": summ["verified_pct"],
            "by_split": summ["by_split"],
            "by_family": summ["by_family"],
            "by_difficulty": summ["by_difficulty"],
            "latency_ms": summ["latency_ms"],
            "failure_count": summ["failure_count"],
            "total_wall_sec": report["total_wall_sec"],
            "estimated_modal_cpu_cost_usd": report["estimated_modal_cpu_cost_usd"],
        }
        print(json.dumps(compact, indent=2))
        if summ["failures"]:
            print("\n--- FIRST 10 FAILURES ---")
            for fail in summ["failures"][:10]:
                print(
                    f"FAIL {fail['slug']} ({fail['family']}): "
                    f"audit={fail['audit_ok']} compile={fail['compile_ok']} "
                    f"io={fail['io_pass']} verified={fail['verified_pass']}\n"
                    f"  compile_stderr: {fail['compile_stderr'][-500:]}\n"
                    f"  verify_stderr:  {fail['verify_stderr'][-1000:]}"
                )
