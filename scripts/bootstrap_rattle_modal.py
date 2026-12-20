"""Bootstrap Anthropic's Rattle + AnTT compiler & verifier toolchain on Modal CPU.

Runs ONCE on a CPU-only x86-64 Linux Modal container (32 vCPU, 128 GiB RAM, gpu=None),
permanently caches the self-contained toolchain bundle onto a Modal Volume (default
`rattle-lora-cache`, override via `RATTLE_MODAL_VOLUME`) under `/cache/rattle_toolchain/`,
benchmarks direct standalone `rattle` CLI vs warm Bazel for both `--unproved` and full
formal AnTT proof verification (valid + deliberately broken smoke tests), and writes a
detailed report to:
  results/bootstrap_report.json

Launch:
  uv run --with modal modal run scripts/bootstrap_rattle_modal.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "rattle-toolchain-cpu-bootstrap"
VOLUME_NAME = os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")
CACHE_ROOT = "/cache/rattle_toolchain"
REPO_URL = "https://github.com/anthropics/rattle.git"

# Modal on-demand pricing estimate for 32 vCPU + 128 GiB RAM (no GPU)
# CPU: ~$0.0000131 / core-s (~$0.04716 / core-hr)
# RAM: ~$0.00000222 / GiB-s (~$0.007992 / GiB-hr)
CPU_CORES = 32
MEMORY_MIB = 131072  # 128 GiB
EPHEMERAL_DISK_MIB = 153600  # 150 GiB
EST_USD_PER_HR = CPU_CORES * 0.04716 + (MEMORY_MIB / 1024.0) * 0.007992  # ~$2.53/hr

CACHE_VOL = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "curl",
        "ca-certificates",
        "build-essential",
        "gcc",
        "g++",
        "binutils",
        "pkg-config",
        "bash",
        "coreutils",
        "gawk",
        "findutils",
        "diffutils",
        "sed",
        "grep",
        "rsync",
        "zstd",
        "tar",
        "gzip",
        "xz-utils",
        "unzip",
        "file",
        "procps",
        "time",
    )
    .env(
        {
            "HOME": "/root",
            "CARGO_HOME": "/root/.cargo",
            "RUSTUP_HOME": "/root/.rustup",
            "PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "LC_ALL": "C",
        }
    )
    .run_commands(
        # Install rustup with the exact toolchain in antt/rust-toolchain.toml + musl target
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
        "sh -s -- -y --default-toolchain nightly-2026-08-15 --profile minimal --component clippy,rustfmt",
        "rustup target add x86_64-unknown-linux-musl --toolchain nightly-2026-08-15",
        "rustc --version && cargo --version",
        # Install Bazelisk as /usr/local/bin/bazel and pre-fetch Bazel 9.3.1 (from rattle/.bazelversion)
        "curl -fsSL -o /usr/local/bin/bazel "
        "https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64",
        "chmod +x /usr/local/bin/bazel",
        "USE_BAZEL_VERSION=9.3.1 bazel --version",
    )
)

app = modal.App(APP_NAME, image=image)


# ---------------------------------------------------------------------------
# Smoke Test Crate Definitions (valid + deliberately broken body)
# ---------------------------------------------------------------------------
SMOKE_CRATE_NAME = "smoke_max"

SMOKE_BUILD_BAZEL = """\
load("//bazel:rules.bzl", "rattle_binary")

rattle_binary(
    name = "smoke_max",
    deps = ["//library/std"],
)
"""

SMOKE_MAIN_VALID_RT = """\
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { y } else { x }
}

#[unconfined]
fn main() {
    println!("max(7, 42) = {}", max(7, 42));
}
"""

SMOKE_MAIN_BROKEN_RT = """\
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { x } else { y }
}

#[unconfined]
fn main() {
    println!("max(7, 42) = {}", max(7, 42));
}
"""

SMOKE_SPECS_LIB_ANTT = """\
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
"""

SMOKE_PROOFS_LIB_ANTT = """\
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
use Rattle.smoke_max.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
"""

STDLIB_CRATES = ["core", "os", "access", "heap", "global", "alloc", "std"]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def _run_stream(
    cmd: list[str] | str,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
    check: bool = True,
) -> tuple[int, float]:
    """Run a command streaming stdout/stderr live and return (returncode, elapsed_sec)."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=shell,
        stdout=sys.stdout,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    rc = proc.wait()
    dt = time.monotonic() - t0
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}) after {dt:.1f}s: {cmd}")
    return rc, dt


def _run_capture(
    cmd: list[str],
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run a command capturing stdout/stderr and wall-clock ms."""
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    ms = (time.monotonic() - t0) * 1000.0
    return {
        "returncode": proc.returncode,
        "elapsed_ms": round(ms, 2),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspect_system() -> dict[str, Any]:
    info: dict[str, Any] = {}
    info["nproc"] = os.cpu_count()
    cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore")
    flags_match = re.search(r"^flags\s*:\s*(.*)$", cpuinfo, re.MULTILINE)
    flags = flags_match.group(1).split() if flags_match else []
    info["has_avx2"] = "avx2" in flags
    info["has_avx512f"] = "avx512f" in flags
    model_match = re.search(r"^model name\s*:\s*(.*)$", cpuinfo, re.MULTILINE)
    info["cpu_model"] = model_match.group(1).strip() if model_match else "unknown"

    meminfo = Path("/proc/meminfo").read_text(errors="ignore")
    mem_avail_match = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
    mem_total_match = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo, re.MULTILINE)
    info["proc_mem_total_gib"] = round(int(mem_total_match.group(1)) / (1024 * 1024), 2) if mem_total_match else None
    info["proc_mem_avail_gib"] = round(int(mem_avail_match.group(1)) / (1024 * 1024), 2) if mem_avail_match else None

    for cg_key, cg_path in [
        ("cgroup_cpu_max", "/sys/fs/cgroup/cpu.max"),
        ("cgroup_memory_max", "/sys/fs/cgroup/memory.max"),
    ]:
        p = Path(cg_path)
        info[cg_key] = p.read_text().strip() if p.exists() else None

    st = os.statvfs("/tmp")
    info["tmp_free_gib"] = round((st.f_bavail * st.f_frsize) / (1024**3), 2)
    return info


def _clone_rattle_sparse(repo_dir: Path) -> dict[str, Any]:
    """Shallow sparse clone of anthropics/rattle skipping huge antt/mathlib & x86-examples."""
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    _run_stream(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--no-checkout",
            REPO_URL,
            str(repo_dir),
        ]
    )
    _run_stream(["git", "sparse-checkout", "init", "--no-cone"], cwd=repo_dir)
    sparse_rules = "\n".join(
        [
            "/*",
            "!/*/",
            "/rattle/",
            "/antt/",
            "!/antt/mathlib/",
            "/x86-model/",
            "!/x86-model/x86-examples/",
            "!/x86-model/x86-demo/",
            "",
        ]
    )
    (repo_dir / ".git" / "info" / "sparse-checkout").write_text(sparse_rules)
    _run_stream(["git", "checkout"], cwd=repo_dir)
    elapsed = time.monotonic() - t0

    # Fail-fast verification that EVERY x86-model file referenced by model.lock is present!
    x86_root = repo_dir / "x86-model"
    lock_files = [
        repo_dir / "rattle" / "logic" / "linux" / "table" / "model.lock",
        repo_dir / "rattle" / "compiler" / "backend" / "refinement" / "model" / "source" / "model.lock",
    ]
    missing_x86: list[str] = []
    checked_x86 = 0
    for lf in lock_files:
        for line in lf.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                rel = parts[1]
                checked_x86 += 1
                if not (x86_root / rel).is_file():
                    missing_x86.append(rel)
    if missing_x86:
        raise RuntimeError(
            f"Missing {len(missing_x86)}/{checked_x86} x86-model files after sparse checkout! First 5: {missing_x86[:5]}"
        )
    _log(f"Verified all {checked_x86} x86-model files from model.lock exist!")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    du = subprocess.check_output(["du", "-sh", str(repo_dir)], text=True).split()[0]
    _log(f"Cloned anthropics/rattle @ {commit[:12]} in {elapsed:.1f}s (size={du})")
    return {"commit": commit, "clone_sec": round(elapsed, 2), "repo_size": du, "x86_files_verified": checked_x86}


def _bootstrap_stages_0_to_4(rattle_dir: Path, jobs: int) -> dict[str, Any]:
    """Run Stage 0, 1, 2, 3, 4 (and optionally Stage 5 if Stage 4 < 600s), timing each."""
    timings: dict[str, float] = {}
    cache_bin_dir = Path(CACHE_ROOT) / "bin"
    cached_rattle = cache_bin_dir / "rattle"
    cached_antt = cache_bin_dir / "antt"

    # Check if Stage 4 binaries were already checkpointed in a previous run!
    if cached_rattle.exists() and cached_antt.exists():
        _log("Found checkpointed Stage 4 binaries on volume! Verifying...")
        (rattle_dir / "build" / "cargo" / "release").mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_rattle, rattle_dir / "build" / "rattle")
        shutil.copy2(cached_antt, rattle_dir / "build" / "cargo" / "release" / "antt")
        os.chmod(rattle_dir / "build" / "rattle", 0o755)
        os.chmod(rattle_dir / "build" / "cargo" / "release" / "antt", 0o755)
        chk = _run_capture([str(rattle_dir / "build" / "rattle"), "--help"])
        if chk["returncode"] == 0:
            _log("Checkpointed build/rattle verified cleanly! Skipping Stages 0-4.")
            ckpt_file = Path(CACHE_ROOT) / "stage4_checkpoint.json"
            prev = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else {}
            return {
                "reused_checkpoint": True,
                "stage_timings_sec": prev.get("stage_timings_sec", {}),
                "stage5_ran": prev.get("stage5_ran", False),
                "rattle_sha256": _sha256_file(rattle_dir / "build" / "rattle"),
                "antt_sha256": _sha256_file(rattle_dir / "build" / "cargo" / "release" / "antt"),
            }
        _log(f"Checkpointed binary failed --help (rc={chk['returncode']}), rebuilding from scratch.")

    # Prepare clean build directories
    build_dir = rattle_dir / "build"
    for s in range(1, 6):
        stage_d = build_dir / f"stage{s}"
        if stage_d.exists():
            shutil.rmtree(stage_d)
        stage_d.mkdir(parents=True, exist_ok=True)
    if (build_dir / "rattle").exists():
        (build_dir / "rattle").unlink()

    env = os.environ.copy()
    env["ANTT_CACHE_DIR"] = str(build_dir / "stage1" / "antt-cache")
    env["JOBS"] = str(jobs)
    # Cap nproc inside steps.sh optimize() if host reports > 32 CPUs by setting helper script
    _log(f"Starting Rattle bootstrap Stages 0-4 with JOBS={jobs} in {rattle_dir}")

    def run_bash_stage(stage_name: str, body: str) -> float:
        _log(f"=== Starting {stage_name} ===")
        script = (
            "set -euo pipefail\n"
            f"cd '{rattle_dir}'\n"
            "source bootstrap/steps.sh\n"
            f"{body}\n"
        )
        _, dt = _run_stream(["bash", "-c", script], cwd=rattle_dir, env=env)
        timings[stage_name] = round(dt, 2)
        _log(f"=== Finished {stage_name} in {dt:.1f}s ({dt/60.0:.2f} min) ===")
        return dt

    # Stage 0a: build_antt (with volume checkpoint so we never rebuild antt on retry!)
    cache_bin_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(CACHE_ROOT) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cached_stage1 = ckpt_dir / "stage1_bootstrap"

    if cached_antt.exists():
        _log("Reusing checkpointed Stage 0 antt binary + fetching Cargo crates for offline Stage 2 image...")
        (build_dir / "cargo" / "release").mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_antt, build_dir / "cargo" / "release" / "antt")
        os.chmod(build_dir / "cargo" / "release" / "antt", 0o755)
        run_bash_stage("stage0a_cargo_fetch_reuse_antt", "env -C ../antt cargo fetch --locked")
    else:
        run_bash_stage("stage0a_build_antt", "build_antt")
        shutil.copy2(build_dir / "cargo" / "release" / "antt", cached_antt)
        os.chmod(cached_antt, 0o755)
        CACHE_VOL.commit()
        _log(f"Checkpointed Stage 0 antt binary to {cached_antt} and committed volume!")

    # Stage 0b: generate_sources + mounts (fast ~2s)
    run_bash_stage(
        "stage0b_sources_and_mounts",
        "generate_sources\nbootstrap/mounts/generate.sh",
    )

    # Stage 1: compile_with_antt (the slowest stage; uses JOBS parallel antt procs + volume checkpoint!)
    if cached_stage1.exists():
        _log("Reusing checkpointed Stage 1 bootstrap binary!")
        shutil.copy2(cached_stage1, build_dir / "stage1" / "bootstrap")
        os.chmod(build_dir / "stage1" / "bootstrap", 0o755)
        timings["stage1_compile_with_antt_reused"] = 0.0
    else:
        run_bash_stage(
            "stage1_compile_with_antt",
            "compile_with_antt build/stage1/bootstrap",
        )
        shutil.copy2(build_dir / "stage1" / "bootstrap", cached_stage1)
        os.chmod(cached_stage1, 0o755)
        CACHE_VOL.commit()
        _log(f"Checkpointed Stage 1 bootstrap binary to {cached_stage1} and committed volume!")

    # Stage 2: compile_with_prover + build_image + link
    run_bash_stage(
        "stage2_compile_with_prover",
        'compile_with_prover build/stage1/bootstrap build/stage2\n'
        'build_image\n'
        'link build/stage1/bootstrap build/stage2 rattle --image "$image"',
    )

    # Stage 3: dev build of self-hosted compiler
    # Override nproc inside subshell to cap parallelism to container CPU count (32)
    run_bash_stage(
        "stage3_dev_self_host",
        f'nproc() {{ echo {CPU_CORES}; }}\n'
        'optimize build/stage2/rattle build/stage3\n'
        'link build/stage2/rattle build/stage3 rattle --image "$image"',
    )

    # Stage 4: -O3 self-hosted compiler with checked-in profile!
    dt_stage4 = run_bash_stage(
        "stage4_o3_self_host",
        f'nproc() {{ echo {CPU_CORES}; }}\n'
        'optimize build/stage3/rattle build/stage4 -O3 --profile compiler/cli/rattle/profile.txt\n'
        'link build/stage3/rattle build/stage4 rattle --image "$image"',
    )

    # Optionally run Stage 5 ONLY if Stage 4 took < 600s (10 min)
    stage5_ran = False
    stage5_identical = None
    final_bin = build_dir / "stage4" / "rattle"
    if dt_stage4 < 600.0:
        _log(f"Stage 4 took only {dt_stage4:.1f}s (< 600s); running Stage 5 reproducibility check!")
        run_bash_stage(
            "stage5_o3_verify",
            f'nproc() {{ echo {CPU_CORES}; }}\n'
            'optimize build/stage4/rattle build/stage5 -O3 --profile compiler/cli/rattle/profile.txt\n'
            'link build/stage4/rattle build/stage5 rattle --image "$image"\n'
            'diff --recursive --brief build/stage4 build/stage5',
        )
        stage5_ran = True
        stage5_identical = True
        final_bin = build_dir / "stage5" / "rattle"
    else:
        _log(f"Stage 4 took {dt_stage4:.1f}s (>= 600s); skipping redundant Stage 5 rebuild as planned.")

    # Install build/rattle and verify --help
    shutil.copy2(final_bin, build_dir / "rattle")
    os.chmod(build_dir / "rattle", 0o755)
    chk = _run_capture([str(build_dir / "rattle"), "--help"])
    if chk["returncode"] != 0:
        raise RuntimeError(f"build/rattle --help failed: rc={chk['returncode']}\n{chk['stderr']}")
    _log(f"Verified build/rattle --help (elapsed {chk['elapsed_ms']} ms).")

    rattle_sha = _sha256_file(build_dir / "rattle")
    antt_sha = _sha256_file(build_dir / "cargo" / "release" / "antt")

    # Immediately back up Stage 4 binaries to Modal Volume + commit!
    cache_bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build_dir / "rattle", cached_rattle)
    shutil.copy2(build_dir / "cargo" / "release" / "antt", cached_antt)
    os.chmod(cached_rattle, 0o755)
    os.chmod(cached_antt, 0o755)
    ckpt = {
        "stage_timings_sec": timings,
        "stage5_ran": stage5_ran,
        "stage5_identical": stage5_identical,
        "rattle_sha256": rattle_sha,
        "antt_sha256": antt_sha,
        "rattle_size_bytes": (build_dir / "rattle").stat().st_size,
        "antt_size_bytes": (build_dir / "cargo" / "release" / "antt").stat().st_size,
    }
    (Path(CACHE_ROOT) / "stage4_checkpoint.json").write_text(json.dumps(ckpt, indent=2))
    CACHE_VOL.commit()
    _log(f"Checkpointed build/rattle ({rattle_sha[:12]}) & antt ({antt_sha[:12]}) to {cache_bin_dir} and committed volume!")
    return {"reused_checkpoint": False, **ckpt}


def _write_smoke_crate(crate_dir: Path, valid: bool = True) -> None:
    (crate_dir / "src").mkdir(parents=True, exist_ok=True)
    (crate_dir / "specs").mkdir(parents=True, exist_ok=True)
    (crate_dir / "proofs").mkdir(parents=True, exist_ok=True)
    (crate_dir / "BUILD.bazel").write_text(SMOKE_BUILD_BAZEL)
    (crate_dir / "src" / "main.rt").write_text(SMOKE_MAIN_VALID_RT if valid else SMOKE_MAIN_BROKEN_RT)
    (crate_dir / "specs" / "Lib.antt").write_text(SMOKE_SPECS_LIB_ANTT)
    (crate_dir / "proofs" / "Lib.antt").write_text(SMOKE_PROOFS_LIB_ANTT)


def _build_stdlib_and_discover_cli(rattle_dir: Path) -> dict[str, Any]:
    """Build stdlib code + proved stdlib + checked logic via Bazel, plus discover exact direct CLI."""
    bazel_common = [
        "bazel",
        "build",
        "--spawn_strategy=local",
        f"--jobs={CPU_CORES}",
        f"--local_resources=cpu={CPU_CORES}",
        "--local_resources=memory=102400",
    ]

    stdlib_targets = [f"//library/{c}" for c in STDLIB_CRATES]

    # 1. Precompile stdlib code (--output_groups=code)
    _log("=== Building stdlib code (--output_groups=code) ===")
    _, dt_code = _run_stream(
        bazel_common + ["--output_groups=code"] + stdlib_targets,
        cwd=rattle_dir,
    )
    _log(f"Built stdlib --output_groups=code in {dt_code:.1f}s")

    # 2. Build proved logic + proved stdlib
    _log("=== Building checked logic + proved stdlib ===")
    _, dt_proved = _run_stream(
        bazel_common
        + ["//bazel:checked_logic", "//bazel:checked_linux_logic"]
        + stdlib_targets,
        cwd=rattle_dir,
    )
    _log(f"Built checked_logic + checked_linux_logic + proved stdlib in {dt_proved:.1f}s")

    # 3. Create tiny smoke_test crate inside rattle repo, build it + its .dev script via Bazel,
    #    and run `bazel aquery` so we capture the 100% exact flags for `theorem`, `verdict`, and `--trial`!
    smoke_in_repo = rattle_dir / "smoke_test"
    if smoke_in_repo.exists():
        shutil.rmtree(smoke_in_repo)
    _write_smoke_crate(smoke_in_repo, valid=True)

    _log("=== Building //smoke_test:smoke_max & //smoke_test:smoke_max.dev via Bazel ===")
    _, dt_bazel_cold = _run_stream(
        bazel_common + ["//smoke_test:smoke_max", "//smoke_test:smoke_max.dev"],
        cwd=rattle_dir,
    )
    _log(f"Built //smoke_test:smoke_max (cold w/ warm stdlib) in {dt_bazel_cold:.1f}s")

    # Verify Bazel-built smoke_max runs cleanly
    bazel_bin = rattle_dir / "bazel-bin"
    run_bazel_bin = _run_capture([str(bazel_bin / "smoke_test" / "smoke_max")])
    _log(
        f"Bazel smoke_max run: rc={run_bazel_bin['returncode']} "
        f"stdout={run_bazel_bin['stdout']!r} ({run_bazel_bin['elapsed_ms']} ms)"
    )

    # Measure warm Bazel rebuild after touching src/main.rt (comment edit)
    (smoke_in_repo / "src" / "main.rt").write_text(SMOKE_MAIN_VALID_RT + "\n// warm rebuild ping\n")
    _, dt_bazel_warm = _run_stream(
        bazel_common + ["//smoke_test:smoke_max"],
        cwd=rattle_dir,
    )
    _log(f"Warm Bazel rebuild of //smoke_test:smoke_max: {dt_bazel_warm*1000:.1f} ms")
    # Restore clean file
    (smoke_in_repo / "src" / "main.rt").write_text(SMOKE_MAIN_VALID_RT)

    # Capture aquery JSON for //smoke_test:smoke_max to inspect exact theorem & verdict args
    aquery_res = _run_capture(
        ["bazel", "aquery", "--output=jsonproto", "mnemonic('Rattle.*', //smoke_test:smoke_max)"],
        cwd=rattle_dir,
    )
    aquery_actions: dict[str, list[str]] = {}
    if aquery_res["returncode"] == 0:
        data = json.loads(aquery_res["stdout"])
        for act in data.get("actions", []):
            mn = act.get("mnemonic", "")
            args = act.get("arguments", [])
            # Find --output value so we match smoke_max itself (not smoke_max.tests!)
            out_arg = ""
            for idx, tok in enumerate(args):
                if tok == "--output" and idx + 1 < len(args):
                    out_arg = args[idx + 1]
                    break
            if mn == "RattleTheorem" and out_arg.endswith("/smoke_max.theorem"):
                aquery_actions[mn] = args
            elif mn == "RattleVerdict" and out_arg.endswith("/smoke_max.verdict"):
                aquery_actions[mn] = args
            elif mn not in aquery_actions and any("smoke_max" in a for a in args) and "--tests" not in args:
                aquery_actions[mn] = args
    dev_script_path = bazel_bin / "smoke_test" / "smoke_max.dev"
    dev_script_text = dev_script_path.read_text() if dev_script_path.exists() else ""

    _log(f"Captured aquery mnemonics for smoke_max: {list(aquery_actions.keys())}")
    for mn, args in aquery_actions.items():
        _log(f"  aquery[{mn}]: {' '.join(args[:20])} ... ({len(args)} args)")

    return {
        "stdlib_code_sec": round(dt_code, 2),
        "stdlib_proved_sec": round(dt_proved, 2),
        "bazel_smoke_cold_sec": round(dt_bazel_cold, 2),
        "bazel_smoke_warm_ms": round(dt_bazel_warm * 1000.0, 2),
        "bazel_smoke_run": run_bazel_bin,
        "aquery_actions": aquery_actions,
        "dev_script_text": dev_script_text,
    }


def _extract_logic_map_from_args(args: list[str]) -> list[tuple[str, str]]:
    """Extract ordered (name, dir_path) pairs from `--logic NAME=PATH` flags."""
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(args):
        if args[i] == "--logic" and i + 1 < len(args):
            name, _, path = args[i + 1].partition("=")
            if name and path:
                pairs.append((name, path))
            i += 2
        else:
            i += 1
    return pairs


def _assemble_standalone_bundle(
    rattle_dir: Path,
    pkg_dir: Path,
    aquery_actions: dict[str, list[str]],
) -> dict[str, Any]:
    """Build a 100% self-contained, relocatable toolchain package in pkg_dir (ZERO Bazel needed)."""
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    (pkg_dir / "bin").mkdir(parents=True)
    (pkg_dir / "stdlib").mkdir(parents=True)
    (pkg_dir / "logic" / "libs").mkdir(parents=True)

    # 1. Binaries
    shutil.copy2(rattle_dir / "build" / "rattle", pkg_dir / "bin" / "rattle")
    shutil.copy2(rattle_dir / "build" / "cargo" / "release" / "antt", pkg_dir / "bin" / "antt")
    os.chmod(pkg_dir / "bin" / "rattle", 0o755)
    os.chmod(pkg_dir / "bin" / "antt", 0o755)

    # 2. All compiled & proved stdlib artifacts (skip .cache dirs & .tests files)
    bazel_bin = rattle_dir / "bazel-bin"
    execroot = Path(
        subprocess.check_output(["bazel", "info", "execution_root"], cwd=rattle_dir, text=True).strip()
    )
    stdlib_files_copied: dict[str, list[str]] = {}
    for c in STDLIB_CRATES:
        src_lib_dir = bazel_bin / "library" / c
        copied: list[str] = []
        for item in sorted(src_lib_dir.iterdir()):
            if item.is_dir():
                continue
            # Keep all artifacts for the crate itself (not *.tests.* unless needed)
            if ".tests." in item.name:
                continue
            dst = pkg_dir / "stdlib" / item.name
            shutil.copy2(item.resolve(), dst)
            copied.append(item.name)
        stdlib_files_copied[c] = copied
        _log(f"Packaged stdlib/{c}: {len(copied)} files ({', '.join(copied[:8])}...)")

    # 3. Logic hashes, checked_logic caches, and all logic library src/ trees!
    shutil.copy2((bazel_bin / "bazel" / "logic.hashes").resolve(), pkg_dir / "logic" / "logic.hashes")
    shutil.copy2(
        (bazel_bin / "bazel" / "linux_logic.hashes").resolve(),
        pkg_dir / "logic" / "linux_logic.hashes",
    )
    shutil.copytree(
        (bazel_bin / "bazel" / "checked_logic").resolve(),
        pkg_dir / "logic" / "checked_logic",
        symlinks=False,
    )
    shutil.copytree(
        (bazel_bin / "bazel" / "checked_linux_logic").resolve(),
        pkg_dir / "logic" / "checked_linux_logic",
        symlinks=False,
    )

    # Extract exact logic roots from aquery (RattleTheorem uses logic; RattleVerdict uses linux_logic)
    theorem_logic = _extract_logic_map_from_args(aquery_actions.get("RattleTheorem", []))
    verdict_logic = _extract_logic_map_from_args(aquery_actions.get("RattleVerdict", []))
    if not verdict_logic:
        raise RuntimeError(f"Could not extract --logic map from aquery! Keys={list(aquery_actions.keys())}")

    copied_libs: dict[str, int] = {}
    for name, rel_path in verdict_logic:
        # rel_path is relative to Bazel execution_root
        src_dir = (execroot / rel_path).resolve()
        if not src_dir.is_dir():
            raise RuntimeError(f"Logic dir not found for {name}: {src_dir} (from {rel_path})")
        dst_dir = pkg_dir / "logic" / "libs" / name / "src"
        shutil.copytree(src_dir, dst_dir, symlinks=False)
        n_antt = sum(1 for _ in dst_dir.rglob("*.antt"))
        copied_libs[name] = n_antt

    # Extract exact stdlib artifact filenames & order directly from Bazel aquery
    theorem_args = aquery_actions.get("RattleTheorem", [])
    verdict_args = aquery_actions.get("RattleVerdict", [])

    def _flag_basenames(args: list[str], flag: str) -> list[str]:
        out: list[str] = []
        for i, tok in enumerate(args):
            if tok == flag and i + 1 < len(args):
                out.append(Path(args[i + 1]).name)
        return out

    theorem_interfaces = _flag_basenames(theorem_args, "--interface")
    theorem_contracts = _flag_basenames(theorem_args, "--contracts")
    verdict_stdlib_theorems = [
        Path(tok).name
        for tok in verdict_args
        if (tok.endswith(".theorem") or tok.endswith(".typing"))
        and not tok.endswith("/smoke_max.theorem")
        and "/library/" in tok
    ]

    manifest = {
        "stdlib_crates": STDLIB_CRATES,
        "stdlib_files": stdlib_files_copied,
        "theorem_stdlib_interfaces": theorem_interfaces,
        "theorem_stdlib_contracts": theorem_contracts,
        "verdict_stdlib_theorems_order": verdict_stdlib_theorems,
        "logic_libs_order": [name for name, _ in theorem_logic],
        "linux_logic_libs_order": [name for name, _ in verdict_logic],
        "logic_lib_antt_counts": copied_libs,
        "aquery_theorem_sample": theorem_args,
        "aquery_verdict_sample": verdict_args,
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    du = subprocess.check_output(["du", "-sh", str(pkg_dir)], text=True).split()[0]
    _log(f"Assembled self-contained bundle at {pkg_dir} (size={du}, {len(copied_libs)} logic libs)")
    return {"bundle_uncompressed_size": du, "manifest": manifest}


def _build_direct_commands(
    pkg_dir: Path,
    crate_name: str,
    crate_dir: Path,
    out_dir: Path,
    manifest: dict[str, Any],
    threads: int = 12,
    use_std: bool = True,
) -> dict[str, list[str]]:
    """Construct standalone direct CLI commands using ONLY pkg_dir (ZERO Bazel, ZERO repo)."""
    rattle_bin = str(pkg_dir / "bin" / "rattle")
    stdlib = pkg_dir / "stdlib"
    logic_dir = pkg_dir / "logic"

    lib_crates = STDLIB_CRATES if use_std else ["core"]
    direct_deps = ["core", "std"] if use_std else ["core"]

    # A. Unproved compile command
    unproved_bin = out_dir / f"{crate_name}.unproved"
    unproved_cmd = [
        rattle_bin,
        "build",
        "--unproved",
        "--crate-name",
        crate_name,
        "--output",
        str(unproved_bin),
        "--library-crates",
        ",".join(lib_crates),
    ]
    for c in lib_crates:
        unproved_cmd.append(f"{c}={stdlib / f'{c}.rti'}")
    unproved_cmd.append(f"{crate_name}={crate_dir / 'src' / 'main.rt'},{','.join(direct_deps)}")

    # Shared logic flags
    logic_flags: list[str] = [
        "--logic-hashes",
        str(logic_dir / "logic.hashes"),
        "--checked-logic",
        str(logic_dir / "checked_logic"),
    ]
    for name in manifest["logic_libs_order"]:
        logic_flags.extend(["--logic", f"{name}={logic_dir / 'libs' / name / 'src'}"])

    linux_logic_flags: list[str] = [
        "--logic-hashes",
        str(logic_dir / "linux_logic.hashes"),
        "--checked-logic",
        str(logic_dir / "checked_linux_logic"),
    ]
    for name in manifest["linux_logic_libs_order"]:
        linux_logic_flags.extend(["--logic", f"{name}={logic_dir / 'libs' / name / 'src'}"])

    # Shared crate interface / contracts / specs / proofs flags
    dep_flags: list[str] = []
    for c in direct_deps:
        dep_flags.extend(["--interface", str(stdlib / f"{c}.rti")])
    for c in lib_crates:
        dep_flags.extend(["--contracts", str(stdlib / f"{c}.contracts")])

    spec_proof_flags: list[str] = []
    specs_dir = crate_dir / "specs"
    if specs_dir.is_dir():
        for f in sorted(specs_dir.rglob("*.antt")):
            rel = f.relative_to(specs_dir).as_posix()
            spec_proof_flags.extend(["--spec", f"{rel}={f}"])
    lemmas_dir = crate_dir / "lemmas"
    if lemmas_dir.is_dir():
        for f in sorted(lemmas_dir.rglob("*.antt")):
            rel = "Lemmas/" + f.relative_to(lemmas_dir).as_posix()
            spec_proof_flags.extend(["--spec", f"{rel}={f}"])
    proofs_dir = crate_dir / "proofs"
    if proofs_dir.is_dir():
        for f in sorted(proofs_dir.rglob("*.antt")):
            rel = f.relative_to(proofs_dir).as_posix()
            spec_proof_flags.extend(["--antt", f"{rel}={f}"])

    # B1. Direct `rattle theorem --trial` (fastest single-step proof verifier!)
    trial_out = out_dir / f"{crate_name}.trial"
    records_flags: list[str] = []
    for c in lib_crates:
        rec = stdlib / f"{c}.contracts.records"
        if rec.exists():
            records_flags.extend(["--records", str(rec)])
    trial_cmd = (
        [
            rattle_bin,
            "theorem",
            "--trial",
            "--crate-name",
            crate_name,
            "--threads",
            str(threads),
            "--output",
            str(trial_out),
        ]
        + logic_flags
        + dep_flags
        + records_flags
        + spec_proof_flags
        + ["--untracked", str(crate_dir / "src" / "main.rt")]
    )

    # B2a. Full `rattle theorem` (produces .theorem for verdict)
    theorem_out = out_dir / f"{crate_name}.theorem"
    theorem_cmd = (
        [
            rattle_bin,
            "theorem",
            "--crate-name",
            crate_name,
            "--threads",
            str(threads),
            "--output",
            str(theorem_out),
        ]
        + logic_flags
        + dep_flags
        + spec_proof_flags
        + ["--untracked", str(crate_dir / "src" / "main.rt")]
    )

    # B2b. Full `rattle verdict --baseline` (checks whole-program contract + compiles verified ELF!)
    # Use exact Bazel-discovered theorem/typing order when using std, or core alone
    verdict_bin = out_dir / f"{crate_name}.verdict"
    discovered = manifest.get("verdict_stdlib_theorems_order") or []
    if use_std and discovered:
        stdlib_theorems = [str(stdlib / name) for name in discovered]
    else:
        stdlib_theorems = []
        for c in lib_crates:
            th = stdlib / f"{c}.theorem"
            if not th.exists():
                th = stdlib / f"{c}.typing"
            stdlib_theorems.append(str(th))

    verdict_cmd = (
        [
            rattle_bin,
            "verdict",
            "--crate-name",
            crate_name,
            "--threads",
            str(threads),
            "--output",
            str(verdict_bin),
        ]
        + linux_logic_flags
        + ["--baseline"]
        + stdlib_theorems
        + [str(theorem_out)]
    )

    return {
        "unproved_cmd": unproved_cmd,
        "unproved_bin": [str(unproved_bin)],
        "trial_cmd": trial_cmd,
        "theorem_cmd": theorem_cmd,
        "verdict_cmd": verdict_cmd,
        "verdict_bin": [str(verdict_bin)],
    }


def _run_standalone_smoke_tests(pkg_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Run Smoke Test A (unproved) & Smoke Test B (trial + full theorem/verdict, valid + broken)."""
    results: dict[str, Any] = {}
    work_root = Path("/tmp/standalone_smoke")
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    valid_crate = work_root / "valid_crate"
    broken_crate = work_root / "broken_crate"
    _write_smoke_crate(valid_crate, valid=True)
    _write_smoke_crate(broken_crate, valid=False)

    # MALLOC_TUNING from bazel/malloc.bzl
    env = os.environ.copy()
    env["GLIBC_TUNABLES"] = "glibc.malloc.top_pad=67108864:glibc.malloc.hugetlb=1:glibc.malloc.tcache_count=1000"

    # ------------------------------------------------------------------
    # Smoke Test A: Unproved compile + run x86-64 binary (3 trials)
    # ------------------------------------------------------------------
    _log("=== Smoke Test A: Direct standalone `rattle build --unproved` + run ===")
    compile_times_ms: list[float] = []
    run_times_ms: list[float] = []
    last_compile = None
    last_run = None
    for i in range(3):
        out_dir = work_root / f"out_unproved_{i}"
        out_dir.mkdir()
        cmds = _build_direct_commands(pkg_dir, SMOKE_CRATE_NAME, valid_crate, out_dir, manifest)
        c_res = _run_capture(cmds["unproved_cmd"], env=env)
        if c_res["returncode"] != 0:
            raise RuntimeError(f"Smoke Test A compile failed: {c_res}")
        compile_times_ms.append(c_res["elapsed_ms"])
        last_compile = c_res
        r_res = _run_capture(cmds["unproved_bin"], env=env)
        if r_res["returncode"] != 0 or r_res["stdout"].strip() != "max(7, 42) = 42":
            raise RuntimeError(f"Smoke Test A binary run mismatch: {r_res}")
        run_times_ms.append(r_res["elapsed_ms"])
        last_run = r_res

    results["smoke_test_a_unproved"] = {
        "passed": True,
        "compile_ms_trials": compile_times_ms,
        "compile_ms_median": round(statistics.median(compile_times_ms), 2),
        "run_ms_trials": run_times_ms,
        "run_ms_median": round(statistics.median(run_times_ms), 2),
        "stdout": last_run["stdout"] if last_run else "",
        "exit_code": last_run["returncode"] if last_run else -1,
    }
    _log(
        f"Smoke Test A PASSED! compile median={results['smoke_test_a_unproved']['compile_ms_median']} ms, "
        f"run median={results['smoke_test_a_unproved']['run_ms_median']} ms, "
        f"stdout={results['smoke_test_a_unproved']['stdout']!r}"
    )

    # ------------------------------------------------------------------
    # Smoke Test B1: Direct standalone `rattle theorem --trial` (valid + broken)
    # ------------------------------------------------------------------
    _log("=== Smoke Test B1: Direct standalone `rattle theorem --trial` (valid & broken) ===")
    trial_valid_ms: list[float] = []
    for i in range(2):
        out_dir = work_root / f"out_trial_valid_{i}"
        out_dir.mkdir()
        cmds = _build_direct_commands(pkg_dir, SMOKE_CRATE_NAME, valid_crate, out_dir, manifest, threads=12)
        t_res = _run_capture(cmds["trial_cmd"], env=env)
        if t_res["returncode"] != 0:
            _log(f"WARNING: trial valid failed (rc={t_res['returncode']}): {t_res['stderr'][:1000]}")
            results["smoke_test_b1_trial"] = {
                "passed": False,
                "valid_result": t_res,
            }
            break
        trial_valid_ms.append(t_res["elapsed_ms"])
    else:
        # Also test warm cache reuse (same out_dir!)
        out_warm = work_root / "out_trial_valid_0"
        cmds_warm = _build_direct_commands(pkg_dir, SMOKE_CRATE_NAME, valid_crate, out_warm, manifest, threads=12)
        t_warm = _run_capture(cmds_warm["trial_cmd"], env=env)

        # Test BROKEN crate (must FAIL!)
        out_broken = work_root / "out_trial_broken"
        out_broken.mkdir()
        cmds_broken = _build_direct_commands(pkg_dir, SMOKE_CRATE_NAME, broken_crate, out_broken, manifest, threads=12)
        t_broken = _run_capture(cmds_broken["trial_cmd"], env=env)
        broken_rejected = t_broken["returncode"] != 0
        if not broken_rejected:
            raise RuntimeError("CRITICAL: Broken crate was NOT rejected by `rattle theorem --trial`!")

        results["smoke_test_b1_trial"] = {
            "passed": True,
            "valid_fresh_ms_trials": trial_valid_ms,
            "valid_fresh_ms_median": round(statistics.median(trial_valid_ms), 2),
            "valid_warm_cache_ms": t_warm["elapsed_ms"],
            "broken_rejected": broken_rejected,
            "broken_exit_code": t_broken["returncode"],
            "broken_ms": t_broken["elapsed_ms"],
            "broken_stderr_snippet": (t_broken["stderr"] or t_broken["stdout"])[:600],
        }
        _log(
            f"Smoke Test B1 (`theorem --trial`) PASSED! "
            f"fresh={results['smoke_test_b1_trial']['valid_fresh_ms_median']} ms, "
            f"warm_cache={t_warm['elapsed_ms']} ms, "
            f"broken rejected (rc={t_broken['returncode']}, {t_broken['elapsed_ms']} ms)"
        )

    # ------------------------------------------------------------------
    # Smoke Test B2: Direct standalone FULL `rattle theorem` + `rattle verdict --baseline` + run
    # ------------------------------------------------------------------
    _log("=== Smoke Test B2: Direct standalone FULL `theorem` + `verdict --baseline` + run ===")
    th_times_ms: list[float] = []
    vd_times_ms: list[float] = []
    run_times_b2_ms: list[float] = []
    last_b2_run = None
    for i in range(2):
        out_dir = work_root / f"out_full_valid_{i}"
        out_dir.mkdir()
        cmds = _build_direct_commands(pkg_dir, SMOKE_CRATE_NAME, valid_crate, out_dir, manifest, threads=12)
        th_res = _run_capture(cmds["theorem_cmd"], env=env)
        if th_res["returncode"] != 0:
            raise RuntimeError(f"Smoke Test B2 theorem failed: {th_res}")
        th_times_ms.append(th_res["elapsed_ms"])

        vd_res = _run_capture(cmds["verdict_cmd"], env=env)
        if vd_res["returncode"] != 0:
            raise RuntimeError(f"Smoke Test B2 verdict failed: {vd_res}")
        vd_times_ms.append(vd_res["elapsed_ms"])

        os.chmod(cmds["verdict_bin"][0], 0o755)
        r_res = _run_capture(cmds["verdict_bin"], env=env)
        if r_res["returncode"] != 0 or r_res["stdout"].strip() != "max(7, 42) = 42":
            raise RuntimeError(f"Smoke Test B2 verified binary run mismatch: {r_res}")
        run_times_b2_ms.append(r_res["elapsed_ms"])
        last_b2_run = r_res

    # Test BROKEN crate on full `rattle theorem` (must FAIL!)
    out_full_broken = work_root / "out_full_broken"
    out_full_broken.mkdir()
    cmds_full_broken = _build_direct_commands(pkg_dir, SMOKE_CRATE_NAME, broken_crate, out_full_broken, manifest, threads=12)
    th_broken = _run_capture(cmds_full_broken["theorem_cmd"], env=env)
    full_broken_rejected = th_broken["returncode"] != 0
    if not full_broken_rejected:
        raise RuntimeError("CRITICAL: Broken crate was NOT rejected by full `rattle theorem`!")

    results["smoke_test_b2_full_proved"] = {
        "passed": True,
        "theorem_ms_trials": th_times_ms,
        "theorem_ms_median": round(statistics.median(th_times_ms), 2),
        "verdict_ms_trials": vd_times_ms,
        "verdict_ms_median": round(statistics.median(vd_times_ms), 2),
        "total_verify_and_compile_ms_median": round(
            statistics.median(th_times_ms) + statistics.median(vd_times_ms), 2
        ),
        "run_ms_median": round(statistics.median(run_times_b2_ms), 2),
        "verified_binary_stdout": last_b2_run["stdout"] if last_b2_run else "",
        "verified_binary_exit_code": last_b2_run["returncode"] if last_b2_run else -1,
        "broken_rejected": full_broken_rejected,
        "broken_exit_code": th_broken["returncode"],
        "broken_ms": th_broken["elapsed_ms"],
        "broken_stderr_snippet": (th_broken["stderr"] or th_broken["stdout"])[:600],
    }
    _log(
        f"Smoke Test B2 (FULL theorem + verdict) PASSED! "
        f"theorem={results['smoke_test_b2_full_proved']['theorem_ms_median']} ms, "
        f"verdict={results['smoke_test_b2_full_proved']['verdict_ms_median']} ms, "
        f"total={results['smoke_test_b2_full_proved']['total_verify_and_compile_ms_median']} ms, "
        f"broken rejected (rc={th_broken['returncode']}, {th_broken['elapsed_ms']} ms)"
    )

    # Also test core-only (no std) theorem --trial latency for pure algorithmic crates!
    _log("=== Bonus Benchmark: Core-only (no std) crate `rattle theorem --trial` ===")
    core_only_crate = work_root / "core_only_crate"
    (core_only_crate / "src").mkdir(parents=True)
    (core_only_crate / "specs").mkdir(parents=True)
    (core_only_crate / "proofs").mkdir(parents=True)
    (core_only_crate / "src" / "main.rt").write_text(
        "#[total]\n"
        "pub fn max(x: u8, y: u8) -> u8\n"
        "    ensures { result ≡ specs.larger x y }\n"
        "{\n"
        "    if x < y { y } else { x }\n"
        "}\n"
        "\n"
        "#[total]\n"
        "fn main() -> u8\n"
        "    ensures { result ≡ 42 }\n"
        "{\n"
        "    max(7, 42)\n"
        "}\n"
    )
    (core_only_crate / "specs" / "Lib.antt").write_text(SMOKE_SPECS_LIB_ANTT)
    (core_only_crate / "proofs" / "Lib.antt").write_text(
        "from RattleGenerated.Prelude use ThisTarget\n"
        "mod proofs ⦃this_target : ThisTarget⦄ where\n"
        "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic\n"
    )
    out_core = work_root / "out_core_only"
    out_core.mkdir()
    cmds_core = _build_direct_commands(
        pkg_dir, SMOKE_CRATE_NAME, core_only_crate, out_core, manifest, threads=12, use_std=False
    )
    res_core_trial = _run_capture(cmds_core["trial_cmd"], env=env)
    res_core_th = _run_capture(cmds_core["theorem_cmd"], env=env)
    res_core_vd = _run_capture(cmds_core["verdict_cmd"], env=env) if res_core_th["returncode"] == 0 else None
    res_core_run = None
    if res_core_vd and res_core_vd["returncode"] == 0:
        os.chmod(cmds_core["verdict_bin"][0], 0o755)
        res_core_run = _run_capture(cmds_core["verdict_bin"], env=env)
    results["bonus_core_only_benchmark"] = {
        "trial_rc": res_core_trial["returncode"],
        "trial_ms": res_core_trial["elapsed_ms"],
        "theorem_rc": res_core_th["returncode"],
        "theorem_ms": res_core_th["elapsed_ms"],
        "verdict_rc": res_core_vd["returncode"] if res_core_vd else None,
        "verdict_ms": res_core_vd["elapsed_ms"] if res_core_vd else None,
        "run_exit_code": res_core_run["returncode"] if res_core_run else None,
        "run_ms": res_core_run["elapsed_ms"] if res_core_run else None,
    }
    _log(
        f"Core-only benchmark: trial={res_core_trial['elapsed_ms']} ms (rc={res_core_trial['returncode']}), "
        f"theorem={res_core_th['elapsed_ms']} ms (rc={res_core_th['returncode']}), "
        f"verdict={res_core_vd['elapsed_ms'] if res_core_vd else None} ms, "
        f"exit={res_core_run['returncode'] if res_core_run else None}"
    )

    return results


def _publish_to_volume(pkg_dir: Path, report_stub: dict[str, Any]) -> dict[str, Any]:
    """Archive self-contained bundle to /cache/rattle_toolchain/ + write READY.json + commit."""
    cache_root = Path(CACHE_ROOT)
    (cache_root / "bin").mkdir(parents=True, exist_ok=True)
    stdlib_rti_dir = cache_root / "stdlib_rti"
    if stdlib_rti_dir.exists():
        shutil.rmtree(stdlib_rti_dir)
    stdlib_rti_dir.mkdir(parents=True)

    # 1. Direct uncompressed binaries
    shutil.copy2(pkg_dir / "bin" / "rattle", cache_root / "bin" / "rattle")
    shutil.copy2(pkg_dir / "bin" / "antt", cache_root / "bin" / "antt")
    os.chmod(cache_root / "bin" / "rattle", 0o755)
    os.chmod(cache_root / "bin" / "antt", 0o755)

    # 2. Direct stdlib code files (.rti/.rtc/.rtb/.rtg/.rto/.rts) for instant unproved builds
    for f in sorted((pkg_dir / "stdlib").iterdir()):
        if f.suffix in {".rti", ".rtc", ".rtb", ".rtg", ".rto", ".rts"}:
            shutil.copy2(f, stdlib_rti_dir / f.name)

    # 3. Single compressed zstd tarball of the ENTIRE self-contained bundle (bin + stdlib + logic)
    #    Extracting on downstream GPU containers takes ~1-2s to local NVMe `/tmp/rattle_toolchain`!
    bundle_tar = Path("/tmp/toolchain_bundle.tar.zst")
    if bundle_tar.exists():
        bundle_tar.unlink()
    t0 = time.monotonic()
    _run_stream(
        ["tar", "-I", "zstd -T0 -3", "-cf", str(bundle_tar), "-C", str(pkg_dir), "."]
    )
    dt_pack = time.monotonic() - t0
    bundle_dst = cache_root / "toolchain_bundle.tar.zst"
    shutil.copy2(bundle_tar, bundle_dst)
    bundle_bytes = bundle_dst.stat().st_size
    bundle_sha = _sha256_file(bundle_dst)

    # Verify round-trip extraction time from volume -> /tmp
    t1 = time.monotonic()
    verify_extract_dir = Path("/tmp/verify_extract_bundle")
    if verify_extract_dir.exists():
        shutil.rmtree(verify_extract_dir)
    verify_extract_dir.mkdir()
    _run_stream(
        ["tar", "-I", "zstd -T0", "-xf", str(bundle_dst), "-C", str(verify_extract_dir)]
    )
    dt_extract = time.monotonic() - t1
    shutil.rmtree(verify_extract_dir)

    artifacts = {
        "cache_root": CACHE_ROOT,
        "rattle_bin": f"{CACHE_ROOT}/bin/rattle",
        "antt_bin": f"{CACHE_ROOT}/bin/antt",
        "stdlib_rti_dir": f"{CACHE_ROOT}/stdlib_rti",
        "toolchain_bundle_tar_zst": f"{CACHE_ROOT}/toolchain_bundle.tar.zst",
        "toolchain_bundle_size_mb": round(bundle_bytes / (1024 * 1024), 2),
        "toolchain_bundle_sha256": bundle_sha,
        "pack_sec": round(dt_pack, 2),
        "extract_test_sec": round(dt_extract, 2),
        "ready_json": f"{CACHE_ROOT}/READY.json",
    }

    ready_payload = {
        "status": "READY",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "artifacts": artifacts,
        **report_stub,
    }
    (cache_root / "READY.json").write_text(json.dumps(ready_payload, indent=2))
    CACHE_VOL.commit()
    _log(
        f"Published bundle ({artifacts['toolchain_bundle_size_mb']} MB, extract={dt_extract:.2f}s) "
        f"and wrote {CACHE_ROOT}/READY.json + committed Modal volume!"
    )
    return ready_payload


@app.function(
    cpu=float(CPU_CORES),
    memory=MEMORY_MIB,
    gpu=None,
    timeout=14400,
    volumes={"/cache": CACHE_VOL},
)
def bootstrap_rattle_toolchain(force: bool = False) -> dict[str, Any]:
    wall_t0 = time.monotonic()
    CACHE_VOL.reload()
    ready_path = Path(CACHE_ROOT) / "READY.json"
    if ready_path.exists() and not force:
        _log(f"Found existing {ready_path} (force=False); returning cached report!")
        return json.loads(ready_path.read_text())

    sys_info = _inspect_system()
    _log(f"Container system info: {json.dumps(sys_info)}")
    if not sys_info["has_avx2"]:
        raise RuntimeError(f"Host CPU lacks AVX2! sys_info={sys_info}")

    # Safe parallel job count for Stage 1 (each AnTT process uses up to ~4.3 GiB -> 24 * 4.3 = 103 GiB < 128 GiB)
    jobs = min(24, CPU_CORES)

    # Step 1: Sparse shallow clone on fast local /tmp/rattle_repo
    repo_dir = Path("/tmp/rattle_repo")
    rattle_dir = repo_dir / "rattle"
    clone_info = _clone_rattle_sparse(repo_dir)

    # Step 2: Run Stages 0-4 (with immediate volume checkpoint after Stage 4!)
    bootstrap_info = _bootstrap_stages_0_to_4(rattle_dir, jobs=jobs)

    # Step 3: Build precompiled stdlib (--output_groups=code) + checked logic + proved stdlib + warm Bazel bench
    bazel_info = _build_stdlib_and_discover_cli(rattle_dir)

    # Step 4: Assemble self-contained, zero-Bazel relocatable toolchain bundle
    pkg_dir = Path("/tmp/rattle_toolchain_pkg")
    bundle_info = _assemble_standalone_bundle(rattle_dir, pkg_dir, bazel_info["aquery_actions"])

    # Step 5: Run Smoke Test A (unproved) & Smoke Test B (direct trial + full theorem/verdict, valid & broken)
    smoke_info = _run_standalone_smoke_tests(pkg_dir, bundle_info["manifest"])

    total_wall_sec = round(time.monotonic() - wall_t0, 2)
    est_cost_usd = round((total_wall_sec / 3600.0) * EST_USD_PER_HR, 3)

    # Construct clear reusable CLI templates for downstream eval & GRPO loops
    cli_templates = {
        "extract_bundle_cmd": (
            "mkdir -p /tmp/rattle_toolchain && "
            "tar -I 'zstd -T0' -xf /cache/rattle_toolchain/toolchain_bundle.tar.zst -C /tmp/rattle_toolchain"
        ),
        "unproved_compile_template": (
            "{TOOL}/bin/rattle build --unproved --crate-name {CRATE} --output {OUT_BIN} "
            "--library-crates core,os,access,heap,global,alloc,std "
            "core={TOOL}/stdlib/core.rti os={TOOL}/stdlib/os.rti access={TOOL}/stdlib/access.rti "
            "heap={TOOL}/stdlib/heap.rti global={TOOL}/stdlib/global.rti alloc={TOOL}/stdlib/alloc.rti "
            "std={TOOL}/stdlib/std.rti "
            "{CRATE}={SRC_MAIN},core,std"
        ),
        "fast_proof_trial_template": (
            "{TOOL}/bin/rattle theorem --trial --crate-name {CRATE} --threads {THREADS} "
            "--output {OUT_DIR}/{CRATE}.trial "
            "--logic-hashes {TOOL}/logic/logic.hashes --checked-logic {TOOL}/logic/checked_logic "
            "[--logic NAME={TOOL}/logic/libs/NAME/src for NAME in manifest.logic_libs_order] "
            "--interface {TOOL}/stdlib/core.rti --interface {TOOL}/stdlib/std.rti "
            "[--contracts {TOOL}/stdlib/C.contracts --records {TOOL}/stdlib/C.contracts.records for C in stdlib_crates] "
            "[--spec REL=PATH ...] [--antt REL=PATH ...] --untracked {SRC_MAIN}"
        ),
        "full_proved_theorem_template": (
            "{TOOL}/bin/rattle theorem --crate-name {CRATE} --threads {THREADS} "
            "--output {OUT_DIR}/{CRATE}.theorem "
            "--logic-hashes {TOOL}/logic/logic.hashes --checked-logic {TOOL}/logic/checked_logic "
            "[--logic NAME={TOOL}/logic/libs/NAME/src for NAME in manifest.logic_libs_order] "
            "--interface {TOOL}/stdlib/core.rti --interface {TOOL}/stdlib/std.rti "
            "[--contracts {TOOL}/stdlib/C.contracts for C in stdlib_crates] "
            "[--spec REL=PATH ...] [--antt REL=PATH ...] --untracked {SRC_MAIN}"
        ),
        "full_proved_verdict_template": (
            "{TOOL}/bin/rattle verdict --crate-name {CRATE} --threads {THREADS} "
            "--output {OUT_DIR}/{CRATE}.verdict "
            "--logic-hashes {TOOL}/logic/linux_logic.hashes --checked-logic {TOOL}/logic/checked_linux_logic "
            "[--logic NAME={TOOL}/logic/libs/NAME/src for NAME in manifest.linux_logic_libs_order] "
            "--baseline "
            "{TOOL}/stdlib/core.theorem {TOOL}/stdlib/os.theorem {TOOL}/stdlib/access.theorem "
            "{TOOL}/stdlib/heap.theorem {TOOL}/stdlib/global.theorem {TOOL}/stdlib/alloc.theorem "
            "{TOOL}/stdlib/std.theorem {OUT_DIR}/{CRATE}.theorem"
        ),
    }

    report_stub = {
        "system_info": sys_info,
        "repo": clone_info,
        "bootstrap": bootstrap_info,
        "bazel_build": {
            "stdlib_code_sec": bazel_info["stdlib_code_sec"],
            "stdlib_proved_sec": bazel_info["stdlib_proved_sec"],
            "bazel_smoke_cold_sec": bazel_info["bazel_smoke_cold_sec"],
            "bazel_smoke_warm_ms": bazel_info["bazel_smoke_warm_ms"],
            "bazel_smoke_run": bazel_info["bazel_smoke_run"],
        },
        "bundle_uncompressed_size": bundle_info["bundle_uncompressed_size"],
        "logic_libs_count": len(bundle_info["manifest"]["linux_logic_libs_order"]),
        "smoke_tests": smoke_info,
        "cli_templates": cli_templates,
        "total_wall_sec": total_wall_sec,
        "total_wall_min": round(total_wall_sec / 60.0, 2),
        "estimated_modal_cpu_cost_usd": est_cost_usd,
        "pricing_rate_usd_per_hr": round(EST_USD_PER_HR, 3),
    }

    final_report = _publish_to_volume(pkg_dir, report_stub)
    _log(
        f"ALL DONE in {final_report['total_wall_min']} min "
        f"(est. Modal CPU spend: ${final_report['estimated_modal_cpu_cost_usd']:.2f})!"
    )
    return final_report


@app.local_entrypoint()
def main(force: bool = False) -> None:
    report = bootstrap_rattle_toolchain.remote(force=force)
    out_path = Path(__file__).resolve().parent.parent / "results" / "bootstrap_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved bootstrap report to {out_path}")
    print(
        json.dumps(
            {
                "status": report.get("status"),
                "total_wall_min": report.get("total_wall_min"),
                "estimated_modal_cpu_cost_usd": report.get("estimated_modal_cpu_cost_usd"),
                "artifacts": report.get("artifacts"),
                "smoke_tests": report.get("smoke_tests"),
                "bazel_smoke_warm_ms": report.get("bazel_build", {}).get("bazel_smoke_warm_ms"),
            },
            indent=2,
        )
    )
