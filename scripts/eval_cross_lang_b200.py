"""Evaluate Stock Qwen/Qwen3.5-9B (No LoRA) on Python-100 & Rust-100 on 1x Modal B200.

Measures the exact native Python 3 and native Rust (edition 2021) ceilings of stock
`Qwen/Qwen3.5-9B` (ZERO LoRA) on the EXACT SAME 100 problems as `Rattle-100` across
4 clean regimes using a single warm SGLang v1.0.0 server on 1x Modal B200:

  1. `python_nothink`: enable_thinking=False, T=0.0 (Pass@1, max_tokens=2048) + T=0.6, K=4 (Pass@4)
  2. `python_think`:   enable_thinking=True,  T=0.0 (Pass@1, max_tokens=4096)
  3. `rust_nothink`:   enable_thinking=False, T=0.0 (Compile@1 + Pass@1, max_tokens=2048) + T=0.6, K=4 (Compile@4 + Pass@4)
  4. `rust_think`:     enable_thinking=True,  T=0.0 (Compile@1 + Pass@1, max_tokens=4096)

Hard B200 budget cap: <= $2.50 (expected runtime ~4-8 min = ~$0.40-$0.85).

Launch:
  RATTLE_MODAL_VOLUME=rattle-lora-cache MODAL_IMAGE_BUILDER_VERSION=2025.06 \\
    uv run --with modal modal run scripts/eval_cross_lang_b200.py
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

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

APP_NAME = "rattle-lora-cross-lang-b200"
VOLUME_NAME = os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")
MODEL_ID = "Qwen/Qwen3.5-9B"

MODAL_B200_USD_PER_HR = 6.25
HARD_BUDGET_USD = 2.50

REMOTE_RESULTS_PATH = "/cache/rattle_lora/results/cross_lang_results.json"
LOCAL_RESULTS_PATH = REPO_ROOT / "results" / "cross_lang_results.json"

SGLANG_PORT = 30000


def _budget_info(elapsed_sec: float) -> dict[str, Any]:
    spent = (max(0.0, elapsed_sec) / 3600.0) * MODAL_B200_USD_PER_HR
    return {
        "elapsed_sec": round(elapsed_sec, 2),
        "usd_per_hr": MODAL_B200_USD_PER_HR,
        "spent_usd": round(spent, 4),
        "hard_budget_usd": HARD_BUDGET_USD,
        "within_budget": spent <= HARD_BUDGET_USD,
    }


def _apply_chat_template_safe(
    tok: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _inspect_sglang_flags() -> set[str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "sglang.launch_server", "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", proc.stdout + "\n" + proc.stderr))
    except Exception:
        return set()


class SGLangServer:
    """Managed SGLang server process for fast BF16 Qwen3.5-9B serving on B200."""

    def __init__(self, model_path: str, tag: str = "cross_lang", port: int = SGLANG_PORT) -> None:
        self.model_path = model_path
        self.tag = tag
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = Path(f"/tmp/sglang_{tag}.log")
        self.proc: Optional[subprocess.Popen[Any]] = None
        self.launch_sec: float = 0.0

    def start(self, timeout_sec: int = 300) -> None:
        import httpx

        supported = _inspect_sglang_flags()
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--dtype",
            "bfloat16",
            "--mem-fraction-static",
            "0.84",
            "--context-length",
            "16384",
            "--trust-remote-code",
        ]
        if "--disable-flashinfer-autotune" in supported:
            cmd.append("--disable-flashinfer-autotune")
        if "--mamba-radix-cache-strategy" in supported:
            cmd.extend(["--mamba-radix-cache-strategy", "extra_buffer"])
        elif "--mamba-scheduler-strategy" in supported:
            cmd.extend(["--mamba-scheduler-strategy", "extra_buffer"])
        if "--mamba-ssm-dtype" in supported:
            cmd.extend(["--mamba-ssm-dtype", "bfloat16"])

        print(f"[SGLANG:{self.tag}] Launching: {' '.join(cmd)}", flush=True)
        t0 = time.monotonic()
        self._log_fh = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = t0 + timeout_sec
        with httpx.Client(timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                    raise RuntimeError(f"SGLang exited early (rc={self.proc.returncode}):\n{tail}")
                try:
                    resp = client.get(f"{self.base_url}/health")
                    if resp.status_code == 200:
                        self.launch_sec = round(time.monotonic() - t0, 2)
                        print(f"[SGLANG:{self.tag}] Ready in {self.launch_sec}s", flush=True)
                        return
                except Exception:
                    pass
                time.sleep(1.5)
        self.stop()
        tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
        raise TimeoutError(f"SGLang failed to start within {timeout_sec}s:\n{tail}")

    def stop(self) -> None:
        if self.proc is not None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self.proc = None
        if hasattr(self, "_log_fh") and self._log_fh:
            try:
                self._log_fh.close()
            except Exception:
                pass


async def _async_sglang_generate(
    base_url: str,
    prompts: list[str],
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_new_tokens: int = 2048,
    n_samples: int = 1,
    concurrency: int = 48,
) -> list[list[dict[str, Any]]]:
    import httpx

    sem = asyncio.Semaphore(max(1, concurrency))
    results: list[list[dict[str, Any]]] = [[] for _ in prompts]

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0)) as client:

        async def _one(p_idx: int, prompt_text: str, s_idx: int) -> tuple[int, int, dict[str, Any]]:
            payload: dict[str, Any] = {
                "text": prompt_text,
                "sampling_params": {
                    "temperature": float(temperature),
                    "top_p": float(top_p if temperature > 0.0 else 1.0),
                    "max_new_tokens": int(max_new_tokens),
                },
            }
            async with sem:
                resp = await client.post(f"{base_url}/generate", json=payload)
                resp.raise_for_status()
                data = resp.json()
                meta = data.get("meta_info", {}) or {}
                return p_idx, s_idx, {
                    "text": data.get("text", ""),
                    "prompt_tokens": int(meta.get("prompt_tokens", 0)),
                    "completion_tokens": int(meta.get("completion_tokens", 0)),
                    "finish_reason": meta.get("finish_reason", ""),
                }

        tasks = [
            asyncio.create_task(_one(p_idx, p_txt, s_idx))
            for p_idx, p_txt in enumerate(prompts)
            for s_idx in range(n_samples)
        ]
        buckets: list[list[Optional[dict[str, Any]]]] = [[None] * n_samples for _ in prompts]
        for fut in asyncio.as_completed(tasks):
            p_idx, s_idx, rec = await fut
            buckets[p_idx][s_idx] = rec
        for i in range(len(prompts)):
            results[i] = [r for r in buckets[i] if r is not None]
    return results


if HAS_MODAL:
    CACHE_VOL = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    image = (
        modal.Image.from_registry("lmsysorg/sglang:v1.0.0-cu130-runtime")
        .entrypoint([])
        .apt_install("rustc", "gcc", "libc6-dev")
        .uv_pip_install("httpx")
        .run_commands(
            "rustc --version && python3 --version",
            "python3 -c \"import sglang, transformers, httpx, huggingface_hub; print('ENV_OK:', sglang.__version__, transformers.__version__)\"",
        )
        .add_local_dir(str(REPO_ROOT / "src" / "rattle_lora"), remote_path="/app/src/rattle_lora")
        .add_local_file(
            str(REPO_ROOT / "data" / "rattle100_eval.jsonl"),
            remote_path="/app/data/rattle100_eval.jsonl",
        )
        .add_local_file(
            str(REPO_ROOT / "data" / "python100_eval.jsonl"),
            remote_path="/app/data/python100_eval.jsonl",
        )
        .add_local_file(
            str(REPO_ROOT / "data" / "rust100_eval.jsonl"),
            remote_path="/app/data/rust100_eval.jsonl",
        )
    )

    app = modal.App(APP_NAME, image=image)

    @app.function(
        gpu="B200",
        cpu=16.0,
        memory=65536,
        timeout=1800,
        volumes={"/cache": CACHE_VOL},
        env={
            "HF_HOME": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
            "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
        },
    )
    def run_cross_lang_eval(
        pass_k: int = 4,
        concurrency: int = 48,
        grade_workers: int = 16,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/app/src")
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        from rattle_lora.cross_lang import (
            build_cross_lang_messages,
            compute_cross_lang_scoreboard,
            format_cross_lang_table,
            grade_cross_lang_batch,
        )

        wall_t0 = time.monotonic()
        CACHE_VOL.reload()

        py_problems = [
            json.loads(ln)
            for ln in Path("/app/data/python100_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rs_problems = [
            json.loads(ln)
            for ln in Path("/app/data/rust100_eval.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(py_problems) == 100 and len(rs_problems) == 100

        # Fast in-container toolchain pre-flight check (all 100 Python gold + 100 Rust gold in parallel)
        t_pre = time.monotonic()
        py_gold_grades = grade_cross_lang_batch(
            [(f"```python\n{p['reference_solution_py']}\n```", p) for p in py_problems],
            max_workers=grade_workers,
            run_timeout_sec=5,
        )
        rs_gold_grades = grade_cross_lang_batch(
            [(f"```rust\n{p['reference_solution_rs']}\n```", p) for p in rs_problems],
            max_workers=grade_workers,
            compile_timeout_sec=15,
            run_timeout_sec=5,
        )
        py_gold_pass = sum(1 for g in py_gold_grades if g.io_pass)
        rs_gold_pass = sum(1 for g in rs_gold_grades if g.io_pass)
        preflight_sec = round(time.monotonic() - t_pre, 2)
        print(
            f"[PREFLIGHT] Container gold verification: Python={py_gold_pass}/100 | Rust={rs_gold_pass}/100 "
            f"in {preflight_sec}s",
            flush=True,
        )
        assert py_gold_pass == 100, f"Container Python gold failed: {[g.to_dict() for g in py_gold_grades if not g.io_pass][:5]}"
        assert rs_gold_pass == 100, f"Container Rust gold failed: {[g.to_dict() for g in rs_gold_grades if not g.io_pass][:5]}"

        base_model_dir = snapshot_download(repo_id=MODEL_ID, cache_dir="/cache/hf/hub")
        print(f"[HF] Model ready at {base_model_dir}", flush=True)
        tok = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)

        rustc_ver = subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()
        py_ver = subprocess.run([sys.executable, "--version"], capture_output=True, text=True).stdout.strip()

        results: dict[str, Any] = {
            "model_id": MODEL_ID,
            "lora": None,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "toolchain": {
                "python_version": py_ver,
                "rustc_version": rustc_ver,
                "preflight_python_gold": f"{py_gold_pass}/100",
                "preflight_rust_gold": f"{rs_gold_pass}/100",
                "preflight_sec": preflight_sec,
            },
            "config": {
                "pass_k": pass_k,
                "concurrency": concurrency,
                "grade_workers": grade_workers,
                "compile_timeout_sec": 15,
                "run_timeout_sec": 5,
                "hard_budget_usd": HARD_BUDGET_USD,
            },
            "regimes": {},
        }

        def _persist() -> None:
            elapsed = time.monotonic() - wall_t0
            results["budget"] = _budget_info(elapsed)
            results["elapsed_sec"] = results["budget"]["elapsed_sec"]
            out = Path(REMOTE_RESULTS_PATH)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(results, indent=2), encoding="utf-8")
            CACHE_VOL.commit()
            print(
                f"[BUDGET] elapsed={results['budget']['elapsed_sec']}s | "
                f"spent=${results['budget']['spent_usd']:.4f} / ${HARD_BUDGET_USD:.2f}",
                flush=True,
            )

        regimes_spec = [
            ("python_nothink", py_problems, False, 2048, pass_k),
            ("python_think", py_problems, True, 4096, 1),
            ("rust_nothink", rs_problems, False, 2048, pass_k),
            ("rust_think", rs_problems, True, 4096, 1),
        ]

        srv = SGLangServer(model_path=base_model_dir, tag="cross_lang")
        srv.start()
        results["sglang_launch_sec"] = srv.launch_sec

        try:
            for regime_name, problems, enable_thinking, max_new_tokens, k_samples in regimes_spec:
                b_now = _budget_info(time.monotonic() - wall_t0)
                if b_now["spent_usd"] >= HARD_BUDGET_USD - 0.15:
                    print(f"[BUDGET] Stopping before {regime_name}: {b_now}", flush=True)
                    break

                prompts = [
                    _apply_chat_template_safe(
                        tok,
                        build_cross_lang_messages(p),
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                    for p in problems
                ]

                # Pass@1 greedy (T=0.0)
                t_g1 = time.perf_counter()
                outs_p1 = asyncio.run(
                    _async_sglang_generate(
                        srv.base_url,
                        prompts,
                        temperature=0.0,
                        top_p=1.0,
                        max_new_tokens=max_new_tokens,
                        n_samples=1,
                        concurrency=concurrency,
                    )
                )
                gen_sec = round(time.perf_counter() - t_g1, 2)
                prompt_toks = [grp[0]["prompt_tokens"] for grp in outs_p1 if grp]
                comp_toks = [grp[0]["completion_tokens"] for grp in outs_p1 if grp]
                total_comp_toks = sum(comp_toks)

                t_gr1 = time.perf_counter()
                grades_p1_obj = grade_cross_lang_batch(
                    [(outs_p1[i][0]["text"], problems[i]) for i in range(len(problems))],
                    max_workers=grade_workers,
                    compile_timeout_sec=15,
                    run_timeout_sec=5,
                )
                grade_sec = round(time.perf_counter() - t_gr1, 2)

                per_problem: list[dict[str, Any]] = []
                for i, g_obj in enumerate(grades_p1_obj):
                    rec = g_obj.to_dict()
                    rec["prompt_tokens"] = outs_p1[i][0]["prompt_tokens"]
                    rec["completion_tokens"] = outs_p1[i][0]["completion_tokens"]
                    rec["finish_reason"] = outs_p1[i][0]["finish_reason"]
                    per_problem.append(rec)

                pass_k_groups: Optional[list[list[dict[str, Any]]]] = None
                gen_k_stats: Optional[dict[str, Any]] = None
                grade_k_sec = 0.0
                if k_samples > 1:
                    t_gk = time.perf_counter()
                    outs_k = asyncio.run(
                        _async_sglang_generate(
                            srv.base_url,
                            prompts,
                            temperature=0.6,
                            top_p=0.95,
                            max_new_tokens=max_new_tokens,
                            n_samples=k_samples,
                            concurrency=concurrency,
                        )
                    )
                    gen_k_sec = round(time.perf_counter() - t_gk, 2)
                    k_comp_toks = sum(r["completion_tokens"] for grp in outs_k for r in grp)
                    gen_k_stats = {
                        "k": k_samples,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "gen_sec": gen_k_sec,
                        "total_completion_tokens": k_comp_toks,
                        "tok_per_sec": round(k_comp_toks / max(gen_k_sec, 1e-3), 1),
                    }

                    t_grk = time.perf_counter()
                    flat_items = [
                        (outs_k[i][j]["text"], problems[i])
                        for i in range(len(problems))
                        for j in range(k_samples)
                    ]
                    flat_grades = [
                        g.to_dict()
                        for g in grade_cross_lang_batch(
                            flat_items,
                            max_workers=grade_workers,
                            compile_timeout_sec=15,
                            run_timeout_sec=5,
                        )
                    ]
                    grade_k_sec = round(time.perf_counter() - t_grk, 2)
                    pass_k_groups = [
                        flat_grades[i * k_samples : (i + 1) * k_samples] for i in range(len(problems))
                    ]
                    for i, grp in enumerate(pass_k_groups):
                        per_problem[i][f"compile_at_{k_samples}_any"] = any(g["compile_ok"] for g in grp)
                        per_problem[i][f"pass_at_{k_samples}_any"] = any(g["io_pass"] for g in grp)

                sb = compute_cross_lang_scoreboard(per_problem, pass_k_groups=pass_k_groups)
                avg_prompt_tok = round(statistics.mean(prompt_toks), 1) if prompt_toks else 0.0
                avg_comp_tok = round(statistics.mean(comp_toks), 1) if comp_toks else 0.0
                avg_lat_sec = round(gen_sec / max(len(problems), 1), 3)

                results["regimes"][regime_name] = {
                    "regime": regime_name,
                    "language": problems[0]["language"],
                    "enable_thinking": enable_thinking,
                    "max_new_tokens": max_new_tokens,
                    "pass_k": k_samples,
                    "avg_prompt_tokens": avg_prompt_tok,
                    "max_prompt_tokens": max(prompt_toks) if prompt_toks else 0,
                    "avg_completion_tokens": avg_comp_tok,
                    "max_completion_tokens": max(comp_toks) if comp_toks else 0,
                    "avg_latency_sec": avg_lat_sec,
                    "gen_sec": gen_sec,
                    "tok_per_sec": round(total_comp_toks / max(gen_sec, 1e-3), 1),
                    "grade_sec": grade_sec,
                    "gen_k_stats": gen_k_stats,
                    "grade_k_sec": grade_k_sec,
                    "scoreboard": sb,
                    "per_problem": per_problem,
                }
                p4_msg = (
                    f" | Compile@{k_samples}={sb[f'compile_at_{k_samples}']:.1f}% | Pass@{k_samples}={sb[f'pass_at_{k_samples}']:.1f}%"
                    if k_samples > 1
                    else ""
                )
                print(
                    f"[REGIME:{regime_name}] Compile@1={sb['compile_at_1']:.1f}% | Pass@1={sb['pass_at_1']:.1f}%{p4_msg} | "
                    f"prompt_tok={avg_prompt_tok} comp_tok={avg_comp_tok} | gen={gen_sec}s grade={grade_sec}s",
                    flush=True,
                )
                _persist()
        finally:
            srv.stop()

        _persist()
        print(format_cross_lang_table(results), flush=True)
        return results

    @app.local_entrypoint()
    def main(pass_k: int = 4, concurrency: int = 48, grade_workers: int = 16) -> None:
        results = run_cross_lang_eval.remote(
            pass_k=pass_k,
            concurrency=concurrency,
            grade_workers=grade_workers,
        )
        LOCAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[LOCAL] Saved verified results -> {LOCAL_RESULTS_PATH}", flush=True)
        from rattle_lora.cross_lang import format_cross_lang_table

        print(format_cross_lang_table(results), flush=True)
        print(f"[LOCAL] Exact Modal B200 spend: {json.dumps(results.get('budget', {}))}", flush=True)
