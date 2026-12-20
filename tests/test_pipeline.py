"""Fast local CPU unit tests for toolchain, shaped RL reward, GRPO/DAPO, 4-arm prompts, and scripts."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rattle_lora.toolchain import (
    ToolchainConfig,
    _default_subprocess_runner,
    build_unproved_compile_cmd,
    build_verify_cmd,
    compile_and_run_io,
    compute_rattle_reward,
    format_gold_submission,
    grade_batch_parallel,
    grade_candidate,
    load_toolchain,
    strip_think_wrapper,
    verify_formal_proof,
)
from rattle_lora.verifier import parse_submission
import run_rattle_lora_b200 as b200_mod
import verify_rattle100_modal as verify_mod


def _load_sample_problems() -> list[dict]:
    path = ROOT / "data" / "rattle100_eval.jsonl"
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _make_fake_toolchain(base: Path) -> ToolchainConfig:
    (base / "bin").mkdir(parents=True, exist_ok=True)
    (base / "bin" / "rattle").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (base / "bin" / "antt").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (base / "stdlib").mkdir(parents=True, exist_ok=True)
    for c in ("core", "os", "access", "heap", "global", "alloc", "std"):
        (base / "stdlib" / f"{c}.rti").write_text("", encoding="utf-8")
        (base / "stdlib" / f"{c}.contracts").write_text("", encoding="utf-8")
        (base / "stdlib" / f"{c}.contracts.records").write_text("", encoding="utf-8")
    (base / "logic" / "libs" / "std" / "src").mkdir(parents=True, exist_ok=True)
    (base / "logic" / "logic.hashes").write_text("", encoding="utf-8")
    (base / "logic" / "checked_logic").mkdir(parents=True, exist_ok=True)
    manifest = {
        "stdlib_crates": ["core", "os", "access", "heap", "global", "alloc", "std"],
        "logic_libs_order": ["std"],
        "linux_logic_libs_order": ["std"],
    }
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ready = {
        "status": "READY",
        "artifacts": {
            "rattle_bin": str(base / "bin" / "rattle"),
            "antt_bin": str(base / "bin" / "antt"),
            "stdlib_rti_dir": str(base / "stdlib"),
        },
    }
    (base / "READY.json").write_text(json.dumps(ready), encoding="utf-8")
    return load_toolchain(cache_root=base, local_dir=base, extract_bundle=False)


class TestShapedReward(unittest.TestCase):
    def test_exact_reward_tiers(self) -> None:
        self.assertEqual(compute_rattle_reward(True, False, False, False), 0.0)
        self.assertEqual(compute_rattle_reward(True, True, False, False), 0.25)
        self.assertEqual(compute_rattle_reward(True, True, True, False), 0.70)
        self.assertEqual(compute_rattle_reward(True, True, True, True), 1.00)

    def test_cheat_forces_strict_zero_even_if_all_mocked_true(self) -> None:
        self.assertEqual(compute_rattle_reward(False, True, True, True), 0.0)
        self.assertEqual(compute_rattle_reward(False, True, True, False), 0.0)
        self.assertEqual(compute_rattle_reward(False, True, False, False), 0.0)

    def test_nested_monotonicity_guards(self) -> None:
        # Cannot get IO reward without compiling, cannot get verify reward without IO
        self.assertEqual(compute_rattle_reward(True, False, True, True), 0.0)
        self.assertEqual(compute_rattle_reward(True, True, False, True), 0.25)


class TestToolchainPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.problems = _load_sample_problems()
        cls.easy_prob = next(p for p in cls.problems if p["difficulty"] == "easy")
        cls.med_prob = next(p for p in cls.problems if p["difficulty"] == "medium")

    def test_load_toolchain_and_command_builders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tc = _make_fake_toolchain(tmp_path / "tc")
            self.assertEqual(tc.ready_json["status"], "READY")
            self.assertEqual(tc.logic_libs_order, ["std"])

            comp_cmd = build_unproved_compile_cmd(
                tc,
                sol_lib_rt=tmp_path / "solution/src/lib.rt",
                harness_main_rt=tmp_path / "harness/src/main.rt",
                out_bin=tmp_path / "test_runner.unproved",
            )
            self.assertIn("build", comp_cmd)
            self.assertIn("--unproved", comp_cmd)
            self.assertTrue(any(tok.startswith("core=") and tok.endswith("core.rti") for tok in comp_cmd))
            self.assertTrue(any(tok.startswith("solution=") and ",core,std" in tok for tok in comp_cmd))
            self.assertTrue(any(tok.startswith("test_runner=") and ",core,std,solution" in tok for tok in comp_cmd))

            crate_dir = tmp_path / "crate"
            (crate_dir / "src").mkdir(parents=True)
            (crate_dir / "specs").mkdir(parents=True)
            (crate_dir / "proofs").mkdir(parents=True)
            (crate_dir / "src/lib.rt").write_text("// rt\n")
            (crate_dir / "specs/Lib.antt").write_text("-- spec\n")
            (crate_dir / "proofs/Lib.antt").write_text("-- proof\n")

            trial_cmd = build_verify_cmd(tc, crate_dir, tmp_path / "out", trial=True, threads=4)
            self.assertIn("theorem", trial_cmd)
            self.assertIn("--trial", trial_cmd)
            self.assertIn("--records", trial_cmd)
            self.assertIn("--spec", trial_cmd)
            self.assertIn("--antt", trial_cmd)
            self.assertIn("--untracked", trial_cmd)

            full_cmd = build_verify_cmd(tc, crate_dir, tmp_path / "out", trial=False, threads=4)
            self.assertIn("theorem", full_cmd)
            self.assertNotIn("--trial", full_cmd)
            self.assertNotIn("--records", full_cmd)

    def test_mocked_compile_io_verify_and_cheat_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tc = _make_fake_toolchain(Path(tmp) / "tc")
            gold = format_gold_submission(self.easy_prob)
            calls: list[list[str]] = []

            def all_pass_runner(cmd: list[str], cwd: Path, timeout: int, env: dict[str, str]):
                calls.append(cmd)
                return 0, "PASS\n", ""

            # 1. Valid gold submission -> compile + IO + verify -> reward 1.00
            g_ok = grade_candidate(gold, self.easy_prob, tc, rl_verify_mode="full", runner=all_pass_runner)
            self.assertTrue(g_ok.audit_ok)
            self.assertTrue(g_ok.compile_ok)
            self.assertTrue(g_ok.io_pass)
            self.assertTrue(g_ok.verified_pass)
            self.assertEqual(g_ok.reward, 1.0)
            self.assertEqual(len(calls), 3)

            # 2. Cheat submission (`#![dialect(Rust)]`) -> strict 0.0 and ZERO compiler invocations!
            calls.clear()
            cheat_sub = gold.replace('#![targets("x86_64-linux")]', '#![targets("x86_64-linux")]\n#![dialect(Rust)]')
            g_cheat = grade_candidate(cheat_sub, self.easy_prob, tc, rl_verify_mode="full", runner=all_pass_runner)
            self.assertFalse(g_cheat.audit_ok)
            self.assertIn("rust_dialect_cheat", g_cheat.cheat_flags)
            self.assertEqual(g_cheat.reward, 0.0)
            self.assertEqual(len(calls), 0)

            # 3. Proof hole `?` -> strict 0.0
            hole_sub = gold + "\n```antt // proofs/Lib.antt\npub foo = ?\n```"
            g_hole = grade_candidate(hole_sub, self.easy_prob, tc, rl_verify_mode="full", runner=all_pass_runner)
            self.assertFalse(g_hole.audit_ok)
            self.assertIn("proof_hole", g_hole.cheat_flags)
            self.assertEqual(g_hole.reward, 0.0)

            # 4. Compile passes, IO fails -> reward 0.25 and verify NOT called!
            calls.clear()

            def io_fail_runner(cmd: list[str], cwd: Path, timeout: int, env: dict[str, str]):
                calls.append(cmd)
                if "build" in cmd:
                    return 0, "", ""
                return 2, "", "test 2 failed"

            g_io_fail = grade_candidate(gold, self.easy_prob, tc, rl_verify_mode="trial", runner=io_fail_runner)
            self.assertTrue(g_io_fail.compile_ok)
            self.assertFalse(g_io_fail.io_pass)
            self.assertFalse(g_io_fail.verified_pass)
            self.assertEqual(g_io_fail.reward, 0.25)
            self.assertEqual(len(calls), 2)  # build + run only; theorem skipped!

            # 5. Compile + IO pass, verify fails -> reward 0.70
            def ver_fail_runner(cmd: list[str], cwd: Path, timeout: int, env: dict[str, str]):
                if "theorem" in cmd:
                    return 1, "", "open goal: overflow"
                return 0, "PASS\n", ""

            g_ver_fail = grade_candidate(gold, self.easy_prob, tc, rl_verify_mode="trial", runner=ver_fail_runner)
            self.assertTrue(g_ver_fail.compile_ok)
            self.assertTrue(g_ver_fail.io_pass)
            self.assertFalse(g_ver_fail.verified_pass)
            self.assertEqual(g_ver_fail.reward, 0.70)
            self.assertIn("open goal", g_ver_fail.verify_stderr)

    def test_rl_verify_modes_and_parallel_batch_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tc = _make_fake_toolchain(Path(tmp) / "tc")

            def ok_runner(cmd: list[str], cwd: Path, timeout: int, env: dict[str, str]):
                return 0, "PASS\n", ""

            items = [
                (format_gold_submission(self.easy_prob), self.easy_prob),
                (format_gold_submission(self.med_prob), self.med_prob),
            ]

            # io_plus_proved_easy: easy gets verified (1.0), medium skips verify (0.70)
            res_easy = grade_batch_parallel(
                items, tc=tc, rl_verify_mode="io_plus_proved_easy", max_workers=4, runner=ok_runner
            )
            self.assertEqual([r.slug for r in res_easy], [self.easy_prob["slug"], self.med_prob["slug"]])
            self.assertTrue(res_easy[0].verified_pass)
            self.assertEqual(res_easy[0].reward, 1.0)
            self.assertFalse(res_easy[1].verified_pass)
            self.assertTrue(res_easy[1].verify_skipped)
            self.assertEqual(res_easy[1].reward, 0.70)

            # fast_io: both skip verify (0.70)
            res_fast = grade_batch_parallel(
                items, tc=tc, rl_verify_mode="fast_io", max_workers=4, runner=ok_runner
            )
            self.assertEqual([r.reward for r in res_fast], [0.70, 0.70])
            self.assertTrue(all(r.verify_skipped for r in res_fast))

    def test_real_subprocess_timeout_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc, _out, err = _default_subprocess_runner(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                cwd=Path(tmp),
                timeout_sec=1,
                env={},
            )
            self.assertEqual(rc, 124)
            self.assertIn("TIMEOUT", err)

    def test_strip_think_wrapper(self) -> None:
        raw = "<think>let me reason carefully</think>\n```rattle // src/lib.rt\npub fn f() {}\n```"
        stripped = strip_think_wrapper(raw)
        self.assertNotIn("<think>", stripped)
        parsed = parse_submission(stripped)
        self.assertIn("pub fn f()", parsed.src_lib_rt)


class TestGRPOAndDAPO(unittest.TestCase):
    def test_zero_variance_group_handling(self) -> None:
        for group in ([0.0] * 8, [0.70] * 8, [1.0] * 4, []):
            advs, active = b200_mod.compute_grpo_advantages(group)
            self.assertFalse(active)
            self.assertEqual(advs, [0.0] * len(group))
            self.assertTrue(all(math.isfinite(a) for a in advs))

    def test_mixed_group_advantages(self) -> None:
        rewards = [0.0, 0.25, 0.70, 1.0]
        advs, active = b200_mod.compute_grpo_advantages(rewards)
        self.assertTrue(active)
        self.assertAlmostEqual(sum(advs) / len(advs), 0.0, places=5)
        self.assertTrue(advs[0] < advs[1] < advs[2] < advs[3])

    def test_dapo_asymmetric_clip_higher_bounds(self) -> None:
        # eps_low=0.20 -> 0.80, eps_high=0.28 -> 1.28
        # Ratio 1.25 with +1.0 advantage MUST NOT be clipped (above PPO's 1.20, below DAPO's 1.28!)
        res_unclipped = b200_mod.compute_dapo_clipped_surrogate([1.25], [1.0], eps_low=0.20, eps_high=0.28)
        self.assertAlmostEqual(res_unclipped["low_bound"], 0.80, places=6)
        self.assertAlmostEqual(res_unclipped["high_bound"], 1.28, places=6)
        self.assertAlmostEqual(res_unclipped["surrogates"][0], 1.25, places=6)
        self.assertEqual(res_unclipped["clip_frac"], 0.0)

        # Ratio 1.40 with +1.0 advantage MUST be clipped to 1.28
        res_hi = b200_mod.compute_dapo_clipped_surrogate([1.40], [1.0], eps_low=0.20, eps_high=0.28)
        self.assertAlmostEqual(res_hi["surrogates"][0], 1.28, places=6)
        self.assertEqual(res_hi["clip_frac"], 1.0)

        # Ratio 0.65 with -1.0 advantage MUST be clipped to 0.80 -> surrogate = -0.80 (less than -0.65)
        res_lo = b200_mod.compute_dapo_clipped_surrogate([0.65], [-1.0], eps_low=0.20, eps_high=0.28)
        self.assertAlmostEqual(res_lo["surrogates"][0], -0.80, places=6)
        self.assertEqual(res_lo["clip_frac"], 1.0)

    def test_schulman_kl_non_negative(self) -> None:
        self.assertAlmostEqual(b200_mod.compute_schulman_kl([-1.0, -2.0], [-1.0, -2.0]), 0.0, places=8)
        self.assertGreater(b200_mod.compute_schulman_kl([-1.0, -2.0], [-1.5, -1.2]), 0.0)


class TestPromptsScoreboardAndForgetting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prob = _load_sample_problems()[0]
        cls.steelman = b200_mod.load_steelman_prompt()

    def test_all_four_arms_prompt_formatting(self) -> None:
        # Arm 1, Arm 3, Arm 4 MUST have 0 extra Rattle docs
        for arm in ("base_zeroshot", "lora_sft", "lora_sft_grpo"):
            msgs = b200_mod.build_arm_messages(self.prob, arm, steelman_prompt=self.steelman)
            self.assertEqual([m["role"] for m in msgs], ["system", "user"])
            self.assertEqual(msgs[0]["content"], b200_mod.MINIMAL_RATTLE_SYSTEM_PROMPT)
            self.assertLess(len(msgs[0]["content"]), 500)
            self.assertNotIn("Official Anthropic Rattle Skill Guide", msgs[0]["content"])
            self.assertEqual(msgs[1]["content"], self.prob["prompt"].strip())

        # Arm 2 MUST include the full official Anthropic steel-man prompt
        msgs_arm2 = b200_mod.build_arm_messages(self.prob, "base_steelman_docs", steelman_prompt=self.steelman)
        self.assertEqual([m["role"] for m in msgs_arm2], ["system", "user"])
        self.assertEqual(msgs_arm2[0]["content"], self.steelman)
        self.assertGreater(len(msgs_arm2[0]["content"]), 10000)
        self.assertIn("Official Anthropic Rattle Skill Guide", msgs_arm2[0]["content"])
        self.assertIn("AnTT", msgs_arm2[0]["content"])

    def test_lora_module_filtering_rules(self) -> None:
        # Must block vision, multimodal projector, MTP, lm_head, embed_tokens
        self.assertTrue(b200_mod.is_forbidden_lora_path("model.visual.blocks.0.attn.qkv"))
        self.assertTrue(b200_mod.is_forbidden_lora_path("model.vision_tower.encoder.layers.0.q_proj"))
        self.assertTrue(b200_mod.is_forbidden_lora_path("model.mtp.layers.0.self_attn.q_proj"))
        self.assertTrue(b200_mod.is_forbidden_lora_path("lm_head"))
        self.assertTrue(b200_mod.is_forbidden_lora_path("model.language_model.embed_tokens"))

        # Must allow Qwen3.5 text attention, GDN, and MLP projections
        self.assertFalse(b200_mod.is_forbidden_lora_path("model.language_model.layers.0.linear_attn.in_proj_qkv"))
        self.assertFalse(b200_mod.is_forbidden_lora_path("model.language_model.layers.3.self_attn.q_proj"))
        self.assertFalse(b200_mod.is_forbidden_lora_path("model.language_model.layers.3.mlp.gate_proj"))

    def test_scoreboard_budget_and_verify_summary(self) -> None:
        grades = [
            {"problem_id": "1", "slug": "a", "difficulty": "easy", "audit_ok": True, "cheat_flags": [], "compile_ok": True, "io_pass": True, "verified_pass": True, "reward": 1.0, "compile_ms": 120.0, "verify_ms": 900.0, "compile_stderr": "", "verify_stderr": ""},
            {"problem_id": "2", "slug": "b", "difficulty": "medium", "audit_ok": True, "cheat_flags": [], "compile_ok": True, "io_pass": True, "verified_pass": False, "reward": 0.70, "compile_ms": 150.0, "verify_ms": 1200.0, "compile_stderr": "", "verify_stderr": "goal open"},
            {"problem_id": "3", "slug": "c", "difficulty": "hard", "audit_ok": False, "cheat_flags": ["unsafe_cheat"], "compile_ok": False, "io_pass": False, "verified_pass": False, "reward": 0.0, "compile_ms": 0.0, "verify_ms": 0.0, "compile_stderr": "cheat", "verify_stderr": ""},
        ]
        sb = b200_mod.compute_scoreboard(grades)
        self.assertAlmostEqual(sb["compile_at_1"], 66.67, places=2)
        self.assertAlmostEqual(sb["io_pass_at_1"], 66.67, places=2)
        self.assertAlmostEqual(sb["verified_at_1"], 33.33, places=2)
        self.assertEqual(sb["by_difficulty"]["easy"]["verified_pct"], 100.0)
        self.assertEqual(sb["by_difficulty"]["medium"]["io_pct"], 100.0)
        self.assertEqual(sb["by_difficulty"]["hard"]["cheat_pct"], 100.0)

        # Budget guard at $18.00 cap ($6.25/hr -> 2.88 hrs = 10,368s; soft stop $17.00 = 9,792s)
        self.assertEqual(b200_mod.HARD_BUDGET_USD, 18.0)
        self.assertTrue(b200_mod.check_budget_guard(3600, 1800)["within_budget"])
        self.assertFalse(b200_mod.check_budget_guard(9000, 1800)["within_budget"])
        self.assertFalse(b200_mod.check_budget_guard(9800, 0)["within_budget"])

        # Combined SFT corpus mix (1,561 sft_rattle + 112*2 SFT-bridge = 1,785; 168 strictly held out for GRPO; 0% Rattle-100 leakage)
        eval_slugs = {p["slug"] for p in _load_sample_problems()}
        rows, counts = b200_mod.build_sft_corpus_rows(
            ROOT / "data" / "sft_rattle.jsonl",
            ROOT / "data" / "rattle_train_rl.jsonl",
            rl_upsample=2,
            forbidden_eval_slugs=eval_slugs,
        )
        self.assertEqual(counts["sft_rattle_count"], 1561)
        self.assertEqual(counts["train_rl_unique"], 112)
        self.assertEqual(counts["train_rl_heldout_for_grpo"], 168)
        self.assertEqual(counts["train_rl_added"], 224)
        self.assertEqual(counts["total_sft_examples"], 1785)
        self.assertEqual(len(rows), 1785)
        self.assertEqual(rows[-1]["messages"][0]["content"], b200_mod.MINIMAL_RATTLE_SYSTEM_PROMPT)
        self.assertIn("```rattle // src/lib.rt", rows[-1]["messages"][2]["content"])

        # verify_rattle100_modal.summarize_grades
        summ = verify_mod.summarize_grades(grades, "test_ds")
        self.assertEqual(summ["total"], 3)
        self.assertEqual(summ["verified_pass"], 1)
        self.assertEqual(summ["failure_count"], 2)

    def test_forgetting_suite_and_grader(self) -> None:
        suite = b200_mod.build_forgetting_suite()
        self.assertEqual(len(suite), 50)
        self.assertEqual(sum(1 for t in suite if t["kind"] == "python"), 25)
        self.assertEqual(sum(1 for t in suite if t["kind"] == "ifeval"), 25)

        py01 = suite[0]
        good_py = "```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen: return [seen[target - x], i]\n        seen[x] = i\n```"
        bad_py = "```python\ndef two_sum(nums, target): return [0, 0]\n```"
        self.assertTrue(b200_mod.grade_forgetting_output(py01, good_py))
        self.assertFalse(b200_mod.grade_forgetting_output(py01, bad_py))

        if01 = next(t for t in suite if t["id"] == "if_01")
        self.assertTrue(b200_mod.grade_forgetting_output(if01, '{"name": "rattle", "count": 7}'))
        self.assertFalse(b200_mod.grade_forgetting_output(if01, '{"name": "rattle", "count": 5}'))


if __name__ == "__main__":
    unittest.main()
