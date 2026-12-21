"""Fast CPU unit tests for `scripts/train_rattle_lora_v2_b200.py`."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_rattle_lora_v2_b200 as v2


class _FakeTokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 999
    pad_token_id = 0

    def __init__(self, emit_open_think_in_prompt: bool = True) -> None:
        self.emit_open_think_in_prompt = emit_open_think_in_prompt

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking and self.emit_open_think_in_prompt:
                parts.append("<|im_start|>assistant\n<think>\n")
            elif not enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        # Simple deterministic byte-level token ids
        ids = [b + 1 for b in text.encode("utf-8")]
        if text.endswith(self.eos_token):
            ids.append(self.eos_token_id)
        return {"input_ids": ids}


class TestTrainRattleLoRAV2(unittest.TestCase):
    def test_v2_reward_and_strict_zero_on_cheat(self) -> None:
        self.assertEqual(v2.compute_v2_reward(True, False, False, False), 0.0)
        self.assertEqual(v2.compute_v2_reward(True, True, False, False), 0.20)
        self.assertEqual(v2.compute_v2_reward(True, True, True, False), 0.60)
        self.assertEqual(v2.compute_v2_reward(True, True, True, True), 1.00)
        # Strict 0.0 on cheat even if everything mocked True
        self.assertEqual(v2.compute_v2_reward(False, True, True, True), 0.0)
        # Monotonicity guard
        self.assertEqual(v2.compute_v2_reward(True, False, True, True), 0.0)
        self.assertEqual(v2.compute_v2_reward(True, True, False, True), 0.20)

    def test_v2_budget_guard_and_truncation_detector(self) -> None:
        self.assertEqual(v2.HARD_BUDGET_USD, 21.25)
        self.assertEqual(v2.SOFT_STOP_USD, 20.25)
        self.assertTrue(v2.check_v2_budget_guard(3600, 1800)["within_budget"])
        self.assertFalse(v2.check_v2_budget_guard(11700, 0)["within_budget"])  # > $20.25 soft stop
        self.assertFalse(v2.check_v2_budget_guard(10000, 3000)["within_budget"])  # projected > $21.25

        self.assertTrue(v2.is_length_truncated({"type": "length", "length": 2048}))
        self.assertFalse(v2.is_length_truncated({"type": "stop", "matched": 248046}))
        self.assertTrue(v2.is_length_truncated("length"))
        self.assertFalse(v2.is_length_truncated("stop"))

    def test_stage1_sft_corpus_counts_and_zero_leakage(self) -> None:
        items, counts = v2.build_stage1_sft_corpus(
            sft_rattle_jsonl=ROOT / "data" / "sft_rattle.jsonl",
            train_v2_jsonl=ROOT / "data" / "rattle_train_v2.jsonl",
            eval_jsonl=ROOT / "data" / "rattle100_eval.jsonl",
            thinking_upsample=2,
            fast_upsample=1,
        )
        self.assertEqual(counts["sft_rattle_count"], 1561)
        self.assertEqual(counts["sft_algo_unique"], 336)
        self.assertEqual(counts["grpo_unseen_heldout"], 224)
        self.assertEqual(counts["sft_algo_think_added"], 672)
        self.assertEqual(counts["sft_algo_fast_added"], 336)
        self.assertEqual(counts["total_stage1_examples"], 2569)
        self.assertEqual(len(items), 2569)

        # Ensure thinking examples have non-empty thinking_content and fast examples have empty
        think_items = [x for x in items if x["enable_thinking"]]
        fast_items = [x for x in items if not x["enable_thinking"]]
        self.assertEqual(len(think_items), 672)
        self.assertEqual(len(fast_items), 1561 + 336)
        self.assertTrue(all(len(x["thinking_content"]) > 10 for x in think_items))
        self.assertTrue(all("```rattle // src/lib.rt" in x["final_content"] for x in think_items))

    def test_think_template_alignment_both_variants(self) -> None:
        item = {
            "enable_thinking": True,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "prob"},
            ],
            "thinking_content": "step 1\nstep 2",
            "final_content": "```rattle // src/lib.rt\npub fn f() {}\n```",
        }
        # Variant A: chat template already appends `<think>\n` -> target must NOT duplicate `<think>`
        tok_open = _FakeTokenizer(emit_open_think_in_prompt=True)
        ids_a, lbs_a, pre_a, tgt_a = v2.tokenize_v2_sft_example(tok_open, item)  # type: ignore[misc]
        self.assertTrue(pre_a.endswith("<think>\n"))
        self.assertTrue(tgt_a.startswith("step 1\nstep 2\n</think>\n\n```rattle"))
        self.assertNotIn("<think>", tgt_a)
        self.assertEqual(len(ids_a), len(lbs_a))
        self.assertEqual(lbs_a[0], -100)
        self.assertEqual(lbs_a[-1], tok_open.eos_token_id)

        # Variant B: chat template ends with `<|im_start|>assistant\n` -> target emits `<think>\n...`
        tok_plain = _FakeTokenizer(emit_open_think_in_prompt=False)
        _ids_b, _lbs_b, pre_b, tgt_b = v2.tokenize_v2_sft_example(tok_plain, item)  # type: ignore[misc]
        self.assertFalse(pre_b.endswith("<think>\n"))
        self.assertTrue(tgt_b.startswith("<think>\nstep 1\nstep 2\n</think>\n\n```rattle"))

    def test_repair_feedback_zero_leakage_and_repair_sft_corpus(self) -> None:
        # I/O failure must NEVER echo any hidden test details
        io_fb = v2.format_repair_feedback_message(
            {
                "audit_ok": True,
                "compile_ok": True,
                "io_pass": False,
                "verified_pass": False,
                "compile_stderr": "SECRET_TEST_INPUT_12345",
            }
        )
        self.assertNotIn("SECRET_TEST_INPUT_12345", io_fb)
        self.assertIn("hidden I/O test failed", io_fb)

        # Verification failure MUST include real AnTT diagnostic
        ver_fb = v2.format_repair_feedback_message(
            {
                "audit_ok": True,
                "compile_ok": True,
                "io_pass": True,
                "verified_pass": False,
                "verify_stderr": "unknown field `loop-i` expected `loop-idx`",
            }
        )
        self.assertIn("loop-idx", ver_fb)

        sft_algo, grpo_unseen = v2.load_v2_train_splits(
            ROOT / "data" / "rattle_train_v2.jsonl",
            eval_jsonl=ROOT / "data" / "rattle100_eval.jsonl",
        )
        # Leakage guard: grpo_unseen problem_id must be rejected!
        with self.assertRaises(AssertionError):
            v2.build_repair_sft_corpus(
                mined_failures=[
                    {
                        "problem_id": grpo_unseen[0]["id"],
                        "raw_output": "```rattle // src/lib.rt\nbad\n```",
                        "grade": {"audit_ok": True, "compile_ok": False, "io_pass": False, "verified_pass": False, "compile_stderr": "err"},
                    }
                ],
                sft_algo_rows=sft_algo,
                sft_rattle_jsonl=ROOT / "data" / "sft_rattle.jsonl",
            )

        # Valid sft_algo failures build clean multi-turn Turn-2 assistant examples
        mined = [
            {
                "problem_id": sft_algo[0]["id"],
                "raw_output": "<think>wrong</think>\n```rattle // src/lib.rt\nbad code\n```",
                "grade": {
                    "audit_ok": True,
                    "compile_ok": True,
                    "io_pass": True,
                    "verified_pass": False,
                    "verify_stderr": "open goal at line 12",
                },
            },
            {
                "problem_id": sft_algo[1]["id"],
                "raw_output": "```rattle // src/lib.rt\nsyntax err\n```",
                "grade": {
                    "audit_ok": True,
                    "compile_ok": False,
                    "io_pass": False,
                    "verified_pass": False,
                    "compile_stderr": "expected `;`",
                },
            },
        ]
        rep_items, rep_counts = v2.build_repair_sft_corpus(
            mined_failures=mined,
            sft_algo_rows=sft_algo,
            sft_rattle_jsonl=ROOT / "data" / "sft_rattle.jsonl",
            max_repair_examples=500,
            sft_rattle_subsample=500,
            seed=42,
        )
        self.assertEqual(rep_counts["repair_examples_kept"], 2)
        self.assertEqual(rep_counts["repair_verify_fail"], 1)
        self.assertEqual(rep_counts["repair_compile_fail"], 1)
        self.assertEqual(rep_counts["total_repair_sft_examples"], 2 + 336 + 336 + 500)
        first = rep_items[0]
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user", "assistant", "user"])
        self.assertNotIn("<think>", first["messages"][2]["content"])
        self.assertIn("open goal at line 12", first["messages"][3]["content"])
        self.assertTrue(first["enable_thinking"])

    def test_grpo_round_prompt_sweep_and_curriculum(self) -> None:
        _, grpo_unseen = v2.load_v2_train_splits(ROOT / "data" / "rattle_train_v2.jsonl")
        r0 = v2.select_grpo_round_prompts(grpo_unseen, 0, {}, seed=42)
        r1 = v2.select_grpo_round_prompts(grpo_unseen, 1, {}, seed=42)
        r2 = v2.select_grpo_round_prompts(grpo_unseen, 2, {}, seed=42)
        self.assertEqual((len(r0), len(r1), len(r2)), (75, 75, 74))
        covered = {p["id"] for p in r0 + r1 + r2}
        self.assertEqual(len(covered), 224)

        # Round 3 curriculum prioritizes io_rate > 0 & verified_rate < 1.0 first
        stats = {
            p["id"]: {"mean_reward": 1.0, "io_rate": 1.0, "verified_rate": 1.0}
            for p in grpo_unseen
        }
        hard_proof_id = grpo_unseen[10]["id"]
        stats[hard_proof_id] = {"mean_reward": 0.60, "io_rate": 1.0, "verified_rate": 0.0}
        r3 = v2.select_grpo_round_prompts(grpo_unseen, 3, stats, seed=42, curriculum_size=80)
        self.assertEqual(len(r3), 80)
        self.assertEqual(r3[0]["id"], hard_proof_id)

    def test_repair3_cumulative_scoreboard_monotonic(self) -> None:
        t1 = [
            {"problem_id": "1", "slug": "a", "difficulty": "easy", "audit_ok": True, "compile_ok": True, "io_pass": True, "verified_pass": True, "reward": 1.0},
            {"problem_id": "2", "slug": "b", "difficulty": "medium", "audit_ok": True, "compile_ok": True, "io_pass": True, "verified_pass": False, "reward": 0.6},
            {"problem_id": "3", "slug": "c", "difficulty": "hard", "audit_ok": True, "compile_ok": False, "io_pass": False, "verified_pass": False, "reward": 0.0},
        ]
        t2 = [
            t1[0],
            {"problem_id": "2", "slug": "b", "difficulty": "medium", "audit_ok": True, "compile_ok": True, "io_pass": True, "verified_pass": True, "reward": 1.0},
            {"problem_id": "3", "slug": "c", "difficulty": "hard", "audit_ok": True, "compile_ok": True, "io_pass": True, "verified_pass": False, "reward": 0.6},
        ]
        t3 = [
            t1[0],
            t2[1],
            {"problem_id": "3", "slug": "c", "difficulty": "hard", "audit_ok": True, "compile_ok": True, "io_pass": True, "verified_pass": True, "reward": 1.0},
        ]
        res = v2.compute_repair3_scoreboard([t1, t2, t3])
        self.assertAlmostEqual(res["turns"]["turn_1"]["verified_at_1"], 33.33, places=2)
        self.assertAlmostEqual(res["turns"]["turn_2"]["verified_at_1"], 66.67, places=2)
        self.assertAlmostEqual(res["turns"]["turn_3"]["verified_at_1"], 100.0, places=2)

    def test_synthetic_repair_boost_candidates_and_zero_leakage(self) -> None:
        sft_algo, grpo_unseen = v2.load_v2_train_splits(
            ROOT / "data" / "rattle_train_v2.jsonl",
            eval_jsonl=ROOT / "data" / "rattle100_eval.jsonl",
        )
        # Leakage guard: grpo_unseen rows must be rejected!
        with self.assertRaises(AssertionError):
            v2.generate_synthetic_repair_candidates(grpo_unseen, target_count=10, seed=42)

        cands = v2.generate_synthetic_repair_candidates(sft_algo, target_count=320, seed=42)
        self.assertGreaterEqual(len(cands), 280)
        kinds = {c["perturbation_kind"] for c in cands}
        self.assertGreaterEqual(len(kinds), 6)

        # Verify every synthetic candidate still passes anti-cheat audit (so real compiler generates stderr!)
        from rattle_lora.verifier import audit_submission, parse_submission

        audit_ok_count = sum(
            1 for c in cands if audit_submission(parse_submission(c["raw_output"]), c["problem"], check_proof_holes=True).passed
        )
        self.assertEqual(audit_ok_count, len(cands))

        # Test corpus builder with simulated real-stderr failures
        sim_fails = [
            {
                "problem_id": c["problem_id"],
                "perturbation_kind": c["perturbation_kind"],
                "raw_output": c["raw_output"],
                "repair_hint": c["repair_hint"],
                "grade": {
                    "audit_ok": True,
                    "compile_ok": True,
                    "io_pass": True,
                    "verified_pass": False,
                    "verify_stderr": "error: missing field(s) of given: loop-i-measure",
                },
            }
            for c in cands[:5]
        ]
        items, counts = v2.build_synthetic_repair_boost_corpus(
            graded_failures=sim_fails,
            sft_algo_rows=sft_algo,
            sft_rattle_jsonl=ROOT / "data" / "sft_rattle.jsonl",
            max_repair_examples=300,
            algo_think_refresh=200,
            algo_fast_refresh=200,
            sft_rattle_refresh=250,
            seed=42,
        )
        self.assertEqual(counts["repair_examples_kept"], 5)
        self.assertEqual(counts["total_repair_boost_examples"], 5 + 200 + 200 + 250)
        self.assertEqual(len(items), 655)
        self.assertEqual([m["role"] for m in items[0]["messages"]], ["system", "user", "assistant", "user"])
        self.assertIn("loop-i-measure", items[0]["messages"][3]["content"])

    def test_script_portability_and_self_contained(self) -> None:
        src = (ROOT / "scripts" / "train_rattle_lora_v2_b200.py").read_text(encoding="utf-8")
        self.assertNotIn("run_rattle_lora_b200", src)
        self.assertNotIn("/Users/", src)
        self.assertIn('os.environ.get("RATTLE_MODAL_VOLUME", "rattle-lora-cache")', src)


if __name__ == "__main__":
    unittest.main()
