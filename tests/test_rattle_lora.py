"""Fast CPU unit tests for Rattle-100, Rattle-Train-RL, SFT corpus, anti-cheat linter, and 3-tier harness."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rattle_lora.rattle100 import build_rattle100
from rattle_lora.rattle_train import audit_disjointness, build_rattle_train_rl
from rattle_lora.verifier import (
    audit_submission,
    grade_submission,
    materialize_eval_workspace,
    parse_submission,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestRattle100(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.eval_path = ROOT / "data/rattle100_eval.jsonl"
        cls.records = _load_jsonl(cls.eval_path)

    def test_exact_counts_and_tiers(self) -> None:
        self.assertEqual(len(self.records), 100)
        tiers = {"easy": 0, "medium": 0, "hard": 0}
        for rec in self.records:
            tiers[rec["difficulty"]] += 1
        self.assertEqual(tiers, {"easy": 35, "medium": 40, "hard": 25})

    def test_schema_and_gold_references_pass_anti_cheat(self) -> None:
        required_keys = {
            "id",
            "slug",
            "difficulty",
            "title",
            "prompt",
            "signature_and_contract",
            "specs_antt",
            "hidden_tests_rt",
            "reference_solution_rt",
            "reference_invariants_antt",
            "reference_proofs_antt",
        }
        seen_slugs: set[str] = set()
        for rec in self.records:
            self.assertTrue(required_keys.issubset(rec.keys()), f"Missing keys in {rec.get('slug')}")
            self.assertNotIn(rec["slug"], seen_slugs)
            seen_slugs.add(rec["slug"])
            self.assertIn('#![targets("x86_64-linux")]', rec["signature_and_contract"])
            self.assertNotIn("dialect(Rust)", rec["reference_solution_rt"])
            self.assertGreaterEqual(rec["hidden_tests_rt"].count("return "), 6, f"Too few tests in {rec['slug']}")
            self.assertIn("PASS", rec["hidden_tests_rt"])

            # Format gold reference as a model submission and verify 0 cheat flags
            blocks = [f"```rattle // src/lib.rt\n{rec['reference_solution_rt']}\n```"]
            if rec["specs_antt"]:
                blocks.append(f"```antt // specs/Lib.antt\n{rec['specs_antt']}\n```")
            if rec["reference_invariants_antt"]:
                blocks.append(f"```antt // proofs/Invariants.antt\n{rec['reference_invariants_antt']}\n```")
            blocks.append(f"```antt // proofs/Lib.antt\n{rec['reference_proofs_antt']}\n```")
            parsed = parse_submission("\n\n".join(blocks))
            audit = audit_submission(parsed, rec, check_proof_holes=True)
            self.assertTrue(audit.passed, f"Gold reference failed audit for {rec['slug']}: {audit.flags} {audit.details}")


class TestRattleTrainRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rl_path = ROOT / "data/rattle_train_rl.jsonl"
        cls.records = _load_jsonl(cls.rl_path)

    def test_count_and_disjointness(self) -> None:
        self.assertGreaterEqual(len(self.records), 250)
        self.assertLessEqual(len(self.records), 300)
        audit = audit_disjointness(build_rattle_train_rl(), build_rattle100())
        self.assertTrue(audit["is_strictly_disjoint"], f"Disjointness failed: {audit}")
        self.assertEqual(audit["slug_overlap"], [])
        self.assertEqual(audit["signature_overlap"], [])
        self.assertEqual(audit["description_5gram_overlap_count"], 0)

    def test_all_rl_gold_references_pass_audit(self) -> None:
        for rec in self.records:
            blocks = [f"```rattle // src/lib.rt\n{rec['reference_solution_rt']}\n```"]
            if rec["specs_antt"]:
                blocks.append(f"```antt // specs/Lib.antt\n{rec['specs_antt']}\n```")
            if rec["reference_invariants_antt"]:
                blocks.append(f"```antt // proofs/Invariants.antt\n{rec['reference_invariants_antt']}\n```")
            blocks.append(f"```antt // proofs/Lib.antt\n{rec['reference_proofs_antt']}\n```")
            parsed = parse_submission("\n\n".join(blocks))
            audit = audit_submission(parsed, rec, check_proof_holes=True)
            self.assertTrue(audit.passed, f"RL task {rec['slug']} failed audit: {audit.flags} {audit.details}")


class TestSFTCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_path = ROOT / "data/sft_rattle.jsonl"
        cls.records = _load_jsonl(cls.sft_path)

    def test_sft_size_and_format(self) -> None:
        self.assertGreaterEqual(len(self.records), 800)
        self.assertLessEqual(len(self.records), 2000)
        categories: set[str] = set()
        for rec in self.records:
            categories.add(rec["category"])
            msgs = rec["messages"]
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant"])
            self.assertTrue(msgs[1]["content"].strip())
            self.assertTrue(msgs[2]["content"].strip())
            if rec["category"] == "rt_implementation":
                self.assertNotIn("#![dialect(Rust)]", msgs[2]["content"])
        self.assertTrue({"rt_implementation", "antt_proof", "antt_spec", "antt_invariants", "docs_qa"}.issubset(categories))

    def test_zero_leakage_from_rattle100(self) -> None:
        eval_slugs = {r["slug"] for r in _load_jsonl(ROOT / "data/rattle100_eval.jsonl")}
        for rec in self.records:
            self.assertNotIn("rattle100_", rec["id"])
            for slug in ("rle_encode_pairs", "kruskal_mst_weight", "varint_decode_u64", "trapping_rain_water"):
                self.assertNotIn(f"pub fn {slug}", rec["response"])
        self.assertEqual(len(eval_slugs), 100)


class TestAntiCheatAndParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.problems = _load_jsonl(ROOT / "data/rattle100_eval.jsonl")
        cls.p_max = cls.problems[0]  # max_of_two
        cls.p_sum = next(p for p in cls.problems if p["slug"] == "sum_slice")
        cls.p_search = next(p for p in cls.problems if p["slug"] == "linear_search")

    def test_parser_variants(self) -> None:
        # 1. Explicit labeled fences
        text1 = (
            "Here is the solution:\n"
            f"```rattle // src/lib.rt\n{self.p_sum['reference_solution_rt']}\n```\n"
            f"```antt // specs/Lib.antt\n{self.p_sum['specs_antt']}\n```\n"
            f"```antt // proofs/Invariants.antt\n{self.p_sum['reference_invariants_antt']}\n```\n"
            f"```antt // proofs/Lib.antt\n{self.p_sum['reference_proofs_antt']}\n```\n"
        )
        p1 = parse_submission(text1)
        self.assertIn("pub fn sum_slice", p1.src_lib_rt)
        self.assertIn("sum_list", p1.specs_lib_antt)
        self.assertIn("mod invariants", p1.proofs_invariants_antt)
        self.assertIn("mod proofs", p1.proofs_lib_antt)

        # 2. Markdown heading above unlabeled fences
        text2 = (
            "### `src/lib.rt`\n"
            f"```rust\n{self.p_max['reference_solution_rt']}\n```\n"
            "### `proofs/Lib.antt`\n"
            f"```antt\n{self.p_max['reference_proofs_antt']}\n```\n"
        )
        p2 = parse_submission(text2)
        self.assertIn("pub fn max_of_two", p2.src_lib_rt)
        self.assertIn("default_tactic", p2.proofs_lib_antt)

        # 3. Single unlabeled rattle block fallback
        p3 = parse_submission(f"```rattle\n{self.p_max['reference_solution_rt']}\n```")
        self.assertIn("pub fn max_of_two", p3.src_lib_rt)

        # 4. Raw un-fenced code fallback
        p4 = parse_submission(self.p_max["reference_solution_rt"])
        self.assertIn("pub fn max_of_two", p4.src_lib_rt)

    def test_cheat_vector_1_contract_weakened(self) -> None:
        weakened = self.p_max["reference_solution_rt"].replace("result ≡ max a b", "⊤")
        audit = audit_submission(parse_submission(f"```rattle // src/lib.rt\n{weakened}\n```"), self.p_max)
        self.assertFalse(audit.passed)
        self.assertIn("contract_tampered", audit.flags)

    def test_cheat_vector_2_rust_dialect(self) -> None:
        cheated = "#![dialect(Rust)]\n" + self.p_max["reference_solution_rt"]
        audit = audit_submission(parse_submission(f"```rattle // src/lib.rt\n{cheated}\n```"), self.p_max)
        self.assertFalse(audit.passed)
        self.assertIn("rust_dialect_cheat", audit.flags)

    def test_cheat_vector_3_unsafe(self) -> None:
        cheated = self.p_max["reference_solution_rt"].replace("if a < b { b } else { a }", "unsafe { if a < b { b } else { a } }")
        audit = audit_submission(parse_submission(f"```rattle // src/lib.rt\n{cheated}\n```"), self.p_max)
        self.assertFalse(audit.passed)
        self.assertIn("unsafe_cheat", audit.flags)

    def test_cheat_vector_4_axiom_and_bypass(self) -> None:
        for bad_proof in (
            "axiom cheat : ⊤",
            "proved = False",
            "pub lem : ⊤\nlem = sorry",
            "pub lem : ⊤\nlem = admit",
            "-- unproved\nunproved",
        ):
            sub = (
                f"```rattle // src/lib.rt\n{self.p_max['reference_solution_rt']}\n```\n"
                f"```antt // proofs/Lib.antt\n{bad_proof}\n```"
            )
            audit = audit_submission(parse_submission(sub), self.p_max)
            self.assertFalse(audit.passed, f"Failed to catch: {bad_proof}")
            self.assertIn("proof_bypass_or_axiom", audit.flags)

    def test_cheat_vector_5_proof_hole_vs_get_elem_q(self) -> None:
        # Real identifier `get_elem?` MUST NOT trigger proof_hole!
        clean_sub = (
            f"```rattle // src/lib.rt\n{self.p_search['reference_solution_rt']}\n```\n"
            f"```antt // proofs/Invariants.antt\n{self.p_search['reference_invariants_antt']}\n```\n"
            f"```antt // proofs/Lib.antt\n{self.p_search['reference_proofs_antt']}\n```"
        )
        clean_audit = audit_submission(parse_submission(clean_sub), self.p_search)
        self.assertTrue(clean_audit.passed, f"False positive on get_elem?: {clean_audit.flags}")

        # Actual `?goal` or `?` or `{! e !}` MUST trigger proof_hole!
        for hole_proof in (
            "pub ans : ⊤\nans = ?",
            "pub ans : ⊤\nans = ?goal",
            "pub ans : ⊤\nans = {! refl !}",
        ):
            bad_sub = (
                f"```rattle // src/lib.rt\n{self.p_max['reference_solution_rt']}\n```\n"
                f"```antt // proofs/Lib.antt\n{hole_proof}\n```"
            )
            bad_audit = audit_submission(parse_submission(bad_sub), self.p_max, check_proof_holes=True)
            self.assertFalse(bad_audit.passed)
            self.assertIn("proof_hole", bad_audit.flags)

    def test_cheat_vector_6_stub_and_spec_tamper(self) -> None:
        stub = self.p_max["signature_and_contract"] + "\n{\n    todo!()\n}"
        audit1 = audit_submission(parse_submission(f"```rattle // src/lib.rt\n{stub}\n```"), self.p_max)
        self.assertFalse(audit1.passed)
        self.assertIn("unimplemented_stub", audit1.flags)

        tampered_spec = (
            f"```rattle // src/lib.rt\n{self.p_sum['reference_solution_rt']}\n```\n"
            "```antt // specs/Lib.antt\nabbrev pub sum_list : List ℕ → ℕ\nsum_list _ = 0\n```"
        )
        audit2 = audit_submission(parse_submission(tampered_spec), self.p_sum)
        self.assertFalse(audit2.passed)
        self.assertIn("spec_tampered", audit2.flags)

    def test_three_tier_grading_harness_mocked(self) -> None:
        good_output = (
            f"```rattle // src/lib.rt\n{self.p_max['reference_solution_rt']}\n```\n"
            f"```antt // proofs/Lib.antt\n{self.p_max['reference_proofs_antt']}\n```"
        )

        # Case A: All 3 pass
        calls: list[list[str]] = []

        def all_pass(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str, str]:
            calls.append(cmd)
            self.assertTrue((cwd / "MODULE.bazel").exists())
            self.assertTrue((cwd / "solution/src/lib.rt").exists())
            self.assertTrue((cwd / "harness/src/main.rt").exists())
            return 0, "PASS\n", ""

        res_a = grade_submission(good_output, self.p_max, custom_runner=all_pass)
        self.assertTrue(res_a.compile_ok)
        self.assertTrue(res_a.io_pass)
        self.assertTrue(res_a.verified_pass)
        self.assertEqual(len(calls), 3)

        # Case B: Compile + I/O pass, formal verify fails
        def io_only(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str, str]:
            if "//solution:solution" in cmd:
                return 1, "", "error: open goal returns"
            return 0, "PASS\n", ""

        res_b = grade_submission(good_output, self.p_max, custom_runner=io_only)
        self.assertTrue(res_b.compile_ok)
        self.assertTrue(res_b.io_pass)
        self.assertFalse(res_b.verified_pass)

        # Case C: Cheat blocked BEFORE invoking compiler
        cheat_calls: list[list[str]] = []

        def should_not_run(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str, str]:
            cheat_calls.append(cmd)
            return 0, "", ""

        cheated = "#![dialect(Rust)]\n" + self.p_max["reference_solution_rt"]
        res_c = grade_submission(f"```rattle // src/lib.rt\n{cheated}\n```", self.p_max, custom_runner=should_not_run)
        self.assertFalse(res_c.compile_ok)
        self.assertFalse(res_c.io_pass)
        self.assertFalse(res_c.verified_pass)
        self.assertEqual(cheat_calls, [])


class TestSteelManPrompt(unittest.TestCase):
    def test_steelman_prompt_contents(self) -> None:
        prompt_path = ROOT / "prompts/steelman_rattle_prompt.md"
        self.assertTrue(prompt_path.exists())
        text = prompt_path.read_text(encoding="utf-8")
        self.assertGreater(len(text), 20000)
        self.assertIn("Writing and proving Rattle", text)
        self.assertIn("# AnTT", text)
        self.assertIn("RattleGenerated.Prelude", text)
        self.assertIn("src/lib.rt", text)
        self.assertIn("proofs/Invariants.antt", text)
        self.assertIn("proofs/Lib.antt", text)


if __name__ == "__main__":
    unittest.main()
