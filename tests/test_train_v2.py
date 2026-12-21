"""Fast local CPU unit tests for Rattle-Train-v2 (20 families, 560 tasks, zero leakage, 0 cheats)."""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rattle_lora.rattle_train_v2 import (
    ALL_V2_FAMILIES,
    GRPO_UNSEEN_FAMILIES,
    SFT_ALGO_FAMILIES,
    audit_disjointness_v2,
    build_rattle_train_v2,
)
from rattle_lora.verifier import audit_submission, parse_submission
import verify_train_v2_modal as verify_v2_mod


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestRattleTrainV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v2_path = ROOT / "data" / "rattle_train_v2.jsonl"
        cls.eval_path = ROOT / "data" / "rattle100_eval.jsonl"
        cls.records = _load_jsonl(cls.v2_path)
        cls.eval_records = _load_jsonl(cls.eval_path)
        cls.tasks = build_rattle_train_v2()

    def test_exact_counts_families_and_splits(self) -> None:
        self.assertEqual(len(self.records), 560)
        self.assertEqual(len(self.tasks), 560)

        fam_counts = Counter(r["family"] for r in self.records)
        self.assertEqual(len(fam_counts), 20)
        self.assertEqual(set(fam_counts.keys()), set(ALL_V2_FAMILIES))
        for fam in ALL_V2_FAMILIES:
            self.assertEqual(fam_counts[fam], 28, f"Family {fam} should have exactly 28 tasks")

        split_counts = Counter(r["split"] for r in self.records)
        self.assertEqual(split_counts, {"sft_algo": 336, "grpo_unseen": 224})

        sft_fams = {r["family"] for r in self.records if r["split"] == "sft_algo"}
        grpo_fams = {r["family"] for r in self.records if r["split"] == "grpo_unseen"}
        self.assertEqual(sft_fams, set(SFT_ALGO_FAMILIES))
        self.assertEqual(grpo_fams, set(GRPO_UNSEEN_FAMILIES))
        self.assertEqual(sft_fams & grpo_fams, set())

    def test_zero_leakage_with_rattle100_and_between_splits(self) -> None:
        audit = audit_disjointness_v2(self.tasks, eval_jsonl_path=self.eval_path)
        self.assertTrue(audit["is_strictly_disjoint"], f"Disjointness failed: {audit}")
        self.assertEqual(audit["slug_overlap"], [])
        self.assertEqual(audit["signature_overlap"], [])
        self.assertEqual(audit["description_5gram_overlap_count"], 0)
        self.assertEqual(audit["split_family_overlap"], [])
        self.assertEqual(audit["split_slug_overlap"], [])
        self.assertEqual(audit["split_signature_overlap"], [])
        self.assertEqual(audit["trivial_top_contract_slugs"], [])

    def test_schema_no_top_contracts_and_gold_reasoning_plan(self) -> None:
        required_keys = {
            "id",
            "slug",
            "family",
            "split",
            "difficulty",
            "title",
            "prompt",
            "signature_and_contract",
            "specs_antt",
            "hidden_tests_rt",
            "reference_solution_rt",
            "reference_invariants_antt",
            "reference_proofs_antt",
            "gold_reasoning_plan",
        }
        seen_ids: set[str] = set()
        seen_slugs: set[str] = set()
        for rec in self.records:
            self.assertTrue(required_keys.issubset(rec.keys()), f"Missing keys in {rec.get('slug')}")
            self.assertNotIn(rec["id"], seen_ids)
            self.assertNotIn(rec["slug"], seen_slugs)
            seen_ids.add(rec["id"])
            seen_slugs.add(rec["slug"])

            # Plain verified Rattle checks
            self.assertIn('#![targets("x86_64-linux")]', rec["signature_and_contract"])
            self.assertIn("#[total]", rec["signature_and_contract"])
            self.assertNotIn("dialect(Rust)", rec["reference_solution_rt"])
            self.assertNotIn("unsafe", rec["reference_solution_rt"])
            self.assertNotIn("⊤", rec["signature_and_contract"], f"Trivial top contract in {rec['slug']}")
            self.assertIn("ensures", rec["signature_and_contract"], f"Missing ensures in {rec['slug']}")

            # Hidden tests & gold reasoning plan
            self.assertGreaterEqual(rec["hidden_tests_rt"].count("return "), 5, f"Too few tests in {rec['slug']}")
            self.assertIn("PASS", rec["hidden_tests_rt"])
            bullets = [ln for ln in rec["gold_reasoning_plan"].splitlines() if ln.strip().startswith("- ")]
            self.assertGreaterEqual(len(bullets), 3, f"Plan too short in {rec['slug']}")
            self.assertLessEqual(len(bullets), 6, f"Plan too long in {rec['slug']}")

    def test_all_560_gold_references_pass_anti_cheat_audit(self) -> None:
        for rec in self.records:
            blocks = [f"```rattle // src/lib.rt\n{rec['reference_solution_rt']}\n```"]
            if rec["specs_antt"]:
                blocks.append(f"```antt // specs/Lib.antt\n{rec['specs_antt']}\n```")
            if rec["reference_invariants_antt"]:
                blocks.append(f"```antt // proofs/Invariants.antt\n{rec['reference_invariants_antt']}\n```")
            blocks.append(f"```antt // proofs/Lib.antt\n{rec['reference_proofs_antt']}\n```")
            parsed = parse_submission("\n\n".join(blocks))
            audit = audit_submission(parsed, rec, check_proof_holes=True)
            self.assertTrue(audit.passed, f"Task {rec['slug']} failed audit: {audit.flags} {audit.details}")

    def test_verify_script_summary_helper(self) -> None:
        grades = [
            {"problem_id": "1", "slug": "s1", "difficulty": "medium", "audit_ok": True, "cheat_flags": [], "compile_ok": True, "io_pass": True, "verified_pass": True, "compile_ms": 100.0, "verify_ms": 500.0, "compile_stderr": "", "verify_stderr": ""},
            {"problem_id": "2", "slug": "s2", "difficulty": "hard", "audit_ok": True, "cheat_flags": [], "compile_ok": True, "io_pass": False, "verified_pass": False, "compile_ms": 120.0, "verify_ms": 0.0, "compile_stderr": "io fail", "verify_stderr": ""},
        ]
        meta = {
            "s1": {"family": "rl2_bsearch", "split": "sft_algo", "difficulty": "medium"},
            "s2": {"family": "rl2_graph", "split": "grpo_unseen", "difficulty": "hard"},
        }
        summ = verify_v2_mod.summarize_v2_grades(grades, meta)
        self.assertEqual(summ["total"], 2)
        self.assertEqual(summ["verified_pass"], 1)
        self.assertEqual(summ["failure_count"], 1)
        self.assertEqual(summ["by_family"]["rl2_bsearch"]["verified_pass"], 1)
        self.assertEqual(summ["by_split"]["grpo_unseen"]["io_pass"], 0)


if __name__ == "__main__":
    unittest.main()
