"""Problem definitions and helpers for Rattle-100."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_ANTT_IMPORTS = """from Prim.Native.Nat use suc, zero
from RattleGenerated.Prelude use
    Bool, Err, List, None, Ok, Option, Result, Some, [], bit_and, bit_or, bit_xor, cond, drop, eqb, false,
    inl, inr, leb, length, ltb, max, min, not, pos, refl, take, true, ℕ, ℤ, ⊤, ◌%◌, ◌&&◌, ◌*◌, ◌*ℤ◌, ◌++◌,
    ◌+◌, ◌+ℤ◌, ◌-◌, ◌-ℤ◌, ◌/◌, ◌<◌, ◌<ℤ◌, ◌>◌, ◌^◌, ◌||◌, ◌↔◌, ◌∷◌, ◌≡◌, ◌≢◌, ◌≤◌, ◌≤ℤ◌, ◌≥◌, ◌⊎◌
from native.List use elements, get_elem?, get_or, lengths, replicate, set
from std.List use append-nil, append_assoc, reverse
from std.Path use ap, subst, sym, ◌∙◌"""

DEFAULT_PROOFS_LIB = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
"""

ELEMENTS_PROOFS_LIB = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.core.specs.Lemmas.Unsafe.Elements use at_bound
from native.List use elements, get_elem?-eq-none
from std.List use append-nil, append_assoc

pub ruleset default_tactic = (with_elements, elements, at_bound, get_elem?-eq-none, append-nil, append_assoc)
"""

POWERS_PROOFS_LIB = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_powers, with_elements
from native.List use elements
from native.Nat use pow-suc, pow-add, mul-le-mul, mul-le-mul_left, mul-le-mul_right

pub ruleset default_tactic = (with_powers, with_elements, elements, pow-suc, pow-add, mul-le-mul, mul-le-mul_left, mul-le-mul_right)
"""

BITS_PROOFS_LIB = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use auto
from native.Bits use bit_and-two-pow-sub-one, bit_xor-zero, zero-bit_xor, bit_xor_assoc, bit_xor_comm

pub ruleset default_tactic = (auto, bit_and-two-pow-sub-one, bit_xor-zero, zero-bit_xor, bit_xor_assoc, bit_xor_comm)
"""

MUL_ELEMENTS_PROOFS_LIB = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.core.specs.Lemmas.Unsafe.Elements use at_bound
from native.List use elements, get_elem?-eq-none
from native.Nat use mul-le-mul, mul-le-mul_left, mul-le-mul_right
from std.List use append-nil, append_assoc

pub ruleset default_tactic = (with_elements, elements, at_bound, get_elem?-eq-none, mul-le-mul, mul-le-mul_left, mul-le-mul_right, append-nil, append_assoc)
"""


def make_invariants_file(crate: str, fn_name: str, body: str, extra_imports: str = "") -> str:
    extra = f"{extra_imports.strip()}\n" if extra_imports.strip() else ""
    return (
        "from RattleGenerated.Prelude use ThisTarget\n"
        "mod invariants ⦃this_target : ThisTarget⦄ where\n\n"
        f"from Rattle.{crate}.crate.given use {fn_name}-given\n"
        f"{extra}"
        f"{DEFAULT_ANTT_IMPORTS}\n\n"
        f"abbrev pub {fn_name} {{𝓁}} : {fn_name}-given {{𝓁, _}}\n"
        f"{fn_name} = record {{\n"
        f"{body.rstrip()}\n"
        "}\n"
    )


def make_specs_file(body: str) -> str:
    return f"{DEFAULT_ANTT_IMPORTS}\n\n{body.strip()}\n"


def make_hidden_test_main(checks: list[str], helpers: str = "") -> str:
    helper_block = f"\n{helpers.strip()}\n" if helpers.strip() else ""
    lines = [
        '#![targets("x86_64-linux")]',
        helper_block,
        "#[unconfined]",
        "fn main() -> u8 {",
    ]
    for idx, check in enumerate(checks, start=1):
        lines.append(f"    if !({check}) {{ return {idx}; }}")
    lines.append('    println!("PASS");')
    lines.append("    0")
    lines.append("}")
    return "\n".join(line for line in lines if line is not None).replace("\n\n\n", "\n\n") + "\n"


def make_prompt(
    title: str,
    difficulty: str,
    description: str,
    signature_and_contract: str,
    specs_antt: str = "",
) -> str:
    spec_section = ""
    if specs_antt.strip():
        spec_section = (
            "\n\n### Pinned Specification (`specs/Lib.antt`)\n"
            f"```antt // specs/Lib.antt\n{specs_antt.strip()}\n```"
        )
    return (
        f"## {title} ({difficulty.capitalize()})\n\n"
        f"{description.strip()}\n\n"
        "### Required Rattle Signature & Contract (`src/lib.rt`)\n"
        "Keep the exact header, `ghost` imports, attributes, function signature, `requires`, and `ensures` clauses verbatim. "
        "Do NOT use `#![dialect(Rust)]`, `unsafe`, `proved = False`, `unproved`, `axiom`, `admit`, `sorry`, or `?` holes.\n\n"
        f"```rattle // src/lib.rt\n{signature_and_contract.strip()}\n{{ /* implement */ }}\n```"
        f"{spec_section}\n\n"
        "Provide `src/lib.rt`, `proofs/Lib.antt`, and (when loops/recursion are used) `proofs/Invariants.antt` "
        "for crate name `solution`."
    )


@dataclass
class RattleProblem:
    id: str
    slug: str
    difficulty: str
    title: str
    description: str
    signature_and_contract: str
    specs_antt: str
    hidden_tests_rt: str
    reference_solution_rt: str
    reference_invariants_antt: str
    reference_proofs_antt: str
    category: str = "algorithms"

    def to_record(self) -> dict:
        prompt = make_prompt(
            title=self.title,
            difficulty=self.difficulty,
            description=self.description,
            signature_and_contract=self.signature_and_contract,
            specs_antt=self.specs_antt,
        )
        return {
            "id": self.id,
            "slug": self.slug,
            "difficulty": self.difficulty,
            "category": self.category,
            "title": self.title,
            "prompt": prompt,
            "signature_and_contract": self.signature_and_contract.strip(),
            "specs_antt": self.specs_antt.strip(),
            "hidden_tests_rt": self.hidden_tests_rt.strip(),
            "reference_solution_rt": self.reference_solution_rt.strip(),
            "reference_invariants_antt": self.reference_invariants_antt.strip(),
            "reference_proofs_antt": self.reference_proofs_antt.strip(),
        }
