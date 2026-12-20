"""Tier 1 — Easy (35 iconic LeetCode-style problems in plain verified Rattle)."""

from __future__ import annotations

from . import (
    BITS_PROOFS_LIB,
    DEFAULT_PROOFS_LIB,
    ELEMENTS_PROOFS_LIB,
    POWERS_PROOFS_LIB,
    RattleProblem,
    make_hidden_test_main,
    make_invariants_file,
    make_specs_file,
)


def _p(
    idx: int,
    slug: str,
    title: str,
    description: str,
    header: str,
    body: str,
    checks: list[str],
    specs_antt: str = "",
    invariants_antt: str = "",
    proofs_antt: str = DEFAULT_PROOFS_LIB,
    category: str = "easy_core",
    helpers: str = "",
) -> RattleProblem:
    ref_rt = f"{header.strip()}\n{body.strip()}\n"
    return RattleProblem(
        id=f"rattle100_{idx:03d}",
        slug=slug,
        difficulty="easy",
        category=category,
        title=title,
        description=description,
        signature_and_contract=header.strip(),
        specs_antt=specs_antt.strip(),
        hidden_tests_rt=make_hidden_test_main(checks, helpers=helpers),
        reference_solution_rt=ref_rt,
        reference_invariants_antt=invariants_antt.strip(),
        reference_proofs_antt=proofs_antt.strip(),
    )


def build_easy_problems() -> list[RattleProblem]:
    problems: list[RattleProblem] = []

    # 1. max_of_two
    problems.append(
        _p(
            1,
            "max_of_two",
            "Maximum of Two Integers",
            "Return the larger of two unsigned 64-bit integers `a` and `b`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn max_of_two(a: u64, b: u64) -> u64
    ensures { result ≡ max a b }""",
            """{
    if a < b { b } else { a }
}""",
            [
                "solution::max_of_two(0, 0) == 0",
                "solution::max_of_two(3, 5) == 5",
                "solution::max_of_two(10, 2) == 10",
                "solution::max_of_two(42, 42) == 42",
                "solution::max_of_two(0, 999999999) == 999999999",
                "solution::max_of_two(u64::MAX, 1) == u64::MAX",
                "solution::max_of_two(1, u64::MAX) == u64::MAX",
            ],
            category="arithmetic",
        )
    )

    # 2. min_of_three
    problems.append(
        _p(
            2,
            "min_of_three",
            "Minimum of Three Integers",
            "Return the smallest of three unsigned 64-bit integers `a`, `b`, and `c`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn min_of_three(a: u64, b: u64, c: u64) -> u64
    ensures { result ≡ min a (min b c) }""",
            """{
    let m = if a < b { a } else { b };
    if m < c { m } else { c }
}""",
            [
                "solution::min_of_three(1, 2, 3) == 1",
                "solution::min_of_three(3, 1, 2) == 1",
                "solution::min_of_three(3, 2, 1) == 1",
                "solution::min_of_three(5, 5, 5) == 5",
                "solution::min_of_three(0, 100, 50) == 0",
                "solution::min_of_three(u64::MAX, u64::MAX - 1, u64::MAX) == u64::MAX - 1",
                "solution::min_of_three(9, 4, 4) == 4",
            ],
            category="arithmetic",
        )
    )

    # 3. clamp_u64
    problems.append(
        _p(
            3,
            "clamp_u64",
            "Clamp Value to Interval",
            "Clamp `x` into the closed interval `[lo, hi]`, given `lo <= hi`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn clamp_u64(x: u64, lo: u64, hi: u64) -> u64
    requires { lo ≤ hi }
    ensures { result ≡ min hi (max lo x) }""",
            """{
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}""",
            [
                "solution::clamp_u64(5, 1, 10) == 5",
                "solution::clamp_u64(0, 1, 10) == 1",
                "solution::clamp_u64(15, 1, 10) == 10",
                "solution::clamp_u64(7, 7, 7) == 7",
                "solution::clamp_u64(0, 7, 7) == 7",
                "solution::clamp_u64(99, 7, 7) == 7",
                "solution::clamp_u64(u64::MAX, 10, 20) == 20",
            ],
            category="arithmetic",
        )
    )

    # 4. abs_diff_u64
    problems.append(
        _p(
            4,
            "abs_diff_u64",
            "Absolute Difference of Unsigned Integers",
            "Return the unsigned absolute difference `|a - b|` without underflow.",
            """#![targets("x86_64-linux")]

#[total]
pub fn abs_diff_u64(a: u64, b: u64) -> u64
    ensures { result ≡ cond (ltb a b) (b - a) (a - b) }""",
            """{
    if a < b { b - a } else { a - b }
}""",
            [
                "solution::abs_diff_u64(10, 3) == 7",
                "solution::abs_diff_u64(3, 10) == 7",
                "solution::abs_diff_u64(0, 0) == 0",
                "solution::abs_diff_u64(42, 42) == 0",
                "solution::abs_diff_u64(0, 100) == 100",
                "solution::abs_diff_u64(u64::MAX, 0) == u64::MAX",
                "solution::abs_diff_u64(0, u64::MAX) == u64::MAX",
            ],
            category="arithmetic",
        )
    )

    # 5. is_even
    problems.append(
        _p(
            5,
            "is_even",
            "Parity Check (Is Even)",
            "Return `true` if `n` is divisible by 2, and `false` otherwise.",
            """#![targets("x86_64-linux")]

#[total]
pub fn is_even(n: u64) -> bool
    ensures { result ≡ eqb (n % 2) 0 }""",
            """{
    n % 2 == 0
}""",
            [
                "solution::is_even(0)",
                "!solution::is_even(1)",
                "solution::is_even(2)",
                "!solution::is_even(3)",
                "solution::is_even(1000000)",
                "!solution::is_even(u64::MAX)",
                "solution::is_even(u64::MAX - 1)",
            ],
            category="arithmetic",
        )
    )

    # 6. is_power_of_two
    problems.append(
        _p(
            6,
            "is_power_of_two",
            "Power of Two",
            "Return `true` iff `n` is a power of two (`n > 0` and `n & (n - 1) == 0`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn is_power_of_two(n: u64) -> bool
    ensures { (result ≡ true) ↔ ((0 < n) × (bit_and n (n - 1) ≡ 0)) }""",
            """{
    n > 0 && (n & (n - 1)) == 0
}""",
            [
                "!solution::is_power_of_two(0)",
                "solution::is_power_of_two(1)",
                "solution::is_power_of_two(2)",
                "!solution::is_power_of_two(3)",
                "solution::is_power_of_two(4)",
                "solution::is_power_of_two(1024)",
                "!solution::is_power_of_two(1023)",
                "solution::is_power_of_two(1u64 << 63)",
                "!solution::is_power_of_two(u64::MAX)",
            ],
            category="bitwise",
        )
    )

    # 7. count_set_bits
    problems.append(
        _p(
            7,
            "count_set_bits",
            "Number of 1 Bits (Hamming Weight)",
            "Count the number of set bits (`1` bits) in the binary representation of `n`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn count_set_bits(n: u64) -> u32
    ensures { result ≤ 64 }""",
            """{
    let mut x = n;
    let mut count: u32 = 0;
    let mut step: u32 = 0;
    while step < 64 {
        if (x & 1) == 1 {
            count += 1;
        }
        x >>= 1;
        step += 1;
    }
    count
}""",
            [
                "solution::count_set_bits(0) == 0",
                "solution::count_set_bits(1) == 1",
                "solution::count_set_bits(2) == 1",
                "solution::count_set_bits(3) == 2",
                "solution::count_set_bits(11) == 3",
                "solution::count_set_bits(0xFFFF_FFFF) == 32",
                "solution::count_set_bits(u64::MAX) == 64",
                "solution::count_set_bits(0xAAAA_AAAA_AAAA_AAAA) == 32",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "count_set_bits",
                "  loop-step = λ now. (now.step ≤ 64) × (now.count ≤ now.step);\n"
                "  loop-step-measure = λ now. 64 - now.step;",
            ),
            category="bitwise",
        )
    )

    # 8. reverse_bits_u32
    problems.append(
        _p(
            8,
            "reverse_bits_u32",
            "Reverse Bits of a 32-bit Unsigned Integer",
            "Reverse the 32 bits of an unsigned 32-bit integer `n`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn reverse_bits_u32(n: u32) -> u32
    ensures { result < 2 ^ 32 }""",
            """{
    let mut x = n;
    let mut acc: u32 = 0;
    let mut i: u32 = 0;
    while i < 32 {
        acc = (acc << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    acc
}""",
            [
                "solution::reverse_bits_u32(0) == 0",
                "solution::reverse_bits_u32(1) == 0x8000_0000",
                "solution::reverse_bits_u32(0x8000_0000) == 1",
                "solution::reverse_bits_u32(0xFFFF_FFFF) == 0xFFFF_FFFF",
                "solution::reverse_bits_u32(43261596) == 964176192",
                "solution::reverse_bits_u32(964176192) == 43261596",
                "solution::reverse_bits_u32(0x0F0F_0F0F) == 0xF0F0_F0F0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "reverse_bits_u32",
                "  loop-i = λ now. now.i ≤ 32;\n"
                "  loop-i-measure = λ now. 32 - now.i;",
            ),
            category="bitwise",
        )
    )

    # 9. gcd_u64
    problems.append(
        _p(
            9,
            "gcd_u64",
            "Greatest Common Divisor (Euclidean Algorithm)",
            "Compute the greatest common divisor of `a` and `b` using the Euclidean algorithm. When both are 0, return 0.",
            """#![targets("x86_64-linux")]

#[total]
pub fn gcd_u64(a: u64, b: u64) -> u64
    ensures bound { result ≤ max a b }
    ensures pos_res { (0 < a) ⊎ (0 < b) → 0 < result }""",
            """{
    let mut x = a;
    let mut y = b;
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    x
}""",
            [
                "solution::gcd_u64(0, 0) == 0",
                "solution::gcd_u64(0, 7) == 7",
                "solution::gcd_u64(7, 0) == 7",
                "solution::gcd_u64(48, 18) == 6",
                "solution::gcd_u64(18, 48) == 6",
                "solution::gcd_u64(17, 13) == 1",
                "solution::gcd_u64(100, 25) == 25",
                "solution::gcd_u64(1071, 462) == 21",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "gcd_u64",
                "  loop-y = λ now. (max now.x now.y ≤ max now.args.a now.args.b) × (((0 < now.args.a) ⊎ (0 < now.args.b)) → (0 < now.x) ⊎ (0 < now.y));\n"
                "  loop-y-measure = λ now. now.y;",
            ),
            category="number_theory",
        )
    )

    # 10. lcm_u64
    problems.append(
        _p(
            10,
            "lcm_u64",
            "Least Common Multiple",
            "Return the least common multiple of `a` and `b` (or `0` if either is `0`), given `a <= 1_000_000_000` and `b <= 1_000_000_000`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn lcm_u64(a: u64, b: u64) -> u64
    requires { (a ≤ 1000000000) × (b ≤ 1000000000) }
    ensures { result ≤ a * b }""",
            """{
    if a == 0 || b == 0 {
        return 0;
    }
    let mut x = a;
    let mut y = b;
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    (a / x) * b
}""",
            [
                "solution::lcm_u64(0, 5) == 0",
                "solution::lcm_u64(5, 0) == 0",
                "solution::lcm_u64(4, 6) == 12",
                "solution::lcm_u64(21, 6) == 42",
                "solution::lcm_u64(7, 13) == 91",
                "solution::lcm_u64(12, 12) == 12",
                "solution::lcm_u64(100000, 150000) == 300000",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "lcm_u64",
                "  loop-y = λ now. (0 < now.x) ⊎ (0 < now.y);\n"
                "  loop-y-measure = λ now. now.y;",
            ),
            category="number_theory",
        )
    )

    # 11. fibonacci_iter
    problems.append(
        _p(
            11,
            "fibonacci_iter",
            "Fibonacci Number (Iterative)",
            "Compute the `n`-th Fibonacci number with `F(0) = 0`, `F(1) = 1`, `F(k) = F(k-1) + F(k-2)`, for `n <= 90`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn fibonacci_iter(n: u32) -> u64
    requires { n ≤ 90 }
    ensures { result ≡ specs.fib n }""",
            """{
    if n == 0 {
        return 0;
    }
    let mut prev: u64 = 0;
    let mut curr: u64 = 1;
    let mut i: u32 = 1;
    while i < n {
        let next = prev + curr;
        prev = curr;
        curr = next;
        i += 1;
    }
    curr
}""",
            [
                "solution::fibonacci_iter(0) == 0",
                "solution::fibonacci_iter(1) == 1",
                "solution::fibonacci_iter(2) == 1",
                "solution::fibonacci_iter(3) == 2",
                "solution::fibonacci_iter(10) == 55",
                "solution::fibonacci_iter(20) == 6765",
                "solution::fibonacci_iter(50) == 12586269025",
                "solution::fibonacci_iter(90) == 2880067194370816120",
            ],
            specs_antt=make_specs_file(
                "abbrev pub fib : ℕ → ℕ\n"
                "fib zero = 0\n"
                "fib (suc zero) = 1\n"
                "fib (suc (suc k)) = fib (suc k) + fib k"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "fibonacci_iter",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.args.n) × (now.prev ≡ fib (now.i - 1)) × (now.curr ≡ fib now.i);\n"
                "  loop-i-measure = λ now. now.args.n - now.i;",
                extra_imports="from Rattle.solution.specs use fib",
            ),
            category="dp",
        )
    )

    # 12. climbing_stairs
    problems.append(
        _p(
            12,
            "climbing_stairs",
            "Climbing Stairs",
            "Count the number of distinct ways to climb `n` stairs taking 1 or 2 steps at a time (`ways(0) = 1`, `ways(1) = 1`, `n <= 88`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn climbing_stairs(n: u32) -> u64
    requires { n ≤ 88 }
    ensures { result ≡ specs.stairs n }""",
            """{
    let mut a: u64 = 1;
    let mut b: u64 = 1;
    let mut i: u32 = 0;
    while i < n {
        let next = a + b;
        a = b;
        b = next;
        i += 1;
    }
    a
}""",
            [
                "solution::climbing_stairs(0) == 1",
                "solution::climbing_stairs(1) == 1",
                "solution::climbing_stairs(2) == 2",
                "solution::climbing_stairs(3) == 3",
                "solution::climbing_stairs(4) == 5",
                "solution::climbing_stairs(5) == 8",
                "solution::climbing_stairs(10) == 89",
                "solution::climbing_stairs(45) == 1836311903",
            ],
            specs_antt=make_specs_file(
                "abbrev pub stairs : ℕ → ℕ\n"
                "stairs zero = 1\n"
                "stairs (suc zero) = 1\n"
                "stairs (suc (suc k)) = stairs (suc k) + stairs k"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "climbing_stairs",
                "  loop-i = λ now. (now.i ≤ now.args.n) × (now.a ≡ stairs now.i) × (now.b ≡ stairs (now.i + 1));\n"
                "  loop-i-measure = λ now. now.args.n - now.i;",
                extra_imports="from Rattle.solution.specs use stairs",
            ),
            category="dp",
        )
    )

    # 13. tribonacci
    problems.append(
        _p(
            13,
            "tribonacci",
            "N-th Tribonacci Number",
            "Compute `T(n)` where `T(0) = 0`, `T(1) = 1`, `T(2) = 1`, and `T(k+3) = T(k) + T(k+1) + T(k+2)`, for `n <= 70`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn tribonacci(n: u32) -> u64
    requires { n ≤ 70 }
    ensures { result ≡ specs.trib n }""",
            """{
    if n == 0 {
        return 0;
    }
    if n == 1 || n == 2 {
        return 1;
    }
    let mut a: u64 = 0;
    let mut b: u64 = 1;
    let mut c: u64 = 1;
    let mut i: u32 = 2;
    while i < n {
        let next = a + b + c;
        a = b;
        b = c;
        c = next;
        i += 1;
    }
    c
}""",
            [
                "solution::tribonacci(0) == 0",
                "solution::tribonacci(1) == 1",
                "solution::tribonacci(2) == 1",
                "solution::tribonacci(3) == 2",
                "solution::tribonacci(4) == 4",
                "solution::tribonacci(5) == 7",
                "solution::tribonacci(10) == 149",
                "solution::tribonacci(25) == 1389537",
            ],
            specs_antt=make_specs_file(
                "abbrev pub trib : ℕ → ℕ\n"
                "trib zero = 0\n"
                "trib (suc zero) = 1\n"
                "trib (suc (suc zero)) = 1\n"
                "trib (suc (suc (suc k))) = trib k + trib (suc k) + trib (suc (suc k))"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "tribonacci",
                "  loop-i = λ now. (2 ≤ now.i) × (now.i ≤ now.args.n) × (now.a ≡ trib (now.i - 2)) × (now.b ≡ trib (now.i - 1)) × (now.c ≡ trib now.i);\n"
                "  loop-i-measure = λ now. now.args.n - now.i;",
                extra_imports="from Rattle.solution.specs use trib",
            ),
            category="dp",
        )
    )

    # 14. is_prime
    problems.append(
        _p(
            14,
            "is_prime",
            "Primality Test",
            "Return `true` iff `n` is a prime number (`n >= 2` with no divisors in `2..n`), for `n <= 10_000_000`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn is_prime(n: u64) -> bool
    requires { n ≤ 10000000 }
    ensures { (result ≡ true) → (2 ≤ n) }""",
            """{
    if n < 2 {
        return false;
    }
    let mut d: u64 = 2;
    while d <= n / d {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}""",
            [
                "!solution::is_prime(0)",
                "!solution::is_prime(1)",
                "solution::is_prime(2)",
                "solution::is_prime(3)",
                "!solution::is_prime(4)",
                "solution::is_prime(17)",
                "!solution::is_prime(121)",
                "solution::is_prime(7919)",
                "!solution::is_prime(7921)",
                "solution::is_prime(999983)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "is_prime",
                "  loop-d = λ now. (2 ≤ now.d) × (now.d ≤ now.args.n + 1);\n"
                "  loop-d-measure = λ now. now.args.n + 1 - now.d;",
            ),
            category="number_theory",
        )
    )

    # 15. int_sqrt
    problems.append(
        _p(
            15,
            "int_sqrt",
            "Integer Square Root (Sqrt(x))",
            "Compute `floor(sqrt(x))` for `x <= 1_000_000_000_000` without floating-point arithmetic.",
            """#![targets("x86_64-linux")]

#[total]
pub fn int_sqrt(x: u64) -> u64
    requires { x ≤ 1000000000000 }
    ensures lower { result * result ≤ x }
    ensures upper { x < (result + 1) * (result + 1) }""",
            """{
    let mut lo: u64 = 0;
    let mut hi: u64 = 1000001;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if mid * mid <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}""",
            [
                "solution::int_sqrt(0) == 0",
                "solution::int_sqrt(1) == 1",
                "solution::int_sqrt(2) == 1",
                "solution::int_sqrt(3) == 1",
                "solution::int_sqrt(4) == 2",
                "solution::int_sqrt(8) == 2",
                "solution::int_sqrt(9) == 3",
                "solution::int_sqrt(1000000) == 1000",
                "solution::int_sqrt(999999999999) == 999999",
                "solution::int_sqrt(1000000000000) == 1000000",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "int_sqrt",
                "  loop-lo = λ now. (now.lo < now.hi) × (now.hi ≤ 1000001) × (now.lo * now.lo ≤ now.args.x) × (now.args.x < now.hi * now.hi);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            category="binary_search",
        )
    )

    # 16. pow_u64
    problems.append(
        _p(
            16,
            "pow_u64",
            "Integer Exponentiation",
            "Compute `base ^ exp` for `base <= 20` and `exp <= 12`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn pow_u64(base: u64, exp: u32) -> u64
    requires { (base ≤ 20) × (exp ≤ 12) }
    ensures { result ≡ base ^ exp }""",
            """{
    let mut acc: u64 = 1;
    let mut i: u32 = 0;
    while i < exp {
        acc *= base;
        i += 1;
    }
    acc
}""",
            [
                "solution::pow_u64(0, 0) == 1",
                "solution::pow_u64(0, 5) == 0",
                "solution::pow_u64(2, 0) == 1",
                "solution::pow_u64(2, 10) == 1024",
                "solution::pow_u64(3, 5) == 243",
                "solution::pow_u64(10, 6) == 1000000",
                "solution::pow_u64(20, 12) == 4096000000000000",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "pow_u64",
                "  loop-i = λ now. (now.i ≤ now.args.exp) × (now.acc ≡ now.args.base ^ now.i) × (now.acc ≤ 20 ^ now.i);\n"
                "  loop-i-measure = λ now. now.args.exp - now.i;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use suc, zero, ℕ, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_powers
from native.Nat use mul-le-mul, pow-suc
from std.Logic use inl, inr, ◌⊎◌
from std.Path use refl, subst, sym, ◌≡◌

pub pow_mono_exp : (b m n : ℕ) → 1 ≤ b → m ≤ n → b ^ m ≤ b ^ n
pow_mono_exp _ zero zero _ _ = omega
pow_mono_exp _ (suc _) zero _ le = omega only (le)
pow_mono_exp b m (suc n) pos le =
    let cases : (m ≤ n) ⊎ (m ≡ suc n) = omega only (le) in
    elim cases [
      | inl lt ↦
          let ih = pow_mono_exp b m n pos lt in
          let step = mul-le-mul pos ih in
          omega only (step, pow-suc b n)
      | inr eq ↦ subst (λ x. b ^ x ≤ b ^ suc n) (sym eq) omega
    ]

pub pow20_cap : (k : ℕ) → k ≤ 11 → 20 ^ k ≤ 20 ^ 11
pow20_cap k le = pow_mono_exp 20 k 11 omega le

pub ruleset default_tactic = (with_powers, pow-suc, mul-le-mul, pow20_cap)
""",
            category="arithmetic",
        )
    )

    # 17. mod_pow
    problems.append(
        _p(
            17,
            "mod_pow",
            "Modular Exponentiation",
            "Compute `(base ^ exp) % modulus` via binary exponentiation for `1 <= modulus <= 1_000_000_000`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn mod_pow(base: u64, exp: u64, modulus: u64) -> u64
    requires { (1 ≤ modulus) × (modulus ≤ 1000000000) }
    ensures { result < modulus }""",
            """{
    if modulus == 1 {
        return 0;
    }
    let mut acc: u64 = 1;
    let mut b = base % modulus;
    let mut e = exp;
    while e > 0 {
        if (e & 1) == 1 {
            acc = (acc * b) % modulus;
        }
        b = (b * b) % modulus;
        e >>= 1;
    }
    acc
}""",
            [
                "solution::mod_pow(2, 10, 1000) == 24",
                "solution::mod_pow(3, 0, 7) == 1",
                "solution::mod_pow(5, 3, 1) == 0",
                "solution::mod_pow(2, 20, 1000000007) == 1048576",
                "solution::mod_pow(7, 13, 19) == 7",
                "solution::mod_pow(123456, 789, 1000000007) == 182677862",
                "solution::mod_pow(0, 5, 13) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "mod_pow",
                "  loop-e = λ now. (now.acc < now.args.modulus) × (now.b < now.args.modulus);\n"
                "  loop-e-measure = λ now. now.e;",
            ),
            category="number_theory",
        )
    )

    # 18. sum_slice
    problems.append(
        _p(
            18,
            "sum_slice",
            "Sum of Slice Elements",
            "Return the sum of all elements in `xs`, given `xs.len() <= 1024` and every element is `<= 1_000_000_000`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn sum_slice(xs: &[u64]) -> u64
    requires len_bound { length xs.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length xs.now → get_or xs.now i 0 ≤ 1000000000 }
    ensures { result ≡ specs.sum_list xs.now }""",
            """{
    let mut total: u64 = 0;
    let mut i: usize = 0;
    while i < xs.len() {
        total += xs[i];
        i += 1;
    }
    total
}""",
            [
                "solution::sum_slice(&[]) == 0",
                "solution::sum_slice(&[5]) == 5",
                "solution::sum_slice(&[1, 2, 3, 4, 5]) == 15",
                "solution::sum_slice(&[0, 0, 0]) == 0",
                "solution::sum_slice(&[1000000000, 1000000000, 1000000000]) == 3000000000",
                "solution::sum_slice(&[10, 20, 30, 40]) == 100",
            ],
            specs_antt=make_specs_file(
                "abbrev pub sum_list : List ℕ → ℕ\n"
                "sum_list [] = 0\n"
                "sum_list (x ∷ rest) = x + sum_list rest"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "sum_slice",
                "  loop-i = λ now. (now.i ≤ length now.xs.now)\n"
                "    × (now.total + sum_list (drop now.i now.xs.now) ≡ sum_list now.xs.now)\n"
                "    × (now.total ≤ now.i * 1000000000);\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
                extra_imports="from Rattle.solution.specs use sum_list",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_elements
from native.List use drop-eq-get_or-cons, drop-length, elements

pub ruleset default_tactic = (with_elements, elements, drop-eq-get_or-cons, drop-length)
""",
            category="arrays",
        )
    )

    # 19. max_in_slice
    problems.append(
        _p(
            19,
            "max_in_slice",
            "Maximum Element in Slice",
            "Return the maximum value in a non-empty slice `xs`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_elem? };

#[total]
pub fn max_in_slice(xs: &[u64]) -> u64
    requires { 0 < length xs.now }
    ensures ge_all { (i : ℕ) (v : ℕ) → get_elem? xs.now i ≡ Some v → v ≤ result }""",
            """{
    let mut best = xs[0];
    let mut i: usize = 1;
    while i < xs.len() {
        if xs[i] > best {
            best = xs[i];
        }
        i += 1;
    }
    best
}""",
            [
                "solution::max_in_slice(&[7]) == 7",
                "solution::max_in_slice(&[1, 5, 3, 9, 2]) == 9",
                "solution::max_in_slice(&[9, 5, 3, 1]) == 9",
                "solution::max_in_slice(&[1, 2, 3, 4, 5]) == 5",
                "solution::max_in_slice(&[0, 0, 0]) == 0",
                "solution::max_in_slice(&[4, u64::MAX, 10]) == u64::MAX",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "max_in_slice",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ length now.xs.now) × ((j : ℕ) (v : ℕ) → j < now.i → get_elem? now.xs.now j ≡ Some v → v ≤ now.best);\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="arrays",
        )
    )

    # 20. min_in_slice
    problems.append(
        _p(
            20,
            "min_in_slice",
            "Minimum Element in Slice",
            "Return the minimum value in a non-empty slice `xs`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_elem? };

#[total]
pub fn min_in_slice(xs: &[u64]) -> u64
    requires { 0 < length xs.now }
    ensures le_all { (i : ℕ) (v : ℕ) → get_elem? xs.now i ≡ Some v → result ≤ v }""",
            """{
    let mut best = xs[0];
    let mut i: usize = 1;
    while i < xs.len() {
        if xs[i] < best {
            best = xs[i];
        }
        i += 1;
    }
    best
}""",
            [
                "solution::min_in_slice(&[7]) == 7",
                "solution::min_in_slice(&[5, 3, 9, 1, 2]) == 1",
                "solution::min_in_slice(&[1, 5, 9]) == 1",
                "solution::min_in_slice(&[9, 5, 1]) == 1",
                "solution::min_in_slice(&[0, 0, 0]) == 0",
                "solution::min_in_slice(&[u64::MAX, 42, u64::MAX]) == 42",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "min_in_slice",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ length now.xs.now) × ((j : ℕ) (v : ℕ) → j < now.i → get_elem? now.xs.now j ≡ Some v → now.best ≤ v);\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="arrays",
        )
    )

    # 21. count_occurrences
    problems.append(
        _p(
            21,
            "count_occurrences",
            "Count Occurrences of Target",
            "Return how many elements in `xs` are equal to `target`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn count_occurrences(xs: &[u64], target: u64) -> usize
    ensures { result ≡ specs.count_eq target xs.now }""",
            """{
    let mut count: usize = 0;
    for &x in xs {
        if x == target {
            count += 1;
        }
    }
    count
}""",
            [
                "solution::count_occurrences(&[], 5) == 0",
                "solution::count_occurrences(&[5], 5) == 1",
                "solution::count_occurrences(&[5], 3) == 0",
                "solution::count_occurrences(&[1, 2, 2, 3, 2, 4], 2) == 3",
                "solution::count_occurrences(&[7, 7, 7, 7], 7) == 4",
                "solution::count_occurrences(&[1, 2, 3, 4], 9) == 0",
            ],
            specs_antt=make_specs_file(
                "abbrev pub count_eq : ℕ → List ℕ → ℕ\n"
                "count_eq _ [] = 0\n"
                "count_eq target (x ∷ rest) = cond (eqb x target) 1 0 + count_eq target rest"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "count_occurrences",
                "  loop-x = λ now. (now.count + count_eq now.target now.x-iterator ≡ count_eq now.target now.xs.now) × (now.count + length now.x-iterator ≤ length now.xs.now);",
                extra_imports="from Rattle.solution.specs use count_eq",
            ),
            category="arrays",
        )
    )

    # 22. linear_search
    problems.append(
        _p(
            22,
            "linear_search",
            "Linear Search",
            "Return `Some(i)` for the first index `i` where `xs[i] == key`, or `None` if `key` does not appear in `xs`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_elem? };

#[total]
pub fn linear_search(xs: &[u64], key: u64) -> Option<usize>
    ensures hit { (i : ℕ) → result ≡ Some i → get_elem? xs.now i ≡ Some key }
    ensures miss { result ≡ None → (i : ℕ) → get_elem? xs.now i ≢ Some key }""",
            """{
    let mut i: usize = 0;
    while i < xs.len() {
        if xs[i] == key {
            return Some(i);
        }
        i += 1;
    }
    None
}""",
            [
                "solution::linear_search(&[], 1) == None",
                "solution::linear_search(&[10], 10) == Some(0)",
                "solution::linear_search(&[10], 5) == None",
                "solution::linear_search(&[4, 2, 7, 2, 9], 2) == Some(1)",
                "solution::linear_search(&[4, 2, 7, 2, 9], 9) == Some(4)",
                "solution::linear_search(&[4, 2, 7, 2, 9], 8) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "linear_search",
                "  loop-i = λ now. (now.i ≤ length now.xs.now) × ((j : ℕ) → j < now.i → get_elem? now.xs.now j ≢ Some now.key);\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="searching",
        )
    )

    # 23. binary_search
    problems.append(
        _p(
            23,
            "binary_search",
            "Binary Search",
            "Given a non-decreasing slice `xs` and a `target`, return `Some(i)` with `xs[i] == target`, or `None` if absent.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_elem?, get_or };

#[total]
pub fn binary_search(xs: &[u64], target: u64) -> Option<usize>
    requires sorted { (i : ℕ) (j : ℕ) → i < j → j < length xs.now → get_or xs.now i 0 ≤ get_or xs.now j 0 }
    ensures hit { (i : ℕ) → result ≡ Some i → get_elem? xs.now i ≡ Some target }
    ensures miss { result ≡ None → (i : ℕ) → get_elem? xs.now i ≢ Some target }""",
            """{
    let mut lo: usize = 0;
    let mut hi: usize = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] == target {
            return Some(mid);
        } else if xs[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}""",
            [
                "solution::binary_search(&[], 5) == None",
                "solution::binary_search(&[5], 5) == Some(0)",
                "solution::binary_search(&[5], 4) == None",
                "solution::binary_search(&[1, 3, 5, 7, 9], 1) == Some(0)",
                "solution::binary_search(&[1, 3, 5, 7, 9], 9) == Some(4)",
                "solution::binary_search(&[1, 3, 5, 7, 9], 5) == Some(2)",
                "solution::binary_search(&[1, 3, 5, 7, 9], 6) == None",
                "solution::binary_search(&[2, 4, 6, 8], 10) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "binary_search",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi ≤ length now.xs.now)\n"
                "    × ((j : ℕ) → j < now.lo → get_or now.xs.now j 0 < now.args.target)\n"
                "    × ((j : ℕ) → now.hi ≤ j → j < length now.xs.now → now.args.target < get_or now.xs.now j 0);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌<◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.core.specs.Lemmas.Unsafe.Elements use at_bound
from Rattle.solution.crate.needs use binary_search-loop-lo-preserved-goal
from native.List use elements, get_elem?-eq-none
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ◌≡◌

pub ruleset default_tactic = (with_elements, elements, at_bound, get_elem?-eq-none)

pub binary_search-loop-lo-preserved {𝓁} : binary_search-loop-lo-preserved-goal {𝓁}
binary_search-loop-lo-preserved known =
    elim known.if-xs-target-else-xs-target.branch [
      | inl way ↦
          ( omega,
            omega,
            (λ j jlt.
              let c : (j < known.mid.result) ⊎ (j ≡ known.mid.result) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted j known.mid.result lt)
                | inr eq ↦ grind (with_elements, elements)
              ]),
            (λ j jge jlt. known.loop-lo.invariant.3 j omega jlt) )
      | inr way ↦
          ( omega,
            omega,
            (λ j jlt. known.loop-lo.invariant.2 j omega),
            (λ j jge jlt.
              let c : (known.mid.result < j) ⊎ (known.mid.result ≡ j) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted known.mid.result j lt)
                | inr eq ↦ grind (with_elements, elements)
              ]) )
    ]
""",
            category="binary_search",
        )
    )

    # 24. lower_bound
    problems.append(
        _p(
            24,
            "lower_bound",
            "Lower Bound (Search Insert Position)",
            "Return the smallest index `i` in `0..=xs.len()` such that `xs[i] >= target` (for sorted `xs`).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn lower_bound(xs: &[u64], target: u64) -> usize
    requires sorted { (i : ℕ) (j : ℕ) → i < j → j < length xs.now → get_or xs.now i 0 ≤ get_or xs.now j 0 }
    ensures bound { result ≤ length xs.now }
    ensures left { (i : ℕ) → i < result → get_or xs.now i 0 < target }
    ensures right { (i : ℕ) → result ≤ i → i < length xs.now → target ≤ get_or xs.now i 0 }""",
            """{
    let mut lo: usize = 0;
    let mut hi: usize = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}""",
            [
                "solution::lower_bound(&[], 5) == 0",
                "solution::lower_bound(&[1, 3, 5, 6], 5) == 2",
                "solution::lower_bound(&[1, 3, 5, 6], 2) == 1",
                "solution::lower_bound(&[1, 3, 5, 6], 7) == 4",
                "solution::lower_bound(&[1, 3, 5, 6], 0) == 0",
                "solution::lower_bound(&[2, 2, 2, 5], 2) == 0",
                "solution::lower_bound(&[1, 2, 2, 2, 5], 2) == 1",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "lower_bound",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi ≤ length now.xs.now)\n"
                "    × ((j : ℕ) → j < now.lo → get_or now.xs.now j 0 < now.args.target)\n"
                "    × ((j : ℕ) → now.hi ≤ j → j < length now.xs.now → now.args.target ≤ get_or now.xs.now j 0);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌<◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.core.specs.Lemmas.Unsafe.Elements use at_bound
from Rattle.solution.crate.needs use lower_bound-loop-lo-preserved-goal
from native.List use elements, get_elem?-eq-none
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ◌≡◌

pub ruleset default_tactic = (with_elements, elements, at_bound, get_elem?-eq-none)

pub lower_bound-loop-lo-preserved {𝓁} : lower_bound-loop-lo-preserved-goal {𝓁}
lower_bound-loop-lo-preserved known =
    elim known.if-xs-target.branch [
      | inl way ↦
          ( omega,
            omega,
            (λ j jlt.
              let c : (j < known.mid.result) ⊎ (j ≡ known.mid.result) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted j known.mid.result lt)
                | inr eq ↦ grind (with_elements, elements)
              ]),
            (λ j jge jlt. known.loop-lo.invariant.3 j omega jlt) )
      | inr way ↦
          ( omega,
            omega,
            (λ j jlt. known.loop-lo.invariant.2 j omega),
            (λ j jge jlt.
              let c : (known.mid.result < j) ⊎ (known.mid.result ≡ j) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted known.mid.result j lt)
                | inr eq ↦ grind (with_elements, elements)
              ]) )
    ]
""",
            category="binary_search",
        )
    )

    # 25. upper_bound
    problems.append(
        _p(
            25,
            "upper_bound",
            "Upper Bound (First Strictly Greater Index)",
            "Return the smallest index `i` in `0..=xs.len()` such that `xs[i] > target` (for sorted `xs`).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn upper_bound(xs: &[u64], target: u64) -> usize
    requires sorted { (i : ℕ) (j : ℕ) → i < j → j < length xs.now → get_or xs.now i 0 ≤ get_or xs.now j 0 }
    ensures bound { result ≤ length xs.now }
    ensures left { (i : ℕ) → i < result → get_or xs.now i 0 ≤ target }
    ensures right { (i : ℕ) → result ≤ i → i < length xs.now → target < get_or xs.now i 0 }""",
            """{
    let mut lo: usize = 0;
    let mut hi: usize = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if xs[mid] <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}""",
            [
                "solution::upper_bound(&[], 5) == 0",
                "solution::upper_bound(&[1, 3, 5, 6], 5) == 3",
                "solution::upper_bound(&[1, 3, 5, 6], 2) == 1",
                "solution::upper_bound(&[1, 3, 5, 6], 7) == 4",
                "solution::upper_bound(&[1, 3, 5, 6], 0) == 0",
                "solution::upper_bound(&[2, 2, 2, 5], 2) == 3",
                "solution::upper_bound(&[2, 2, 2], 2) == 3",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "upper_bound",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi ≤ length now.xs.now)\n"
                "    × ((j : ℕ) → j < now.lo → get_or now.xs.now j 0 ≤ now.args.target)\n"
                "    × ((j : ℕ) → now.hi ≤ j → j < length now.xs.now → now.args.target < get_or now.xs.now j 0);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌<◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.core.specs.Lemmas.Unsafe.Elements use at_bound
from Rattle.solution.crate.needs use upper_bound-loop-lo-preserved-goal
from native.List use elements, get_elem?-eq-none
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ◌≡◌

pub ruleset default_tactic = (with_elements, elements, at_bound, get_elem?-eq-none)

pub upper_bound-loop-lo-preserved {𝓁} : upper_bound-loop-lo-preserved-goal {𝓁}
upper_bound-loop-lo-preserved known =
    elim known.if-xs-target.branch [
      | inl way ↦
          ( omega,
            omega,
            (λ j jlt.
              let c : (j < known.mid.result) ⊎ (j ≡ known.mid.result) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted j known.mid.result lt)
                | inr eq ↦ grind (with_elements, elements)
              ]),
            (λ j jge jlt. known.loop-lo.invariant.3 j omega jlt) )
      | inr way ↦
          ( omega,
            omega,
            (λ j jlt. known.loop-lo.invariant.2 j omega),
            (λ j jge jlt.
              let c : (known.mid.result < j) ⊎ (known.mid.result ≡ j) = omega in
              elim c [
                | inl lt ↦ grind (with_elements, elements, known.requires.sorted known.mid.result j lt)
                | inr eq ↦ grind (with_elements, elements)
              ]) )
    ]
""",
            category="binary_search",
        )
    )

    # 26. is_sorted
    problems.append(
        _p(
            26,
            "is_sorted",
            "Check Non-Decreasing Order",
            "Return `true` iff `xs` is sorted in non-decreasing order (`xs[i] <= xs[i + 1]` for all adjacent pairs).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn is_sorted(xs: &[u64]) -> bool
    ensures { (result ≡ true) ↔ ((i : ℕ) → i + 1 < length xs.now → get_or xs.now i 0 ≤ get_or xs.now (i + 1) 0) }""",
            """{
    if xs.len() < 2 {
        return true;
    }
    let mut i: usize = 0;
    while i + 1 < xs.len() {
        if xs[i] > xs[i + 1] {
            return false;
        }
        i += 1;
    }
    true
}""",
            [
                "solution::is_sorted(&[])",
                "solution::is_sorted(&[42])",
                "solution::is_sorted(&[1, 2, 2, 5, 9])",
                "!solution::is_sorted(&[1, 3, 2, 4])",
                "!solution::is_sorted(&[5, 4, 3, 2, 1])",
                "solution::is_sorted(&[7, 7, 7])",
                "!solution::is_sorted(&[1, 2, 3, 0])",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "is_sorted",
                "  loop-i = λ now. (now.i + 1 ≤ length now.xs.now) × ((j : ℕ) → j < now.i → get_or now.xs.now j 0 ≤ get_or now.xs.now (j + 1) 0);\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="arrays",
        )
    )

    # 27. is_palindrome_slice
    problems.append(
        _p(
            27,
            "is_palindrome_slice",
            "Valid Palindrome Slice",
            "Return `true` iff `xs` reads the same forwards and backwards (`xs[i] == xs[len - 1 - i]` for all `i`).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn is_palindrome_slice(xs: &[u64]) -> bool
    ensures { (result ≡ true) ↔ ((i : ℕ) → i < length xs.now → get_or xs.now i 0 ≡ get_or xs.now (length xs.now - 1 - i) 0) }""",
            """{
    let n = xs.len();
    let mut i: usize = 0;
    while i < n / 2 {
        if xs[i] != xs[n - 1 - i] {
            return false;
        }
        i += 1;
    }
    true
}""",
            [
                "solution::is_palindrome_slice(&[])",
                "solution::is_palindrome_slice(&[7])",
                "solution::is_palindrome_slice(&[1, 2, 1])",
                "solution::is_palindrome_slice(&[1, 2, 2, 1])",
                "!solution::is_palindrome_slice(&[1, 2, 3])",
                "!solution::is_palindrome_slice(&[1, 2, 3, 1])",
                "solution::is_palindrome_slice(&[5, 5, 5, 5, 5])",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "is_palindrome_slice",
                "  loop-i = λ now. (now.i ≤ length now.xs.now / 2)\n"
                "    × ((j : ℕ) → j < now.i → get_or now.xs.now j 0 ≡ get_or now.xs.now (length now.xs.now - 1 - j) 0);\n"
                "  loop-i-measure = λ now. length now.xs / 2 - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="two_pointers",
        )
    )

    # 28. two_sum_sorted
    problems.append(
        _p(
            28,
            "two_sum_sorted",
            "Two Sum II — Input Array Is Sorted",
            "Given a sorted slice `xs` (elements `<= 1_000_000_000`) and `target`, find two distinct indices `i < j` such that `xs[i] + xs[j] == target`, returning `Some((i, j))` or `None`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn two_sum_sorted(xs: &[u64], target: u64) -> Option<(usize, usize)>
    requires sorted { (i : ℕ) (j : ℕ) → i < j → j < length xs.now → get_or xs.now i 0 ≤ get_or xs.now j 0 }
    requires bound { (i : ℕ) → i < length xs.now → get_or xs.now i 0 ≤ 1000000000 }
    ensures hit { (i : ℕ) (j : ℕ) → result ≡ Some (i, j) → (i < j) × (j < length xs.now) × (get_or xs.now i 0 + get_or xs.now j 0 ≡ target) }""",
            """{
    if xs.len() < 2 {
        return None;
    }
    let mut lo: usize = 0;
    let mut hi: usize = xs.len() - 1;
    while lo < hi {
        let s = xs[lo] + xs[hi];
        if s == target {
            return Some((lo, hi));
        } else if s < target {
            lo += 1;
        } else {
            hi -= 1;
        }
    }
    None
}""",
            [
                "solution::two_sum_sorted(&[], 5) == None",
                "solution::two_sum_sorted(&[5], 5) == None",
                "solution::two_sum_sorted(&[2, 7, 11, 15], 9) == Some((0, 1))",
                "solution::two_sum_sorted(&[2, 3, 4], 6) == Some((0, 2))",
                "solution::two_sum_sorted(&[1, 2, 3, 4, 5], 10) == None",
                "solution::two_sum_sorted(&[3, 3], 6) == Some((0, 1))",
                "solution::two_sum_sorted(&[1, 4, 6, 8, 12], 14) == Some((2, 3)) || solution::two_sum_sorted(&[1, 4, 6, 8, 12], 14) == Some((1, 4))",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "two_sum_sorted",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < length now.xs.now);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="two_pointers",
        )
    )

    # 29. best_time_buy_sell_stock
    problems.append(
        _p(
            29,
            "best_time_buy_sell_stock",
            "Best Time to Buy and Sell Stock",
            "Given daily stock prices `prices`, return the maximum profit achievable from one buy followed by one sell (or `0` if no profit is possible).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn best_time_buy_sell_stock(prices: &[u64]) -> u64
    ensures optimal { (i : ℕ) (j : ℕ) → i < j → j < length prices.now → get_or prices.now j 0 - get_or prices.now i 0 ≤ result }""",
            """{
    if prices.len() < 2 {
        return 0;
    }
    let mut min_price = prices[0];
    let mut best_profit: u64 = 0;
    let mut i: usize = 1;
    while i < prices.len() {
        let p = prices[i];
        if p < min_price {
            min_price = p;
        } else {
            let profit = p - min_price;
            if profit > best_profit {
                best_profit = profit;
            }
        }
        i += 1;
    }
    best_profit
}""",
            [
                "solution::best_time_buy_sell_stock(&[]) == 0",
                "solution::best_time_buy_sell_stock(&[5]) == 0",
                "solution::best_time_buy_sell_stock(&[7, 1, 5, 3, 6, 4]) == 5",
                "solution::best_time_buy_sell_stock(&[7, 6, 4, 3, 1]) == 0",
                "solution::best_time_buy_sell_stock(&[1, 2, 3, 4, 5]) == 4",
                "solution::best_time_buy_sell_stock(&[2, 4, 1]) == 2",
                "solution::best_time_buy_sell_stock(&[3, 3, 3]) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "best_time_buy_sell_stock",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ length now.prices.now)\n"
                "    × ((j : ℕ) → j < now.i → now.min_price ≤ get_or now.prices.now j 0)\n"
                "    × ((a : ℕ) (b : ℕ) → a < b → b < now.i → get_or now.prices.now b 0 - get_or now.prices.now a 0 ≤ now.best_profit);\n"
                "  loop-i-measure = λ now. length now.prices - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="greedy",
        )
    )

    # 30. single_number_xor
    problems.append(
        _p(
            30,
            "single_number_xor",
            "Single Number (XOR Reduction)",
            "Compute the bitwise XOR of all elements in `xs` (returns the unique element when every other element appears twice).",
            """#![targets("x86_64-linux")]

#[total]
pub fn single_number_xor(xs: &[u64]) -> u64
    ensures { result ≡ specs.xor_all xs.now }""",
            """{
    let mut acc: u64 = 0;
    for &x in xs {
        acc ^= x;
    }
    acc
}""",
            [
                "solution::single_number_xor(&[]) == 0",
                "solution::single_number_xor(&[42]) == 42",
                "solution::single_number_xor(&[2, 2, 1]) == 1",
                "solution::single_number_xor(&[4, 1, 2, 1, 2]) == 4",
                "solution::single_number_xor(&[9, 9, 7, 3, 7]) == 3",
                "solution::single_number_xor(&[0, 5, 0]) == 5",
            ],
            specs_antt=make_specs_file(
                "abbrev pub xor_all : List ℕ → ℕ\n"
                "xor_all [] = 0\n"
                "xor_all (x ∷ rest) = bit_xor x (xor_all rest)"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "single_number_xor",
                "  loop-x = λ now. bit_xor now.acc (xor_all now.x-iterator) ≡ xor_all now.xs.now;",
                extra_imports="from Rattle.solution.specs use xor_all",
            ),
            proofs_antt=BITS_PROOFS_LIB,
            category="bitwise",
        )
    )

    # 31. missing_number
    problems.append(
        _p(
            31,
            "missing_number",
            "Missing Number in 0..=n",
            "Given `xs` containing `n` distinct numbers taken from `0..=n` (`n <= 10_000`), return the unique missing number.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn missing_number(xs: &[u64]) -> u64
    requires len_bound { length xs.now ≤ 10000 }
    requires elem_bound { (i : ℕ) → i < length xs.now → get_or xs.now i 0 ≤ length xs.now }
    requires sum_range { (specs.sum_list xs.now ≤ length xs.now * (length xs.now + 1) / 2) × (length xs.now * (length xs.now + 1) / 2 ≤ specs.sum_list xs.now + length xs.now) }
    ensures exact { result + specs.sum_list xs.now ≡ length xs.now * (length xs.now + 1) / 2 }
    ensures bound { result ≤ length xs.now }""",
            """{
    let n = xs.len() as u64;
    let expected: u64 = (n * (n + 1)) / 2;
    let mut total: u64 = 0;
    let mut i: usize = 0;
    while i < xs.len() {
        total += xs[i];
        i += 1;
    }
    expected - total
}""",
            [
                "solution::missing_number(&[]) == 0",
                "solution::missing_number(&[0]) == 1",
                "solution::missing_number(&[1]) == 0",
                "solution::missing_number(&[3, 0, 1]) == 2",
                "solution::missing_number(&[0, 1]) == 2",
                "solution::missing_number(&[9, 6, 4, 2, 3, 5, 7, 0, 1]) == 8",
                "solution::missing_number(&[1, 2, 3, 4]) == 0",
            ],
            specs_antt=make_specs_file(
                "abbrev pub sum_list : List ℕ → ℕ\n"
                "sum_list [] = 0\n"
                "sum_list (x ∷ rest) = x + sum_list rest"
            ),
            invariants_antt=make_invariants_file(
                "solution",
                "missing_number",
                "  loop-i = λ now. (now.i ≤ length now.xs.now)\n"
                "    × (now.total + sum_list (drop now.i now.xs.now) ≡ sum_list now.xs.now)\n"
                "    × (now.total ≤ now.i * 10000);\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
                extra_imports="from Rattle.solution.specs use sum_list",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_elements
from native.List use drop-eq-get_or-cons, drop-length, elements

pub ruleset default_tactic = (with_elements, elements, drop-eq-get_or-cons, drop-length)
""",
            category="bitwise",
        )
    )

    # 32. majority_element
    problems.append(
        _p(
            32,
            "majority_element",
            "Majority Element (Boyer-Moore Voting)",
            "Given a non-empty slice `xs` where a majority element appears strictly more than `xs.len() / 2` times, return the Boyer-Moore majority candidate.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn majority_element(xs: &[u64]) -> u64
    requires { 0 < length xs.now }
    ensures { (lo : ℕ) (hi : ℕ) → ((i : ℕ) → i < length xs.now → (lo ≤ get_or xs.now i 0) × (get_or xs.now i 0 ≤ hi)) → (lo ≤ result) × (result ≤ hi) }""",
            """{
    let mut cand = xs[0];
    let mut count: usize = 1;
    let mut i: usize = 1;
    while i < xs.len() {
        if count == 0 {
            cand = xs[i];
            count = 1;
        } else if xs[i] == cand {
            count += 1;
        } else {
            count -= 1;
        }
        i += 1;
    }
    cand
}""",
            [
                "solution::majority_element(&[7]) == 7",
                "solution::majority_element(&[3, 2, 3]) == 3",
                "solution::majority_element(&[2, 2, 1, 1, 1, 2, 2]) == 2",
                "solution::majority_element(&[5, 5, 5, 1, 2]) == 5",
                "solution::majority_element(&[1, 2, 3, 4, 4, 4, 4]) == 4",
                "solution::majority_element(&[0, 1, 0]) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "majority_element",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ length now.xs.now) × (now.count ≤ now.i)\n"
                "    × ((lo : ℕ) (hi : ℕ) → ((j : ℕ) → j < length now.xs.now → (lo ≤ get_or now.xs.now j 0) × (get_or now.xs.now j 0 ≤ hi)) → (lo ≤ now.cand) × (now.cand ≤ hi));\n"
                "  loop-i-measure = λ now. length now.xs - now.i;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="arrays",
        )
    )

    # 33. move_zeroes_count
    problems.append(
        _p(
            33,
            "move_zeroes_count",
            "Move Zeroes In-Place and Return Non-Zero Count",
            "Move all non-zero elements of `xs` to the front in their original relative order, fill the trailing slots with `0`, and return the count of non-zero elements.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn move_zeroes_count(xs: &mut [u64]) -> usize
    ensures bound { result ≤ length xs.old }
    ensures tail_zero { (i : ℕ) → result ≤ i → i < length xs.new → get_or xs.new i 1 ≡ 0 }""",
            """{
    let mut write: usize = 0;
    let mut read: usize = 0;
    let n = xs.len();
    while read < n {
        if xs[read] != 0 {
            xs[write] = xs[read];
            write += 1;
        }
        read += 1;
    }
    let mut z = write;
    while z < n {
        xs[z] = 0;
        z += 1;
    }
    write
}""",
            [
                "{ let mut a: [u64; 0] = []; solution::move_zeroes_count(&mut a) == 0 }",
                "{ let mut a = [0, 1, 0, 3, 12]; solution::move_zeroes_count(&mut a) == 3 && a == [1, 3, 12, 0, 0] }",
                "{ let mut a = [0, 0, 0]; solution::move_zeroes_count(&mut a) == 0 && a == [0, 0, 0] }",
                "{ let mut a = [1, 2, 3]; solution::move_zeroes_count(&mut a) == 3 && a == [1, 2, 3] }",
                "{ let mut a = [5, 0, 0, 7]; solution::move_zeroes_count(&mut a) == 2 && a == [5, 7, 0, 0] }",
                "{ let mut a = [0, 0, 9]; solution::move_zeroes_count(&mut a) == 1 && a == [9, 0, 0] }",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "move_zeroes_count",
                "  loop-read = λ now. (now.write ≤ now.read) × (now.read ≤ now.n) × (now.n ≡ length now.xs.old);\n"
                "  loop-read-measure = λ now. now.n - now.read;\n"
                "  loop-z = λ now. (now.write ≤ now.z) × (now.z ≤ now.n) × (now.n ≡ length now.xs.old)\n"
                "    × ((j : ℕ) → now.write ≤ j → j < now.z → get_or now.xs.old j 1 ≡ 0);\n"
                "  loop-z-measure = λ now. now.n - now.z;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="two_pointers",
        )
    )

    # 34. remove_duplicates_sorted_len
    problems.append(
        _p(
            34,
            "remove_duplicates_sorted_len",
            "Remove Duplicates from Sorted Array",
            "Given a sorted mutable slice `xs`, compact the unique elements in-place at the front of `xs` and return the number of unique elements `k`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn remove_duplicates_sorted_len(xs: &mut [u64]) -> usize
    requires sorted { (i : ℕ) (j : ℕ) → i < j → j < length xs.old → get_or xs.old i 0 ≤ get_or xs.old j 0 }
    ensures bound { result ≤ length xs.old }
    ensures strict { (i : ℕ) → i + 1 < result → get_or xs.new i 0 < get_or xs.new (i + 1) 0 }""",
            """{
    let n = xs.len();
    if n == 0 {
        return 0;
    }
    let mut write: usize = 1;
    let mut read: usize = 1;
    while read < n {
        if xs[read] != xs[write - 1] {
            xs[write] = xs[read];
            write += 1;
        }
        read += 1;
    }
    write
}""",
            [
                "{ let mut a: [u64; 0] = []; solution::remove_duplicates_sorted_len(&mut a) == 0 }",
                "{ let mut a = [5]; solution::remove_duplicates_sorted_len(&mut a) == 1 && a[0] == 5 }",
                "{ let mut a = [1, 1, 2]; solution::remove_duplicates_sorted_len(&mut a) == 2 && a[0] == 1 && a[1] == 2 }",
                "{ let mut a = [0, 0, 1, 1, 1, 2, 2, 3, 3, 4]; solution::remove_duplicates_sorted_len(&mut a) == 5 && a[0] == 0 && a[1] == 1 && a[2] == 2 && a[3] == 3 && a[4] == 4 }",
                "{ let mut a = [7, 7, 7, 7]; solution::remove_duplicates_sorted_len(&mut a) == 1 && a[0] == 7 }",
                "{ let mut a = [1, 2, 3, 4]; solution::remove_duplicates_sorted_len(&mut a) == 4 && a == [1, 2, 3, 4] }",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "remove_duplicates_sorted_len",
                "  loop-read = λ now. (1 ≤ now.write) × (now.write ≤ now.read) × (now.read ≤ now.n) × (now.n ≡ length now.xs.old)\n"
                "    × ((j : ℕ) → j + 1 < now.write → get_or now.xs.old j 0 < get_or now.xs.old (j + 1) 0)\n"
                "    × ((j : ℕ) → now.read ≤ j → j < now.n → get_or now.xs.old j 0 ≡ get_or now.args.xs.old j 0)\n"
                "    × (get_or now.xs.old (now.write - 1) 0 ≡ get_or now.args.xs.old (now.read - 1) 0);\n"
                "  loop-read-measure = λ now. now.n - now.read;",
            ),
            proofs_antt=ELEMENTS_PROOFS_LIB,
            category="two_pointers",
        )
    )

    # 35. valid_mountain_array
    problems.append(
        _p(
            35,
            "valid_mountain_array",
            "Valid Mountain Array",
            "Return `true` iff `xs.len() >= 3` and there exists a peak index `0 < p < xs.len() - 1` where `xs` strictly increases up to `p` and strictly decreases after `p`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn valid_mountain_array(xs: &[u64]) -> bool
    ensures { (result ≡ true) → 3 ≤ length xs.now }""",
            """{
    let n = xs.len();
    if n < 3 {
        return false;
    }
    let mut i: usize = 0;
    while i + 1 < n && xs[i] < xs[i + 1] {
        i += 1;
    }
    if i == 0 || i + 1 == n {
        return false;
    }
    while i + 1 < n && xs[i] > xs[i + 1] {
        i += 1;
    }
    i + 1 == n
}""",
            [
                "!solution::valid_mountain_array(&[])",
                "!solution::valid_mountain_array(&[2, 1])",
                "!solution::valid_mountain_array(&[3, 5, 5])",
                "solution::valid_mountain_array(&[0, 3, 2, 1])",
                "!solution::valid_mountain_array(&[1, 2, 3, 4])",
                "!solution::valid_mountain_array(&[4, 3, 2, 1])",
                "solution::valid_mountain_array(&[1, 2, 5, 4, 2, 0])",
                "!solution::valid_mountain_array(&[1, 3, 2, 4, 1])",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "valid_mountain_array",
                "  loop-i = λ now. now.i < now.n;\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-i-2 = λ now. now.i < now.n;\n"
                "  loop-i-2-measure = λ now. now.n - now.i;",
            ),
            category="arrays",
        )
    )

    assert len(problems) == 35
    return problems
