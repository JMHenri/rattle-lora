"""Tier 2 — Medium (40 classic LeetCode Medium problems in plain verified Rattle)."""

from __future__ import annotations

from . import (
    DEFAULT_PROOFS_LIB,
    ELEMENTS_PROOFS_LIB,
    MUL_ELEMENTS_PROOFS_LIB,
    POWERS_PROOFS_LIB,
    RattleProblem,
    make_hidden_test_main,
    make_invariants_file,
)


def _m(
    idx: int,
    slug: str,
    title: str,
    description: str,
    header: str,
    body: str,
    checks: list[str],
    specs_antt: str = "",
    invariants_antt: str = "",
    proofs_antt: str = ELEMENTS_PROOFS_LIB,
    category: str = "medium_alg",
    helpers: str = "",
) -> RattleProblem:
    ref_rt = f"{header.strip()}\n{body.strip()}\n"
    return RattleProblem(
        id=f"rattle100_{idx:03d}",
        slug=slug,
        difficulty="medium",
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


def build_medium_problems() -> list[RattleProblem]:
    problems: list[RattleProblem] = []

    # 36. two_sum_unsorted
    problems.append(
        _m(
            36,
            "two_sum_unsorted",
            "Two Sum (Unsorted Array)",
            "Given an unsorted slice `nums` (elements `<= 1_000_000_000`) and `target`, return `Some((i, j))` with `i < j` and `nums[i] + nums[j] == target`, or `None`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn two_sum_unsorted(nums: &[u64], target: u64) -> Option<(usize, usize)>
    requires len_bound { length nums.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 1000000000 }
    ensures hit { (i : ℕ) (j : ℕ) → result ≡ Some (i, j) → (i < j) × (j < length nums.now) × (get_or nums.now i 0 + get_or nums.now j 0 ≡ target) }""",
            """{
    let n = nums.len();
    let mut i: usize = 0;
    while i < n {
        let mut j = i + 1;
        while j < n {
            if nums[i] + nums[j] == target {
                return Some((i, j));
            }
            j += 1;
        }
        i += 1;
    }
    None
}""",
            [
                "solution::two_sum_unsorted(&[], 5) == None",
                "solution::two_sum_unsorted(&[5], 5) == None",
                "solution::two_sum_unsorted(&[2, 7, 11, 15], 9) == Some((0, 1))",
                "solution::two_sum_unsorted(&[3, 2, 4], 6) == Some((1, 2))",
                "solution::two_sum_unsorted(&[3, 3], 6) == Some((0, 1))",
                "solution::two_sum_unsorted(&[10, 1, 5, 8], 13) == Some((2, 3))",
                "solution::two_sum_unsorted(&[1, 2, 3], 10) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "two_sum_unsorted",
                "  loop-i = λ now. now.i ≤ now.n;\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.i < now.j) × (now.j ≤ now.n);\n"
                "  loop-j-measure = λ now. now.n - now.j;",
            ),
            category="arrays",
        )
    )

    # 37. max_subarray_kadane
    problems.append(
        _m(
            37,
            "max_subarray_kadane",
            "Maximum Subarray Sum (Kadane's Algorithm)",
            "Given a non-empty slice `nums` of signed integers (`len <= 1024`, `-1_000_000 <= nums[i] <= 1_000_000`), return the maximum sum of any non-empty contiguous subarray.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn max_subarray_kadane(nums: &[i64]) -> i64
    requires non_empty { (0 < length nums.now) × (length nums.now ≤ 1024) }
    requires elem_bound { (i : ℕ) → i < length nums.now → ((pos 0 -ℤ pos 1000000) ≤ℤ get_or nums.now i (pos 0)) × (get_or nums.now i (pos 0) ≤ℤ pos 1000000) }
    ensures ge_elems { (i : ℕ) → i < length nums.now → get_or nums.now i (pos 0) ≤ℤ result }""",
            """{
    let mut cur = nums[0];
    let mut best = nums[0];
    let mut i: usize = 1;
    while i < nums.len() {
        let v = nums[i];
        if cur + v > v {
            cur = cur + v;
        } else {
            cur = v;
        }
        if cur > best {
            best = cur;
        }
        i += 1;
    }
    best
}""",
            [
                "solution::max_subarray_kadane(&[-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6",
                "solution::max_subarray_kadane(&[1]) == 1",
                "solution::max_subarray_kadane(&[5, 4, -1, 7, 8]) == 23",
                "solution::max_subarray_kadane(&[-5, -2, -8, -1]) == -1",
                "solution::max_subarray_kadane(&[-3, 0, -2]) == 0",
                "solution::max_subarray_kadane(&[10, -20, 15, -5, 10]) == 20",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "max_subarray_kadane",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ length now.nums.now)\n"
                "    × ((pos 0 -ℤ pos (now.i * 1000000)) ≤ℤ now.cur) × (now.cur ≤ℤ pos (now.i * 1000000))\n"
                "    × ((j : ℕ) → j < now.i → get_or now.nums.now j (pos 0) ≤ℤ now.best);\n"
                "  loop-i-measure = λ now. length now.nums - now.i;",
            ),
            category="dp",
        )
    )

    # 38. max_product_subarray_nonneg
    problems.append(
        _m(
            38,
            "max_product_subarray_nonneg",
            "Maximum Product Subarray (Non-Negative)",
            "Given a non-empty slice `nums` (`len <= 20`, elements `<= 5`), return the maximum product of any non-empty contiguous subarray.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn max_product_subarray_nonneg(nums: &[u64]) -> u64
    requires len_bound { (0 < length nums.now) × (length nums.now ≤ 20) }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 5 }
    ensures ge_elems { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ result }""",
            """{
    let n = nums.len();
    let mut best = nums[0];
    let mut i: usize = 0;
    while i < n {
        let mut prod: u64 = 1;
        let mut j = i;
        while j < n {
            prod *= nums[j];
            if prod > best {
                best = prod;
            }
            j += 1;
        }
        i += 1;
    }
    best
}""",
            [
                "solution::max_product_subarray_nonneg(&[0]) == 0",
                "solution::max_product_subarray_nonneg(&[2, 3, 0, 4]) == 6",
                "solution::max_product_subarray_nonneg(&[2, 3, 2, 0, 5, 2]) == 12",
                "solution::max_product_subarray_nonneg(&[0, 0, 0]) == 0",
                "solution::max_product_subarray_nonneg(&[1, 1, 1, 1]) == 1",
                "solution::max_product_subarray_nonneg(&[5, 0, 2, 3, 4]) == 24",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "max_product_subarray_nonneg",
                "  loop-i = λ now. (now.i ≤ now.n)\n"
                "    × ((k : ℕ) → k < now.i → get_or now.nums.now k 0 ≤ now.best);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.i ≤ now.j) × (now.j ≤ now.n) × (now.prod ≤ 5 ^ (now.j - now.i))\n"
                "    × ((k : ℕ) → k < now.i → get_or now.nums.now k 0 ≤ now.best)\n"
                "    × (now.i < now.j → get_or now.nums.now now.i 0 ≤ now.best)\n"
                "    × (now.j ≡ now.i → now.prod ≡ 1);\n"
                "  loop-j-measure = λ now. now.n - now.j;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use suc, zero, ℕ, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements, with_powers
from Rattle.solution.crate.needs use
    max_product_subarray_nonneg-loop-j-preserved-goal,
    max_product_subarray_nonneg-overflow_mul-prod-goal
from native.List use elements
from native.Nat use mul-le-mul, pow-suc
from std.Logic use inl, inr, ◌⊎◌
from std.Path use subst, sym, ◌≡◌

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

pub pow5_cap : (k : ℕ) → k ≤ 19 → 5 ^ k ≤ 5 ^ 19
pow5_cap k le = pow_mono_exp 5 k 19 omega le

pub ruleset default_tactic = (with_elements, with_powers, elements, pow-suc, mul-le-mul, pow5_cap)

pub max_product_subarray_nonneg-overflow_mul-prod {𝓁} : max_product_subarray_nonneg-overflow_mul-prod-goal {𝓁}
max_product_subarray_nonneg-overflow_mul-prod known =
    let hv = known.requires.elem_bound known.loop-j.j omega in
    let hp = pow5_cap (known.loop-j.j - known.loop-i.i) omega in
    let hprod : known.loop-j.prod ≤ 5 ^ 19 = omega only (known.loop-j.invariant.2, hp) in
    let hval : known.element-nums-2.value ≤ 5 = grind (with_elements, elements, hv) in
    let m = mul-le-mul hprod hval in
    omega only (m)

pub max_product_subarray_nonneg-loop-j-preserved {𝓁} : max_product_subarray_nonneg-loop-j-preserved-goal {𝓁}
max_product_subarray_nonneg-loop-j-preserved known =
    let hv = known.requires.elem_bound known.loop-j.j omega in
    let hval : known.element-nums-2.value ≤ 5 = grind (with_elements, elements, hv) in
    let m = mul-le-mul known.loop-j.invariant.2 hval in
    let eq_exp : known.j.result - known.loop-i.i ≡ suc (known.loop-j.j - known.loop-i.i) = omega in
    let ps = pow-suc 5 (known.loop-j.j - known.loop-i.i) in
    let hprod : known.prod.result ≤ 5 ^ (known.j.result - known.loop-i.i) =
        subst (λ e. known.prod.result ≤ 5 ^ e) (sym eq_exp) (omega only (known.prod.is, m, ps)) in
    ( omega,
      omega,
      hprod,
      (λ k klt. grind (with_elements, elements, known.loop-j.invariant.3 k klt)),
      (λ ilt.
        let c : (known.loop-i.i < known.loop-j.j) ⊎ (known.loop-i.i ≡ known.loop-j.j) = omega in
        elim c [
          | inl lt ↦ grind (with_elements, elements, known.loop-j.invariant.4 lt)
          | inr eq ↦
              let p1 : known.loop-j.prod ≡ 1 = known.loop-j.invariant.5 (sym eq) in
              grind (with_elements, elements, p1)
        ]),
      (λ eq. omega) )
""",
            category="dp",
        )
    )

    # 39. container_with_most_water
    problems.append(
        _m(
            39,
            "container_with_most_water",
            "Container With Most Water",
            "Given vertical line heights `heights` (`len <= 1024`, each `<= 1_000_000`), return the maximum water area `(j - i) * min(heights[i], heights[j])`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn container_with_most_water(heights: &[u64]) -> u64
    requires len_bound { length heights.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length heights.now → get_or heights.now i 0 ≤ 1000000 }
    ensures { result ≤ length heights.now * 1000000 }""",
            """{
    if heights.len() < 2 {
        return 0;
    }
    let mut lo: usize = 0;
    let mut hi: usize = heights.len() - 1;
    let mut best: u64 = 0;
    while lo < hi {
        let h = if heights[lo] < heights[hi] { heights[lo] } else { heights[hi] };
        let area = ((hi - lo) as u64) * h;
        if area > best {
            best = area;
        }
        if heights[lo] < heights[hi] {
            lo += 1;
        } else {
            hi -= 1;
        }
    }
    best
}""",
            [
                "solution::container_with_most_water(&[]) == 0",
                "solution::container_with_most_water(&[5]) == 0",
                "solution::container_with_most_water(&[1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49",
                "solution::container_with_most_water(&[1, 1]) == 1",
                "solution::container_with_most_water(&[4, 3, 2, 1, 4]) == 16",
                "solution::container_with_most_water(&[1, 2, 1]) == 2",
                "solution::container_with_most_water(&[0, 5, 0]) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "container_with_most_water",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < length now.heights.now) × (now.best ≤ length now.heights.now * 1000000);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
            category="two_pointers",
        )
    )

    # 40. trapping_rain_water
    problems.append(
        _m(
            40,
            "trapping_rain_water",
            "Trapping Rain Water",
            "Given an elevation map `heights` (`len <= 1024`, each `<= 1_000_000`), compute how much total rain water can be trapped after raining.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn trapping_rain_water(heights: &[u64]) -> u64
    requires len_bound { length heights.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length heights.now → get_or heights.now i 0 ≤ 1000000 }
    ensures { result ≤ length heights.now * 1000000 }""",
            """{
    let n = heights.len();
    if n < 3 {
        return 0;
    }
    let mut lo: usize = 0;
    let mut hi: usize = n - 1;
    let mut left_max: u64 = 0;
    let mut right_max: u64 = 0;
    let mut water: u64 = 0;
    while lo < hi {
        if heights[lo] <= heights[hi] {
            if heights[lo] >= left_max {
                left_max = heights[lo];
            } else {
                water += left_max - heights[lo];
            }
            lo += 1;
        } else {
            if heights[hi] >= right_max {
                right_max = heights[hi];
            } else {
                water += right_max - heights[hi];
            }
            hi -= 1;
        }
    }
    water
}""",
            [
                "solution::trapping_rain_water(&[]) == 0",
                "solution::trapping_rain_water(&[4, 2]) == 0",
                "solution::trapping_rain_water(&[0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6",
                "solution::trapping_rain_water(&[4, 2, 0, 3, 2, 5]) == 9",
                "solution::trapping_rain_water(&[3, 0, 3]) == 3",
                "solution::trapping_rain_water(&[1, 2, 3, 4]) == 0",
                "solution::trapping_rain_water(&[5, 1, 2, 1, 5]) == 11",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "trapping_rain_water",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < now.n) × (now.left_max ≤ 1000000) × (now.right_max ≤ 1000000)\n"
                "    × (now.water ≤ (now.lo + (now.n - 1 - now.hi)) * 1000000);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            category="two_pointers",
        )
    )

    # 41. jump_game_can_reach
    problems.append(
        _m(
            41,
            "jump_game_can_reach",
            "Jump Game (Can Reach Last Index)",
            "Given `jumps` (`len <= 1024`, elements `<= 1024`) where `jumps[i]` is the maximum jump length from index `i`, return `true` iff index `len - 1` is reachable from `0` (empty slice returns `true`).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn jump_game_can_reach(jumps: &[usize]) -> bool
    requires len_bound { length jumps.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length jumps.now → get_or jumps.now i 0 ≤ 1024 }
    ensures { length jumps.now ≤ 1 → result ≡ true }""",
            """{
    let n = jumps.len();
    if n <= 1 {
        return true;
    }
    let mut reach: usize = 0;
    let mut i: usize = 0;
    while i < n {
        if i > reach {
            return false;
        }
        let cand = i + jumps[i];
        if cand > reach {
            reach = cand;
        }
        if reach >= n - 1 {
            return true;
        }
        i += 1;
    }
    true
}""",
            [
                "solution::jump_game_can_reach(&[])",
                "solution::jump_game_can_reach(&[0])",
                "solution::jump_game_can_reach(&[2, 3, 1, 1, 4])",
                "!solution::jump_game_can_reach(&[3, 2, 1, 0, 4])",
                "solution::jump_game_can_reach(&[2, 0, 0])",
                "!solution::jump_game_can_reach(&[0, 1])",
                "solution::jump_game_can_reach(&[1, 1, 1, 1])",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "jump_game_can_reach",
                "  loop-i = λ now. now.i ≤ now.n;\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            ),
            category="greedy",
        )
    )

    # 42. jump_game_min_jumps
    problems.append(
        _m(
            42,
            "jump_game_min_jumps",
            "Jump Game II (Minimum Jumps)",
            "Return `Some(k)` for the minimum number of jumps to reach `jumps.len() - 1` from `0`, or `None` if unreachable (`len <= 1024`, elements `<= 1024`).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn jump_game_min_jumps(jumps: &[usize]) -> Option<usize>
    requires len_bound { length jumps.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length jumps.now → get_or jumps.now i 0 ≤ 1024 }
    ensures { (k : ℕ) → result ≡ Some k → k ≤ length jumps.now }""",
            """{
    let n = jumps.len();
    if n <= 1 {
        return Some(0);
    }
    let mut steps: usize = 0;
    let mut cur_end: usize = 0;
    let mut farthest: usize = 0;
    let mut i: usize = 0;
    while i < n - 1 {
        if i > farthest {
            return None;
        }
        let cand = i + jumps[i];
        if cand > farthest {
            farthest = cand;
        }
        if i == cur_end {
            if farthest <= cur_end {
                return None;
            }
            steps += 1;
            cur_end = farthest;
            if cur_end >= n - 1 {
                return Some(steps);
            }
        }
        i += 1;
    }
    Some(steps)
}""",
            [
                "solution::jump_game_min_jumps(&[]) == Some(0)",
                "solution::jump_game_min_jumps(&[0]) == Some(0)",
                "solution::jump_game_min_jumps(&[2, 3, 1, 1, 4]) == Some(2)",
                "solution::jump_game_min_jumps(&[2, 3, 0, 1, 4]) == Some(2)",
                "solution::jump_game_min_jumps(&[3, 2, 1, 0, 4]) == None",
                "solution::jump_game_min_jumps(&[1, 1, 1, 1]) == Some(3)",
                "solution::jump_game_min_jumps(&[5, 1, 1, 1]) == Some(1)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "jump_game_min_jumps",
                "  loop-i = λ now. (now.i ≤ now.n - 1) × (now.steps ≤ now.i);\n"
                "  loop-i-measure = λ now. now.n - 1 - now.i;",
            ),
            category="greedy",
        )
    )

    # 43. house_robber
    problems.append(
        _m(
            43,
            "house_robber",
            "House Robber",
            "Given non-negative stash values `houses` (`len <= 1024`, each `<= 1_000_000`), return the maximum amount you can rob without robbing two adjacent houses.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn house_robber(houses: &[u64]) -> u64
    requires len_bound { length houses.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length houses.now → get_or houses.now i 0 ≤ 1000000 }
    ensures { result ≤ length houses.now * 1000000 }""",
            """{
    let mut prev2: u64 = 0;
    let mut prev1: u64 = 0;
    let mut i: usize = 0;
    while i < houses.len() {
        let take = prev2 + houses[i];
        let best = if take > prev1 { take } else { prev1 };
        prev2 = prev1;
        prev1 = best;
        i += 1;
    }
    prev1
}""",
            [
                "solution::house_robber(&[]) == 0",
                "solution::house_robber(&[9]) == 9",
                "solution::house_robber(&[1, 2, 3, 1]) == 4",
                "solution::house_robber(&[2, 7, 9, 3, 1]) == 12",
                "solution::house_robber(&[2, 1, 1, 2]) == 4",
                "solution::house_robber(&[5, 5, 10, 100, 10, 5]) == 110",
                "solution::house_robber(&[0, 0, 0]) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "house_robber",
                "  loop-i = λ now. (now.i ≤ length now.houses.now) × (now.prev2 ≤ now.i * 1000000) × (now.prev1 ≤ now.i * 1000000);\n"
                "  loop-i-measure = λ now. length now.houses - now.i;",
            ),
            category="dp",
        )
    )

    # 44. house_robber_circular
    problems.append(
        _m(
            44,
            "house_robber_circular",
            "House Robber II (Circular Street)",
            "Houses are arranged in a circle so the first and last houses are adjacent (`len <= 1024`, each `<= 1_000_000`). Return the maximum amount you can rob.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn house_robber_circular(houses: &[u64]) -> u64
    requires len_bound { length houses.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length houses.now → get_or houses.now i 0 ≤ 1000000 }
    ensures { result ≤ length houses.now * 1000000 }""",
            """{
    let n = houses.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return houses[0];
    }
    // Pass 1: 0..n-1
    let mut prev2: u64 = 0;
    let mut prev1: u64 = 0;
    let mut i: usize = 0;
    while i < n - 1 {
        let take = prev2 + houses[i];
        let best = if take > prev1 { take } else { prev1 };
        prev2 = prev1;
        prev1 = best;
        i += 1;
    }
    let best_a = prev1;

    // Pass 2: 1..n
    let mut q2: u64 = 0;
    let mut q1: u64 = 0;
    let mut j: usize = 1;
    while j < n {
        let take = q2 + houses[j];
        let best = if take > q1 { take } else { q1 };
        q2 = q1;
        q1 = best;
        j += 1;
    }
    if best_a > q1 { best_a } else { q1 }
}""",
            [
                "solution::house_robber_circular(&[]) == 0",
                "solution::house_robber_circular(&[7]) == 7",
                "solution::house_robber_circular(&[2, 3, 2]) == 3",
                "solution::house_robber_circular(&[1, 2, 3, 1]) == 4",
                "solution::house_robber_circular(&[1, 2, 3]) == 3",
                "solution::house_robber_circular(&[200, 3, 140, 20, 10]) == 340",
                "solution::house_robber_circular(&[5, 5]) == 5",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "house_robber_circular",
                "  loop-i = λ now. (now.i ≤ now.n - 1) × (now.prev2 ≤ now.i * 1000000) × (now.prev1 ≤ now.i * 1000000);\n"
                "  loop-i-measure = λ now. now.n - 1 - now.i;\n"
                "  loop-j = λ now. (1 ≤ now.j) × (now.j ≤ now.n) × (now.q2 ≤ now.j * 1000000) × (now.q1 ≤ now.j * 1000000);\n"
                "  loop-j-measure = λ now. now.n - now.j;",
            ),
            category="dp",
        )
    )

    # 45. coin_change_min
    problems.append(
        _m(
            45,
            "coin_change_min",
            "Coin Change (Minimum Number of Coins)",
            "Given positive coin denominations `coins` (`len <= 64`, each `1 <= c <= 1000`) and `amount <= 1000`, return `Some(min_coins)` or `None` if impossible.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn coin_change_min(coins: &[usize], amount: usize) -> Option<usize>
    requires bounds { (length coins.now ≤ 64) × (amount ≤ 1000) }
    requires pos_coins { (i : ℕ) → i < length coins.now → (1 ≤ get_or coins.now i 1) × (get_or coins.now i 1 ≤ 1000) }
    ensures { (k : ℕ) → result ≡ Some k → k ≤ amount }""",
            """{
    let inf = amount + 1;
    let mut dp = vec![inf; amount + 1];
    dp[0] = 0;
    let mut a: usize = 1;
    while a <= amount {
        let mut c_idx: usize = 0;
        while c_idx < coins.len() {
            let c = coins[c_idx];
            if c <= a {
                let prev = dp[a - c];
                if prev < inf && prev + 1 < dp[a] {
                    dp[a] = prev + 1;
                }
            }
            c_idx += 1;
        }
        a += 1;
    }
    if dp[amount] > amount {
        None
    } else {
        Some(dp[amount])
    }
}""",
            [
                "solution::coin_change_min(&[1, 2, 5], 11) == Some(3)",
                "solution::coin_change_min(&[2], 3) == None",
                "solution::coin_change_min(&[1], 0) == Some(0)",
                "solution::coin_change_min(&[1, 3, 4], 6) == Some(2)",
                "solution::coin_change_min(&[5, 10], 7) == None",
                "solution::coin_change_min(&[], 0) == Some(0)",
                "solution::coin_change_min(&[], 5) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "coin_change_min",
                "  loop-a = λ now. (1 ≤ now.a) × (now.a ≤ now.args.amount + 1) × (length now.dp ≡ now.args.amount + 1);\n"
                "  loop-a-measure = λ now. now.args.amount + 1 - now.a;\n"
                "  loop-c_idx = λ now. (now.c_idx ≤ length now.coins.now) × (length now.dp ≡ now.args.amount + 1);\n"
                "  loop-c_idx-measure = λ now. length now.coins - now.c_idx;",
            ),
            category="dp",
        )
    )

    # 46. coin_change_ways
    problems.append(
        _m(
            46,
            "coin_change_ways",
            "Coin Change II (Number of Combinations)",
            "Count the number of combinations of `coins` (`len <= 16`, distinct positive values `1..=50`) that sum to `amount <= 50`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn coin_change_ways(coins: &[usize], amount: usize) -> u64
    requires bounds { (length coins.now ≤ 16) × (amount ≤ 50) }
    requires pos_coins { (i : ℕ) → i < length coins.now → (1 ≤ get_or coins.now i 1) × (get_or coins.now i 1 ≤ 50) }
    ensures { amount ≡ 0 → result ≡ 1 }""",
            """{
    let mut dp = vec![0u64; amount + 1];
    dp[0] = 1;
    let mut ci: usize = 0;
    while ci < coins.len() {
        let c = coins[ci];
        if c <= amount {
            let mut a = c;
            while a <= amount {
                dp[a] = dp[a].wrapping_add(dp[a - c]);
                a += 1;
            }
        }
        ci += 1;
    }
    dp[amount]
}""",
            [
                "solution::coin_change_ways(&[1, 2, 5], 5) == 4",
                "solution::coin_change_ways(&[2], 3) == 0",
                "solution::coin_change_ways(&[10], 10) == 1",
                "solution::coin_change_ways(&[1, 2, 5], 0) == 1",
                "solution::coin_change_ways(&[], 0) == 1",
                "solution::coin_change_ways(&[], 4) == 0",
                "solution::coin_change_ways(&[1, 2, 3], 4) == 4",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "coin_change_ways",
                "  loop-ci = λ now. (now.ci ≤ length now.coins.now) × (length now.dp ≡ now.args.amount + 1) × (get_or now.dp 0 0 ≡ 1);\n"
                "  loop-ci-measure = λ now. length now.coins - now.ci;\n"
                "  loop-a = λ now. (now.c ≤ now.a) × (now.a ≤ now.args.amount + 1) × (length now.dp ≡ now.args.amount + 1) × (get_or now.dp 0 0 ≡ 1);\n"
                "  loop-a-measure = λ now. now.args.amount + 1 - now.a;",
            ),
            category="dp",
        )
    )

    # 47. longest_increasing_subseq_len
    problems.append(
        _m(
            47,
            "longest_increasing_subseq_len",
            "Longest Increasing Subsequence Length",
            "Return the length of the longest strictly increasing subsequence of `nums` (`len <= 512`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn longest_increasing_subseq_len(nums: &[i64]) -> usize
    requires { length nums.now ≤ 512 }
    ensures { result ≤ length nums.now }""",
            """{
    let n = nums.len();
    if n == 0 {
        return 0;
    }
    let mut dp = vec![1usize; n];
    let mut best: usize = 1;
    let mut i: usize = 1;
    while i < n {
        let mut j: usize = 0;
        while j < i {
            if nums[j] < nums[i] && dp[j] + 1 > dp[i] {
                dp[i] = dp[j] + 1;
            }
            j += 1;
        }
        if dp[i] > best {
            best = dp[i];
        }
        i += 1;
    }
    best
}""",
            [
                "solution::longest_increasing_subseq_len(&[]) == 0",
                "solution::longest_increasing_subseq_len(&[5]) == 1",
                "solution::longest_increasing_subseq_len(&[10, 9, 2, 5, 3, 7, 101, 18]) == 4",
                "solution::longest_increasing_subseq_len(&[0, 1, 0, 3, 2, 3]) == 4",
                "solution::longest_increasing_subseq_len(&[7, 7, 7, 7]) == 1",
                "solution::longest_increasing_subseq_len(&[5, 4, 3, 2, 1]) == 1",
                "solution::longest_increasing_subseq_len(&[-3, -1, 0, 2]) == 4",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "longest_increasing_subseq_len",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (now.best ≤ now.n) × (length now.dp ≡ now.n)\n"
                "    × ((k : ℕ) → k < now.n → get_or now.dp k 0 ≤ k + 1);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (length now.dp ≡ now.n)\n"
                "    × ((k : ℕ) → k < now.n → get_or now.dp k 0 ≤ k + 1);\n"
                "  loop-j-measure = λ now. now.i - now.j;",
            ),
            category="dp",
        )
    )

    # 48. longest_common_subseq_len
    problems.append(
        _m(
            48,
            "longest_common_subseq_len",
            "Longest Common Subsequence Length",
            "Return the length of the longest common subsequence of byte slices `a` and `b` (`len <= 128`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn longest_common_subseq_len(a: &[u8], b: &[u8]) -> usize
    requires { (length a.now ≤ 128) × (length b.now ≤ 128) }
    ensures { result ≤ min (length a.now) (length b.now) }""",
            """{
    let n = a.len();
    let m = b.len();
    let mut prev = vec![0usize; m + 1];
    let mut i: usize = 1;
    while i <= n {
        let mut curr = vec![0usize; m + 1];
        let mut j: usize = 1;
        while j <= m {
            let cur = if a[i - 1] == b[j - 1] {
                prev[j - 1] + 1
            } else {
                let up = prev[j];
                let left = curr[j - 1];
                if up > left { up } else { left }
            };
            curr[j] = cur;
            j += 1;
        }
        prev = curr;
        i += 1;
    }
    prev[m]
}""",
            [
                "solution::longest_common_subseq_len(b\"\", b\"abc\") == 0",
                "solution::longest_common_subseq_len(b\"abcde\", b\"ace\") == 3",
                "solution::longest_common_subseq_len(b\"abc\", b\"abc\") == 3",
                "solution::longest_common_subseq_len(b\"abc\", b\"def\") == 0",
                "solution::longest_common_subseq_len(b\"aggtab\", b\"gxtxayb\") == 4",
                "solution::longest_common_subseq_len(b\"aaaa\", b\"aa\") == 2",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "longest_common_subseq_len",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n + 1) × (length now.prev ≡ now.m + 1)\n"
                "    × ((c : ℕ) → c ≤ now.m → get_or now.prev c 0 ≤ min (now.i - 1) c);\n"
                "  loop-i-measure = λ now. now.n + 1 - now.i;\n"
                "  loop-j = λ now. (1 ≤ now.j) × (now.j ≤ now.m + 1) × (length now.curr ≡ now.m + 1)\n"
                "    × ((c : ℕ) → c < now.j → get_or now.curr c 0 ≤ min now.i c);\n"
                "  loop-j-measure = λ now. now.m + 1 - now.j;",
            ),
            category="dp",
        )
    )

    # 49. edit_distance
    problems.append(
        _m(
            49,
            "edit_distance",
            "Edit Distance (Levenshtein Distance)",
            "Compute the minimum number of single-byte insertions, deletions, or replacements needed to transform `a` into `b` (`len <= 128`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn edit_distance(a: &[u8], b: &[u8]) -> usize
    requires { (length a.now ≤ 128) × (length b.now ≤ 128) }
    ensures { result ≤ length a.now + length b.now }""",
            """{
    let n = a.len();
    let m = b.len();
    let mut prev = vec![0usize; m + 1];
    let mut j: usize = 0;
    while j <= m {
        prev[j] = j;
        j += 1;
    }
    let mut r: usize = 1;
    while r <= n {
        let mut curr = vec![0usize; m + 1];
        curr[0] = r;
        let mut c: usize = 1;
        while c <= m {
            let cost = if a[r - 1] == b[c - 1] {
                prev[c - 1]
            } else {
                let del = prev[c] + 1;
                let ins = curr[c - 1] + 1;
                let rep = prev[c - 1] + 1;
                let m1 = if del < ins { del } else { ins };
                if m1 < rep { m1 } else { rep }
            };
            curr[c] = cost;
            c += 1;
        }
        prev = curr;
        r += 1;
    }
    prev[m]
}""",
            [
                "solution::edit_distance(b\"\", b\"\") == 0",
                "solution::edit_distance(b\"\", b\"abc\") == 3",
                "solution::edit_distance(b\"horse\", b\"ros\") == 3",
                "solution::edit_distance(b\"intention\", b\"execution\") == 5",
                "solution::edit_distance(b\"kitten\", b\"sitting\") == 3",
                "solution::edit_distance(b\"same\", b\"same\") == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "edit_distance",
                "  loop-j = λ now. (now.j ≤ now.m + 1) × (length now.prev ≡ now.m + 1)\n"
                "    × ((k : ℕ) → k ≤ now.m → get_or now.prev k 0 ≤ k);\n"
                "  loop-j-measure = λ now. now.m + 1 - now.j;\n"
                "  loop-r = λ now. (1 ≤ now.r) × (now.r ≤ now.n + 1) × (length now.prev ≡ now.m + 1)\n"
                "    × ((k : ℕ) → k ≤ now.m → get_or now.prev k 0 ≤ (now.r - 1) + k);\n"
                "  loop-r-measure = λ now. now.n + 1 - now.r;\n"
                "  loop-c = λ now. (1 ≤ now.c) × (now.c ≤ now.m + 1) × (length now.curr ≡ now.m + 1)\n"
                "    × ((k : ℕ) → k < now.c → get_or now.curr k 0 ≤ now.r + k);\n"
                "  loop-c-measure = λ now. now.m + 1 - now.c;",
            ),
            category="dp",
        )
    )

    # 50. knapsack_01
    problems.append(
        _m(
            50,
            "knapsack_01",
            "0/1 Knapsack Maximum Value",
            "Given item `weights` and `values` of equal length (`len <= 64`, `values[i] <= 1_000_000`) and `cap <= 256`, return the maximum total value fitting within capacity `cap`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn knapsack_01(weights: &[usize], values: &[u64], cap: usize) -> u64
    requires shapes { (length weights.now ≡ length values.now) × (length weights.now ≤ 64) × (cap ≤ 256) }
    requires val_bound { (i : ℕ) → i < length values.now → get_or values.now i 0 ≤ 1000000 }
    ensures { result ≤ length values.now * 1000000 }""",
            """{
    let n = weights.len();
    let mut dp = vec![0u64; cap + 1];
    let mut i: usize = 0;
    while i < n {
        let w = weights[i];
        let v = values[i];
        if w <= cap {
            let mut c = cap;
            while c >= w {
                let cand = dp[c - w] + v;
                if cand > dp[c] {
                    dp[c] = cand;
                }
                if c == w {
                    break;
                }
                c -= 1;
            }
        }
        i += 1;
    }
    dp[cap]
}""",
            [
                "solution::knapsack_01(&[], &[], 10) == 0",
                "solution::knapsack_01(&[1, 2, 3], &[6, 10, 12], 5) == 22",
                "solution::knapsack_01(&[10, 20, 30], &[60, 100, 120], 50) == 220",
                "solution::knapsack_01(&[5, 4, 6, 3], &[10, 40, 30, 50], 10) == 90",
                "solution::knapsack_01(&[6, 7], &[10, 20], 5) == 0",
                "solution::knapsack_01(&[2, 2, 2], &[5, 5, 5], 4) == 10",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "knapsack_01",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.dp ≡ now.args.cap + 1)\n"
                "    × ((k : ℕ) → k ≤ now.args.cap → get_or now.dp k 0 ≤ now.i * 1000000);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-c = λ now. (now.c ≤ now.args.cap) × (length now.dp ≡ now.args.cap + 1)\n"
                "    × ((k : ℕ) → k ≤ now.c → get_or now.dp k 0 ≤ now.i * 1000000)\n"
                "    × ((k : ℕ) → now.c < k → k ≤ now.args.cap → get_or now.dp k 0 ≤ (now.i + 1) * 1000000);\n"
                "  loop-c-measure = λ now. now.c;",
            ),
            category="dp",
        )
    )

    # 51. partition_equal_subset_sum
    problems.append(
        _m(
            51,
            "partition_equal_subset_sum",
            "Partition Equal Subset Sum",
            "Return `true` iff `nums` (`len <= 64`, each `<= 100`) can be partitioned into two subsets with equal sum.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn partition_equal_subset_sum(nums: &[usize]) -> bool
    requires len_bound { length nums.now ≤ 64 }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 100 }
    ensures { length nums.now ≡ 0 → result ≡ true }""",
            """{
    let mut total: usize = 0;
    let mut i: usize = 0;
    while i < nums.len() {
        total += nums[i];
        i += 1;
    }
    if total % 2 != 0 {
        return false;
    }
    let target = total / 2;
    let mut dp = vec![false; target + 1];
    dp[0] = true;
    let mut k: usize = 0;
    while k < nums.len() {
        let x = nums[k];
        if x <= target {
            let mut s = target;
            while s >= x {
                if dp[s - x] {
                    dp[s] = true;
                }
                if s == x {
                    break;
                }
                s -= 1;
            }
        }
        k += 1;
    }
    dp[target]
}""",
            [
                "solution::partition_equal_subset_sum(&[])",
                "!solution::partition_equal_subset_sum(&[1])",
                "solution::partition_equal_subset_sum(&[1, 5, 11, 5])",
                "!solution::partition_equal_subset_sum(&[1, 2, 3, 5])",
                "solution::partition_equal_subset_sum(&[2, 2, 1, 1])",
                "!solution::partition_equal_subset_sum(&[1, 2, 5])",
                "solution::partition_equal_subset_sum(&[3, 3, 3, 4, 5])",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "partition_equal_subset_sum",
                "  loop-i = λ now. (now.i ≤ length now.nums.now) × (now.total ≤ now.i * 100);\n"
                "  loop-i-measure = λ now. length now.nums - now.i;\n"
                "  loop-k = λ now. (now.k ≤ length now.nums.now) × (length now.dp ≡ now.target + 1) × (get_or now.dp 0 false ≡ true);\n"
                "  loop-k-measure = λ now. length now.nums - now.k;\n"
                "  loop-s = λ now. (now.s ≤ now.target) × (length now.dp ≡ now.target + 1) × (get_or now.dp 0 false ≡ true);\n"
                "  loop-s-measure = λ now. now.s;",
            ),
            category="dp",
        )
    )

    # 52. product_except_self
    problems.append(
        _m(
            52,
            "product_except_self",
            "Product of Array Except Self",
            "Given `nums` (`len <= 16`, each `<= 10`), return a `Vec<u64>` of the same length where `result[i]` is the product of all elements except `nums[i]`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn product_except_self(nums: &[u64]) -> Vec<u64>
    requires len_bound { length nums.now ≤ 16 }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 10 }
    ensures { length result ≡ length nums.now }""",
            """{
    let n = nums.len();
    let mut out = vec![1u64; n];
    let mut prefix: u64 = 1;
    let mut i: usize = 0;
    while i < n {
        out[i] = prefix;
        prefix *= nums[i];
        i += 1;
    }
    let mut suffix: u64 = 1;
    let mut j: usize = n;
    while j > 0 {
        j -= 1;
        out[j] *= suffix;
        suffix *= nums[j];
    }
    out
}""",
            [
                "solution::product_except_self(&[]).as_slice() == &[]",
                "solution::product_except_self(&[5]).as_slice() == &[1]",
                "solution::product_except_self(&[1, 2, 3, 4]).as_slice() == &[24, 12, 8, 6]",
                "solution::product_except_self(&[2, 0, 4]).as_slice() == &[0, 8, 0]",
                "solution::product_except_self(&[0, 0, 5]).as_slice() == &[0, 0, 0]",
                "solution::product_except_self(&[2, 3, 5]).as_slice() == &[15, 10, 6]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "product_except_self",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.out ≡ now.n) × (now.prefix ≤ 10 ^ now.i)\n"
                "    × ((k : ℕ) → k < now.i → get_or now.out k 0 ≤ 10 ^ k);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.n) × (length now.out ≡ now.n) × (now.suffix ≤ 10 ^ (now.n - now.j))\n"
                "    × ((k : ℕ) → k < now.j → get_or now.out k 0 ≤ 10 ^ k);\n"
                "  loop-j-measure = λ now. now.j;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use suc, zero, ℕ, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements, with_powers
from Rattle.solution.crate.needs use
    product_except_self-loop-i-preserved-goal,
    product_except_self-loop-j-preserved-goal,
    product_except_self-overflow_mul-deref_mut-goal,
    product_except_self-overflow_mul-prefix-goal,
    product_except_self-overflow_mul-suffix-goal
from native.List use elements
from native.Nat use mul-le-mul, pow-add, pow-suc
from std.Logic use inl, inr, ◌⊎◌
from std.Path use ap, subst, sym, ◌≡◌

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

pub pow10_cap : (k : ℕ) → k ≤ 15 → 10 ^ k ≤ 10 ^ 15
pow10_cap k le = pow_mono_exp 10 k 15 omega le

pub ruleset default_tactic = (with_elements, with_powers, elements, pow-suc, pow-add, mul-le-mul, pow10_cap)

pub product_except_self-overflow_mul-prefix {𝓁} : product_except_self-overflow_mul-prefix-goal {𝓁}
product_except_self-overflow_mul-prefix known =
    let hv = known.requires.elem_bound known.loop-i.i omega in
    let hp = pow10_cap known.loop-i.i omega in
    let hpre : known.loop-i.prefix ≤ 10 ^ 15 = omega only (known.loop-i.invariant.2, hp) in
    let hval : known.element-nums.value ≤ 10 = grind (with_elements, elements, hv) in
    let m = mul-le-mul hpre hval in
    omega only (m)

pub product_except_self-loop-i-preserved {𝓁} : product_except_self-loop-i-preserved-goal {𝓁}
product_except_self-loop-i-preserved known =
    let hv = known.requires.elem_bound known.loop-i.i omega in
    let hval : known.element-nums.value ≤ 10 = grind (with_elements, elements, hv) in
    let m = mul-le-mul known.loop-i.invariant.2 hval in
    let eq_exp : known.i.result ≡ suc known.loop-i.i = omega in
    let ps = pow-suc 10 known.loop-i.i in
    let hpre : known.prefix.result ≤ 10 ^ known.i.result =
        subst (λ e. known.prefix.result ≤ 10 ^ e) (sym eq_exp) (omega only (known.prefix.is, m, ps)) in
    ( omega,
      grind (with_elements, elements),
      hpre,
      (λ k klt.
        let c : (k < known.loop-i.i) ⊎ (k ≡ known.loop-i.i) = omega in
        elim c [
          | inl lt ↦ grind (with_elements, elements, known.loop-i.invariant.3 k lt)
          | inr eq ↦ grind (with_elements, elements, known.loop-i.invariant.2)
        ]) )

pub product_except_self-overflow_mul-deref_mut {𝓁} : product_except_self-overflow_mul-deref_mut-goal {𝓁}
product_except_self-overflow_mul-deref_mut known =
    let ho : known.element-value.value ≤ 10 ^ known.j.result =
        grind (with_elements, elements, known.loop-j.invariant.3 known.j.result omega) in
    let m = mul-le-mul ho known.loop-j.invariant.2 in
    let pa = sym (pow-add 10 known.j.result (known.len-n.result - known.loop-j.j)) in
    let cap = pow10_cap (known.j.result + (known.len-n.result - known.loop-j.j)) omega in
    omega only (m, pa, cap)

pub product_except_self-overflow_mul-suffix {𝓁} : product_except_self-overflow_mul-suffix-goal {𝓁}
product_except_self-overflow_mul-suffix known =
    let hv = known.requires.elem_bound known.j.result omega in
    let hp = pow10_cap (known.len-n.result - known.loop-j.j) omega in
    let hsuf : known.loop-j.suffix ≤ 10 ^ 15 = omega only (known.loop-j.invariant.2, hp) in
    let hval : known.element-nums.value ≤ 10 = grind (with_elements, elements, hv) in
    let m = mul-le-mul hsuf hval in
    omega only (m)

pub product_except_self-loop-j-preserved {𝓁} : product_except_self-loop-j-preserved-goal {𝓁}
product_except_self-loop-j-preserved known =
    let hv = known.requires.elem_bound known.j.result omega in
    let hval : known.element-nums.value ≤ 10 = grind (with_elements, elements, hv) in
    let m = mul-le-mul known.loop-j.invariant.2 hval in
    let eq_exp : known.len-n.result - known.j.result ≡ suc (known.len-n.result - known.loop-j.j) = omega in
    let ps = pow-suc 10 (known.len-n.result - known.loop-j.j) in
    let hsuf : known.suffix.result ≤ 10 ^ (known.len-n.result - known.j.result) =
        subst (λ e. known.suffix.result ≤ 10 ^ e) (sym eq_exp) (omega only (known.suffix.is, m, ps)) in
    ( omega,
      grind (with_elements, elements),
      hsuf,
      (λ k klt. grind (with_elements, elements, known.loop-j.invariant.3 k omega)) )
""",
            category="prefix",
        )
    )

    # 53. subarray_sum_equals_k
    problems.append(
        _m(
            53,
            "subarray_sum_equals_k",
            "Subarray Sum Equals K",
            "Count the number of contiguous non-empty subarrays of `nums` (`len <= 256`, `-100_000 <= nums[i] <= 100_000`) whose sum equals `k`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn subarray_sum_equals_k(nums: &[i64], k: i64) -> usize
    requires len_bound { length nums.now ≤ 256 }
    requires elem_bound { (i : ℕ) → i < length nums.now → ((pos 0 -ℤ pos 100000) ≤ℤ get_or nums.now i (pos 0)) × (get_or nums.now i (pos 0) ≤ℤ pos 100000) }
    ensures { result ≤ length nums.now * length nums.now }""",
            """{
    let n = nums.len();
    let mut count: usize = 0;
    let mut i: usize = 0;
    while i < n {
        let mut sum: i64 = 0;
        let mut j = i;
        while j < n {
            sum += nums[j];
            if sum == k {
                count += 1;
            }
            j += 1;
        }
        i += 1;
    }
    count
}""",
            [
                "solution::subarray_sum_equals_k(&[], 0) == 0",
                "solution::subarray_sum_equals_k(&[1, 1, 1], 2) == 2",
                "solution::subarray_sum_equals_k(&[1, 2, 3], 3) == 2",
                "solution::subarray_sum_equals_k(&[1, -1, 0], 0) == 3",
                "solution::subarray_sum_equals_k(&[3, 4, 7, 2, -3, 1, 4, 2], 7) == 4",
                "solution::subarray_sum_equals_k(&[5], 5) == 1",
                "solution::subarray_sum_equals_k(&[5], 3) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "subarray_sum_equals_k",
                "  loop-i = λ now. (now.i ≤ now.n) × (now.count ≤ now.i * now.n);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.i ≤ now.j) × (now.j ≤ now.n) × (now.count ≤ now.i * now.n + (now.j - now.i))\n"
                "    × ((pos 0 -ℤ pos ((now.j - now.i) * 100000)) ≤ℤ now.sum)\n"
                "    × (now.sum ≤ℤ pos ((now.j - now.i) * 100000));\n"
                "  loop-j-measure = λ now. now.n - now.j;",
            ),
            category="prefix",
        )
    )

    # 54. longest_subarray_sum_at_most_k
    problems.append(
        _m(
            54,
            "longest_subarray_sum_at_most_k",
            "Longest Subarray With Sum At Most K",
            "Given non-negative `nums` (`len <= 1024`, each `<= 1_000_000`) and `k`, return the maximum length of a contiguous subarray with sum `<= k`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn longest_subarray_sum_at_most_k(nums: &[u64], k: u64) -> usize
    requires len_bound { length nums.now ≤ 1024 }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 1000000 }
    ensures { result ≤ length nums.now }""",
            """{
    let n = nums.len();
    let mut pref = vec![0u64; n + 1];
    let mut p: usize = 0;
    while p < n {
        pref[p + 1] = pref[p] + nums[p];
        p += 1;
    }
    let mut left: usize = 0;
    let mut best: usize = 0;
    let mut right: usize = 0;
    while right < n {
        while left <= right && pref[right + 1] - pref[left] > k {
            left += 1;
        }
        let len = right + 1 - left;
        if len > best {
            best = len;
        }
        right += 1;
    }
    best
}""",
            [
                "solution::longest_subarray_sum_at_most_k(&[], 5) == 0",
                "solution::longest_subarray_sum_at_most_k(&[1, 2, 1, 0, 1, 1, 0], 4) == 5",
                "solution::longest_subarray_sum_at_most_k(&[5, 6, 7], 4) == 0",
                "solution::longest_subarray_sum_at_most_k(&[1, 2, 3], 10) == 3",
                "solution::longest_subarray_sum_at_most_k(&[3, 1, 2, 7, 4, 2, 1, 1, 5], 8) == 4",
                "solution::longest_subarray_sum_at_most_k(&[0, 0, 0], 0) == 3",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "longest_subarray_sum_at_most_k",
                "  loop-p = λ now. (now.p ≤ now.n) × (length now.pref ≡ now.n + 1)\n"
                "    × ((idx : ℕ) → idx ≤ now.p → get_or now.pref idx 0 ≤ idx * 1000000)\n"
                "    × ((a : ℕ) (b : ℕ) → a ≤ b → b ≤ now.p → get_or now.pref a 0 ≤ get_or now.pref b 0);\n"
                "  loop-p-measure = λ now. now.n - now.p;\n"
                "  loop-right = λ now. (now.left ≤ now.right) × (now.right ≤ now.n) × (now.best ≤ now.n);\n"
                "  loop-right-measure = λ now. now.n - now.right;\n"
                "  loop-left = λ now. now.left ≤ now.right + 1;\n"
                "  loop-left-measure = λ now. now.right + 1 - now.left;",
            ),
            category="sliding_window",
        )
    )

    # 55. sliding_window_max
    problems.append(
        _m(
            55,
            "sliding_window_max",
            "Sliding Window Maximum",
            "Given `nums` (`len <= 512`) and window size `1 <= k <= nums.len()`, return a `Vec<u64>` of length `nums.len() - k + 1` with the maximum of each window.",
            """#![targets("x86_64-linux")]

#[total]
pub fn sliding_window_max(nums: &[u64], k: usize) -> Vec<u64>
    requires { (1 ≤ k) × (k ≤ length nums.now) × (length nums.now ≤ 512) }
    ensures { length result ≡ length nums.now + 1 - k }""",
            """{
    let n = nums.len();
    let count = n + 1 - k;
    let mut out = Vec::with_capacity(count);
    let mut i: usize = 0;
    while i < count {
        let mut best = nums[i];
        let mut j: usize = 1;
        while j < k {
            if nums[i + j] > best {
                best = nums[i + j];
            }
            j += 1;
        }
        out.push(best);
        i += 1;
    }
    out
}""",
            [
                "solution::sliding_window_max(&[1, 3, 2, 5, 4, 6], 3).as_slice() == &[3, 5, 5, 6]",
                "solution::sliding_window_max(&[7], 1).as_slice() == &[7]",
                "solution::sliding_window_max(&[9, 8, 7, 6], 2).as_slice() == &[9, 8, 7]",
                "solution::sliding_window_max(&[1, 2, 3, 4], 4).as_slice() == &[4]",
                "solution::sliding_window_max(&[4, 4, 4], 2).as_slice() == &[4, 4]",
                "solution::sliding_window_max(&[1, 5, 2, 8, 3], 1).as_slice() == &[1, 5, 2, 8, 3]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "sliding_window_max",
                "  loop-i = λ now. (now.i ≤ now.count) × (length now.out ≡ now.i);\n"
                "  loop-i-measure = λ now. now.count - now.i;\n"
                "  loop-j = λ now. (1 ≤ now.j) × (now.j ≤ now.args.k);\n"
                "  loop-j-measure = λ now. now.args.k - now.j;",
            ),
            category="sliding_window",
        )
    )

    # 56. merge_sorted_vecs
    problems.append(
        _m(
            56,
            "merge_sorted_vecs",
            "Merge Two Sorted Slices",
            "Merge two sorted slices `a` and `b` (`len <= 512`) into a single sorted `Vec<u64>` of length `a.len() + b.len()`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn merge_sorted_vecs(a: &[u64], b: &[u64]) -> Vec<u64>
    requires bounds { (length a.now ≤ 512) × (length b.now ≤ 512) }
    requires sorted_a { (i : ℕ) (j : ℕ) → i < j → j < length a.now → get_or a.now i 0 ≤ get_or a.now j 0 }
    requires sorted_b { (i : ℕ) (j : ℕ) → i < j → j < length b.now → get_or b.now i 0 ≤ get_or b.now j 0 }
    ensures len_sum { length result ≡ length a.now + length b.now }""",
            """{
    let na = a.len();
    let nb = b.len();
    let mut out = Vec::with_capacity(na + nb);
    let mut i: usize = 0;
    let mut j: usize = 0;
    while i < na && j < nb {
        if a[i] <= b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    while i < na {
        out.push(a[i]);
        i += 1;
    }
    while j < nb {
        out.push(b[j]);
        j += 1;
    }
    out
}""",
            [
                "solution::merge_sorted_vecs(&[], &[]).as_slice() == &[]",
                "solution::merge_sorted_vecs(&[1, 3, 5], &[]).as_slice() == &[1, 3, 5]",
                "solution::merge_sorted_vecs(&[], &[2, 4]).as_slice() == &[2, 4]",
                "solution::merge_sorted_vecs(&[1, 2, 4], &[1, 3, 4]).as_slice() == &[1, 1, 2, 3, 4, 4]",
                "solution::merge_sorted_vecs(&[1, 5, 9], &[2, 3, 10]).as_slice() == &[1, 2, 3, 5, 9, 10]",
                "solution::merge_sorted_vecs(&[7], &[3]).as_slice() == &[3, 7]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "merge_sorted_vecs",
                "  loop-i = λ now. (now.i ≤ now.na) × (now.j ≤ now.nb) × (length now.out ≡ now.i + now.j);\n"
                "  loop-i-measure = λ now. (now.na - now.i) + (now.nb - now.j);\n"
                "  loop-i-2 = λ now. (now.i ≤ now.na) × (length now.out ≡ now.i + now.j);\n"
                "  loop-i-2-measure = λ now. now.na - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.nb) × (length now.out ≡ now.i + now.j);\n"
                "  loop-j-measure = λ now. now.nb - now.j;",
            ),
            category="sorting",
        )
    )

    # 57. sort_colors_dutch_flag
    problems.append(
        _m(
            57,
            "sort_colors_dutch_flag",
            "Sort Colors (Dutch National Flag)",
            "Given a mutable slice `colors` containing only values `0`, `1`, or `2`, sort it in-place in non-decreasing order.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn sort_colors_dutch_flag(colors: &mut [u8])
    requires valid_colors { (i : ℕ) → i < length colors.old → get_or colors.old i 0 ≤ 2 }
    ensures sorted { (i : ℕ) → i + 1 < length colors.new → get_or colors.new i 0 ≤ get_or colors.new (i + 1) 0 }""",
            """{
    let n = colors.len();
    let mut c0: usize = 0;
    let mut c1: usize = 0;
    let mut i: usize = 0;
    while i < n {
        if colors[i] == 0 {
            c0 += 1;
        } else if colors[i] == 1 {
            c1 += 1;
        }
        i += 1;
    }
    let mut k: usize = 0;
    while k < n {
        if k < c0 {
            colors[k] = 0;
        } else if k < c0 + c1 {
            colors[k] = 1;
        } else {
            colors[k] = 2;
        }
        k += 1;
    }
}""",
            [
                "{ let mut a: [u8; 0] = []; solution::sort_colors_dutch_flag(&mut a); a.is_empty() }",
                "{ let mut a = [2, 0, 2, 1, 1, 0]; solution::sort_colors_dutch_flag(&mut a); a == [0, 0, 1, 1, 2, 2] }",
                "{ let mut a = [2, 0, 1]; solution::sort_colors_dutch_flag(&mut a); a == [0, 1, 2] }",
                "{ let mut a = [0, 0, 0]; solution::sort_colors_dutch_flag(&mut a); a == [0, 0, 0] }",
                "{ let mut a = [2, 2, 1, 1]; solution::sort_colors_dutch_flag(&mut a); a == [1, 1, 2, 2] }",
                "{ let mut a = [1]; solution::sort_colors_dutch_flag(&mut a); a == [1] }",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "sort_colors_dutch_flag",
                "  loop-i = λ now. (now.i ≤ now.n) × (now.c0 + now.c1 ≤ now.i) × (now.n ≡ length now.colors.old);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-k = λ now. (now.k ≤ now.n) × (now.n ≡ length now.colors.old) × (now.c0 + now.c1 ≤ now.n)\n"
                "    × ((j : ℕ) → j < now.k → j < now.c0 → get_or now.colors.old j 0 ≡ 0)\n"
                "    × ((j : ℕ) → j < now.k → now.c0 ≤ j → j < now.c0 + now.c1 → get_or now.colors.old j 0 ≡ 1)\n"
                "    × ((j : ℕ) → j < now.k → now.c0 + now.c1 ≤ j → get_or now.colors.old j 0 ≡ 2);\n"
                "  loop-k-measure = λ now. now.n - now.k;",
            ),
            category="sorting",
        )
    )

    # 58. insertion_sort_vec
    problems.append(
        _m(
            58,
            "insertion_sort_vec",
            "Insertion Sort (In-Place)",
            "Sort a mutable slice `xs` (`len <= 512`) in non-decreasing order using insertion sort.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn insertion_sort_vec(xs: &mut [u64])
    requires { length xs.old ≤ 512 }
    ensures sorted { (i : ℕ) → i + 1 < length xs.new → get_or xs.new i 0 ≤ get_or xs.new (i + 1) 0 }""",
            """{
    let n = xs.len();
    if n < 2 {
        return;
    }
    let mut i: usize = 1;
    while i < n {
        let key = xs[i];
        let mut j = i;
        while j > 0 && xs[j - 1] > key {
            xs[j] = xs[j - 1];
            j -= 1;
        }
        xs[j] = key;
        i += 1;
    }
}""",
            [
                "{ let mut a: [u64; 0] = []; solution::insertion_sort_vec(&mut a); a.is_empty() }",
                "{ let mut a = [7]; solution::insertion_sort_vec(&mut a); a == [7] }",
                "{ let mut a = [5, 2, 4, 6, 1, 3]; solution::insertion_sort_vec(&mut a); a == [1, 2, 3, 4, 5, 6] }",
                "{ let mut a = [4, 3, 2, 1]; solution::insertion_sort_vec(&mut a); a == [1, 2, 3, 4] }",
                "{ let mut a = [2, 2, 1, 3, 1]; solution::insertion_sort_vec(&mut a); a == [1, 1, 2, 2, 3] }",
                "{ let mut a = [1, 2, 3, 4]; solution::insertion_sort_vec(&mut a); a == [1, 2, 3, 4] }",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "insertion_sort_vec",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (now.n ≡ length now.xs.old)\n"
                "    × ((a : ℕ) → a + 1 < now.i → get_or now.xs.old a 0 ≤ get_or now.xs.old (a + 1) 0);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (now.n ≡ length now.xs.old)\n"
                "    × ((a : ℕ) → a + 1 < now.j → get_or now.xs.old a 0 ≤ get_or now.xs.old (a + 1) 0)\n"
                "    × ((a : ℕ) → now.j < a → a + 1 ≤ now.i → get_or now.xs.old a 0 ≤ get_or now.xs.old (a + 1) 0)\n"
                "    × (0 < now.j → now.j < now.i → get_or now.xs.old (now.j - 1) 0 ≤ get_or now.xs.old (now.j + 1) 0)\n"
                "    × ((a : ℕ) → now.j < a → a ≤ now.i → now.key ≤ get_or now.xs.old a 0);\n"
                "  loop-j-measure = λ now. now.j;",
            ),
            category="sorting",
        )
    )

    # 59. kth_largest_element
    problems.append(
        _m(
            59,
            "kth_largest_element",
            "Kth Largest Element in an Array",
            "Given a non-empty slice `nums` (`len <= 512`) and `1 <= k <= nums.len()`, return the `k`-th largest element in sorted descending order.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn kth_largest_element(nums: &[u64], k: usize) -> u64
    requires { (1 ≤ k) × (k ≤ length nums.now) × (length nums.now ≤ 512) }
    ensures { length nums.now ≡ 1 → result ≡ get_or nums.now 0 0 }""",
            """{
    let n = nums.len();
    let mut copy = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n {
        copy.push(nums[idx]);
        idx += 1;
    }
    let mut i: usize = 1;
    while i < n {
        let key = copy[i];
        let mut j = i;
        while j > 0 && copy[j - 1] > key {
            copy[j] = copy[j - 1];
            j -= 1;
        }
        copy[j] = key;
        i += 1;
    }
    copy[n - k]
}""",
            [
                "solution::kth_largest_element(&[3, 2, 1, 5, 6, 4], 2) == 5",
                "solution::kth_largest_element(&[3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4",
                "solution::kth_largest_element(&[42], 1) == 42",
                "solution::kth_largest_element(&[1, 2, 3, 4, 5], 1) == 5",
                "solution::kth_largest_element(&[1, 2, 3, 4, 5], 5) == 1",
                "solution::kth_largest_element(&[7, 7, 7], 2) == 7",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "kth_largest_element",
                "  loop-idx = λ now. (now.idx ≤ now.n) × (length now.copy ≡ now.idx)\n"
                "    × (0 < now.idx → get_or now.copy 0 0 ≡ get_or now.nums.now 0 0);\n"
                "  loop-idx-measure = λ now. now.n - now.idx;\n"
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (length now.copy ≡ now.n)\n"
                "    × (now.n ≡ 1 → get_or now.copy 0 0 ≡ get_or now.nums.now 0 0);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (length now.copy ≡ now.n);\n"
                "  loop-j-measure = λ now. now.j;",
            ),
            category="sorting",
        )
    )

    # 60. rotate_slice_right
    problems.append(
        _m(
            60,
            "rotate_slice_right",
            "Rotate Array Right by K Steps",
            "Return a `Vec<u64>` obtained by rotating `xs` to the right by `k` steps (`len <= 1024`).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn rotate_slice_right(xs: &[u64], k: usize) -> Vec<u64>
    requires { length xs.now ≤ 1024 }
    ensures len_eq { length result ≡ length xs.now }
    ensures rotated { (i : ℕ) → i < length xs.now → get_or result ((i + k) % length xs.now) 0 ≡ get_or xs.now i 0 }""",
            """{
    let n = xs.len();
    if n == 0 {
        return Vec::new();
    }
    let shift = k % n;
    let mut out = vec![0u64; n];
    let mut i: usize = 0;
    while i < n {
        let dst = if i + shift < n { i + shift } else { i + shift - n };
        out[dst] = xs[i];
        i += 1;
    }
    out
}""",
            [
                "solution::rotate_slice_right(&[], 3).as_slice() == &[]",
                "solution::rotate_slice_right(&[1, 2, 3, 4, 5, 6, 7], 3).as_slice() == &[5, 6, 7, 1, 2, 3, 4]",
                "solution::rotate_slice_right(&[1, 2, 3, 4], 0).as_slice() == &[1, 2, 3, 4]",
                "solution::rotate_slice_right(&[1, 2, 3, 4], 4).as_slice() == &[1, 2, 3, 4]",
                "solution::rotate_slice_right(&[1, 2, 3, 4], 6).as_slice() == &[3, 4, 1, 2]",
                "solution::rotate_slice_right(&[9], 100).as_slice() == &[9]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "rotate_slice_right",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.out ≡ now.n)\n"
                "    × ((j : ℕ) → j < now.i → get_or now.out (cond (ltb (j + now.shift) now.n) (j + now.shift) (j + now.shift - now.n)) 0 ≡ get_or now.xs.now j 0);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use ℕ, ◌%◌, ◌+◌, ◌-◌, ◌<◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements
from native.Bool use ltb
from native.List use elements
from native.Nat use add-mod-mod, mod-eq-sub-mod, mod-eq_of_lt, mod-lt
from std.Bool use cond
from std.Logic use inl, inr, ◌⊎◌
from std.Path use sym, ◌∙◌, ◌≡◌

pub shift_mod_eq : (j k n : ℕ) → 0 < n → j < n →
    (j + k) % n ≡ cond (ltb (j + k % n) n) (j + k % n) (j + k % n - n)
shift_mod_eq j k n pos jlt =
    let s = k % n in
    let slt : s < n = mod-lt k pos in
    let step1 : (j + k) % n ≡ (j + s) % n = sym (add-mod-mod j k n) in
    let cases : (j + s < n) ⊎ (n ≤ j + s) = omega in
    elim cases [
      | inl lt ↦ step1 ∙ mod-eq_of_lt lt ∙ grind
      | inr ge ↦
          let step2 : (j + s) % n ≡ j + s - n =
              mod-eq-sub-mod ge ∙ mod-eq_of_lt (omega only (jlt, slt, ge)) in
          step1 ∙ step2 ∙ grind
    ]

pub ruleset default_tactic = (with_elements, elements, shift_mod_eq)
""",
            category="arrays",
        )
    )

    # 61. find_peak_element
    problems.append(
        _m(
            61,
            "find_peak_element",
            "Find Peak Element",
            "Given a non-empty slice `nums` with strictly distinct neighbors, return an index `p` that is greater than or equal to its neighbors.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn find_peak_element(nums: &[i64]) -> usize
    requires { 0 < length nums.now }
    ensures in_bounds { result < length nums.now }
    ensures left_ok { 0 < result → get_or nums.now (result - 1) (pos 0) ≤ℤ get_or nums.now result (pos 0) }
    ensures right_ok { result + 1 < length nums.now → get_or nums.now (result + 1) (pos 0) ≤ℤ get_or nums.now result (pos 0) }""",
            """{
    let mut lo: usize = 0;
    let mut hi: usize = nums.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if nums[mid] < nums[mid + 1] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}""",
            [
                "solution::find_peak_element(&[1]) == 0",
                "solution::find_peak_element(&[1, 2, 3, 1]) == 2",
                "{ let a = [1, 2, 1, 3, 5, 6, 4]; let p = solution::find_peak_element(&a); p == 1 || p == 5 }",
                "solution::find_peak_element(&[5, 4, 3, 2, 1]) == 0",
                "solution::find_peak_element(&[1, 2, 3, 4, 5]) == 4",
                "solution::find_peak_element(&[-5, -2, -10]) == 1",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "find_peak_element",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < length now.nums.now)\n"
                "    × (0 < now.lo → get_or now.nums.now (now.lo - 1) (pos 0) ≤ℤ get_or now.nums.now now.lo (pos 0))\n"
                "    × (now.hi + 1 < length now.nums.now → get_or now.nums.now (now.hi + 1) (pos 0) ≤ℤ get_or now.nums.now now.hi (pos 0));\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            category="binary_search",
        )
    )

    # 62. search_rotated_sorted
    problems.append(
        _m(
            62,
            "search_rotated_sorted",
            "Search in Rotated Sorted Array",
            "Search for `target` in a rotated strictly-increasing array `nums` (`len <= 1024`), returning `Some(i)` if found or `None`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_elem? };

#[total]
pub fn search_rotated_sorted(nums: &[u64], target: u64) -> Option<usize>
    requires { length nums.now ≤ 1024 }
    ensures hit { (i : ℕ) → result ≡ Some i → get_elem? nums.now i ≡ Some target }""",
            """{
    if nums.is_empty() {
        return None;
    }
    let mut lo: usize = 0;
    let mut hi: usize = nums.len() - 1;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        if nums[mid] == target {
            return Some(mid);
        }
        if nums[lo] <= nums[mid] {
            if nums[lo] <= target && target < nums[mid] {
                if mid == 0 {
                    return None;
                }
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        } else {
            if nums[mid] < target && target <= nums[hi] {
                lo = mid + 1;
            } else {
                if mid == 0 {
                    return None;
                }
                hi = mid - 1;
            }
        }
    }
    None
}""",
            [
                "solution::search_rotated_sorted(&[], 5) == None",
                "solution::search_rotated_sorted(&[4, 5, 6, 7, 0, 1, 2], 0) == Some(4)",
                "solution::search_rotated_sorted(&[4, 5, 6, 7, 0, 1, 2], 3) == None",
                "solution::search_rotated_sorted(&[1], 0) == None",
                "solution::search_rotated_sorted(&[1], 1) == Some(0)",
                "solution::search_rotated_sorted(&[5, 1, 3], 3) == Some(2)",
                "solution::search_rotated_sorted(&[5, 1, 3], 5) == Some(0)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "search_rotated_sorted",
                "  loop-lo = λ now. now.hi < length now.nums.now;\n"
                "  loop-lo-measure = λ now. now.hi + 1 - now.lo;",
            ),
            category="binary_search",
        )
    )

    # 63. find_min_rotated_sorted
    problems.append(
        _m(
            63,
            "find_min_rotated_sorted",
            "Find Minimum in Rotated Sorted Array",
            "Given a non-empty rotated sorted array `nums` of distinct elements, return its minimum element.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn find_min_rotated_sorted(nums: &[u64]) -> u64
    requires { 0 < length nums.now }
    ensures { result ≤ get_or nums.now (length nums.now - 1) 0 }""",
            """{
    let mut lo: usize = 0;
    let mut hi: usize = nums.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if nums[mid] > nums[hi] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    nums[lo]
}""",
            [
                "solution::find_min_rotated_sorted(&[3, 4, 5, 1, 2]) == 1",
                "solution::find_min_rotated_sorted(&[4, 5, 6, 7, 0, 1, 2]) == 0",
                "solution::find_min_rotated_sorted(&[11, 13, 15, 17]) == 11",
                "solution::find_min_rotated_sorted(&[2, 1]) == 1",
                "solution::find_min_rotated_sorted(&[42]) == 42",
                "solution::find_min_rotated_sorted(&[7, 8, 1, 2, 3, 4, 5]) == 1",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "find_min_rotated_sorted",
                "  loop-lo = λ now. (now.lo ≤ now.hi) × (now.hi < length now.nums.now)\n"
                "    × (get_or now.nums.now now.hi 0 ≤ get_or now.nums.now (length now.nums.now - 1) 0);\n"
                "  loop-lo-measure = λ now. now.hi - now.lo;",
            ),
            category="binary_search",
        )
    )

    # 64. valid_parentheses_bytes
    problems.append(
        _m(
            64,
            "valid_parentheses_bytes",
            "Valid Parentheses (Bracket Matching)",
            "Given a byte slice `s` (`len <= 1024`) containing brackets `(`, `)`, `[`, `]`, `{`, `}`, return `true` iff all brackets are properly matched and nested.",
            """#![targets("x86_64-linux")]

#[total]
pub fn valid_parentheses_bytes(s: &[u8]) -> bool
    requires { length s.now ≤ 1024 }
    ensures { (result ≡ true) → length s.now % 2 ≡ 0 }""",
            """{
    let mut stack: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < s.len() {
        let ch = s[i];
        if ch == b'(' {
            stack.push(b')');
        } else if ch == b'[' {
            stack.push(b']');
        } else if ch == b'{' {
            stack.push(b'}');
        } else {
            match stack.pop() {
                Some(expected) => {
                    if expected != ch {
                        return false;
                    }
                }
                None => return false,
            }
        }
        i += 1;
    }
    stack.is_empty()
}""",
            [
                "solution::valid_parentheses_bytes(b\"\")",
                "solution::valid_parentheses_bytes(b\"()\")",
                "solution::valid_parentheses_bytes(b\"()[]{}\")",
                "!solution::valid_parentheses_bytes(b\"(]\")",
                "!solution::valid_parentheses_bytes(b\"([)]\")",
                "solution::valid_parentheses_bytes(b\"{[]}\")",
                "!solution::valid_parentheses_bytes(b\"(\")",
                "!solution::valid_parentheses_bytes(b\")\")",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "valid_parentheses_bytes",
                "  loop-i = λ now. (now.i ≤ length now.s.now) × (length now.stack ≤ now.i) × ((now.i + length now.stack) % 2 ≡ 0);\n"
                "  loop-i-measure = λ now. length now.s - now.i;",
            ),
            category="stack",
        )
    )

    # 65. eval_rpn_tokens
    problems.append(
        _m(
            65,
            "eval_rpn_tokens",
            "Evaluate Reverse Polish Notation",
            "Evaluate an RPN token stream encoded as `i64`: values `>= -1000` are literal integers, `-1001` is `+`, `-1002` is `-`, `-1003` is `*`, `-1004` is `/` (truncated toward zero; division by zero returns `None`). Use wrapping arithmetic for intermediate ops and return `Some(value)` iff valid.",
            """#![targets("x86_64-linux")]

#[total]
pub fn eval_rpn_tokens(tokens: &[i64]) -> Option<i64>
    requires { length tokens.now ≤ 512 }
    ensures { length tokens.now ≡ 0 → result ≡ None }""",
            """{
    let mut stack: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < tokens.len() {
        let t = tokens[i];
        if t >= -1000 {
            stack.push(t);
        } else {
            let Some(rhs) = stack.pop() else {
                return None;
            };
            let Some(lhs) = stack.pop() else {
                return None;
            };
            let val = if t == -1001 {
                lhs.wrapping_add(rhs)
            } else if t == -1002 {
                lhs.wrapping_sub(rhs)
            } else if t == -1003 {
                lhs.wrapping_mul(rhs)
            } else if t == -1004 {
                if rhs == 0 || (lhs == i64::MIN && rhs == -1) {
                    return None;
                }
                lhs / rhs
            } else {
                return None;
            };
            stack.push(val);
        }
        i += 1;
    }
    if stack.len() == 1 {
        Some(stack[0])
    } else {
        None
    }
}""",
            [
                "solution::eval_rpn_tokens(&[]) == None",
                "solution::eval_rpn_tokens(&[42]) == Some(42)",
                "solution::eval_rpn_tokens(&[2, 1, -1001, 3, -1003]) == Some(9)",
                "solution::eval_rpn_tokens(&[4, 13, 5, -1004, -1001]) == Some(6)",
                "solution::eval_rpn_tokens(&[10, 3, -1002]) == Some(7)",
                "solution::eval_rpn_tokens(&[10, 0, -1004]) == None",
                "solution::eval_rpn_tokens(&[1, -1001]) == None",
                "solution::eval_rpn_tokens(&[1, 2]) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "eval_rpn_tokens",
                "  loop-i = λ now. (now.i ≤ length now.tokens.now) × (now.i ≡ 0 → length now.stack ≡ 0);\n"
                "  loop-i-measure = λ now. length now.tokens - now.i;",
            ),
            category="stack",
        )
    )

    # 66. daily_temperatures
    problems.append(
        _m(
            66,
            "daily_temperatures",
            "Daily Temperatures (Next Warmer Day)",
            "Given daily temperatures `temps` (`len <= 512`), return a `Vec<usize>` where `result[i]` is the number of days until a strictly warmer temperature (or `0` if none).",
            """#![targets("x86_64-linux")]

#[total]
pub fn daily_temperatures(temps: &[u64]) -> Vec<usize>
    requires { length temps.now ≤ 512 }
    ensures { length result ≡ length temps.now }""",
            """{
    let n = temps.len();
    let mut ans = vec![0usize; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        while !stack.is_empty() {
            let top = stack[stack.len() - 1];
            if temps[i] > temps[top] {
                ans[top] = i - top;
                let _ = stack.pop();
            } else {
                break;
            }
        }
        stack.push(i);
        i += 1;
    }
    ans
}""",
            [
                "solution::daily_temperatures(&[]).as_slice() == &[]",
                "solution::daily_temperatures(&[73, 74, 75, 71, 69, 72, 76, 73]).as_slice() == &[1, 1, 4, 2, 1, 1, 0, 0]",
                "solution::daily_temperatures(&[30, 40, 50, 60]).as_slice() == &[1, 1, 1, 0]",
                "solution::daily_temperatures(&[30, 60, 90]).as_slice() == &[1, 1, 0]",
                "solution::daily_temperatures(&[90, 80, 70]).as_slice() == &[0, 0, 0]",
                "solution::daily_temperatures(&[50, 50, 50]).as_slice() == &[0, 0, 0]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "daily_temperatures",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.ans ≡ now.n)\n"
                "    × ((k : ℕ) → k < length now.stack → get_or now.stack k 0 < now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-stack = λ now. (length now.ans ≡ now.n)\n"
                "    × ((k : ℕ) → k < length now.stack → get_or now.stack k 0 < now.i);\n"
                "  loop-stack-measure = λ now. length now.stack;",
            ),
            category="stack",
        )
    )

    # 67. min_stack_ops
    problems.append(
        _m(
            67,
            "min_stack_ops",
            "Min Stack Operation Simulator",
            "Simulate a MinStack over operation stream `ops` (`len <= 512`): `(0, x)` pushes `x`, `(1, _)` pops (no-op if empty), `(2, _)` appends the current minimum to the output `Vec<i64>` (ignored if empty).",
            """#![targets("x86_64-linux")]

#[total]
pub fn min_stack_ops(ops: &[(u8, i64)]) -> Vec<i64>
    requires { length ops.now ≤ 512 }
    ensures { length result ≤ length ops.now }""",
            """{
    let mut vals: Vec<i64> = Vec::new();
    let mut mins: Vec<i64> = Vec::new();
    let mut out: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < ops.len() {
        let (tag, arg) = ops[i];
        if tag == 0 {
            vals.push(arg);
            let m = if mins.is_empty() {
                arg
            } else {
                let prev = mins[mins.len() - 1];
                if arg < prev { arg } else { prev }
            };
            mins.push(m);
        } else if tag == 1 {
            let _ = vals.pop();
            let _ = mins.pop();
        } else if tag == 2 {
            if !mins.is_empty() {
                out.push(mins[mins.len() - 1]);
            }
        }
        i += 1;
    }
    out
}""",
            [
                "solution::min_stack_ops(&[]).as_slice() == &[]",
                "solution::min_stack_ops(&[(0, -2), (0, 0), (0, -3), (2, 0), (1, 0), (2, 0)]).as_slice() == &[-3, -2]",
                "solution::min_stack_ops(&[(2, 0), (1, 0), (0, 5), (2, 0)]).as_slice() == &[5]",
                "solution::min_stack_ops(&[(0, 4), (0, 2), (0, 2), (1, 0), (2, 0), (1, 0), (2, 0)]).as_slice() == &[2, 4]",
                "solution::min_stack_ops(&[(0, 10), (0, 20), (2, 0)]).as_slice() == &[10]",
                "solution::min_stack_ops(&[(0, 1), (1, 0), (2, 0)]).as_slice() == &[]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "min_stack_ops",
                "  loop-i = λ now. (now.i ≤ length now.ops.now) × (length now.vals ≡ length now.mins) × (length now.out ≤ now.i);\n"
                "  loop-i-measure = λ now. length now.ops - now.i;",
            ),
            category="stack",
        )
    )

    # 68. gas_station_circuit
    problems.append(
        _m(
            68,
            "gas_station_circuit",
            "Gas Station Circular Tour",
            "Given equal-length `gas` and `cost` slices (`len <= 1024`, values `<= 1_000_000`), return `Some(start)` for the unique starting index that completes the circuit, or `None` if impossible.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn gas_station_circuit(gas: &[u64], cost: &[u64]) -> Option<usize>
    requires shapes { (length gas.now ≡ length cost.now) × (length gas.now ≤ 1024) }
    requires gas_bound { (i : ℕ) → i < length gas.now → get_or gas.now i 0 ≤ 1000000 }
    requires cost_bound { (i : ℕ) → i < length cost.now → get_or cost.now i 0 ≤ 1000000 }
    ensures { (idx : ℕ) → result ≡ Some idx → idx < length gas.now }""",
            """{
    let n = gas.len();
    if n == 0 {
        return None;
    }
    let mut total_gas: u64 = 0;
    let mut total_cost: u64 = 0;
    let mut tank: i64 = 0;
    let mut start: usize = 0;
    let mut i: usize = 0;
    while i < n {
        total_gas += gas[i];
        total_cost += cost[i];
        tank += (gas[i] as i64) - (cost[i] as i64);
        if tank < 0 {
            start = i + 1;
            tank = 0;
        }
        i += 1;
    }
    if total_gas >= total_cost && start < n {
        Some(start)
    } else {
        None
    }
}""",
            [
                "solution::gas_station_circuit(&[], &[]) == None",
                "solution::gas_station_circuit(&[1, 2, 3, 4, 5], &[3, 4, 5, 1, 2]) == Some(3)",
                "solution::gas_station_circuit(&[2, 3, 4], &[3, 4, 3]) == None",
                "solution::gas_station_circuit(&[5], &[4]) == Some(0)",
                "solution::gas_station_circuit(&[4], &[5]) == None",
                "solution::gas_station_circuit(&[5, 1, 2, 3, 4], &[4, 4, 1, 5, 1]) == Some(4)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "gas_station_circuit",
                "  loop-i = λ now. (now.i ≤ now.n) × (now.start ≤ now.i) × (now.total_gas ≤ now.i * 1000000) × (now.total_cost ≤ now.i * 1000000)\n"
                "    × (pos 0 ≤ℤ now.tank) × (now.tank ≤ℤ pos (now.i * 1000000));\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            ),
            category="greedy",
        )
    )

    # 69. candy_distribution
    problems.append(
        _m(
            69,
            "candy_distribution",
            "Candy Distribution",
            "Given children's `ratings` (`len <= 512`), every child gets at least 1 candy and children with a higher rating than an immediate neighbor get strictly more candies. Return the minimum total candies needed.",
            """#![targets("x86_64-linux")]

#[total]
pub fn candy_distribution(ratings: &[u64]) -> u64
    requires { length ratings.now ≤ 512 }
    ensures { length ratings.now ≤ result }""",
            """{
    let n = ratings.len();
    if n == 0 {
        return 0;
    }
    let mut candies = vec![1u64; n];
    let mut i: usize = 1;
    while i < n {
        if ratings[i] > ratings[i - 1] {
            candies[i] = candies[i - 1] + 1;
        }
        i += 1;
    }
    let mut j: usize = n - 1;
    while j > 0 {
        j -= 1;
        if ratings[j] > ratings[j + 1] {
            let need = candies[j + 1] + 1;
            if need > candies[j] {
                candies[j] = need;
            }
        }
    }
    let mut total: u64 = 0;
    let mut k: usize = 0;
    while k < n {
        total += candies[k];
        k += 1;
    }
    total
}""",
            [
                "solution::candy_distribution(&[]) == 0",
                "solution::candy_distribution(&[5]) == 1",
                "solution::candy_distribution(&[1, 0, 2]) == 5",
                "solution::candy_distribution(&[1, 2, 2]) == 4",
                "solution::candy_distribution(&[1, 2, 3, 4]) == 10",
                "solution::candy_distribution(&[4, 3, 2, 1]) == 10",
                "solution::candy_distribution(&[1, 3, 4, 5, 2]) == 11",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "candy_distribution",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (length now.candies ≡ now.n)\n"
                "    × ((idx : ℕ) → idx < now.n → (1 ≤ get_or now.candies idx 0) × (get_or now.candies idx 0 ≤ idx + 1));\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j < now.n) × (length now.candies ≡ now.n)\n"
                "    × ((idx : ℕ) → idx < now.n → (1 ≤ get_or now.candies idx 0) × (get_or now.candies idx 0 ≤ now.n + (now.n - now.j)));\n"
                "  loop-j-measure = λ now. now.j;\n"
                "  loop-k = λ now. (now.k ≤ now.n) × (now.k ≤ now.total) × (now.total ≤ now.k * (2 * now.n));\n"
                "  loop-k-measure = λ now. now.n - now.k;",
            ),
            category="greedy",
        )
    )

    # 70. longest_consecutive_run
    problems.append(
        _m(
            70,
            "longest_consecutive_run",
            "Longest Consecutive Sequence Length",
            "Given an unsorted slice `nums` (`len <= 512`), return the length of the longest consecutive elements sequence (`x, x+1, ..., x+L-1`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn longest_consecutive_run(nums: &[i64]) -> usize
    requires { length nums.now ≤ 512 }
    ensures { result ≤ length nums.now }""",
            """{
    let n = nums.len();
    if n == 0 {
        return 0;
    }
    let mut copy = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n {
        copy.push(nums[idx]);
        idx += 1;
    }
    let mut i: usize = 1;
    while i < n {
        let key = copy[i];
        let mut j = i;
        while j > 0 && copy[j - 1] > key {
            copy[j] = copy[j - 1];
            j -= 1;
        }
        copy[j] = key;
        i += 1;
    }
    let mut best: usize = 1;
    let mut run: usize = 1;
    let mut k: usize = 1;
    while k < n {
        if copy[k] == copy[k - 1] {
            // duplicate
        } else if copy[k] == copy[k - 1].wrapping_add(1) && copy[k] > copy[k - 1] {
            run += 1;
            if run > best {
                best = run;
            }
        } else {
            run = 1;
        }
        k += 1;
    }
    best
}""",
            [
                "solution::longest_consecutive_run(&[]) == 0",
                "solution::longest_consecutive_run(&[100, 4, 200, 1, 3, 2]) == 4",
                "solution::longest_consecutive_run(&[0, 3, 7, 2, 5, 8, 4, 6, 0, 1]) == 9",
                "solution::longest_consecutive_run(&[1, 2, 0, 1]) == 3",
                "solution::longest_consecutive_run(&[9]) == 1",
                "solution::longest_consecutive_run(&[10, 20, 30]) == 1",
                "solution::longest_consecutive_run(&[-2, -1, 0, 1]) == 4",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "longest_consecutive_run",
                "  loop-idx = λ now. (now.idx ≤ now.n) × (length now.copy ≡ now.idx);\n"
                "  loop-idx-measure = λ now. now.n - now.idx;\n"
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (length now.copy ≡ now.n);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (length now.copy ≡ now.n);\n"
                "  loop-j-measure = λ now. now.j;\n"
                "  loop-k = λ now. (1 ≤ now.k) × (now.k ≤ now.n) × (now.run ≤ now.k) × (now.best ≤ now.k);\n"
                "  loop-k-measure = λ now. now.n - now.k;",
            ),
            category="sorting",
        )
    )

    # 71. rle_encode_pairs
    problems.append(
        _m(
            71,
            "rle_encode_pairs",
            "Run-Length Encoding (Byte Pairs)",
            "Run-length encode byte slice `bytes` (`len <= 1024`) into a `Vec<(u8, usize)>` of maximal contiguous `(byte, count)` runs.",
            """#![targets("x86_64-linux")]

#[total]
pub fn rle_encode_pairs(bytes: &[u8]) -> Vec<(u8, usize)>
    requires { length bytes.now ≤ 1024 }
    ensures { length result ≤ length bytes.now }""",
            """{
    let n = bytes.len();
    let mut out: Vec<(u8, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        let ch = bytes[i];
        let mut run: usize = 1;
        while run < n - i && bytes[i + run] == ch {
            run += 1;
        }
        out.push((ch, run));
        i += run;
    }
    out
}""",
            [
                "solution::rle_encode_pairs(b\"\").as_slice() == &[]",
                "solution::rle_encode_pairs(b\"a\").as_slice() == &[(b'a', 1)]",
                "solution::rle_encode_pairs(b\"aaabbc\").as_slice() == &[(b'a', 3), (b'b', 2), (b'c', 1)]",
                "solution::rle_encode_pairs(b\"aaaa\").as_slice() == &[(b'a', 4)]",
                "solution::rle_encode_pairs(b\"abab\").as_slice() == &[(b'a', 1), (b'b', 1), (b'a', 1), (b'b', 1)]",
                "solution::rle_encode_pairs(b\"xxxyyyxx\").as_slice() == &[(b'x', 3), (b'y', 3), (b'x', 2)]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "rle_encode_pairs",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.out ≤ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-run = λ now. (1 ≤ now.run) × (now.i + now.run ≤ now.n);\n"
                "  loop-run-measure = λ now. now.n - (now.i + now.run);",
            ),
            category="encoding",
        )
    )

    # 72. rle_decode_pairs
    problems.append(
        _m(
            72,
            "rle_decode_pairs",
            "Run-Length Decoding (Byte Pairs)",
            "Decode a slice of `(byte, count)` pairs (`len <= 256`, each `count <= 64`) into the expanded `Vec<u8>`.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn rle_decode_pairs(pairs: &[(u8, usize)]) -> Vec<u8>
    requires len_bound { length pairs.now ≤ 256 }
    requires run_bound { (i : ℕ) → i < length pairs.now → (get_or pairs.now i (0, 0)).1 ≤ 64 }
    ensures { length result ≤ length pairs.now * 64 }""",
            """{
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < pairs.len() {
        let (ch, count) = pairs[i];
        let mut k: usize = 0;
        while k < count {
            out.push(ch);
            k += 1;
        }
        i += 1;
    }
    out
}""",
            [
                "solution::rle_decode_pairs(&[]).as_slice() == b\"\"",
                "solution::rle_decode_pairs(&[(b'a', 0)]).as_slice() == b\"\"",
                "solution::rle_decode_pairs(&[(b'a', 3), (b'b', 2), (b'c', 1)]).as_slice() == b\"aaabbc\"",
                "solution::rle_decode_pairs(&[(b'z', 5)]).as_slice() == b\"zzzzz\"",
                "solution::rle_decode_pairs(&[(b'x', 2), (b'y', 0), (b'x', 2)]).as_slice() == b\"xxxx\"",
                "solution::rle_decode_pairs(&[(b'1', 1), (b'2', 1)]).as_slice() == b\"12\"",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "rle_decode_pairs",
                "  loop-i = λ now. (now.i ≤ length now.pairs.now) × (length now.out ≤ now.i * 64);\n"
                "  loop-i-measure = λ now. length now.pairs - now.i;\n"
                "  loop-k = λ now. (now.k ≤ now.count) × (length now.out ≤ now.i * 64 + now.k);\n"
                "  loop-k-measure = λ now. now.count - now.k;",
            ),
            category="encoding",
        )
    )

    # 73. merge_intervals_count
    problems.append(
        _m(
            73,
            "merge_intervals_count",
            "Merge Overlapping Intervals (Count Merged)",
            "Given closed intervals `(start, end)` (`len <= 512`, `start <= end`), merge all overlapping intervals and return the number of resulting disjoint intervals.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn merge_intervals_count(intervals: &[(u64, u64)]) -> usize
    requires len_bound { length intervals.now ≤ 512 }
    requires valid { (i : ℕ) → i < length intervals.now → (get_or intervals.now i (0, 0)).0 ≤ (get_or intervals.now i (0, 0)).1 }
    ensures { result ≤ length intervals.now }""",
            """{
    let n = intervals.len();
    if n == 0 {
        return 0;
    }
    let mut copy: Vec<(u64, u64)> = Vec::with_capacity(n);
    let mut idx: usize = 0;
    while idx < n {
        copy.push(intervals[idx]);
        idx += 1;
    }
    let mut i: usize = 1;
    while i < n {
        let key = copy[i];
        let mut j = i;
        while j > 0 && (copy[j - 1].0 > key.0 || (copy[j - 1].0 == key.0 && copy[j - 1].1 > key.1)) {
            copy[j] = copy[j - 1];
            j -= 1;
        }
        copy[j] = key;
        i += 1;
    }
    let mut count: usize = 1;
    let mut cur_end = copy[0].1;
    let mut k: usize = 1;
    while k < n {
        if copy[k].0 <= cur_end {
            if copy[k].1 > cur_end {
                cur_end = copy[k].1;
            }
        } else {
            count += 1;
            cur_end = copy[k].1;
        }
        k += 1;
    }
    count
}""",
            [
                "solution::merge_intervals_count(&[]) == 0",
                "solution::merge_intervals_count(&[(1, 3), (2, 6), (8, 10), (15, 18)]) == 3",
                "solution::merge_intervals_count(&[(1, 4), (4, 5)]) == 1",
                "solution::merge_intervals_count(&[(5, 7), (1, 2), (2, 5)]) == 1",
                "solution::merge_intervals_count(&[(1, 2), (3, 4), (5, 6)]) == 3",
                "solution::merge_intervals_count(&[(1, 10), (2, 3), (4, 5)]) == 1",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "merge_intervals_count",
                "  loop-idx = λ now. (now.idx ≤ now.n) × (length now.copy ≡ now.idx);\n"
                "  loop-idx-measure = λ now. now.n - now.idx;\n"
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (length now.copy ≡ now.n);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (length now.copy ≡ now.n);\n"
                "  loop-j-measure = λ now. now.j;\n"
                "  loop-k = λ now. (1 ≤ now.k) × (now.k ≤ now.n) × (now.count ≤ now.k);\n"
                "  loop-k-measure = λ now. now.n - now.k;",
            ),
            category="intervals",
        )
    )

    # 74. matrix_diagonal_sum
    problems.append(
        _m(
            74,
            "matrix_diagonal_sum",
            "Matrix Diagonal Sum",
            "Given a flattened `n x n` square matrix `mat` (`n <= 64`, elements `<= 1_000_000`), return the sum of the primary and secondary diagonals without double-counting the center element when `n` is odd.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn matrix_diagonal_sum(mat: &[u64], n: usize) -> u64
    requires shapes { (n ≤ 64) × (length mat.now ≡ n * n) }
    requires elem_bound { (i : ℕ) → i < length mat.now → get_or mat.now i 0 ≤ 1000000 }
    ensures { result ≤ 2 * n * 1000000 }""",
            """{
    let mut sum: u64 = 0;
    let mut i: usize = 0;
    while i < n {
        sum += mat[i * n + i];
        let j = n - 1 - i;
        if j != i {
            sum += mat[i * n + j];
        }
        i += 1;
    }
    sum
}""",
            [
                "solution::matrix_diagonal_sum(&[], 0) == 0",
                "solution::matrix_diagonal_sum(&[5], 1) == 5",
                "solution::matrix_diagonal_sum(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 3) == 25",
                "solution::matrix_diagonal_sum(&[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 4) == 8",
                "solution::matrix_diagonal_sum(&[2, 3, 4, 5], 2) == 14",
                "solution::matrix_diagonal_sum(&[10, 0, 0, 0, 20, 0, 0, 0, 30], 3) == 60",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "matrix_diagonal_sum",
                "  loop-i = λ now. (now.i ≤ now.args.n) × (now.sum ≤ 2 * now.i * 1000000);\n"
                "  loop-i-measure = λ now. now.args.n - now.i;",
            ),
            category="matrix",
        )
    )

    # 75. unique_paths_grid
    problems.append(
        _m(
            75,
            "unique_paths_grid",
            "Unique Paths in a Grid",
            "Count the number of unique monotone right/down paths from `(0, 0)` to `(rows - 1, cols - 1)` in a grid (`1 <= rows <= 20`, `1 <= cols <= 20`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn unique_paths_grid(rows: usize, cols: usize) -> u64
    requires { (1 ≤ rows) × (rows ≤ 20) × (1 ≤ cols) × (cols ≤ 20) }
    ensures { 1 ≤ result }""",
            """{
    let mut dp = vec![1u64; cols];
    let mut r: usize = 1;
    while r < rows {
        let mut c: usize = 1;
        while c < cols {
            dp[c] = dp[c] + dp[c - 1];
            c += 1;
        }
        r += 1;
    }
    dp[cols - 1]
}""",
            [
                "solution::unique_paths_grid(1, 1) == 1",
                "solution::unique_paths_grid(1, 10) == 1",
                "solution::unique_paths_grid(10, 1) == 1",
                "solution::unique_paths_grid(3, 2) == 3",
                "solution::unique_paths_grid(3, 7) == 28",
                "solution::unique_paths_grid(7, 3) == 28",
                "solution::unique_paths_grid(10, 10) == 48620",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "unique_paths_grid",
                "  loop-r = λ now. (1 ≤ now.r) × (now.r ≤ now.args.rows) × (length now.dp ≡ now.args.cols)\n"
                "    × ((k : ℕ) → k < now.args.cols → (1 ≤ get_or now.dp k 0) × (get_or now.dp k 0 ≤ 2 ^ (now.r + k - 1)));\n"
                "  loop-r-measure = λ now. now.args.rows - now.r;\n"
                "  loop-c = λ now. (1 ≤ now.c) × (now.c ≤ now.args.cols) × (length now.dp ≡ now.args.cols)\n"
                "    × ((k : ℕ) → k < now.c → (1 ≤ get_or now.dp k 0) × (get_or now.dp k 0 ≤ 2 ^ (now.r + k)))\n"
                "    × ((k : ℕ) → now.c ≤ k → k < now.args.cols → (1 ≤ get_or now.dp k 0) × (get_or now.dp k 0 ≤ 2 ^ (now.r + k - 1)));\n"
                "  loop-c-measure = λ now. now.args.cols - now.c;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Prim.Native.Nat use suc, ℕ, ◌+◌, ◌-◌, ◌<◌, ◌^◌, ◌≤◌
from Rattle.core.specs.Lemmas.Auto use with_elements, with_powers
from Rattle.solution.crate.needs use
    unique_paths_grid-loop-c-preserved-goal,
    unique_paths_grid-overflow_add-deref_mut-goal,
    unique_paths_grid-returns-goal
from native.Bits use two-pow-le-two-pow
from native.List use elements
from native.Nat use pow-suc
from std.Logic use inl, inr, ◌⊎◌
from std.Path use subst, sym, ◌≡◌

pub two_pow_cap : (k : ℕ) → k ≤ 38 → 2 ^ k ≤ 2 ^ 38
two_pow_cap k le = two-pow-le-two-pow k 38 le

pub ruleset default_tactic = (with_elements, with_powers, elements, pow-suc, two_pow_cap)

pub unique_paths_grid-overflow_add-deref_mut {𝓁} : unique_paths_grid-overflow_add-deref_mut-goal {𝓁}
unique_paths_grid-overflow_add-deref_mut known =
    let h1 = known.loop-c.invariant.3 (known.loop-c.c - 1) omega in
    let h2 = known.loop-c.invariant.4 known.loop-c.c omega omega in
    let b1 = two-pow-le-two-pow (known.loop-r.r + (known.loop-c.c - 1)) 38 omega in
    let b2 = two-pow-le-two-pow (known.loop-r.r + known.loop-c.c - 1) 38 omega in
    grind (with_elements, elements, h1, h2, b1, b2)

pub unique_paths_grid-loop-c-preserved {𝓁} : unique_paths_grid-loop-c-preserved-goal {𝓁}
unique_paths_grid-loop-c-preserved known =
    let h1 = known.loop-c.invariant.3 (known.loop-c.c - 1) omega in
    let h2 = known.loop-c.invariant.4 known.loop-c.c omega omega in
    let eq_e : known.loop-r.r + (known.loop-c.c - 1) ≡ known.loop-r.r + known.loop-c.c - 1 = omega in
    let eq_s : known.loop-r.r + known.loop-c.c ≡ suc (known.loop-r.r + known.loop-c.c - 1) = omega in
    let ps = pow-suc 2 (known.loop-r.r + known.loop-c.c - 1) in
    ( omega,
      omega,
      grind (with_elements, elements),
      (λ k klt.
        let c : (k < known.loop-c.c) ⊎ (k ≡ known.loop-c.c) = omega in
        elim c [
          | inl lt ↦ grind (with_elements, elements, known.loop-c.invariant.3 k lt)
          | inr eq ↦ grind (with_elements, elements, h1, h2, eq_e, eq_s, ps)
        ]),
      (λ k kge klt.
        grind (with_elements, elements, known.loop-c.invariant.4 k omega klt)) )

pub unique_paths_grid-returns {𝓁} : unique_paths_grid-returns-goal {𝓁}
unique_paths_grid-returns known =
    grind (with_elements, elements, known.loop-r.invariant.3 (known.args.cols - 1) omega)
""",
            category="dp",
        )
    )

    assert len(problems) == 40
    return problems
