"""Tier 3 — Hard (25 classic LeetCode Hards & Verified Systems Primitives in plain verified Rattle)."""

from __future__ import annotations

from . import (
    ELEMENTS_PROOFS_LIB,
    MUL_ELEMENTS_PROOFS_LIB,
    RattleProblem,
    make_hidden_test_main,
    make_invariants_file,
)


def _h(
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
    category: str = "hard_alg",
    helpers: str = "",
) -> RattleProblem:
    ref_rt = f"{header.strip()}\n{body.strip()}\n"
    return RattleProblem(
        id=f"rattle100_{idx:03d}",
        slug=slug,
        difficulty="hard",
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


def build_hard_problems() -> list[RattleProblem]:
    problems: list[RattleProblem] = []

    # 76. longest_valid_parens
    problems.append(
        _h(
            76,
            "longest_valid_parens",
            "Longest Valid Parentheses",
            "Given a byte slice `s` of `(` and `)` (`len <= 1024`), return the length of the longest well-formed parentheses substring.",
            """#![targets("x86_64-linux")]

#[total]
pub fn longest_valid_parens(s: &[u8]) -> usize
    requires { length s.now ≤ 1024 }
    ensures { result ≤ length s.now }""",
            """{
    let n = s.len();
    if n < 2 {
        return 0;
    }
    let mut dp = vec![0usize; n];
    let mut best: usize = 0;
    let mut i: usize = 1;
    while i < n {
        let mut val: usize = 0;
        if s[i] == b')' {
            if s[i - 1] == b'(' {
                let prev = if i >= 2 { dp[i - 2] } else { 0 };
                val = prev + 2;
            } else if dp[i - 1] > 0 && i > dp[i - 1] {
                let open_idx = i - dp[i - 1] - 1;
                if s[open_idx] == b'(' {
                    let before = if open_idx >= 1 { dp[open_idx - 1] } else { 0 };
                    val = dp[i - 1] + 2 + before;
                }
            }
        }
        dp[i] = val;
        if val > best {
            best = val;
        }
        i += 1;
    }
    best
}""",
            [
                "solution::longest_valid_parens(b\"\") == 0",
                "solution::longest_valid_parens(b\"(()\") == 2",
                "solution::longest_valid_parens(b\")()())\") == 4",
                "solution::longest_valid_parens(b\"()(())\") == 6",
                "solution::longest_valid_parens(b\"(((\") == 0",
                "solution::longest_valid_parens(b\"()(()\") == 2",
                "solution::longest_valid_parens(b\"(()(((()\") == 2",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "longest_valid_parens",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (now.best ≤ now.n) × (length now.dp ≡ now.n)\n"
                "    × ((k : ℕ) → k < now.n → get_or now.dp k 0 ≤ k + 1);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            ),
            category="dp",
        )
    )

    # 77. largest_rect_histogram
    problems.append(
        _h(
            77,
            "largest_rect_histogram",
            "Largest Rectangle in Histogram",
            "Given bar heights `heights` (`len <= 512`, each `<= 1_000_000`), return the area of the largest rectangle in the histogram.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn largest_rect_histogram(heights: &[u64]) -> u64
    requires len_bound { length heights.now ≤ 512 }
    requires elem_bound { (i : ℕ) → i < length heights.now → get_or heights.now i 0 ≤ 1000000 }
    ensures { result ≤ length heights.now * 1000000 }""",
            """{
    let n = heights.len();
    let mut stack: Vec<usize> = Vec::new();
    let mut best: u64 = 0;
    let mut i: usize = 0;
    while i <= n {
        let cur_h = if i < n { heights[i] } else { 0 };
        while !stack.is_empty() {
            let top = stack[stack.len() - 1];
            if heights[top] > cur_h {
                let width = if stack.len() == 1 {
                    i
                } else {
                    i - 1 - stack[stack.len() - 2]
                };
                let _ = stack.pop();
                let area = heights[top] * (width as u64);
                if area > best {
                    best = area;
                }
            } else {
                break;
            }
        }
        if i < n {
            stack.push(i);
        }
        i += 1;
    }
    best
}""",
            [
                "solution::largest_rect_histogram(&[]) == 0",
                "solution::largest_rect_histogram(&[5]) == 5",
                "solution::largest_rect_histogram(&[2, 1, 5, 6, 2, 3]) == 10",
                "solution::largest_rect_histogram(&[2, 4]) == 4",
                "solution::largest_rect_histogram(&[1, 1, 1, 1]) == 4",
                "solution::largest_rect_histogram(&[6, 2, 5, 4, 5, 1, 6]) == 12",
                "solution::largest_rect_histogram(&[0, 0, 0]) == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "largest_rect_histogram",
                "  loop-i = λ now. (now.i ≤ now.n + 1) × (now.best ≤ now.n * 1000000)\n"
                "    × ((k : ℕ) → k < length now.stack → (get_or now.stack k 0 < now.n) × (get_or now.stack k 0 < now.i));\n"
                "  loop-i-measure = λ now. now.n + 1 - now.i;\n"
                "  loop-stack = λ now. (now.best ≤ now.n * 1000000)\n"
                "    × ((k : ℕ) → k < length now.stack → (get_or now.stack k 0 < now.n) × (get_or now.stack k 0 < now.i));\n"
                "  loop-stack-measure = λ now. length now.stack;",
            ),
            proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
            category="stack",
        )
    )

    # 78. maximal_square_area
    problems.append(
        _h(
            78,
            "maximal_square_area",
            "Maximal Square Area in Binary Matrix",
            "Given a flattened `rows x cols` binary matrix `grid` (`0` or `1`, `rows <= 64`, `cols <= 64`), return the area of the largest square containing only `1`s.",
            """#![targets("x86_64-linux")]

#[total]
pub fn maximal_square_area(grid: &[u8], rows: usize, cols: usize) -> usize
    requires { (rows ≤ 64) × (cols ≤ 64) × (length grid.now ≡ rows * cols) }
    ensures { result ≤ rows * cols }""",
            """{
    if rows == 0 || cols == 0 {
        return 0;
    }
    let mut prev = vec![0usize; cols + 1];
    let mut max_side: usize = 0;
    let mut r: usize = 1;
    while r <= rows {
        let mut curr = vec![0usize; cols + 1];
        let mut c: usize = 1;
        while c <= cols {
            if grid[(r - 1) * cols + (c - 1)] != 0 {
                let up = prev[c];
                let left = curr[c - 1];
                let diag = prev[c - 1];
                let m1 = if up < left { up } else { left };
                let side = (if m1 < diag { m1 } else { diag }) + 1;
                curr[c] = side;
                if side > max_side {
                    max_side = side;
                }
            }
            c += 1;
        }
        prev = curr;
        r += 1;
    }
    max_side * max_side
}""",
            [
                "solution::maximal_square_area(&[], 0, 0) == 0",
                "solution::maximal_square_area(&[0], 1, 1) == 0",
                "solution::maximal_square_area(&[1], 1, 1) == 1",
                "solution::maximal_square_area(&[1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0], 4, 5) == 4",
                "solution::maximal_square_area(&[1, 1, 1, 1, 1, 1, 1, 1, 1], 3, 3) == 9",
                "solution::maximal_square_area(&[0, 1, 1, 0], 2, 2) == 1",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "maximal_square_area",
                "  loop-r = λ now. (1 ≤ now.r) × (now.r ≤ now.args.rows + 1) × (now.max_side ≤ min now.args.rows now.args.cols) × (length now.prev ≡ now.args.cols + 1)\n"
                "    × ((k : ℕ) → k ≤ now.args.cols → get_or now.prev k 0 ≤ min (now.r - 1) k);\n"
                "  loop-r-measure = λ now. now.args.rows + 1 - now.r;\n"
                "  loop-c = λ now. (1 ≤ now.c) × (now.c ≤ now.args.cols + 1) × (now.max_side ≤ min now.args.rows now.args.cols) × (length now.curr ≡ now.args.cols + 1)\n"
                "    × ((k : ℕ) → k ≤ now.args.cols → get_or now.curr k 0 ≤ min now.r k);\n"
                "  loop-c-measure = λ now. now.args.cols + 1 - now.c;",
            ),
            proofs_antt=MUL_ELEMENTS_PROOFS_LIB,
            category="dp",
        )
    )

    # 79. wildcard_match_bytes
    problems.append(
        _h(
            79,
            "wildcard_match_bytes",
            "Wildcard Pattern Matching (`?` and `*`)",
            "Match input bytes `txt` against pattern `pat` (`len <= 128`) where `?` matches any single byte and `*` matches any byte sequence (including empty).",
            """#![targets("x86_64-linux")]

#[total]
pub fn wildcard_match_bytes(txt: &[u8], pat: &[u8]) -> bool
    requires { (length txt.now ≤ 128) × (length pat.now ≤ 128) }
    ensures { (length txt.now ≡ 0) × (length pat.now ≡ 0) → result ≡ true }""",
            """{
    let n = txt.len();
    let m = pat.len();
    let cols = m + 1;
    let mut dp = vec![false; (n + 1) * cols];
    dp[0] = true;
    let mut j: usize = 1;
    while j <= m {
        if pat[j - 1] == b'*' {
            dp[j] = dp[j - 1];
        }
        j += 1;
    }
    let mut i: usize = 1;
    while i <= n {
        let mut k: usize = 1;
        while k <= m {
            if pat[k - 1] == b'*' {
                dp[i * cols + k] = dp[(i - 1) * cols + k] || dp[i * cols + (k - 1)];
            } else if pat[k - 1] == b'?' || pat[k - 1] == txt[i - 1] {
                dp[i * cols + k] = dp[(i - 1) * cols + (k - 1)];
            }
            k += 1;
        }
        i += 1;
    }
    dp[n * cols + m]
}""",
            [
                "solution::wildcard_match_bytes(b\"\", b\"\")",
                "solution::wildcard_match_bytes(b\"\", b\"***\")",
                "!solution::wildcard_match_bytes(b\"aa\", b\"a\")",
                "solution::wildcard_match_bytes(b\"aa\", b\"*\")",
                "!solution::wildcard_match_bytes(b\"cb\", b\"?a\")",
                "solution::wildcard_match_bytes(b\"adceb\", b\"*a*b\")",
                "!solution::wildcard_match_bytes(b\"acdcb\", b\"a*c?b\")",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "wildcard_match_bytes",
                "  loop-j = λ now. (1 ≤ now.j) × (now.j ≤ now.m + 1) × (length now.dp ≡ (now.n + 1) * now.cols) × (get_or now.dp 0 false ≡ true);\n"
                "  loop-j-measure = λ now. now.m + 1 - now.j;\n"
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n + 1) × (length now.dp ≡ (now.n + 1) * now.cols) × (get_or now.dp 0 false ≡ true);\n"
                "  loop-i-measure = λ now. now.n + 1 - now.i;\n"
                "  loop-k = λ now. (1 ≤ now.k) × (now.k ≤ now.m + 1) × (length now.dp ≡ (now.n + 1) * now.cols) × (get_or now.dp 0 false ≡ true);\n"
                "  loop-k-measure = λ now. now.m + 1 - now.k;",
            ),
            category="strings",
        )
    )

    # 80. kmp_find_substring
    problems.append(
        _h(
            80,
            "kmp_find_substring",
            "KMP Substring Search",
            "Find the first index of `needle` inside `haystack` (`len <= 1024`) using the Knuth-Morris-Pratt algorithm. Return `Some(0)` if `needle` is empty, or `None` if not found.",
            """#![targets("x86_64-linux")]

#[total]
pub fn kmp_find_substring(haystack: &[u8], needle: &[u8]) -> Option<usize>
    requires { (length haystack.now ≤ 1024) × (length needle.now ≤ 1024) }
    ensures hit { (pos_idx : ℕ) → result ≡ Some pos_idx → pos_idx + length needle.now ≤ length haystack.now }""",
            """{
    let n = haystack.len();
    let m = needle.len();
    if m == 0 {
        return Some(0);
    }
    if m > n {
        return None;
    }
    let mut lps = vec![0usize; m];
    let mut len: usize = 0;
    let mut i: usize = 1;
    while i < m {
        if needle[i] == needle[len] {
            len += 1;
            lps[i] = len;
            i += 1;
        } else if len > 0 {
            len = lps[len - 1];
        } else {
            lps[i] = 0;
            i += 1;
        }
    }
    let mut h: usize = 0;
    let mut k: usize = 0;
    while h < n {
        if haystack[h] == needle[k] {
            h += 1;
            k += 1;
            if k == m {
                return Some(h - m);
            }
        } else if k > 0 {
            k = lps[k - 1];
        } else {
            h += 1;
        }
    }
    None
}""",
            [
                "solution::kmp_find_substring(b\"hello\", b\"\") == Some(0)",
                "solution::kmp_find_substring(b\"sadbutsad\", b\"sad\") == Some(0)",
                "solution::kmp_find_substring(b\"leetcode\", b\"leeto\") == None",
                "solution::kmp_find_substring(b\"abxabcabcaby\", b\"abcaby\") == Some(6)",
                "solution::kmp_find_substring(b\"aaaaa\", b\"bba\") == None",
                "solution::kmp_find_substring(b\"mississippi\", b\"issip\") == Some(4)",
                "solution::kmp_find_substring(b\"ab\", b\"abc\") == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "kmp_find_substring",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.m) × (now.len < now.i) × (length now.lps ≡ now.m)\n"
                "    × ((p : ℕ) → p < now.i → get_or now.lps p 0 ≤ p);\n"
                "  loop-i-measure = λ now. 2 * now.m + now.len - 2 * now.i;\n"
                "  loop-h = λ now. (now.h ≤ now.n) × (now.k < now.m) × (now.k ≤ now.h)\n"
                "    × ((p : ℕ) → p < now.m → get_or now.lps p 0 ≤ p);\n"
                "  loop-h-measure = λ now. 2 * now.n + now.k - 2 * now.h;",
            ),
            category="strings",
        )
    )

    # 81. z_function_max
    problems.append(
        _h(
            81,
            "z_function_max",
            "Z-Function Maximum Prefix Match",
            "Compute the Z-array of `s` (`len <= 512`) where `Z[i]` (`i >= 1`) is the length of the longest common prefix of `s` and `s[i..]`, and return `max_{i >= 1} Z[i]` (`0` if `len < 2`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn z_function_max(s: &[u8]) -> usize
    requires { length s.now ≤ 512 }
    ensures { result ≤ length s.now }""",
            """{
    let n = s.len();
    if n < 2 {
        return 0;
    }
    let mut z = vec![0usize; n];
    let mut l: usize = 0;
    let mut r: usize = 0;
    let mut best: usize = 0;
    let mut i: usize = 1;
    while i < n {
        let mut zi: usize = 0;
        if i <= r {
            let rem = r + 1 - i;
            let mirror = z[i - l];
            zi = if rem < mirror { rem } else { mirror };
        }
        while zi < n - i && s[zi] == s[i + zi] {
            zi += 1;
        }
        z[i] = zi;
        if zi > best {
            best = zi;
        }
        if zi > 0 && i + zi - 1 > r {
            l = i;
            r = i + zi - 1;
        }
        i += 1;
    }
    best
}""",
            [
                "solution::z_function_max(b\"\") == 0",
                "solution::z_function_max(b\"a\") == 0",
                "solution::z_function_max(b\"aaaaa\") == 4",
                "solution::z_function_max(b\"abacaba\") == 3",
                "solution::z_function_max(b\"abcdef\") == 0",
                "solution::z_function_max(b\"aabxaabxcaabxaabxay\") == 8",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "z_function_max",
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.n) × (now.l < now.i) × (now.r < now.n) × (now.best ≤ now.n) × (length now.z ≡ now.n);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-zi = λ now. now.i + now.zi ≤ now.n;\n"
                "  loop-zi-measure = λ now. now.n - (now.i + now.zi);",
            ),
            category="strings",
        )
    )

    # 82. manacher_longest_palin_len
    problems.append(
        _h(
            82,
            "manacher_longest_palin_len",
            "Longest Palindromic Substring Length",
            "Return the length of the longest palindromic contiguous substring of byte slice `s` (`len <= 512`).",
            """#![targets("x86_64-linux")]

#[total]
pub fn manacher_longest_palin_len(s: &[u8]) -> usize
    requires { length s.now ≤ 512 }
    ensures { result ≤ length s.now }""",
            """{
    let n = s.len();
    if n <= 1 {
        return n;
    }
    let mut best: usize = 1;
    let mut center: usize = 0;
    while center < n {
        // Odd length
        let mut rad: usize = 0;
        while rad <= center && center + rad < n && s[center - rad] == s[center + rad] {
            let len = 2 * rad + 1;
            if len > best {
                best = len;
            }
            rad += 1;
        }
        // Even length centered between center and center + 1
        let mut erad: usize = 0;
        while erad <= center && center + 1 + erad < n && s[center - erad] == s[center + 1 + erad] {
            let len = 2 * erad + 2;
            if len > best {
                best = len;
            }
            erad += 1;
        }
        center += 1;
    }
    best
}""",
            [
                "solution::manacher_longest_palin_len(b\"\") == 0",
                "solution::manacher_longest_palin_len(b\"a\") == 1",
                "solution::manacher_longest_palin_len(b\"babad\") == 3",
                "solution::manacher_longest_palin_len(b\"cbbd\") == 2",
                "solution::manacher_longest_palin_len(b\"racecar\") == 7",
                "solution::manacher_longest_palin_len(b\"abccba\") == 6",
                "solution::manacher_longest_palin_len(b\"abcdef\") == 1",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "manacher_longest_palin_len",
                "  loop-center = λ now. (now.center ≤ now.n) × (now.best ≤ now.n);\n"
                "  loop-center-measure = λ now. now.n - now.center;\n"
                "  loop-rad = λ now. (now.center + now.rad ≤ now.n) × (now.best ≤ now.n);\n"
                "  loop-rad-measure = λ now. now.n - now.rad;\n"
                "  loop-erad = λ now. (now.center + now.erad ≤ now.n) × (now.best ≤ now.n);\n"
                "  loop-erad-measure = λ now. now.n - now.erad;",
            ),
            category="strings",
        )
    )

    # 83. median_two_sorted_merged
    problems.append(
        _h(
            83,
            "median_two_sorted_merged",
            "Median of Two Sorted Arrays (Doubled Exact Value)",
            "Given two sorted slices `a` and `b` (`len <= 512`, non-empty total, elements `<= 1_000_000_000`), return `2 * median` as an exact `u64` (i.e., `2 * mid` if total length is odd, or `mid_lo + mid_hi` if even).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn median_two_sorted_merged(a: &[u64], b: &[u64]) -> u64
    requires shapes { (0 < length a.now + length b.now) × (length a.now ≤ 512) × (length b.now ≤ 512) }
    requires bound_a { (i : ℕ) → i < length a.now → get_or a.now i 0 ≤ 1000000000 }
    requires bound_b { (i : ℕ) → i < length b.now → get_or b.now i 0 ≤ 1000000000 }
    ensures { result ≤ 2000000000 }""",
            """{
    let na = a.len();
    let nb = b.len();
    let total = na + nb;
    let target_hi = total / 2;
    let target_lo = if total % 2 == 1 { target_hi } else { target_hi - 1 };
    let mut i: usize = 0;
    let mut j: usize = 0;
    let mut step: usize = 0;
    let mut val_lo: u64 = 0;
    let mut val_hi: u64 = 0;
    while step <= target_hi {
        let cur = if i < na && (j >= nb || a[i] <= b[j]) {
            let v = a[i];
            i += 1;
            v
        } else {
            let v = b[j];
            j += 1;
            v
        };
        if step == target_lo {
            val_lo = cur;
        }
        if step == target_hi {
            val_hi = cur;
        }
        step += 1;
    }
    val_lo + val_hi
}""",
            [
                "solution::median_two_sorted_merged(&[1, 3], &[2]) == 4",
                "solution::median_two_sorted_merged(&[1, 2], &[3, 4]) == 5",
                "solution::median_two_sorted_merged(&[], &[7]) == 14",
                "solution::median_two_sorted_merged(&[2, 4], &[]) == 6",
                "solution::median_two_sorted_merged(&[0, 0], &[0, 0]) == 0",
                "solution::median_two_sorted_merged(&[1, 5, 9], &[2, 3, 10]) == 8",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "median_two_sorted_merged",
                "  loop-step = λ now. (now.step ≤ now.target_hi + 1) × (now.i + now.j ≡ now.step) × (now.i ≤ now.na) × (now.j ≤ now.nb) × (now.val_lo ≤ 1000000000) × (now.val_hi ≤ 1000000000);\n"
                "  loop-step-measure = λ now. now.target_hi + 1 - now.step;",
            ),
            category="binary_search",
        )
    )

    # 84. burst_balloons_score
    problems.append(
        _h(
            84,
            "burst_balloons_score",
            "Burst Balloons (Maximum Coins)",
            "Given balloon values `nums` (`len <= 32`, each `<= 100`), bursting balloon `i` yields `left * nums[i] * right` coins (virtual boundary balloons have value `1`). Return the maximum total coins.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn burst_balloons_score(nums: &[u64]) -> u64
    requires len_bound { length nums.now ≤ 32 }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 100 }
    ensures { length nums.now ≡ 0 → result ≡ 0 }""",
            """{
    let n = nums.len();
    if n == 0 {
        return 0;
    }
    let m = n + 2;
    let mut arr = vec![1u64; m];
    let mut idx: usize = 0;
    while idx < n {
        arr[idx + 1] = nums[idx];
        idx += 1;
    }
    let mut dp = vec![0u64; m * m];
    let mut gap: usize = 2;
    while gap < m {
        let mut left: usize = 0;
        while left + gap < m {
            let right = left + gap;
            let mut best: u64 = 0;
            let mut k = left + 1;
            while k < right {
                let score = dp[left * m + k]
                    .wrapping_add(dp[k * m + right])
                    .wrapping_add(arr[left] * arr[k] * arr[right]);
                if score > best {
                    best = score;
                }
                k += 1;
            }
            dp[left * m + right] = best;
            left += 1;
        }
        gap += 1;
    }
    dp[m - 1]
}""",
            [
                "solution::burst_balloons_score(&[]) == 0",
                "solution::burst_balloons_score(&[5]) == 5",
                "solution::burst_balloons_score(&[3, 1, 5, 8]) == 167",
                "solution::burst_balloons_score(&[1, 5]) == 10",
                "solution::burst_balloons_score(&[2, 3, 4]) == 36",
                "solution::burst_balloons_score(&[0, 5, 0]) == 5",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "burst_balloons_score",
                "  loop-idx = λ now. (now.idx ≤ now.n) × (length now.arr ≡ now.m)\n"
                "    × ((p : ℕ) → p < now.m → get_or now.arr p 0 ≤ 100);\n"
                "  loop-idx-measure = λ now. now.n - now.idx;\n"
                "  loop-gap = λ now. (2 ≤ now.gap) × (now.gap ≤ now.m) × (length now.dp ≡ now.m * now.m)\n"
                "    × ((p : ℕ) → p < now.m → get_or now.arr p 0 ≤ 100);\n"
                "  loop-gap-measure = λ now. now.m - now.gap;\n"
                "  loop-left = λ now. (now.left + now.gap ≤ now.m) × (length now.dp ≡ now.m * now.m)\n"
                "    × ((p : ℕ) → p < now.m → get_or now.arr p 0 ≤ 100);\n"
                "  loop-left-measure = λ now. now.m - now.left;\n"
                "  loop-k = λ now. (now.left < now.k) × (now.k ≤ now.right)\n"
                "    × ((p : ℕ) → p < now.m → get_or now.arr p 0 ≤ 100);\n"
                "  loop-k-measure = λ now. now.right - now.k;",
            ),
            category="dp",
        )
    )

    # 85. distinct_subsequences
    problems.append(
        _h(
            85,
            "distinct_subsequences",
            "Distinct Subsequences Count",
            "Count the number of distinct subsequences of `src` that equal `tgt` (`len <= 32`, wrapping `u64` accumulation).",
            """#![targets("x86_64-linux")]

#[total]
pub fn distinct_subsequences(src: &[u8], tgt: &[u8]) -> u64
    requires { (length src.now ≤ 32) × (length tgt.now ≤ 32) }
    ensures { length tgt.now ≡ 0 → result ≡ 1 }""",
            """{
    let n = src.len();
    let m = tgt.len();
    let mut dp = vec![0u64; m + 1];
    dp[0] = 1;
    let mut i: usize = 0;
    while i < n {
        let mut j = m;
        while j > 0 {
            if src[i] == tgt[j - 1] {
                dp[j] = dp[j].wrapping_add(dp[j - 1]);
            }
            j -= 1;
        }
        i += 1;
    }
    dp[m]
}""",
            [
                "solution::distinct_subsequences(b\"abc\", b\"\") == 1",
                "solution::distinct_subsequences(b\"\", b\"a\") == 0",
                "solution::distinct_subsequences(b\"rabbbit\", b\"rabbit\") == 3",
                "solution::distinct_subsequences(b\"babgbag\", b\"bag\") == 5",
                "solution::distinct_subsequences(b\"aaaa\", b\"aa\") == 6",
                "solution::distinct_subsequences(b\"abc\", b\"def\") == 0",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "distinct_subsequences",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.dp ≡ now.m + 1) × (get_or now.dp 0 0 ≡ 1);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.m) × (length now.dp ≡ now.m + 1) × (get_or now.dp 0 0 ≡ 1);\n"
                "  loop-j-measure = λ now. now.j;",
            ),
            category="dp",
        )
    )

    # 86. min_window_subarray_sum
    problems.append(
        _h(
            86,
            "min_window_subarray_sum",
            "Minimum Size Subarray Sum >= Target",
            "Given non-negative `nums` (`len <= 1024`, each `<= 1_000_000`) and `target >= 1`, return `Some(min_len)` of a contiguous subarray with sum `>= target`, or `None` if none exists.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn min_window_subarray_sum(nums: &[u64], target: u64) -> Option<usize>
    requires bounds { (length nums.now ≤ 1024) × (1 ≤ target) }
    requires elem_bound { (i : ℕ) → i < length nums.now → get_or nums.now i 0 ≤ 1000000 }
    ensures { (k : ℕ) → result ≡ Some k → (1 ≤ k) × (k ≤ length nums.now) }""",
            """{
    let n = nums.len();
    let mut pref = vec![0u64; n + 1];
    let mut p: usize = 0;
    while p < n {
        pref[p + 1] = pref[p] + nums[p];
        p += 1;
    }
    let mut left: usize = 0;
    let mut best: usize = n + 1;
    let mut right: usize = 0;
    while right < n {
        while left <= right && pref[right + 1] - pref[left] >= target {
            let len = right + 1 - left;
            if len < best {
                best = len;
            }
            left += 1;
        }
        right += 1;
    }
    if best <= n {
        Some(best)
    } else {
        None
    }
}""",
            [
                "solution::min_window_subarray_sum(&[], 5) == None",
                "solution::min_window_subarray_sum(&[2, 3, 1, 2, 4, 3], 7) == Some(2)",
                "solution::min_window_subarray_sum(&[1, 4, 4], 4) == Some(1)",
                "solution::min_window_subarray_sum(&[1, 1, 1, 1], 11) == None",
                "solution::min_window_subarray_sum(&[5, 1, 3, 5, 10, 7, 4, 9, 2, 8], 15) == Some(2)",
                "solution::min_window_subarray_sum(&[1, 2, 3], 6) == Some(3)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "min_window_subarray_sum",
                "  loop-p = λ now. (now.p ≤ now.n) × (length now.pref ≡ now.n + 1)\n"
                "    × ((idx : ℕ) → idx ≤ now.p → get_or now.pref idx 0 ≤ idx * 1000000)\n"
                "    × ((a : ℕ) (b : ℕ) → a ≤ b → b ≤ now.p → get_or now.pref a 0 ≤ get_or now.pref b 0);\n"
                "  loop-p-measure = λ now. now.n - now.p;\n"
                "  loop-right = λ now. (now.left ≤ now.right) × (now.right ≤ now.n) × (1 ≤ now.best) × (now.best ≤ now.n + 1);\n"
                "  loop-right-measure = λ now. now.n - now.right;\n"
                "  loop-left = λ now. (now.left ≤ now.right + 1) × (1 ≤ now.best) × (now.best ≤ now.n + 1);\n"
                "  loop-left-measure = λ now. now.right + 1 - now.left;",
            ),
            category="sliding_window",
        )
    )

    # 87. egg_drop_min_moves
    problems.append(
        _h(
            87,
            "egg_drop_min_moves",
            "Super Egg Drop (Minimum Moves)",
            "Given `eggs` (`1 <= eggs <= 32`) and `floors` (`<= 1000`), return the minimum number of drops needed in the worst case to find the critical floor.",
            """#![targets("x86_64-linux")]

#[total]
pub fn egg_drop_min_moves(eggs: usize, floors: usize) -> usize
    requires { (1 ≤ eggs) × (eggs ≤ 32) × (floors ≤ 1000) }
    ensures { result ≤ floors }""",
            """{
    if floors == 0 {
        return 0;
    }
    let mut dp = vec![0usize; eggs + 1];
    let mut moves: usize = 0;
    while dp[eggs] < floors && moves < floors {
        moves += 1;
        let mut e = eggs;
        while e >= 1 {
            dp[e] = dp[e] + dp[e - 1] + 1;
            if dp[e] > floors {
                dp[e] = floors;
            }
            e -= 1;
        }
    }
    moves
}""",
            [
                "solution::egg_drop_min_moves(1, 0) == 0",
                "solution::egg_drop_min_moves(1, 10) == 10",
                "solution::egg_drop_min_moves(2, 6) == 3",
                "solution::egg_drop_min_moves(3, 14) == 4",
                "solution::egg_drop_min_moves(2, 100) == 14",
                "solution::egg_drop_min_moves(4, 100) == 8",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "egg_drop_min_moves",
                "  loop-dp = λ now. (now.moves ≤ now.args.floors) × (length now.dp ≡ now.args.eggs + 1)\n"
                "    × ((k : ℕ) → k ≤ now.args.eggs → get_or now.dp k 0 ≤ now.args.floors);\n"
                "  loop-dp-measure = λ now. now.args.floors - now.moves;\n"
                "  loop-e = λ now. (now.e ≤ now.args.eggs) × (length now.dp ≡ now.args.eggs + 1)\n"
                "    × ((k : ℕ) → k ≤ now.args.eggs → get_or now.dp k 0 ≤ now.args.floors);\n"
                "  loop-e-measure = λ now. now.e;",
            ),
            category="dp",
        )
    )

    # 88. stone_game_optimal_diff
    problems.append(
        _h(
            88,
            "stone_game_optimal_diff",
            "Stone Game Optimal Score Difference",
            "Two players alternately pick from either end of `piles` (`len <= 64`, values `<= 10_000`). Return the maximum score difference `(first_player - second_player)` under optimal play.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn stone_game_optimal_diff(piles: &[i64]) -> i64
    requires len_bound { length piles.now ≤ 64 }
    requires elem_bound { (i : ℕ) → i < length piles.now → (pos 0 ≤ℤ get_or piles.now i (pos 0)) × (get_or piles.now i (pos 0) ≤ℤ pos 10000) }
    ensures { ((pos 0 -ℤ pos (length piles.now * 10000)) ≤ℤ result) × (result ≤ℤ pos (length piles.now * 10000)) }""",
            """{
    let n = piles.len();
    if n == 0 {
        return 0;
    }
    let mut prev = vec![0i64; n];
    let mut i: usize = 0;
    while i < n {
        prev[i] = piles[i];
        i += 1;
    }
    let mut span: usize = 1;
    while span < n {
        let mut curr = vec![0i64; n];
        let mut lo: usize = 0;
        while lo + span < n {
            let hi = lo + span;
            let pick_lo = piles[lo] - prev[lo + 1];
            let pick_hi = piles[hi] - prev[lo];
            curr[lo] = if pick_lo > pick_hi { pick_lo } else { pick_hi };
            lo += 1;
        }
        prev = curr;
        span += 1;
    }
    prev[0]
}""",
            [
                "solution::stone_game_optimal_diff(&[]) == 0",
                "solution::stone_game_optimal_diff(&[5]) == 5",
                "solution::stone_game_optimal_diff(&[5, 3, 4, 5]) == 1",
                "solution::stone_game_optimal_diff(&[3, 7, 2, 3]) == 5",
                "solution::stone_game_optimal_diff(&[1, 5, 2]) == -2",
                "solution::stone_game_optimal_diff(&[1, 5, 233, 7]) == 222",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "stone_game_optimal_diff",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.prev ≡ now.n)\n"
                "    × ((k : ℕ) → k < now.n → ((pos 0 -ℤ pos 10000) ≤ℤ get_or now.prev k (pos 0)) × (get_or now.prev k (pos 0) ≤ℤ pos 10000));\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-span = λ now. (1 ≤ now.span) × (now.span ≤ now.n) × (length now.prev ≡ now.n)\n"
                "    × ((k : ℕ) → k < now.n → ((pos 0 -ℤ pos (now.span * 10000)) ≤ℤ get_or now.prev k (pos 0)) × (get_or now.prev k (pos 0) ≤ℤ pos (now.span * 10000)));\n"
                "  loop-span-measure = λ now. now.n - now.span;\n"
                "  loop-lo = λ now. (now.lo + now.span ≤ now.n) × (length now.prev ≡ now.n) × (length now.curr ≡ now.n)\n"
                "    × ((k : ℕ) → k < now.n → ((pos 0 -ℤ pos (now.span * 10000)) ≤ℤ get_or now.prev k (pos 0)) × (get_or now.prev k (pos 0) ≤ℤ pos (now.span * 10000)))\n"
                "    × ((k : ℕ) → k < now.n → ((pos 0 -ℤ pos ((now.span + 1) * 10000)) ≤ℤ get_or now.curr k (pos 0)) × (get_or now.curr k (pos 0) ≤ℤ pos ((now.span + 1) * 10000)));\n"
                "  loop-lo-measure = λ now. now.n - now.lo;",
            ),
            proofs_antt="""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from RattleGenerated.Prelude use ◌+◌
from Rattle.core.specs.Lemmas.Auto use with_elements
from Rattle.solution.crate.needs use
    stone_game_optimal_diff-overflow_sub-pick_hi-goal,
    stone_game_optimal_diff-overflow_sub-pick_lo-goal,
    stone_game_optimal_diff-loop-lo-preserved-goal
from native.List use elements

pub ruleset default_tactic = (with_elements, elements)

pub stone_game_optimal_diff-overflow_sub-pick_lo {𝓁} : stone_game_optimal_diff-overflow_sub-pick_lo-goal {𝓁}
stone_game_optimal_diff-overflow_sub-pick_lo known =
    let hp = known.requires.elem_bound known.loop-lo.lo omega in
    let hv = known.loop-lo.invariant.3 (known.loop-lo.lo + 1) omega in
    grind (with_elements, elements, hp, hv)

pub stone_game_optimal_diff-overflow_sub-pick_hi {𝓁} : stone_game_optimal_diff-overflow_sub-pick_hi-goal {𝓁}
stone_game_optimal_diff-overflow_sub-pick_hi known =
    let hp = known.requires.elem_bound known.hi.result omega in
    let hv = known.loop-lo.invariant.3 known.loop-lo.lo omega in
    grind (with_elements, elements, hp, hv)

pub stone_game_optimal_diff-loop-lo-preserved {𝓁} : stone_game_optimal_diff-loop-lo-preserved-goal {𝓁}
stone_game_optimal_diff-loop-lo-preserved known =
    let hp1 = known.requires.elem_bound known.loop-lo.lo omega in
    let hp2 = known.requires.elem_bound known.hi.result omega in
    let hv1 = known.loop-lo.invariant.3 (known.loop-lo.lo + 1) omega in
    let hv2 = known.loop-lo.invariant.3 known.loop-lo.lo omega in
    grind (with_elements, elements, hp1, hp2, hv1, hv2)
""",
            category="dp",
        )
    )

    # 89. dijkstra_shortest_path_dense
    problems.append(
        _h(
            89,
            "dijkstra_shortest_path_dense",
            "Dijkstra Shortest Path on Dense Graph",
            "Given an `n x n` adjacency matrix `adj` (`1 <= n <= 64`, `0` = no edge unless `u == v`, positive weights `<= 1_000_000`), `src < n`, `dst < n`, return `Some(dist)` for the shortest path from `src` to `dst`, or `None` if unreachable.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn dijkstra_shortest_path_dense(adj: &[u64], n: usize, src: usize, dst: usize) -> Option<u64>
    requires shapes { (1 ≤ n) × (n ≤ 64) × (length adj.now ≡ n * n) × (src < n) × (dst < n) }
    requires w_bound { (i : ℕ) → i < length adj.now → get_or adj.now i 0 ≤ 1000000 }
    ensures { src ≡ dst → result ≡ Some 0 }""",
            """{
    let inf: u64 = 1_000_000_000_000;
    let mut dist = vec![inf; n];
    let mut used = vec![false; n];
    dist[src] = 0;
    let mut iter: usize = 0;
    while iter < n {
        let mut best_u: usize = n;
        let mut best_d: u64 = inf;
        let mut v: usize = 0;
        while v < n {
            if !used[v] && dist[v] < best_d {
                best_d = dist[v];
                best_u = v;
            }
            v += 1;
        }
        if best_u == n {
            break;
        }
        used[best_u] = true;
        let mut to: usize = 0;
        while to < n {
            let w = adj[best_u * n + to];
            if w > 0 {
                let cand = dist[best_u] + w;
                if cand < dist[to] {
                    dist[to] = cand;
                }
            }
            to += 1;
        }
        iter += 1;
    }
    if dist[dst] >= inf {
        None
    } else {
        Some(dist[dst])
    }
}""",
            [
                "solution::dijkstra_shortest_path_dense(&[0], 1, 0, 0) == Some(0)",
                "solution::dijkstra_shortest_path_dense(&[0, 4, 1, 0, 0, 0, 0, 2, 0], 3, 0, 1) == Some(3)",
                "solution::dijkstra_shortest_path_dense(&[0, 5, 0, 0, 0, 0, 0, 0, 0], 3, 0, 2) == None",
                "solution::dijkstra_shortest_path_dense(&[0, 1, 10, 0, 0, 2, 0, 0, 0], 3, 0, 2) == Some(3)",
                "solution::dijkstra_shortest_path_dense(&[0, 2, 0, 6, 2, 0, 3, 8, 0, 3, 0, 1, 6, 8, 1, 0], 4, 0, 3) == Some(6)",
                "solution::dijkstra_shortest_path_dense(&[0, 1, 0, 0], 2, 1, 0) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "dijkstra_shortest_path_dense",
                "  loop-iter = λ now. (now.iter ≤ now.args.n) × (length now.dist ≡ now.args.n) × (length now.used ≡ now.args.n)\n"
                "    × (get_or now.dist now.args.src 0 ≡ 0)\n"
                "    × ((k : ℕ) → k < now.args.n → get_or now.dist k 0 ≤ now.inf);\n"
                "  loop-iter-measure = λ now. now.args.n - now.iter;\n"
                "  loop-v = λ now. (now.v ≤ now.args.n) × (now.best_u ≤ now.args.n);\n"
                "  loop-v-measure = λ now. now.args.n - now.v;\n"
                "  loop-to = λ now. (now.to ≤ now.args.n) × (length now.dist ≡ now.args.n) × (length now.used ≡ now.args.n)\n"
                "    × (get_or now.dist now.args.src 0 ≡ 0)\n"
                "    × ((k : ℕ) → k < now.args.n → get_or now.dist k 0 ≤ now.inf);\n"
                "  loop-to-measure = λ now. now.args.n - now.to;",
            ),
            category="graphs",
        )
    )

    # 90. bellman_ford_shortest
    problems.append(
        _h(
            90,
            "bellman_ford_shortest",
            "Bellman-Ford Shortest Path (With Negative Cycle Detection)",
            "Given directed weighted `edges` `(u, v, w)` (`n <= 64`, `len <= 256`, `u < n`, `v < n`, `-10_000 <= w <= 10_000`), `src < n`, `dst < n`, return `Some(dist)` or `None` if unreachable or if a reachable negative cycle exists.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn bellman_ford_shortest(n: usize, edges: &[(usize, usize, i64)], src: usize, dst: usize) -> Option<i64>
    requires shapes { (1 ≤ n) × (n ≤ 64) × (length edges.now ≤ 256) × (src < n) × (dst < n) }
    requires valid_edges { (i : ℕ) → i < length edges.now → ((get_or edges.now i (0, 0, pos 0)).0 < n) × ((get_or edges.now i (0, 0, pos 0)).1 < n) }
    ensures { (v : ℤ) → result ≡ Some v → v <ℤ pos 1000000000000 }""",
            """{
    let inf: i64 = 1_000_000_000_000;
    let mut dist = vec![inf; n];
    dist[src] = 0;
    let mut round: usize = 0;
    while round + 1 < n {
        let mut ei: usize = 0;
        while ei < edges.len() {
            let (u, v, w) = edges[ei];
            if dist[u] < inf {
                let cand = dist[u].wrapping_add(w);
                if cand < dist[v] {
                    dist[v] = cand;
                }
            }
            ei += 1;
        }
        round += 1;
    }
    // Detect negative cycle
    let mut ci: usize = 0;
    while ci < edges.len() {
        let (u, v, w) = edges[ci];
        if dist[u] < inf && dist[u].wrapping_add(w) < dist[v] {
            return None;
        }
        ci += 1;
    }
    if dist[dst] >= inf {
        None
    } else {
        Some(dist[dst])
    }
}""",
            [
                "solution::bellman_ford_shortest(1, &[], 0, 0) == Some(0)",
                "solution::bellman_ford_shortest(3, &[(0, 1, 5), (1, 2, -2), (0, 2, 4)], 0, 2) == Some(3)",
                "solution::bellman_ford_shortest(3, &[(0, 1, 1), (1, 2, -3), (2, 1, 1)], 0, 2) == None",
                "solution::bellman_ford_shortest(3, &[(0, 1, 2)], 0, 2) == None",
                "solution::bellman_ford_shortest(4, &[(0, 1, 4), (0, 2, 5), (2, 1, -3), (1, 3, 2)], 0, 3) == Some(4)",
                "solution::bellman_ford_shortest(2, &[(0, 1, -5)], 0, 1) == Some(-5)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "bellman_ford_shortest",
                "  loop-round = λ now. (now.round + 1 ≤ now.args.n) × (length now.dist ≡ now.args.n);\n"
                "  loop-round-measure = λ now. now.args.n - now.round;\n"
                "  loop-ei = λ now. (now.ei ≤ length now.edges.now) × (length now.dist ≡ now.args.n);\n"
                "  loop-ei-measure = λ now. length now.edges - now.ei;\n"
                "  loop-ci = λ now. now.ci ≤ length now.edges.now;\n"
                "  loop-ci-measure = λ now. length now.edges - now.ci;",
            ),
            category="graphs",
        )
    )

    # 91. topological_sort_check
    problems.append(
        _h(
            91,
            "topological_sort_check",
            "Course Schedule (DAG / Topological Order Check)",
            "Given `n` vertices (`n <= 128`) and directed edges `(u, v)` (`u < n`, `v < n`, `len <= 512`), return `true` iff the graph is a DAG (has a valid topological ordering).",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn topological_sort_check(n: usize, edges: &[(usize, usize)]) -> bool
    requires shapes { (n ≤ 128) × (length edges.now ≤ 512) }
    requires valid_edges { (i : ℕ) → i < length edges.now → ((get_or edges.now i (0, 0)).0 < n) × ((get_or edges.now i (0, 0)).1 < n) }
    ensures { n ≡ 0 → result ≡ true }""",
            """{
    if n == 0 {
        return true;
    }
    let mut indeg = vec![0usize; n];
    let mut ei: usize = 0;
    while ei < edges.len() {
        let (_u, v) = edges[ei];
        indeg[v] += 1;
        ei += 1;
    }
    let mut queue: Vec<usize> = Vec::new();
    let mut u: usize = 0;
    while u < n {
        if indeg[u] == 0 {
            queue.push(u);
        }
        u += 1;
    }
    let mut head: usize = 0;
    while head < queue.len() && head < n {
        let cur = queue[head];
        head += 1;
        let mut k: usize = 0;
        while k < edges.len() {
            let (from, to) = edges[k];
            if from == cur && indeg[to] > 0 {
                indeg[to] -= 1;
                if indeg[to] == 0 {
                    queue.push(to);
                }
            }
            k += 1;
        }
    }
    head == n
}""",
            [
                "solution::topological_sort_check(0, &[])",
                "solution::topological_sort_check(2, &[(0, 1)])",
                "!solution::topological_sort_check(2, &[(0, 1), (1, 0)])",
                "solution::topological_sort_check(4, &[(0, 1), (0, 2), (1, 3), (2, 3)])",
                "!solution::topological_sort_check(3, &[(0, 1), (1, 2), (2, 0)])",
                "!solution::topological_sort_check(1, &[(0, 0)])",
                "solution::topological_sort_check(4, &[])",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "topological_sort_check",
                "  loop-ei = λ now. (now.ei ≤ length now.edges.now) × (length now.indeg ≡ now.args.n)\n"
                "    × ((idx : ℕ) → idx < now.args.n → get_or now.indeg idx 0 ≤ now.ei);\n"
                "  loop-ei-measure = λ now. length now.edges - now.ei;\n"
                "  loop-u = λ now. (now.u ≤ now.args.n) × (length now.queue ≤ now.u);\n"
                "  loop-u-measure = λ now. now.args.n - now.u;\n"
                "  loop-head = λ now. (now.head ≤ now.args.n) × (length now.indeg ≡ now.args.n);\n"
                "  loop-head-measure = λ now. now.args.n - now.head;\n"
                "  loop-k = λ now. (now.k ≤ length now.edges.now) × (length now.indeg ≡ now.args.n);\n"
                "  loop-k-measure = λ now. length now.edges - now.k;",
            ),
            category="graphs",
        )
    )

    # 92. union_find_components
    problems.append(
        _h(
            92,
            "union_find_components",
            "Connected Components via Disjoint-Set Union",
            "Given `n` vertices (`n <= 256`) and undirected `edges` `(u, v)` (`u < n`, `v < n`, `len <= 1024`), return the number of connected components.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn union_find_components(n: usize, edges: &[(usize, usize)]) -> usize
    requires shapes { (n ≤ 256) × (length edges.now ≤ 1024) }
    requires valid_edges { (i : ℕ) → i < length edges.now → ((get_or edges.now i (0, 0)).0 < n) × ((get_or edges.now i (0, 0)).1 < n) }
    ensures { result ≤ n }""",
            """{
    let mut parent = vec![0usize; n];
    let mut i: usize = 0;
    while i < n {
        parent[i] = i;
        i += 1;
    }
    let mut comps = n;
    let mut ei: usize = 0;
    while ei < edges.len() {
        let (a, b) = edges[ei];
        let mut ra = a;
        let mut step_a: usize = 0;
        while parent[ra] != ra && step_a < n {
            ra = parent[ra];
            step_a += 1;
        }
        let mut rb = b;
        let mut step_b: usize = 0;
        while parent[rb] != rb && step_b < n {
            rb = parent[rb];
            step_b += 1;
        }
        if ra != rb {
            parent[ra] = rb;
            if comps > 0 {
                comps -= 1;
            }
        }
        ei += 1;
    }
    comps
}""",
            [
                "solution::union_find_components(0, &[]) == 0",
                "solution::union_find_components(5, &[]) == 5",
                "solution::union_find_components(5, &[(0, 1), (1, 2), (3, 4)]) == 2",
                "solution::union_find_components(5, &[(0, 1), (1, 2), (2, 3), (3, 4)]) == 1",
                "solution::union_find_components(4, &[(0, 1), (1, 2), (2, 0)]) == 2",
                "solution::union_find_components(3, &[(0, 0), (1, 1)]) == 3",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "union_find_components",
                "  loop-i = λ now. (now.i ≤ now.args.n) × (length now.parent ≡ now.args.n)\n"
                "    × ((idx : ℕ) → idx < now.args.n → get_or now.parent idx 0 < now.args.n);\n"
                "  loop-i-measure = λ now. now.args.n - now.i;\n"
                "  loop-ei = λ now. (now.ei ≤ length now.edges.now) × (now.comps ≤ now.args.n) × (length now.parent ≡ now.args.n)\n"
                "    × ((idx : ℕ) → idx < now.args.n → get_or now.parent idx 0 < now.args.n);\n"
                "  loop-ei-measure = λ now. length now.edges - now.ei;\n"
                "  loop-parent = λ now. (now.ra < now.args.n) × (now.step_a ≤ now.args.n) × (length now.parent ≡ now.args.n);\n"
                "  loop-parent-measure = λ now. now.args.n - now.step_a;\n"
                "  loop-parent-2 = λ now. (now.rb < now.args.n) × (now.step_b ≤ now.args.n) × (length now.parent ≡ now.args.n);\n"
                "  loop-parent-2-measure = λ now. now.args.n - now.step_b;",
            ),
            category="graphs",
        )
    )

    # 93. kruskal_mst_weight
    problems.append(
        _h(
            93,
            "kruskal_mst_weight",
            "Kruskal Minimum Spanning Tree Total Weight",
            "Given `n` vertices (`1 <= n <= 64`) and undirected weighted `edges` `(u, v, w)` (`len <= 256`, `u < n`, `v < n`, `w <= 1_000_000`), return `Some(total_weight)` of an MST, or `None` if the graph is disconnected.",
            """#![targets("x86_64-linux")]
ghost { from native.List use get_or };

#[total]
pub fn kruskal_mst_weight(n: usize, edges: &[(usize, usize, u64)]) -> Option<u64>
    requires shapes { (1 ≤ n) × (n ≤ 64) × (length edges.now ≤ 256) }
    requires valid_edges { (i : ℕ) → i < length edges.now → ((get_or edges.now i (0, 0, 0)).0 < n) × ((get_or edges.now i (0, 0, 0)).1 < n) × ((get_or edges.now i (0, 0, 0)).2 ≤ 1000000) }
    ensures { n ≡ 1 → result ≡ Some 0 }""",
            """{
    if n == 1 {
        return Some(0);
    }
    let m = edges.len();
    if m == 0 {
        return None;
    }
    let mut sorted: Vec<(usize, usize, u64)> = Vec::with_capacity(m);
    let mut idx: usize = 0;
    while idx < m {
        sorted.push(edges[idx]);
        idx += 1;
    }
    let mut i: usize = 1;
    while i < m {
        let key = sorted[i];
        let mut j = i;
        while j > 0 && sorted[j - 1].2 > key.2 {
            sorted[j] = sorted[j - 1];
            j -= 1;
        }
        sorted[j] = key;
        i += 1;
    }
    let mut parent = vec![0usize; n];
    let mut p: usize = 0;
    while p < n {
        parent[p] = p;
        p += 1;
    }
    let mut used: usize = 0;
    let mut total: u64 = 0;
    let mut k: usize = 0;
    while k < m && used + 1 < n {
        let (u, v, w) = sorted[k];
        let mut ru = u;
        let mut su: usize = 0;
        'find_u: while parent[ru] != ru && su < n {
            ru = parent[ru];
            su += 1;
        }
        let mut rv = v;
        let mut sv: usize = 0;
        'find_v: while parent[rv] != rv && sv < n {
            rv = parent[rv];
            sv += 1;
        }
        if ru != rv {
            parent[ru] = rv;
            total += w;
            used += 1;
        }
        k += 1;
    }
    if used + 1 == n {
        Some(total)
    } else {
        None
    }
}""",
            [
                "solution::kruskal_mst_weight(1, &[]) == Some(0)",
                "solution::kruskal_mst_weight(3, &[(0, 1, 1), (1, 2, 2), (0, 2, 10)]) == Some(3)",
                "solution::kruskal_mst_weight(4, &[(0, 1, 10), (0, 2, 6), (0, 3, 5), (1, 3, 15), (2, 3, 4)]) == Some(19)",
                "solution::kruskal_mst_weight(3, &[(0, 1, 5)]) == None",
                "solution::kruskal_mst_weight(4, &[(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]) == Some(3)",
                "solution::kruskal_mst_weight(2, &[(0, 1, 7), (0, 1, 3)]) == Some(3)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "kruskal_mst_weight",
                "  loop-idx = λ now. (now.idx ≤ now.m) × (length now.sorted ≡ now.idx)\n"
                "    × ((q : ℕ) → q < now.idx → ((get_or now.sorted q (0, 0, 0)).0 < now.args.n) × ((get_or now.sorted q (0, 0, 0)).1 < now.args.n) × ((get_or now.sorted q (0, 0, 0)).2 ≤ 1000000));\n"
                "  loop-idx-measure = λ now. now.m - now.idx;\n"
                "  loop-i = λ now. (1 ≤ now.i) × (now.i ≤ now.m) × (length now.sorted ≡ now.m)\n"
                "    × ((q : ℕ) → q < now.m → ((get_or now.sorted q (0, 0, 0)).0 < now.args.n) × ((get_or now.sorted q (0, 0, 0)).1 < now.args.n) × ((get_or now.sorted q (0, 0, 0)).2 ≤ 1000000));\n"
                "  loop-i-measure = λ now. now.m - now.i;\n"
                "  loop-j = λ now. (now.j ≤ now.i) × (length now.sorted ≡ now.m)\n"
                "    × ((q : ℕ) → q < now.m → ((get_or now.sorted q (0, 0, 0)).0 < now.args.n) × ((get_or now.sorted q (0, 0, 0)).1 < now.args.n) × ((get_or now.sorted q (0, 0, 0)).2 ≤ 1000000));\n"
                "  loop-j-measure = λ now. now.j;\n"
                "  loop-p = λ now. (now.p ≤ now.args.n) × (length now.parent ≡ now.args.n)\n"
                "    × ((q : ℕ) → q < now.args.n → get_or now.parent q 0 < now.args.n);\n"
                "  loop-p-measure = λ now. now.args.n - now.p;\n"
                "  loop-k = λ now. (now.k ≤ now.m) × (now.used < now.args.n) × (now.total ≤ now.used * 1000000) × (length now.parent ≡ now.args.n)\n"
                "    × ((q : ℕ) → q < now.args.n → get_or now.parent q 0 < now.args.n);\n"
                "  loop-k-measure = λ now. now.m - now.k;\n"
                "  find_u = λ now. (now.ru < now.args.n) × (now.su ≤ now.args.n) × (length now.parent ≡ now.args.n);\n"
                "  find_u-measure = λ now. now.args.n - now.su;\n"
                "  find_v = λ now. (now.rv < now.args.n) × (now.sv ≤ now.args.n) × (length now.parent ≡ now.args.n);\n"
                "  find_v-measure = λ now. now.args.n - now.sv;",
            ),
            category="graphs",
        )
    )

    # 94. varint_encode_u64
    problems.append(
        _h(
            94,
            "varint_encode_u64",
            "LEB128 Unsigned Varint Encoder",
            "Encode a `u64` integer `val` into standard unsigned LEB128 varint bytes (7 data bits per byte, MSB continuation flag `0x80` set on all bytes except the last). Returns a `Vec<u8>` of length `1..=10`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn varint_encode_u64(val: u64) -> Vec<u8>
    ensures len_bounds { (1 ≤ length result) × (length result ≤ 10) }""",
            """{
    let mut out: Vec<u8> = Vec::with_capacity(10);
    let mut v = val;
    let mut step: usize = 0;
    while step < 10 {
        let low = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(low);
            break;
        } else {
            out.push(low | 0x80);
        }
        step += 1;
    }
    out
}""",
            [
                "solution::varint_encode_u64(0).as_slice() == &[0x00]",
                "solution::varint_encode_u64(1).as_slice() == &[0x01]",
                "solution::varint_encode_u64(127).as_slice() == &[0x7F]",
                "solution::varint_encode_u64(128).as_slice() == &[0x80, 0x01]",
                "solution::varint_encode_u64(300).as_slice() == &[0xAC, 0x02]",
                "solution::varint_encode_u64(16384).as_slice() == &[0x80, 0x80, 0x01]",
                "solution::varint_encode_u64(u64::MAX).as_slice() == &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "varint_encode_u64",
                "  loop-step = λ now. (now.step ≤ 10) × (length now.out ≡ now.step);\n"
                "  loop-step-measure = λ now. 10 - now.step;",
            ),
            category="systems",
        )
    )

    # 95. varint_decode_u64
    problems.append(
        _h(
            95,
            "varint_decode_u64",
            "LEB128 Unsigned Varint Decoder",
            "Decode one unsigned LEB128 varint from the front of `bytes` (`len <= 64`). Return `Some((value, consumed_bytes))`, or `None` if truncated or overflowing 64 bits.",
            """#![targets("x86_64-linux")]

#[total]
pub fn varint_decode_u64(bytes: &[u8]) -> Option<(u64, usize)>
    requires { length bytes.now ≤ 64 }
    ensures { (v : ℕ) (k : ℕ) → result ≡ Some (v, k) → (1 ≤ k) × (k ≤ 10) × (k ≤ length bytes.now) }""",
            """{
    let mut acc: u64 = 0;
    let mut shift: u32 = 0;
    let mut i: usize = 0;
    while i < bytes.len() && i < 10 {
        let b = bytes[i];
        let chunk = (b & 0x7F) as u64;
        if shift == 63 && chunk > 1 {
            return None;
        }
        acc |= chunk << shift;
        if (b & 0x80) == 0 {
            return Some((acc, i + 1));
        }
        shift += 7;
        i += 1;
    }
    None
}""",
            [
                "solution::varint_decode_u64(&[]) == None",
                "solution::varint_decode_u64(&[0x00]) == Some((0, 1))",
                "solution::varint_decode_u64(&[0x7F]) == Some((127, 1))",
                "solution::varint_decode_u64(&[0x80, 0x01]) == Some((128, 2))",
                "solution::varint_decode_u64(&[0xAC, 0x02, 0x99]) == Some((300, 2))",
                "solution::varint_decode_u64(&[0x80]) == None",
                "solution::varint_decode_u64(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]) == Some((u64::MAX, 10))",
                "solution::varint_decode_u64(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02]) == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "varint_decode_u64",
                "  loop-i = λ now. (now.i ≤ length now.bytes.now) × (now.i ≤ 10) × (now.shift ≡ now.i * 7);\n"
                "  loop-i-measure = λ now. 10 - now.i;",
            ),
            category="systems",
        )
    )

    # 96. hex_encode_bytes
    problems.append(
        _h(
            96,
            "hex_encode_bytes",
            "Lowercase Hexadecimal Byte Encoder",
            "Encode each byte of `bytes` (`len <= 512`) into two lowercase ASCII hex digits (`'0'..'9'`, `'a'..'f'`). Returns a `Vec<u8>` of length `2 * bytes.len()`.",
            """#![targets("x86_64-linux")]

#[total]
pub fn hex_encode_bytes(bytes: &[u8]) -> Vec<u8>
    requires { length bytes.now ≤ 512 }
    ensures { length result ≡ 2 * length bytes.now }""",
            """{
    let n = bytes.len();
    let mut out: Vec<u8> = Vec::with_capacity(2 * n);
    let mut i: usize = 0;
    while i < n {
        let b = bytes[i];
        let hi = b >> 4;
        let lo = b & 0x0F;
        let c_hi = if hi < 10 { b'0' + hi } else { b'a' + (hi - 10) };
        let c_lo = if lo < 10 { b'0' + lo } else { b'a' + (lo - 10) };
        out.push(c_hi);
        out.push(c_lo);
        i += 1;
    }
    out
}""",
            [
                "solution::hex_encode_bytes(b\"\").as_slice() == b\"\"",
                "solution::hex_encode_bytes(&[0x00]).as_slice() == b\"00\"",
                "solution::hex_encode_bytes(&[0xFF]).as_slice() == b\"ff\"",
                "solution::hex_encode_bytes(&[0xDE, 0xAD, 0xBE, 0xEF]).as_slice() == b\"deadbeef\"",
                "solution::hex_encode_bytes(&[0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF]).as_slice() == b\"0123456789abcdef\"",
                "solution::hex_encode_bytes(b\"Hi\").as_slice() == b\"4869\"",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "hex_encode_bytes",
                "  loop-i = λ now. (now.i ≤ now.n) × (length now.out ≡ 2 * now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            ),
            category="systems",
        )
    )

    # 97. hex_decode_bytes
    problems.append(
        _h(
            97,
            "hex_decode_bytes",
            "Hexadecimal Byte Decoder",
            "Decode an ASCII hex byte slice `hex` (`len <= 1024`, accepting `0-9`, `a-f`, `A-F`) into `Some(Vec<u8>)` of length `hex.len() / 2`, or `None` if odd-length or invalid.",
            """#![targets("x86_64-linux")]

#[total]
pub fn hex_decode_bytes(hex: &[u8]) -> Option<Vec<u8>>
    requires { length hex.now ≤ 1024 }
    ensures { (out : List ℕ) → result ≡ Some out → 2 * length out ≡ length hex.now }""",
            """{
    let n = hex.len();
    if n % 2 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::with_capacity(n / 2);
    let mut i: usize = 0;
    while i < n {
        let a = hex[i];
        let b = hex[i + 1];
        let hi = if a >= b'0' && a <= b'9' {
            a - b'0'
        } else if a >= b'a' && a <= b'f' {
            a - b'a' + 10
        } else if a >= b'A' && a <= b'F' {
            a - b'A' + 10
        } else {
            return None;
        };
        let lo = if b >= b'0' && b <= b'9' {
            b - b'0'
        } else if b >= b'a' && b <= b'f' {
            b - b'a' + 10
        } else if b >= b'A' && b <= b'F' {
            b - b'A' + 10
        } else {
            return None;
        };
        out.push((hi << 4) | lo);
        i += 2;
    }
    Some(out)
}""",
            [
                "solution::hex_decode_bytes(b\"\") == Some(Vec::new())",
                "solution::hex_decode_bytes(b\"0\") == None",
                "solution::hex_decode_bytes(b\"deadbeef\").unwrap().as_slice() == &[0xDE, 0xAD, 0xBE, 0xEF]",
                "solution::hex_decode_bytes(b\"DEADBEEF\").unwrap().as_slice() == &[0xDE, 0xAD, 0xBE, 0xEF]",
                "solution::hex_decode_bytes(b\"00ff1a\").unwrap().as_slice() == &[0x00, 0xFF, 0x1A]",
                "solution::hex_decode_bytes(b\"zz\") == None",
                "solution::hex_decode_bytes(b\"1g\") == None",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "hex_decode_bytes",
                "  loop-i = λ now. (now.i ≤ now.n) × (now.i % 2 ≡ 0) × (2 * length now.out ≡ now.i);\n"
                "  loop-i-measure = λ now. now.n - now.i;",
            ),
            category="systems",
        )
    )

    # 98. crc8_checksum
    problems.append(
        _h(
            98,
            "crc8_checksum",
            "CRC-8 Checksum (Polynomial 0x07)",
            "Compute the standard CRC-8 checksum over `bytes` (`len <= 1024`) with initial value `0x00`, polynomial `0x07`, MSB-first, no final XOR.",
            """#![targets("x86_64-linux")]

#[total]
pub fn crc8_checksum(bytes: &[u8]) -> u8
    requires { length bytes.now ≤ 1024 }
    ensures { result < 256 }""",
            """{
    let mut crc: u8 = 0;
    let mut i: usize = 0;
    while i < bytes.len() {
        crc ^= bytes[i];
        let mut bit: u8 = 0;
        while bit < 8 {
            if (crc & 0x80) != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        i += 1;
    }
    crc
}""",
            [
                "solution::crc8_checksum(b\"\") == 0x00",
                "solution::crc8_checksum(&[0x00]) == 0x00",
                "solution::crc8_checksum(&[0x01]) == 0x07",
                "solution::crc8_checksum(&[0x02]) == 0x0E",
                "solution::crc8_checksum(b\"123456789\") == 0xF4",
                "solution::crc8_checksum(b\"ABC\") == 0x52",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "crc8_checksum",
                "  loop-i = λ now. now.i ≤ length now.bytes.now;\n"
                "  loop-i-measure = λ now. length now.bytes - now.i;\n"
                "  loop-bit = λ now. now.bit ≤ 8;\n"
                "  loop-bit-measure = λ now. 8 - now.bit;",
            ),
            category="systems",
        )
    )

    # 99. ring_buffer_sim
    problems.append(
        _h(
            99,
            "ring_buffer_sim",
            "Bounded Ring Buffer Simulator",
            "Simulate a fixed-capacity FIFO ring buffer (`1 <= cap <= 256`) on `ops` (`len <= 512`): `(0, x)` pushes `x` (dropping `x` if full), `(1, _)` pops the oldest item and appends it to output `Vec<u64>` (no-op if empty).",
            """#![targets("x86_64-linux")]

#[total]
pub fn ring_buffer_sim(cap: usize, ops: &[(u8, u64)]) -> Vec<u64>
    requires { (1 ≤ cap) × (cap ≤ 256) × (length ops.now ≤ 512) }
    ensures { length result ≤ length ops.now }""",
            """{
    let mut buf = vec![0u64; cap];
    let mut head: usize = 0;
    let mut tail: usize = 0;
    let mut count: usize = 0;
    let mut popped: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < ops.len() {
        let (tag, val) = ops[i];
        if tag == 0 {
            if count < cap {
                buf[tail] = val;
                tail = (tail + 1) % cap;
                count += 1;
            }
        } else if tag == 1 {
            if count > 0 {
                popped.push(buf[head]);
                head = (head + 1) % cap;
                count -= 1;
            }
        }
        i += 1;
    }
    popped
}""",
            [
                "solution::ring_buffer_sim(3, &[]).as_slice() == &[]",
                "solution::ring_buffer_sim(2, &[(0, 10), (0, 20), (0, 30), (1, 0), (1, 0), (1, 0)]).as_slice() == &[10, 20]",
                "solution::ring_buffer_sim(2, &[(0, 1), (1, 0), (0, 2), (0, 3), (1, 0), (0, 4), (1, 0), (1, 0)]).as_slice() == &[1, 2, 3, 4]",
                "solution::ring_buffer_sim(1, &[(1, 0), (0, 7), (0, 8), (1, 0)]).as_slice() == &[7]",
                "solution::ring_buffer_sim(4, &[(0, 5), (0, 6), (1, 0)]).as_slice() == &[5]",
                "solution::ring_buffer_sim(3, &[(1, 0), (1, 0)]).as_slice() == &[]",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "ring_buffer_sim",
                "  loop-i = λ now. (now.i ≤ length now.ops.now) × (now.head < now.args.cap) × (now.tail < now.args.cap) × (now.count ≤ now.args.cap) × (length now.buf ≡ now.args.cap) × (length now.popped ≤ now.i);\n"
                "  loop-i-measure = λ now. length now.ops - now.i;",
            ),
            category="systems",
        )
    )

    # 100. mini_expr_eval
    problems.append(
        _h(
            100,
            "mini_expr_eval",
            "Basic Calculator (Infix +, -, *, / Expression Evaluator)",
            "Evaluate an ASCII arithmetic expression `expr` (`len <= 512`) containing non-negative integers, whitespace, and `+`, `-`, `*`, `/` with standard operator precedence (`*`, `/` before `+`, `-`; integer division truncating toward zero; division by zero or invalid bytes returns `None`). Use wrapping `i64` arithmetic.",
            """#![targets("x86_64-linux")]

#[total]
pub fn mini_expr_eval(expr: &[u8]) -> Option<i64>
    requires { length expr.now ≤ 512 }
    ensures { length expr.now ≡ 0 → result ≡ None }""",
            """{
    let n = expr.len();
    let mut stack: Vec<i64> = Vec::new();
    let mut op: u8 = b'+';
    let mut i: usize = 0;
    let mut saw_any = false;
    while i < n {
        let iter_start = i;
        while i < n && expr[i] == b' ' {
            i += 1;
        }
        if i >= n {
            break;
        }
        if expr[i] < b'0' || expr[i] > b'9' {
            return None;
        }
        let mut num: i64 = (expr[i] - b'0') as i64;
        i += 1;
        while i < n && expr[i] >= b'0' && expr[i] <= b'9' {
            let digit = (expr[i] - b'0') as i64;
            num = num.wrapping_mul(10).wrapping_add(digit);
            i += 1;
        }
        saw_any = true;
        if op == b'+' {
            stack.push(num);
        } else if op == b'-' {
            stack.push(0i64.wrapping_sub(num));
        } else if op == b'*' {
            let Some(prev) = stack.pop() else { return None; };
            stack.push(prev.wrapping_mul(num));
        } else if op == b'/' {
            let Some(prev) = stack.pop() else { return None; };
            if num == 0 || (prev == i64::MIN && num == -1) {
                return None;
            }
            stack.push(prev / num);
        } else {
            return None;
        }
        while i < n && expr[i] == b' ' {
            i += 1;
        }
        if i < n {
            let c = expr[i];
            if c == b'+' || c == b'-' || c == b'*' || c == b'/' {
                op = c;
                i += 1;
                if i >= n {
                    return None;
                }
            } else {
                return None;
            }
        }
    }
    if !saw_any {
        return None;
    }
    let mut total: i64 = 0;
    let mut k: usize = 0;
    while k < stack.len() {
        total = total.wrapping_add(stack[k]);
        k += 1;
    }
    Some(total)
}""",
            [
                "solution::mini_expr_eval(b\"\") == None",
                "solution::mini_expr_eval(b\"   \") == None",
                "solution::mini_expr_eval(b\"3+2*2\") == Some(7)",
                "solution::mini_expr_eval(b\" 3/2 \") == Some(1)",
                "solution::mini_expr_eval(b\" 3+5 / 2 \") == Some(5)",
                "solution::mini_expr_eval(b\"14 - 3*2 + 8/4\") == Some(10)",
                "solution::mini_expr_eval(b\"10 / 0\") == None",
                "solution::mini_expr_eval(b\"5 +\") == None",
                "solution::mini_expr_eval(b\"2 * 3 * 4 - 10 / 2\") == Some(19)",
            ],
            invariants_antt=make_invariants_file(
                "solution",
                "mini_expr_eval",
                "  loop-i = λ now. (now.i ≤ now.n) × (now.n ≡ 0 → now.saw_any ≡ false);\n"
                "  loop-i-measure = λ now. now.n - now.i;\n"
                "  loop-i-2 = λ now. (now.iter_start ≤ now.i) × (now.i ≤ now.n);\n"
                "  loop-i-2-measure = λ now. now.n - now.i;\n"
                "  loop-i-3 = λ now. (now.iter_start < now.i) × (now.i ≤ now.n);\n"
                "  loop-i-3-measure = λ now. now.n - now.i;\n"
                "  loop-i-4 = λ now. (now.iter_start < now.i) × (now.i ≤ now.n);\n"
                "  loop-i-4-measure = λ now. now.n - now.i;\n"
                "  loop-k = λ now. now.k ≤ length now.stack;\n"
                "  loop-k-measure = λ now. length now.stack - now.k;",
            ),
            category="systems",
        )
    )

    assert len(problems) == 25
    return problems
