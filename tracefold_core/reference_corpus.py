"""21-Algorithm Canonical Reference Corpus & Built-In Viva Demo Presets."""

from __future__ import annotations

from .canonicalizer import canonicalize_python
from .token_baseline import tok3_jaccard

REFERENCE_ALGORITHMS: dict[str, str] = {
    "binary_search": "def f(a, x):\n l, r = 0, len(a) - 1\n while l <= r:\n  m = (l + r) // 2\n  if a[m] == x: return m\n  if a[m] < x: l = m + 1\n  else: r = m - 1\n return -1",
    "linear_search": "def f(a, x):\n for i, v in enumerate(a):\n  if v == x: return i\n return -1",
    "bubble_sort": "def f(a):\n a = list(a)\n n = len(a)\n for i in range(n):\n  for j in range(0, n - i - 1):\n   if a[j] > a[j + 1]: a[j], a[j + 1] = a[j + 1], a[j]\n return a",
    "insertion_sort": "def f(a):\n a = list(a)\n for i in range(1, len(a)):\n  k = a[i]\n  j = i - 1\n  while j >= 0 and a[j] > k:\n   a[j + 1] = a[j]\n   j -= 1\n  a[j + 1] = k\n return a",
    "selection_sort": "def f(a):\n a = list(a)\n n = len(a)\n for i in range(n):\n  m = i\n  for j in range(i + 1, n):\n   if a[j] < a[m]: m = j\n  a[i], a[m] = a[m], a[i]\n return a",
    "gcd_euclid": "def f(a, b):\n while b:\n  a, b = b, a % b\n return a",
    "is_prime": "def f(n):\n if n < 2: return False\n i = 2\n while i * i <= n:\n  if n % i == 0: return False\n  i += 1\n return True",
    "sieve_primes": "def f(n):\n p = [True] * (n + 1)\n for i in range(2, int(n ** 0.5) + 1):\n  if p[i]:\n   for j in range(i * i, n + 1, i): p[j] = False\n return [i for i in range(2, n + 1) if p[i]]",
    "fib_iter": "def f(n):\n a, b = 0, 1\n for _ in range(n): a, b = b, a + b\n return a",
    "fib_rec": "def f(n):\n if n <= 1: return n\n return f(n - 1) + f(n - 2)",
    "factorial_iter": "def f(n):\n r = 1\n for i in range(2, n + 1): r *= i\n return r",
    "palindrome": "def f(s):\n return s == s[::-1]",
    "reverse_list": "def f(a):\n l, r = 0, len(a) - 1\n a = list(a)\n while l < r:\n  a[l], a[r] = a[r], a[l]\n  l += 1\n  r -= 1\n return a",
    "max_element": "def f(a):\n m = a[0]\n for x in a[1:]:\n  if x > m: m = x\n return m",
    "list_sum": "def f(a):\n s = 0\n for x in a: s += x\n return s",
    "freq_count": "def f(a):\n d = {}\n for x in a: d[x] = d.get(x, 0) + 1\n return d",
    "two_sum": "def f(a, t):\n seen = {}\n for i, x in enumerate(a):\n  if t - x in seen: return [seen[t - x], i]\n  seen[x] = i\n return []",
    "dedup_order": "def f(a):\n seen, out = set(), []\n for x in a:\n  if x not in seen:\n   seen.add(x)\n   out.append(x)\n return out",
    "flatten_2d": "def f(m):\n out = []\n for r in m:\n  for x in r: out.append(x)\n return out",
    "fast_pow": "def f(b, e):\n r = 1\n while e > 0:\n  if e % 2 == 1: r *= b\n  b *= b\n  e //= 2\n return r",
    "merge_sorted": "def f(a, b):\n i = j = 0\n out = []\n while i < len(a) and j < len(b):\n  if a[i] <= b[j]:\n   out.append(a[i])\n   i += 1\n  else:\n   out.append(b[j])\n   j += 1\n return out + a[i:] + b[j:]",
}


def max_reference_similarity(canon_code: str) -> tuple[str, float]:
    """Advisory check against 21 textbook algorithm templates (never used as an exclusion gate)."""
    best_name, best_score = "none", 0.0
    for name, ref_src in REFERENCE_ALGORITHMS.items():
        ref_canon = canonicalize_python(ref_src, apply_v1=True)
        sc = tok3_jaccard(canon_code, ref_canon)
        if sc > best_score:
            best_score = sc
            best_name = name
    return best_name, best_score


DEMO_PRESETS: dict[str, dict[str, str]] = {
    "1. Shallow Laundering Copy (Expected: High-Confidence Derivation)": {
        "description": (
            "Suspect code renames variables, converts `for ... range(len(...))` into nested `while` loops, "
            "flips `distance < threshold` to `limit > abs(...)`, and uses `+=`. "
            "TraceFold v1 canonicalization recovers both functions cleanly."
        ),
        "src": """def has_close_elements(numbers: list[float], threshold: float) -> bool:
    for idx in range(len(numbers)):
        for idx2 in range(len(numbers)):
            if idx != idx2:
                distance = abs(numbers[idx] - numbers[idx2])
                if distance < threshold:
                    return True
    return False
""",
        "sus": """def check_nearby_values(vals, limit):
    i = 0
    while i < len(vals):
        j = 0
        while j < len(vals):
            if i != j:
                if limit > abs(vals[i] - vals[j]):
                    return True
            j += 1
        i += 1
    return False
""",
    },
    "2. Algorithmic Hard Negative: Primality Test (Expected: Convergence Ambiguity Band)": {
        "description": (
            "Two genuinely independent primality algorithms—basic trial division (`is_prime`) vs. "
            "6k +/- 1 wheel optimization (`check_prime`). Shared guard boilerplate triggers the "
            "33%–57% hard-negative convergence band instead of a false accusation."
        ),
        "src": """def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True
""",
        "sus": """def check_prime(num):
    if num < 2:
        return False
    if num < 4:
        return True
    if num % 2 == 0 or num % 3 == 0:
        return False
    k = 5
    while k * k <= num:
        if num % k == 0 or num % (k + 2) == 0:
            return False
        k += 6
    return True
""",
    },
    "3. Deep Algorithmic Substitution (Expected: Low Provenance Overlap)": {
        "description": (
            "Replaces O(n^2) nested index loops with O(n log n) sorting + adjacent pair scan "
            "(`zip(ordered, ordered[1:])`), illustrating the deep algorithmic evasion boundary."
        ),
        "src": """def has_close_elements(numbers: list[float], threshold: float) -> bool:
    for idx in range(len(numbers)):
        for idx2 in range(len(numbers)):
            if idx != idx2:
                distance = abs(numbers[idx] - numbers[idx2])
                if distance < threshold:
                    return True
    return False
""",
        "sus": """def has_close_elements_sorted(numbers: list[float], threshold: float) -> bool:
    ordered = sorted(numbers)
    for left, right in zip(ordered, ordered[1:]):
        if right - left < threshold:
            return True
    return False
""",
    },
}
