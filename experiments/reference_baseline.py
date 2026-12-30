"""21-algorithm canonical reference list and exclusion-rule evaluation on the held-out test split.
Run: python reference_baseline.py
"""
import json
import numpy as np
from calibration_harness import DET, clean, src_of
from llm_generate import load_rows

REFS = {
    "binary_search": "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == x:\n            return mid\n        elif arr[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "linear_search": "def linear_search(arr, x):\n    for i in range(len(arr)):\n        if arr[i] == x:\n            return i\n    return -1\n",
    "bubble_sort": "def bubble_sort(arr):\n    a = list(arr)\n    n = len(a)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n            if a[j] > a[j + 1]:\n                a[j], a[j + 1] = a[j + 1], a[j]\n    return a\n",
    "insertion_sort": "def insertion_sort(arr):\n    a = list(arr)\n    for i in range(1, len(a)):\n        key = a[i]\n        j = i - 1\n        while j >= 0 and a[j] > key:\n            a[j + 1] = a[j]\n            j -= 1\n        a[j + 1] = key\n    return a\n",
    "selection_sort": "def selection_sort(arr):\n    a = list(arr)\n    for i in range(len(a)):\n        m = i\n        for j in range(i + 1, len(a)):\n            if a[j] < a[m]:\n                m = j\n        a[i], a[m] = a[m], a[i]\n    return a\n",
    "gcd": "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
    "is_prime": "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n",
    "sieve": "def sieve(n):\n    if n < 2:\n        return []\n    prime = [True] * (n + 1)\n    prime[0] = prime[1] = False\n    for i in range(2, int(n ** 0.5) + 1):\n        if prime[i]:\n            for j in range(i * i, n + 1, i):\n                prime[j] = False\n    return [i for i, p in enumerate(prime) if p]\n",
    "fib_iter": "def fib_iter(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "fib_rec": "def fib_rec(n):\n    if n <= 1:\n        return n\n    return fib_rec(n - 1) + fib_rec(n - 2)\n",
    "factorial": "def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n",
    "is_palindrome": "def is_palindrome(s):\n    return s == s[::-1]\n",
    "reverse_list": "def reverse_list(arr):\n    res = []\n    for i in range(len(arr) - 1, -1, -1):\n        res.append(arr[i])\n    return res\n",
    "max_element": "def max_element(arr):\n    m = arr[0]\n    for x in arr:\n        if x > m:\n            m = x\n    return m\n",
    "sum_list": "def sum_list(arr):\n    total = 0\n    for x in arr:\n        total += x\n    return total\n",
    "count_freq": "def count_freq(arr):\n    freq = {}\n    for x in arr:\n        freq[x] = freq.get(x, 0) + 1\n    return freq\n",
    "two_sum": "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n",
    "deduplicate": "def deduplicate(arr):\n    seen = set()\n    out = []\n    for x in arr:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
    "flatten": "def flatten(nested):\n    out = []\n    for sub in nested:\n        for x in sub:\n            out.append(x)\n    return out\n",
    "fast_pow": "def fast_pow(base, exp):\n    res = 1\n    while exp > 0:\n        if exp % 2 == 1:\n            res *= base\n        base *= base\n        exp //= 2\n    return res\n",
    "merge_sorted": "def merge_sorted(a, b):\n    i, j, out = 0, 0, []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
}

def max_ref_sim(code, det_name):
    fn = DET[det_name]
    return max(fn(code, ref_code) for ref_code in REFS.values())

def main():
    rows = load_rows()
    recs = [r for r in map(json.loads, open("llm_launder_dataset.jsonl")) if r["split"] == "test" and r["kind"] in ("shallow", "indep")]
    configs = [("dfg_wl_canon", 0.53), ("tok3n_canon", 0.33)]

    print(f"Loaded {len(recs)} test records (shallow + indep) | {len(REFS)} canonical reference algorithms\n")
    for det_name, tau in configs:
        sh_pairs, hd_pairs = [], []
        for r in recs:
            t = rows[r["task_id"]]
            orig = src_of(clean(t["prompt"] + t["canonical_solution"], t["entry_point"]))
            cand = r["clean_code"]
            sim = DET[det_name](orig, cand)
            ref_s = max(max_ref_sim(orig, det_name), max_ref_sim(cand, det_name))
            (sh_pairs if r["kind"] == "shallow" else hd_pairs).append((sim, ref_s))

        base_r = np.mean([s >= tau for s, _ in sh_pairs])
        base_fpr = np.mean([s >= tau for s, _ in hd_pairs])
        print(f"== {det_name} (tau={tau:.2f}) ==")
        print(f"  Baseline (no exclusion):  shallow_recall={base_r:.3f} ({sum(s>=tau for s,_ in sh_pairs)}/{len(sh_pairs)}) | hard_neg_FPR={base_fpr:.3f} ({sum(s>=tau for s,_ in hd_pairs)}/{len(hd_pairs)})")
        for ref_tau in [tau, 0.60, 0.70, 0.80]:
            excl_r = np.mean([(s >= tau and rs < ref_tau) for s, rs in sh_pairs])
            excl_fpr = np.mean([(s >= tau and rs < ref_tau) for s, rs in hd_pairs])
            n_excl_sh = sum(s >= tau and rs >= ref_tau for s, rs in sh_pairs)
            n_excl_hd = sum(s >= tau and rs >= ref_tau for s, rs in hd_pairs)
            print(f"  Exclude if ref_sim>={ref_tau:.2f}: shallow_recall={excl_r:.3f} (-{n_excl_sh}) | hard_neg_FPR={excl_fpr:.3f} (-{n_excl_hd})")
        print()

if __name__ == "__main__":
    main()
