def check_nearby_values(vals, limit):
    # Shallow laundered copy of has_close_elements (while loops + flipped comparison)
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


def verify_prime_wheel(num):
    # Independent 6k +/- 1 wheel primality test (hard negative vs is_prime)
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


def has_close_elements_sorted(numbers: list[float], threshold: float) -> bool:
    # Deep algorithmic rewrite using sorting + adjacent pair scan
    ordered = sorted(numbers)
    for left, right in zip(ordered, ordered[1:]):
        if right - left < threshold:
            return True
    return False


def reverse_words(sentence: str) -> str:
    # Completely unrelated utility function (easy negative)
    parts = sentence.split()
    return " ".join(parts[::-1])
