def has_close_elements(numbers: list[float], threshold: float) -> bool:
    """Check if any two distinct elements are closer than threshold."""
    for idx in range(len(numbers)):
        for idx2 in range(len(numbers)):
            if idx != idx2:
                distance = abs(numbers[idx] - numbers[idx2])
                if distance < threshold:
                    return True
    return False


def is_prime(n: int) -> bool:
    """Return True if n is a prime number using trial division."""
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def max_subarray_sum(nums: list[int]) -> int:
    """Return the maximum contiguous subarray sum."""
    best = nums[0]
    current = 0
    for x in nums:
        current += x
        if current > best:
            best = current
        if current < 0:
            current = 0
    return best


def count_vowels(text: str) -> int:
    """Count standard English vowels in text."""
    vowels = "aeiouAEIOU"
    total = 0
    for ch in text:
        if ch in vowels:
            total += 1
    return total
