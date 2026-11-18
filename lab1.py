import math
import time


def count_naive(a, b, c):
    ans = 0
    for y in range(b):
        val = 1 % b
        for _ in range(y):
            val = (val * a) % b
        if val == c:
            ans += 1
    return ans


def count_fastpow(a, b, c):
    ans = 0
    for y in range(b):
        if pow(a, y, b) == c:
            ans += 1
    return ans


def count_iter(a, b, c):
    ans = 0
    cur = 1 % b
    for _ in range(b):
        if cur == c:
            ans += 1
        cur = (cur * a) % b
    return ans


def get_neighbors(a, b, c):
    return [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
        ("b+1", (a, b + 1, c)),
        ("b-1", (a, b - 1, c)),
    ]


def calc_s(p, p2, n1, n2):
    a, b, c = p
    a2, b2, c2 = p2
    den = max(abs(a2 - a) / max(a, 1), abs(b2 - b) / b, abs(c2 - c) / max(c, 1))
    # забыта регуляризация при n1 == 0
    return (abs(n2 - n1) / n1) / den


def main():
    for a, b, c in [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]:
        print(a, b, c, count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c))

    for b in [100, 300, 1000, 3000, 10000]:
        t0 = time.perf_counter()
        count_naive(2, b, 1)
        tn = time.perf_counter() - t0
        t0 = time.perf_counter()
        count_iter(2, b, 1)
        ti = time.perf_counter() - t0
        print(b, tn, ti)


if __name__ == "__main__":
    main()
