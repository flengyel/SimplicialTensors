"""Minimum totals for squared block sums on all set partitions."""
import sys
from math import comb


def readings(weights):
    blocks = []

    def visit(i):
        if i == len(weights):
            yield sum(b*b for b in blocks)
            return
        x = weights[i]
        for j in range(len(blocks)):
            blocks[j] += x
            yield from visit(i + 1)
            blocks[j] -= x
        blocks.append(x)
        yield from visit(i + 1)
        blocks.pop()

    yield from visit(0)


def identifying(weights):
    seen = set()
    for value in readings(weights):
        if value in seen:
            return False
        seen.add(value)
    return True


def distinct_subset_sums(weights):
    sums = {0}
    for x in weights:
        shifted = {s + x for s in sums}
        if sums & shifted:
            return False
        sums |= shifted
    return True


def a(n):
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    if n <= 2:
        return n
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4*n + 100))

    def find(prefix, remaining, total):
        lo = prefix[-1] + 1 if prefix else 1
        if remaining == 1:
            return total >= lo and identifying(prefix + (total,))
        hi = (total - remaining*(remaining - 1)//2)//remaining
        for x in range(lo, hi + 1):
            extended = prefix + (x,)
            if distinct_subset_sums(extended) and identifying(extended):
                if find(extended, remaining - 1, total - x):
                    return True
        return False

    # Bell[k] counts the partitions of k labels. The polynomial argument
    # for existence gives an identifying tuple with each weight <= Bell[n]**2.
    bell = [1]
    for k in range(n):
        bell.append(sum(comb(k, j)*bell[j] for j in range(k + 1)))
    upper = n*bell[n]**2
    for total in range(n*(n + 1)//2, upper + 1):
        if find((), n, total):
            return total
    raise AssertionError("The explicit upper bound must contain a witness")


if __name__ == "__main__":
    last = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    print([a(n) for n in range(1, last + 1)])
