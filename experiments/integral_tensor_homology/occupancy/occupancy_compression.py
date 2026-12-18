"""Compute bounded-fiber occupancy homology without enumerating the full map.

The domain consists of functions [m] -> [n] whose fibers have size at most
three, ordered lexicographically. Targets are lexicographically ordered
occupancy profiles (nu_0,nu_1,nu_2,nu_3). Multinomial counts determine all
fiber sizes; only the first q functions, where q is the number of profiles,
are generated. The tail-compression theorem then supplies a profile map
with at most 2q source objects and the same integral generated complexes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import islice
from math import factorial, prod
from pathlib import Path

from simplicial_tensors.fiber_compression import finite_fiber_tensor
from simplicial_tensors.rank_shifted import SparseTensor

from ..fiber_experiments import BASE_COMMIT, RUNS, summarize


def _parameters(m, n):
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (m, n)):
        raise TypeError("The domain and target sizes must be integers.")
    if m < 0 or n < 1:
        raise ValueError("Require m >= 0 and n >= 1.")
    if m > 3 * n:
        raise ValueError("There are no functions with all fiber sizes at most three.")
    return m, n


def occupancy_profile_counts(m, n):
    """Return ordered occupancy profiles and their exact multinomial counts."""
    m, n = _parameters(m, n)
    profiles = []
    for nu3 in range(min(n, m // 3) + 1):
        for nu2 in range(min(n - nu3, (m - 3 * nu3) // 2) + 1):
            nu1 = m - 3 * nu3 - 2 * nu2
            nu0 = n - nu1 - nu2 - nu3
            if nu0 >= 0:
                profiles.append((nu0, nu1, nu2, nu3))
    profiles = tuple(sorted(profiles))
    numerator = factorial(n) * factorial(m)
    counts = []
    for profile in profiles:
        denominator = prod(factorial(v) for v in profile) * prod(
            factorial(s) ** profile[s] for s in range(4)
        )
        count, remainder = divmod(numerator, denominator)
        if remainder or count < 1:
            raise AssertionError("The multinomial profile count must be a positive integer.")
        counts.append(count)
    return profiles, tuple(counts)


def _lex_bounded_functions(m, n):
    """Lazily generate admissible function tuples in lexicographic order.

    The depth-first traversal never stores the full list of functions.
    Every explored partial tuple can be extended because m <= 3n and
    the running target counts never exceed three.
    """
    counts = [0] * n
    prefix = []

    def visit():
        if len(prefix) == m:
            yield tuple(prefix)
            return
        for target in range(n):
            if counts[target] == 3:
                continue
            counts[target] += 1
            prefix.append(target)
            yield from visit()
            prefix.pop()
            counts[target] -= 1

    yield from visit()


def compress_occupancy_map(m, n):
    """Return a compressed profile map and enough data to verify its input.

    No complete function list or original label list is formed. Subtracting
    the profile occurrences in the initial q functions from the exact
    profile counts determines which target labels occur later.
    """
    m, n = _parameters(m, n)
    profiles, counts = occupancy_profile_counts(m, n)
    q = len(profiles)
    first_functions = tuple(islice(_lex_bounded_functions(m, n), q))
    if len(first_functions) != q:
        raise AssertionError("Each nonempty profile fiber supplies a source object.")
    lookup = {p: i for i, p in enumerate(profiles)}
    first_labels = []
    for function in first_functions:
        target_sizes = Counter(function)
        sizes = tuple(target_sizes[y] for y in range(n))
        profile = tuple(sizes.count(s) for s in range(4))
        first_labels.append(lookup[profile])
    first_labels = tuple(first_labels)
    prefix_counts = Counter(first_labels)
    tail_counts = tuple(count - prefix_counts[y] for y, count in enumerate(counts))
    if any(count < 0 for count in tail_counts):
        raise AssertionError("The prefix cannot exhaust more than a complete profile fiber.")
    tail_labels = tuple(y for y, count in enumerate(tail_counts) if count)
    compressed = first_labels + tail_labels
    if set(compressed) != set(range(q)) or len(compressed) > 2 * q:
        raise AssertionError("The compressed map must be a surjection with at most 2q objects.")
    return {
        "m": m,
        "n": n,
        "maximum_fiber_size": 3,
        "source_order": "lexicographic admissible function tuples",
        "target_order": "lexicographic occupancy profiles",
        "profiles": profiles,
        "fiber_sizes": counts,
        "source_count": sum(counts),
        "profile_count": q,
        "first_functions": first_functions,
        "first_labels": first_labels,
        "generated_function_count": len(first_functions),
        "tail_fiber_sizes": tail_counts,
        "tail_profile_labels": tail_labels,
        "compressed_labels": compressed,
        "compressed_source_count": len(compressed),
        "generation_method": "multinomial fiber counts and a lazy prefix of q functions",
    }


def build_report(m=13, n=5):
    """Compute the compressed incidence/relation tensors and count vector."""
    metadata = compress_occupancy_map(m, n)
    q = metadata["profile_count"]
    labels = metadata["compressed_labels"]
    counts = metadata["fiber_sizes"]
    report = {
        "base_commit": BASE_COMMIT,
        "coefficient_ring": "ZZ",
        "boundary": "d_0 on integral Moore normalization",
        **metadata,
    }
    for relation in (False, True):
        tensor = finite_fiber_tensor(labels, q, relation=relation)
        report["relation" if relation else "incidence"] = summarize(
            tensor, include_bases=True, prime=2
        )
    vector = SparseTensor(q - 1, (0,), {(i,): count for i, count in enumerate(counts)})
    report["count_vector"] = summarize(vector, include_bases=True, prime=2)
    report["scope"] = (
        "The tail-compression theorem identifies the original incidence and relation "
        "generated complexes with these compressed complexes. The count vector is "
        "a separate tensor and may have different homology."
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=13)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(args.m, args.n)
    output = args.output or RUNS / "compressed" / f"occupancy_{args.m}_{args.n}_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
