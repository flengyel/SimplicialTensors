"""Finite checks of the fiber geometry of OEIS A289587.

Enumerate the defining permutation objects, construct the singleton-deletion
map, and compare its observed fibers with independent coefficient recurrences.
The generic linear algebra comes from ``simplicial_tensors.tensor_geometry``.
This is an exhaustive finite experiment, not an algorithm for tensor prices
on arbitrary tensors. See ``docs/experiments/fiber_enumeration_geometry.md``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
from math import comb, factorial, isclose, lcm, prod
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

from simplicial_tensors.tensor_geometry import (
    diagonal_local_price,
    diagonal_smith_invariants,
    fiber_averaging_projection,
    fiber_euclidean_price,
    fiber_gram,
    fiber_histogram,
    fiber_moment,
    fiber_relation_tensor,
    fiber_sizes,
    flattening_ranks,
    incidence_matrix,
    p_adic_valuation,
)


Permutation = tuple[int, ...]
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments/results/fiber_enumeration_geometry/runs/latest"
)
OEIS_PREFIX = (
    1, 1, 1, 3, 6, 18, 47, 139, 405, 1225, 3740, 11602, 36357,
)
MESH_174 = frozenset({(0, 1), (0, 2), (1, 0), (1, 2), (2, 1)})
MESH_234 = frozenset((j, i) for i, j in MESH_174)


def _require(condition: bool, message: str) -> None:
    """Keep experiment checks active even when Python is run with ``-O``."""
    if not condition:
        raise AssertionError(message)


def direct_sum(parts: Iterable[Permutation]) -> Permutation:
    result: list[int] = []
    for part in parts:
        offset = len(result)
        result.extend(value + offset for value in part)
    return tuple(result)


def sum_components(permutation: Permutation) -> tuple[Permutation, ...]:
    """The unique direct-sum components, standardized separately."""
    components = []
    start = maximum = 0
    for index, value in enumerate(permutation, start=1):
        maximum = max(maximum, value)
        if maximum == index:
            components.append(tuple(v - start for v in permutation[start:index]))
            start = index
    return tuple(components)


def has_linked_lr_maximum(permutation: Permutation) -> bool:
    """An LR maximum followed immediately by the next larger value."""
    maximum = 0
    for index, value in enumerate(permutation):
        if value > maximum:
            if index + 1 < len(permutation) and permutation[index + 1] == value + 1:
                return True
            maximum = value
    return False


def avoids_321(permutation: Permutation) -> bool:
    """Raw classical-pattern check used independently of the generator."""
    return not any(
        any(left > value for left in permutation[:index])
        and any(right < value for right in permutation[index + 1 :])
        for index, value in enumerate(permutation)
    )


def contains_mesh_12(
    permutation: Permutation, shaded_boxes: frozenset[tuple[int, int]] = MESH_174
) -> bool:
    """Use the open rectangles in the definition of a length-two mesh pattern."""
    n = len(permutation)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = permutation[i], permutation[j]
            if a >= b:
                continue
            position_intervals = ((-1, i), (i, j), (j, n))
            value_intervals = ((0, a), (a, b), (b, n + 1))
            occupied = False
            for column, row in shaded_boxes:
                left, right = position_intervals[column]
                bottom, top = value_intervals[row]
                if any(bottom < permutation[k] < top for k in range(left + 1, right)):
                    occupied = True
                    break
            if not occupied:
                return True
    return False


def av321_levels(max_n: int) -> tuple[tuple[Permutation, ...], ...]:
    """Insert the new maximum precisely before an increasing suffix.

    A new 321 involving that maximum exists exactly when its following suffix
    has a descent. Removing the maximum is the inverse of this construction.
    """
    levels: list[tuple[Permutation, ...]] = [((),)]
    for n in range(1, max_n + 1):
        current = []
        for previous in levels[-1]:
            first_allowed = 0
            for i in range(len(previous) - 1):
                if previous[i] > previous[i + 1]:
                    first_allowed = i + 1
            current.extend(
                previous[:i] + (n,) + previous[i:]
                for i in range(first_allowed, len(previous) + 1)
            )
        current.sort()
        _require(len(current) == len(set(current)), f"duplicate 321-avoider at n={n}")
        _require(len(current) == comb(2 * n, n) // (n + 1), f"Catalan count at n={n}")
        levels.append(tuple(current))
    return tuple(levels)


def compress_lr_runs(permutation: Permutation) -> Permutation:
    """Compress maximal intervals of LR maxima increasing by one, then standardize."""
    kept = []
    maximum = index = 0
    while index < len(permutation):
        value = permutation[index]
        kept.append(value)
        if value > maximum:
            while (
                index + 1 < len(permutation)
                and permutation[index + 1] == permutation[index] + 1
            ):
                index += 1
            maximum = permutation[index]
        index += 1
    ranks = {value: rank for rank, value in enumerate(sorted(kept), start=1)}
    return tuple(ranks[value] for value in kept)


def lr_maximum_count(permutation: Permutation) -> int:
    maximum = count = 0
    for value in permutation:
        if value > maximum:
            maximum = value
            count += 1
    return count


def core_and_sequence_levels(
    avoiders: Sequence[Sequence[Permutation]],
) -> tuple[tuple[tuple[Permutation, ...], ...], tuple[tuple[Permutation, ...], ...]]:
    """Enumerate J and B=Seq(J) from the permutation definitions."""
    max_n = len(avoiders) - 1
    cores: list[tuple[Permutation, ...]] = [(), ()][: max_n + 1]
    for n in range(2, max_n + 1):
        cores.append(
            tuple(
                p for p in avoiders[n]
                if len(sum_components(p)) == 1 and not has_linked_lr_maximum(p)
            )
        )
    sequences: list[tuple[Permutation, ...]] = [((),)]
    for n in range(1, max_n + 1):
        current = [
            direct_sum((head, tail))
            for size in range(2, n + 1)
            for head in cores[size]
            for tail in sequences[n - size]
        ]
        current.sort()
        _require(len(current) == len(set(current)), f"nonunique component sequence at n={n}")
        sequences.append(tuple(current))
    return tuple(cores), tuple(sequences)


def singleton_fibers(
    n: int, sequences: Sequence[Sequence[Permutation]]
) -> dict[Permutation, tuple[Permutation, ...]]:
    """Construct d_n by inserting a singleton between indecomposable blocks."""
    result = {core: (core,) for core in sequences[n]}
    if n:
        for core in sequences[n - 1]:
            components = sum_components(core)
            result[core] = tuple(
                direct_sum(components[:gap] + ((1,),) + components[gap:])
                for gap in range(len(components) + 1)
            )
    sources = [p for fiber in result.values() for p in fiber]
    _require(len(sources) == len(set(sources)), f"overlapping deletion fibers at n={n}")
    for core, fiber in result.items():
        for permutation in fiber:
            components = sum_components(permutation)
            singleton_count = sum(len(part) == 1 for part in components)
            _require(singleton_count <= 1, f"multiple singletons: {permutation}")
            reconstructed = direct_sum(part for part in components if len(part) > 1)
            _require(reconstructed == core, f"wrong deletion target: {permutation}")
    return result


def component_count_coefficients(core_counts: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """c[m][k]=[x^m]J(x)^k, by coefficient convolution rather than objects."""
    max_n = len(core_counts) - 1
    coefficients = [[0] * (max_n + 1) for _ in range(max_n + 1)]
    coefficients[0][0] = 1
    for k in range(1, max_n // 2 + 1):
        for n in range(2 * k, max_n + 1):
            coefficients[n][k] = sum(
                core_counts[size] * coefficients[n - size][k - 1]
                for size in range(2, n + 1)
            )
    return tuple(tuple(row) for row in coefficients)


def _labels_from_sizes(sizes: Sequence[int]) -> tuple[int, ...]:
    return tuple(label for label, size in enumerate(sizes) for _ in range(size))


def _permutation_digest(permutations_: Iterable[Permutation]) -> str:
    serialized = json.dumps(sorted(permutations_), separators=(",", ":"))
    return sha256(serialized.encode("ascii")).hexdigest()


def _dense_gram_check(labels: Sequence[int], sizes: Sequence[int]) -> dict[str, object]:
    """Independent exact dense checks, restricted to the small reported examples."""
    incidence = sp.Matrix(incidence_matrix(labels).tolist())
    gram = incidence * incidence.T
    _require(gram == sp.diag(*sizes), "incidence Gram does not count fibers")
    actual_smith = smith_normal_form(gram, domain=sp.ZZ)
    smith_entries = tuple(abs(int(actual_smith[i, i])) for i in range(actual_smith.rows))
    _require(smith_entries == diagonal_smith_invariants(sizes), "dense Smith mismatch")
    exact_projection = incidence.T * sp.diag(*(sp.Rational(1, r) for r in sizes)) * incidence
    _require(exact_projection * exact_projection == exact_projection, "averaging not idempotent")
    _require(exact_projection.T == exact_projection, "averaging not symmetric")
    np.testing.assert_allclose(
        fiber_averaging_projection(labels), np.array(exact_projection.tolist(), dtype=float),
        rtol=0, atol=1e-14,
    )
    _require(
        np.array_equal(fiber_gram(labels), np.array(gram.tolist(), dtype=int)),
        "generic fiber Gram mismatch",
    )
    _require(int(sp.trace(gram)) == len(labels), "Gram trace is not source count")
    return {
        "shape": list(incidence.shape),
        "gram_diagonal": list(sizes),
        "smith_diagonal": list(smith_entries),
        "averaging_denominator": lcm(*(int(entry.q) for entry in exact_projection)),
        "exact_checks_passed": True,
    }


def _compression_report(
    n: int, avoiders: Sequence[Permutation], cores: Sequence[Sequence[Permutation]]
) -> dict[str, object] | None:
    if n < 2:
        return None
    fibers: Counter[Permutation] = Counter(
        compress_lr_runs(p) for p in avoiders if len(sum_components(p)) == 1
    )
    expected_targets = {p for size in range(2, n + 1) for p in cores[size]}
    _require(set(fibers) == expected_targets, f"compression target mismatch at n={n}")
    for core, observed in fibers.items():
        peaks = lr_maximum_count(core)
        predicted = comb(n - len(core) + peaks - 1, peaks - 1)
        _require(observed == predicted, f"compression fiber mismatch: n={n}, core={core}")
    return {
        "source_count": sum(fibers.values()),
        "core_count": len(fibers),
        "fiber_size_histogram": dict(sorted(Counter(fibers.values()).items())),
        "binomial_fiber_formula_checked": True,
    }


def a289587_report(
    max_n: int = 8, mesh_max: int = 7, primes: Sequence[int] = (2, 3, 5, 7)
) -> list[dict[str, object]]:
    """Return bounded exhaustive checks; no closed form supplies the enumeration."""
    if not isinstance(max_n, int) or isinstance(max_n, bool) or not 0 <= max_n <= 12:
        raise ValueError("max_n must be an integer between 0 and 12")
    if not isinstance(mesh_max, int) or isinstance(mesh_max, bool) or not 0 <= mesh_max <= 8:
        raise ValueError("mesh_max must be an integer between 0 and 8")
    if not primes or any(not isinstance(p, int) or isinstance(p, bool) or not sp.isprime(p) for p in primes):
        raise ValueError("primes must be a nonempty sequence of primes")
    levels = av321_levels(max_n)
    cores, sequences = core_and_sequence_levels(levels)
    coefficients = component_count_coefficients([len(row) for row in cores])
    rows = []
    for n in range(max_n + 1):
        fibers = singleton_fibers(n, sequences)
        sources = {p for fiber in fibers.values() for p in fiber}
        sizes = tuple(len(fiber) for fiber in fibers.values())
        labels = _labels_from_sizes(sizes)
        _require(fiber_sizes(labels) == sizes, f"generic sizes mismatch at n={n}")
        histogram = fiber_histogram(labels)
        b_n = len(sequences[n])
        predicted_a = b_n + (sum((k + 1) * count for k, count in enumerate(coefficients[n - 1])) if n else 0)
        _require(len(sources) == predicted_a == OEIS_PREFIX[n], f"A289587 count mismatch at n={n}")
        observed_components = Counter(len(sum_components(p)) for p in sequences[n])
        expected_components = {k: count for k, count in enumerate(coefficients[n]) if count}
        _require(dict(observed_components) == expected_components, f"coefficient recurrence at n={n}")

        direct_mesh_counts = None
        if n <= mesh_max:
            raw_321 = {
                p for p in permutations(range(1, n + 1)) if avoids_321(p)
            }
            _require(raw_321 == set(levels[n]), f"independent 321 enumeration at n={n}")
            mesh_174 = {p for p in raw_321 if not contains_mesh_12(p, MESH_174)}
            mesh_234 = {p for p in raw_321 if not contains_mesh_12(p, MESH_234)}
            _require(mesh_174 == sources, f"raw mesh-174 set mismatch at n={n}")
            _require(len(mesh_234) == len(sources), f"raw mesh-234 count mismatch at n={n}")
            direct_mesh_counts = {"174": len(mesh_174), "234": len(mesh_234)}

        smith = diagonal_smith_invariants(sizes)
        exponent = lcm(*sizes)
        predicted_exponent = lcm(*range(1, (n + 1) // 2 + 1))
        _require(exponent == predicted_exponent, f"torsion exponent mismatch at n={n}")
        _require(prod(smith) == prod(sizes), f"Smith determinant mismatch at n={n}")
        _require(all(b % a == 0 for a, b in zip(smith, smith[1:])), f"Smith divisibility at n={n}")
        p_primary = {}
        for prime in sorted(set(primes)):
            layers = []
            prime_power = prime
            j = 1
            while j == 1 or prime_power <= max(sizes) * prime:
                observed = sum(r % prime_power == 0 for r in sizes)
                predicted = (
                    sum(count for k, count in enumerate(coefficients[n - 1]) if (k + 1) % prime_power == 0)
                    if n else 0
                )
                _require(observed == predicted, f"p-primary coefficient mismatch at n={n}, p={prime}, j={j}")
                _require(
                    observed == sum(r % prime_power == 0 for r in smith),
                    f"Smith p-primary mismatch at n={n}, p={prime}, j={j}",
                )
                layers.append({"j": j, "prime_power": prime_power, "tau": observed})
                if prime_power > max(sizes):
                    break
                prime_power *= prime
                j += 1
            p_primary[str(prime)] = {
                "layers": layers,
                "determinant_valuation": sum(p_adic_valuation(r, prime) for r in sizes),
                "gram_local_price_lambda_2": diagonal_local_price(sizes, prime=prime),
            }

        _require(
            isclose(diagonal_local_price(sizes), 2 * np.log(len(sources)), rel_tol=1e-13, abs_tol=1e-13),
            f"archimedean counting price at n={n}",
        )
        row: dict[str, object] = {
            "n": n,
            "av321_count": len(levels[n]),
            "j_n": len(cores[n]),
            "b_n": b_n,
            "a_n": len(sources),
            "target_count": len(fibers),
            "component_count_histogram": expected_components,
            "fiber_size_histogram": dict(sorted(histogram.items())),
            "integer_moments": {str(k): sum(r ** k for r in sizes) for k in range(4)},
            "moments": [
                {"alpha": alpha, "value": fiber_moment(sizes, alpha)}
                for alpha in (0.0, 0.5, 2 / 3, 1.0)
            ],
            "euclidean_price_log2_width_1_distance_2_over_3": fiber_euclidean_price(sizes),
            "gram_archimedean_price_lambda_2": diagonal_local_price(sizes),
            "smith_invariant_histogram": dict(sorted(Counter(smith).items())),
            "torsion_cyclic_order_histogram": {r: count for r, count in sorted(histogram.items()) if r > 1},
            "torsion_order_decimal": str(prod(sizes)),
            "torsion_exponent": exponent,
            "p_primary": p_primary,
            "raw_mesh_counts": direct_mesh_counts,
            "run_compression": _compression_report(n, levels[n], cores),
            "source_permutations_sha256": _permutation_digest(sources),
            "exact_checks_passed": True,
        }
        if n <= 5:
            row["dense_gram_check"] = _dense_gram_check(labels, sizes)
            row["fibers"] = [
                {"core": list(core), "sources": [list(p) for p in fiber]}
                for core, fiber in fibers.items()
            ]
        rows.append(row)
    return rows


def hermitian_example() -> dict[str, object]:
    """Exact Gaussian-integer amplitudes separate sums from Hermitian masses."""
    labels = (0, 0, 1, 1, 1)
    amplitudes = (sp.Integer(1), sp.Integer(-1), sp.Integer(1), sp.I, sp.Integer(2))
    incidence = sp.Matrix(incidence_matrix(labels).tolist())
    weighted = incidence * sp.diag(*amplitudes)
    gram = weighted * weighted.conjugate().T
    _require(gram == sp.diag(2, 6), "weighted Hermitian Gram mismatch")
    sums = weighted * sp.ones(len(labels), 1)
    _require(sums == sp.Matrix([0, 3 + sp.I]), "amplitude cancellation mismatch")
    projection = weighted.conjugate().T * gram.inv() * weighted
    _require(projection.conjugate().T == projection, "weighted projection is not Hermitian")
    _require(projection * projection == projection, "weighted projection is not idempotent")
    _require(weighted * projection == weighted, "weighted projection loses row information")
    masses = [sp.expand(a * sp.conjugate(a)) for a in amplitudes]
    coarse_probabilities = [sp.Rational(gram[i, i], sp.trace(gram)) for i in range(gram.rows)]
    np.testing.assert_allclose(
        fiber_gram(labels, weights=np.array(masses, dtype=float)),
        np.array(gram.tolist(), dtype=complex), rtol=0, atol=1e-14,
    )
    return {
        "labels": list(labels),
        "amplitudes": [str(a) for a in amplitudes],
        "amplitude_sums": [str(a) for a in sums],
        "fiber_counts": list(fiber_sizes(labels)),
        "hermitian_masses": [int(gram[i, i]) for i in range(gram.rows)],
        "coarse_probabilities": [str(value) for value in coarse_probabilities],
        "total_count": len(labels),
        "total_hermitian_mass": int(sp.trace(gram)),
        "exact_checks_passed": True,
    }


def equal_rank_example() -> list[dict[str, object]]:
    """Identical flattening ranks do not determine the fiber moment curve."""
    examples = []
    for sizes in ((4, 1, 1), (2, 2, 2)):
        labels = _labels_from_sizes(sizes)
        tensor = fiber_relation_tensor(labels)
        ranks = list(flattening_ranks(tensor))
        _require(ranks == [3, 6, 6], "relation tensor flattening ranks")
        examples.append({
            "sizes": list(sizes),
            "flattening_ranks": ranks,
            "moment_2_over_3_exact": str(sum(sp.Integer(r) ** sp.Rational(2, 3) for r in sizes)),
            "moment_2_over_3": fiber_moment(sizes, 2 / 3),
            "smith_invariants": list(diagonal_smith_invariants(sizes)),
            "torsion_order": prod(sizes),
        })
    _require(examples[0]["moment_2_over_3"] < examples[1]["moment_2_over_3"], "fiber moments do not distinguish the examples")
    return examples


def occupancy_profile_example(m: int = 6, n: int = 4) -> dict[str, object]:
    """Finite labeled-function profiles; no claim about the full RSHEC class.

    Restrict functions [m]->[n] to occupancies 0,1,2,3 and report their
    histogram nu=(nu_0,...,nu_3). This map has the elementary multinomial
    fibers n!m! / (prod_s nu_s! prod_s (s!)**nu_s).
    """
    profiles: Counter[tuple[int, ...]] = Counter()
    for function in product(range(n), repeat=m):
        occupied = Counter(function)
        occupancies = [occupied.get(target, 0) for target in range(n)]
        if max(occupancies, default=0) <= 3:
            profiles[tuple(occupancies.count(size) for size in range(4))] += 1
    rows = []
    by_level: Counter[int] = Counter()
    for profile, observed in sorted(profiles.items()):
        denominator = prod(factorial(v) for v in profile) * prod(
            factorial(size) ** multiplicity for size, multiplicity in enumerate(profile)
        )
        numerator = factorial(n) * factorial(m)
        predicted, remainder = divmod(numerator, denominator)
        _require(remainder == 0 and predicted == observed, f"occupancy profile mismatch: {profile}")
        level = profile[2] + 3 * profile[3]
        by_level[level] += observed
        rows.append({"profile": list(profile), "fiber_size": observed, "level": level})
    return {
        "m": m, "n": n, "maximum_occupancy": 3,
        "source_count": sum(profiles.values()),
        "profile_count": len(profiles),
        "profiles": rows,
        "level_counts": dict(sorted(by_level.items())),
        "scope": "Ordinary labeled-function profile fibers only; no RSHEC admissibility or nonrepresentation claim.",
        "exact_checks_passed": True,
    }


def build_report(
    max_n: int = 8, mesh_max: int = 7, primes: Sequence[int] = (2, 3, 5, 7)
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "experiment": "fiber_enumeration_geometry",
        "parameters": {"max_n": max_n, "mesh_max": mesh_max, "primes": list(primes), "randomness": "none; exhaustive enumeration"},
        "scope": "Finite verification of stated fiber constructions and their explicit tensor models; not a general tensor-price algorithm.",
        "a289587": a289587_report(max_n, mesh_max, primes),
        "hermitian_example": hermitian_example(),
        "equal_rank_examples": equal_rank_example(),
        "occupancy_profile_example": occupancy_profile_example(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-n", type=int, default=8, help="enumerate permutation objects through this length (0..12)")
    parser.add_argument("--mesh-max", type=int, default=7, help="independent all-permutations mesh check through this length (0..8)")
    parser.add_argument("--primes", type=int, nargs="+", default=[2, 3, 5, 7])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        report = build_report(args.max_n, args.mesh_max, args.primes)
    except ValueError as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "report.json"
    destination.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print("A289587:", ", ".join(str(row["a_n"]) for row in report["a289587"]))
    print(f"Exact fiber, compression, and torsion checks passed through n={args.max_n}.")
    print(f"Dense exact Gram, Smith, and averaging checks passed through n={min(args.max_n, 5)}.")
    print(f"Independent raw mesh checks passed through n={min(args.max_n, args.mesh_max)}.")
    print(f"Wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
