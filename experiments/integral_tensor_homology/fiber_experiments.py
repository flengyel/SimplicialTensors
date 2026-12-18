"""Exact finite-fiber experiments for integral generated tensor homology.

Run ``python -m experiments.integral_tensor_homology.fiber_experiments``
from an installed checkout.
All choices of source order, target order, grading, and coefficient ring
are explicit. The optional exhaustive sweep concerns labelled surjections.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from math import factorial
from pathlib import Path

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form as reference_hnf
from sympy.matrices.normalforms import smith_normal_form as reference_snf

from simplicial_tensors.fiber_compression import finite_fiber_tensor
from simplicial_tensors.integral_tensor_complex import integral_generated_complex
from simplicial_tensors.rank_shifted import SparseTensor

RUNS = Path(__file__).resolve().parents[1] / "results" / "integral_tensor_homology" / "runs"
# Identifies the original study, independently of the checkout running it.

BASE_COMMIT = "c57a00d2c19bfe4744a6e608c68dff2ef8c332d7"


def occupancy_profile_map(m, n):
    """Map functions [m]→[n] with fiber sizes≤3 to occupancy profiles.

    Functions are lexicographically ordered tuples of target labels.
    Profiles (nu_0,nu_1,nu_2,nu_3) are lexicographically ordered.
    The returned integer labels encode the entire finite map.
    """
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (m, n)):
        raise TypeError("Domain and target sizes must be integers.")
    if m < 0 or n < 1:
        raise ValueError("Require m≥0 and n≥1.")
    if m > 3 * n:
        raise ValueError("There are no admissible functions for m > 3n.")
    functions, profiles = [], []
    for f in product(range(n), repeat=m):
        sizes = tuple(f.count(y) for y in range(n))
        if max(sizes) <= 3:
            functions.append(f)
            profiles.append(tuple(sizes.count(s) for s in range(4)))
    targets = tuple(sorted(set(profiles)))
    lookup = {p: i for i, p in enumerate(targets)}
    labels = tuple(lookup[p] for p in profiles)
    counts = tuple(labels.count(i) for i in range(len(targets)))
    formula_counts = tuple(
        factorial(n)
        * factorial(m)
        // (sp.prod(factorial(v) for v in p) * sp.prod(factorial(s) ** p[s] for s in range(4)))
        for p in targets
    )
    if counts != formula_counts:
        raise AssertionError("Enumerated profile fibers disagree with their multinomial counts.")
    return {
        "m": m,
        "n": n,
        "functions": tuple(functions),
        "profiles": targets,
        "labels": labels,
        "counts": counts,
    }


def counting_table(m):
    """Nonnegative 3×3 counting table with H_1=Z/m for every m≥1."""
    if not isinstance(m, int) or isinstance(m, bool):
        raise TypeError("The modulus parameter must be an integer.")
    if m < 1:
        raise ValueError("The counting-table parameter must be positive.")
    a = ((m - 1, m, 0), (m, m - 1, m - 1), (0, m - 1, m))
    return SparseTensor(2, (0, 0), {(i, j): a[i][j] for i in range(3) for j in range(3) if a[i][j]})


def _reference_invariants(tensor):
    """Independent SymPy HNF/SNF computation of abstract integral homology.

    Only sparse face and normalization operations are shared. Since each
    kernel in a complex of free abelian groups is saturated, the nonunit
    Smith factors of D_(p+1) equal the torsion factors of H_p. Thus no
    rational nullspace basis is used to represent an integer kernel.
    """
    top = min(tensor.degree, len(tensor.shifts))
    records = []
    for p in range(top + 1):
        columns = []
        for vertices in combinations(range(tensor.degree + 1), p + 1):
            image = tensor
            for i in reversed(range(tensor.degree + 1)):
                if i not in vertices:
                    image = image.face(i)
            columns.append(image.normalize())
        labels = tuple(sorted({i for c in columns for i in c.entries}))
        g = sp.Matrix(
            len(labels), len(columns), lambda i, j: int(columns[j].entries.get(labels[i], 0))
        )
        records.append((labels, reference_hnf(g)))
    differentials = [sp.zeros(0, records[0][1].cols)]
    for p in range(1, top + 1):
        labels, b = records[p]
        previous_labels, previous_basis = records[p - 1]
        faces = []
        for j in range(b.cols):
            image = SparseTensor(
                p, tensor.shifts, {i: int(b[r, j]) for r, i in enumerate(labels) if b[r, j]}
            )
            faces.append(image.face(0))
        known = set(previous_labels)
        if any(i not in known for f in faces for i in f.entries):
            raise AssertionError("The independently generated lattice is not closed under d_0.")
        y = sp.Matrix(
            len(previous_labels),
            len(faces),
            lambda i, j: int(faces[j].entries.get(previous_labels[i], 0)),
        )
        if not b.cols:
            d = sp.zeros(previous_basis.cols, 0)
        elif previous_basis.cols:
            d = previous_basis.gauss_jordan_solve(y)[0]
        else:
            if any(y):
                raise AssertionError("Nonzero boundary in a zero target lattice.")
            d = sp.zeros(0, b.cols)
        if any(v.q != 1 for v in d):
            raise AssertionError("A boundary has nonintegral lattice coordinates.")
        differentials.append(d)
    answer = []
    for p, (_, b) in enumerate(records):
        dn = differentials[p + 1] if p < top else sp.zeros(b.cols, 0)
        s = reference_snf(dn, domain=sp.ZZ)
        factors = tuple(abs(int(s[i, i])) for i in range(min(s.shape)) if s[i, i])
        answer.append(
            (b.cols - differentials[p].rank() - len(factors), tuple(v for v in factors if v > 1))
        )
    return tuple(answer)


def _matrix_record(matrix):
    return {"shape": list(matrix.shape), "rows": [list(map(int, row)) for row in matrix.tolist()]}


def _tensor_digest(tensor):
    payload = {
        "degree": tensor.degree,
        "shifts": tensor.shifts,
        "entries": [(i, int(v)) for i, v in sorted(tensor.entries.items())],
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def summarize(tensor, *, include_bases=False, prime=None):
    complex_ = integral_generated_complex(tensor)
    homology = complex_.homology()
    if not complex_.verify() or not all(h.verify() for h in homology):
        raise AssertionError("An integral algebraic witness failed verification.")
    invariants = tuple((h.free_rank, h.torsion) for h in homology)
    reference = _reference_invariants(tensor)
    if invariants != reference:
        raise AssertionError((invariants, reference))
    record = {
        "degree": tensor.degree,
        "shifts": list(tensor.shifts),
        "input_sha256": _tensor_digest(tensor),
        "chain_ranks": list(complex_.dimensions),
        "differentials": [_matrix_record(d) for d in complex_.differentials],
        "homology": [{"free_rank": h.free_rank, "torsion": list(h.torsion)} for h in homology],
        "witnesses_verified": True,
        "independent_normal_forms_agree": True,
    }
    if include_bases:
        record["ambient_bases"] = [
            [list(label) for label in labels] for labels in complex_.ambient_labels
        ]
        record["lifts"] = [_matrix_record(b) for b in complex_.lifts]
        record["homology_representatives"] = [_matrix_record(h.representatives) for h in homology]
        record["torsion_bounding_chains"] = [
            _matrix_record(h.torsion_bounding_chains) for h in homology
        ]
    if prime is not None:
        c = complex_.base_change(prime)
        if not c.verify():
            raise AssertionError("A base-change comparison witness failed verification.")
        record["base_change"] = {
            "prime": prime,
            "abstract_homology": list(c.abstract_homology),
            "fresh_homology": list(c.fresh_homology),
            "degree_defects": list(c.degree_defects),
        }
    return record


def small_surjection_sweep():
    """Exhaust all q-target, N-source surjections for 2≤q≤4, q≤N≤5."""
    rows = []
    for q in range(2, 5):
        for n in range(q, 6):
            histograms = [Counter(), Counter()]
            count = 0
            for labels in product(range(q), repeat=n):
                if set(labels) != set(range(q)):
                    continue
                count += 1
                for relation in (False, True):
                    result = summarize(finite_fiber_tensor(labels, q, relation=relation))
                    signature = json.dumps(
                        result["homology"], sort_keys=True, separators=(",", ":")
                    )
                    histograms[int(relation)][signature] += 1
            rows.append(
                {
                    "target_count": q,
                    "source_count": n,
                    "surjections": count,
                    "incidence_homology_histogram": dict(sorted(histograms[0].items())),
                    "relation_homology_histogram": dict(sorted(histograms[1].items())),
                }
            )
    return rows


def build_report(*, sweep=True):
    fixtures = []
    for name, labels in [
        ("reverse_three", (2, 1, 0)),
        ("four_cycle", (1, 2, 3, 0)),
        ("identity_three", (0, 1, 2)),
        ("three_torsion_incidence", (0, 3, 2, 0, 1)),
    ]:
        q = max(labels) + 1
        for relation in (False, True):
            t = finite_fiber_tensor(labels, q, relation=relation)
            fixtures.append(
                {
                    "name": name,
                    "kind": "relation" if relation else "incidence",
                    "labels": list(labels),
                    "fiber_sizes": [labels.count(i) for i in range(q)],
                    **summarize(t, include_bases=True, prime=2),
                }
            )
    profiles = []
    for m, n in [(4, 3), (4, 4)]:
        data = occupancy_profile_map(m, n)
        row = {
            "m": m,
            "n": n,
            "source_order": "lexicographic function tuples",
            "target_order": "lexicographic occupancy profiles",
            "source_count": len(data["functions"]),
            "profiles": data["profiles"],
            "fiber_sizes": data["counts"],
            "first_three_functions": data["functions"][:3],
            "first_three_labels": data["labels"][:3],
            "labels_sha256": sha256(
                json.dumps(data["labels"], separators=(",", ":")).encode()
            ).hexdigest(),
        }
        for relation in (False, True):
            row["relation" if relation else "incidence"] = summarize(
                finite_fiber_tensor(data["labels"], len(data["profiles"]), relation=relation)
            )
        profiles.append(row)
    tables = [
        {"m": m, **summarize(counting_table(m), prime=2 if m % 2 == 0 else 3)}
        for m in (1, 2, 3, 4, 5, 7, 11, 23)
    ]
    return {
        "base_commit": BASE_COMMIT,
        "sympy_version": sp.__version__,
        "coefficient_ring": "ZZ",
        "boundary": "d_0 on integral Moore normalization",
        "fixtures": fixtures,
        "occupancy_profiles": profiles,
        "counting_tables": tables,
        "exhaustive_surjections": small_surjection_sweep() if sweep else [],
        "scope": "Finite labelled examples and exact enumeration; no conclusion about the RSHEC conjecture.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "fiber_results.json")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args()
    report = build_report(sweep=not args.skip_sweep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
