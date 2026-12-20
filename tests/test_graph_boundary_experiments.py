"""Tests for graph_ops binary boundary consolidation and cospectral experiments."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import importlib
import itertools
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors.graph_ops import (
    binary_boundary,
    boundary_rank_distribution,
    boundary_rank_mod2,
    deletion_homology_mod2,
    pack_binary_rows,
    rank_binary_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _independent_binary_boundary(matrix: np.ndarray) -> np.ndarray:
    """Direct coface-insertion mod-2 boundary reference without package face/bdry."""
    arr = np.asarray(matrix)
    n_rows, n_cols = arr.shape
    out = np.zeros((n_rows - 1, n_cols - 1), dtype=np.uint8)
    for k in range(min(n_rows, n_cols)):
        for r in range(n_rows - 1):
            src_r = r + 1 if r >= k else r
            for c in range(n_cols - 1):
                src_c = c + 1 if c >= k else c
                out[r, c] ^= int(arr[src_r, src_c]) & 1
    return out


def _independent_xor_span_rank(matrix_mod2: np.ndarray) -> int:
    """Independent F_2 rank as log2(|XOR span(rows)|) starting from {0}."""
    span = {0}
    for row in matrix_mod2:
        mask = 0
        for j, bit in enumerate(row):
            if int(bit) & 1:
                mask |= 1 << j
        if mask:
            span = span | {v ^ mask for v in span}
    size = len(span)
    assert size > 0 and (size & (size - 1)) == 0
    return size.bit_length() - 1


def test_binary_boundary_mod2_parity_single_vertex_edgeless_and_wide_masks():
    # Symmetric 3x3 supported on (0,1),(1,0) with common value c:
    # mod-2 reduction MUST happen before Boolean conversion -> ranks 2, 0, 2, 2.
    for c, expected_rank in ((1, 2), (2, 0), (3, 2), (-3, 2), (-4, 0)):
        mat = np.array([[0, c, 0], [c, 0, 0], [0, 0, 0]], dtype=int)
        expected_b = _independent_binary_boundary(mat)
        actual_b = binary_boundary(mat)
        np.testing.assert_array_equal(actual_b.astype(np.uint8), expected_b)
        assert expected_b[0, 0] == 0 and expected_b[1, 1] == 0
        assert expected_b[0, 1] == (c & 1) and expected_b[1, 0] == (c & 1)
        assert boundary_rank_mod2(mat) == expected_rank
        assert _independent_xor_span_rank(expected_b) == expected_rank

    # Single vertex and edgeless graphs.
    single = np.zeros((1, 1), dtype=int)
    assert binary_boundary(single).shape == (0, 0)
    assert boundary_rank_mod2(single) == 0
    for n in (2, 3, 5):
        edgeless = np.zeros((n, n), dtype=int)
        assert boundary_rank_mod2(edgeless) == 0
        assert boundary_rank_distribution(edgeless) == {0: int(sp.factorial(n))}

    # Asymmetric packing: column j goes into bit j.
    asym = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=int)
    assert pack_binary_rows(asym) == (0b0101, 0b1010)
    assert rank_binary_rows(pack_binary_rows(asym)) == 2

    # Masks beyond 64 bits.
    wide = np.zeros((3, 135), dtype=int)
    wide[0, 70] = 1
    wide[1, 130] = 3
    wide[2, 70] = -5
    wide[2, 130] = 1
    packed = pack_binary_rows(wide)
    assert packed == (1 << 70, 1 << 130, (1 << 70) | (1 << 130))
    assert rank_binary_rows(packed) == 2

    # Rejection of negative masks and lossy conversions in packed-row interface.
    with pytest.raises(ValueError):
        rank_binary_rows([-1])
    for bad in ([1.9], [1.0], ["2"], [True], [np.bool_(True)], [Fraction(3, 2)]):
        with pytest.raises(TypeError):
            rank_binary_rows(bad)  # type: ignore[arg-type]

    # deletion_homology_mod2 sanity check on P_3 (0-1-2).
    p3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=int)
    hom = deletion_homology_mod2(p3)
    assert hom.homology_dimensions == tuple(
        d - out_r - in_r
        for d, out_r, in_r in zip(
            hom.chain_dimensions, hom.boundary_ranks, hom.boundary_ranks[1:] + (0,)
        )
    )


def test_atlas_four_graphs_against_independent_xor_span_and_exact_charpoly():
    nx = pytest.importorskip("networkx")
    g115_mod = importlib.import_module("experiments.g115_g117_full_enumeration")
    scan_mod = importlib.import_module("experiments.atlas_cospectral_scan")
    proof_mod = importlib.import_module("experiments.cospectral_proof")

    atlas = nx.graph_atlas_g()
    x = sp.Symbol("x")
    expected_tables = {
        63: ({0: 64, 2: 336, 4: 320}, sp.Poly(x**4 * (x - 2) * (x + 2), x)),
        64: ({2: 432, 4: 288}, sp.Poly(x**4 * (x - 2) * (x + 2), x)),
        115: ({0: 12, 2: 244, 4: 464}, sp.Poly((x - 1) * (x + 1) ** 2 * (x**3 - x**2 - 5 * x + 1), x)),
        117: ({2: 224, 4: 496}, sp.Poly((x - 1) * (x + 1) ** 2 * (x**3 - x**2 - 5 * x + 1), x)),
    }

    for atlas_id, (expected_dist, expected_poly) in expected_tables.items():
        A = nx.to_numpy_array(atlas[atlas_id], dtype=np.uint8)
        assert g115_mod.exact_charpoly(A) == expected_poly
        assert scan_mod.exact_charpoly(A) == expected_poly
        assert proof_mod.exact_charpoly(A) == expected_poly

        # Compare every one of the 720 labelings against independent coface + XOR-span reference.
        indep_counts: Counter[int] = Counter()
        for perm in itertools.permutations(range(6)):
            Ap = A[np.ix_(perm, perm)]
            ref_b = _independent_binary_boundary(Ap)
            ref_r = _independent_xor_span_rank(ref_b)
            assert np.array_equal(g115_mod.boundary_mod2(Ap), ref_b)
            assert g115_mod.rank_gf2(ref_b) == ref_r
            assert scan_mod.boundary_rank_mod2(Ap) == ref_r
            assert proof_mod.boundary_rank_mod2(Ap) == ref_r
            indep_counts[ref_r] += 1

        assert dict(sorted(indep_counts.items())) == expected_dist
        assert sum(indep_counts.values()) == 720
        assert dict(sorted(g115_mod.rank_distribution_full_enum(A).items())) == expected_dist
        assert dict(sorted(scan_mod.exact_rank_distribution(A).items())) == expected_dist
        assert boundary_rank_distribution(A) == expected_dist


def test_graph_experiment_bounded_cli_and_petersen_sample():
    pytest.importorskip("networkx")
    # 1. G115/G117 script
    p1 = subprocess.run(
        [sys.executable, "experiments/g115_g117_full_enumeration.py"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "Exact cospectral (charpoly equality)? True" in p1.stdout
    assert "{0: 12, 2: 244, 4: 464}" in p1.stdout
    assert "{2: 224, 4: 496}" in p1.stdout

    # 2. Atlas scan (bounded N=6, max_pairs=2 -> G63/G64 and G115/G117)
    p2 = subprocess.run(
        [sys.executable, "experiments/atlas_cospectral_scan.py", "--n", "6", "--max_pairs", "2"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "G63 vs G64" in p2.stdout
    assert "{0: 64, 2: 336, 4: 320}" in p2.stdout

    # 3. Cospectral proof with bounded labeled Petersen sample (seed 20261219)
    p3 = subprocess.run(
        [
            sys.executable,
            "experiments/cospectral_proof.py",
            "--petersen-samples",
            "200",
            "--seed",
            "20261219",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "EXPERIMENT B (SAMPLED)" in p3.stdout
    assert "seed=20261219" in p3.stdout
    assert "does not constitute an exhaustive 10! proof" in p3.stdout
