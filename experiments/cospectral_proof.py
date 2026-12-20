#!/usr/bin/env python3
"""Cospectral boundary-rank split (N=6) and Petersen boundary-rank checks (N=10).

Uses the shared mod-2 boundary and packed binary rank helpers in
``simplicial_tensors.graph_ops``. Vertex relabeling follows
``A^p[i, j] = A[p[i], p[j]]``. Adjacency cospectrality is verified via exact
integer characteristic polynomials (SymPy) before reporting a cospectral pair.
Boundary-matrix ranks are distinct from homology dimensions.

Run from the checkout root:
  python experiments/cospectral_proof.py --petersen-samples 500 --seed 20261219
  python experiments/cospectral_proof.py --exhaustive-petersen
"""

from __future__ import annotations

import argparse
from collections import Counter
import itertools
import time
from typing import Optional, Sequence

import networkx as nx
import numpy as np
import sympy as sp

from simplicial_tensors.graph_ops import boundary_rank_mod2 as _pkg_boundary_rank_mod2


def boundary_rank_mod2(T: np.ndarray) -> int:
    """Delegate ``rank_GF2(bdry(T mod 2))`` to ``simplicial_tensors.graph_ops``."""
    return _pkg_boundary_rank_mod2(T)


def exact_charpoly(A: np.ndarray) -> sp.Poly:
    """Return the exact characteristic polynomial det(xI - A) over Z[x]."""
    x = sp.Symbol("x")
    mat = sp.Matrix([[int(v) for v in row] for row in np.asarray(A)])
    return mat.charpoly(x)


def compute_rank_spectrum(G: nx.Graph, name: str) -> Counter[int]:
    """Compute the multiset of mod-2 boundary-matrix ranks over all N! permutations."""
    A = nx.to_numpy_array(G, dtype=np.uint8)
    n = G.number_of_nodes()

    print(f"Analyzing {name} (N={n}, A^p[i,j]=A[p(i),p(j)])...")
    counts: Counter[int] = Counter()
    for p in itertools.permutations(range(n)):
        counts[boundary_rank_mod2(A[np.ix_(p, p)])] += 1
    return counts


def run_cospectral_experiment() -> tuple[tuple[int, int], Counter[int], Counter[int]] | None:
    print("\n--- EXPERIMENT A: Cospectral Split (N=6) ---")
    print("Searching Graph Atlas for exact cospectral non-isomorphic pair...")

    atlas = nx.graph_atlas_g()
    graphs_n6 = [(idx, g) for idx, g in enumerate(atlas) if len(g) == 6]

    spectra_map: dict[tuple[float, ...], list[tuple[int, nx.Graph, sp.Poly]]] = {}
    pair: tuple[tuple[int, nx.Graph], tuple[int, nx.Graph], sp.Poly] | None = None

    for idx, g in graphs_n6:
        A = nx.to_numpy_array(g, dtype=np.uint8)
        evals = np.linalg.eigvalsh(A.astype(float))
        sig = tuple(sorted(np.round(evals, 5)))
        poly = exact_charpoly(A)

        bucket = spectra_map.setdefault(sig, [])
        for prev_idx, prev_g, prev_poly in bucket:
            if poly == prev_poly and not nx.is_isomorphic(g, prev_g):
                print(
                    f"Found exact cospectral pair: G{prev_idx} vs G{idx} "
                    f"(charpoly = {sp.factor(poly.as_expr())})"
                )
                pair = ((prev_idx, prev_g), (idx, g), poly)
                break
        if pair is not None:
            break
        bucket.append((idx, g, poly))

    if pair is None:
        print("Could not find pair in Atlas subset.")
        return None

    (idx1, G1), (idx2, G2), _ = pair
    dist1 = compute_rank_spectrum(G1, f"G{idx1}")
    dist2 = compute_rank_spectrum(G2, f"G{idx2}")

    print("\nBoundary-matrix rank results (not homology dimensions):")
    print(f"G{idx1} Spectrum: {dict(sorted(dist1.items()))}")
    print(f"G{idx2} Spectrum: {dict(sorted(dist2.items()))}")

    if dist1 != dist2:
        print("\n[SUCCESS] The graphs are exact-cospectral with distinct mod-2 boundary-matrix rank spectra.")
        has_zero_1 = 0 in dist1
        has_zero_2 = 0 in dist2
        if has_zero_1 != has_zero_2:
            print(
                f"[INSIGHT] Rank 0 split: G{idx1 if has_zero_1 else idx2} admits a "
                "zero boundary matrix; the other does not."
            )
    return ((idx1, idx2), dist1, dist2)


def run_petersen_sample(samples: int = 500, seed: int = 20261219) -> Counter[int]:
    """Run a clearly labeled random permutation sample on the Petersen graph (N=10)."""
    print(
        f"\n--- EXPERIMENT B (SAMPLED): Petersen Graph (N=10, "
        f"samples={samples}, seed={seed}, A^p[i,j]=A[p(i),p(j)]) ---"
    )
    P = nx.petersen_graph()
    A = nx.to_numpy_array(P, dtype=np.uint8)
    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    counts: Counter[int] = Counter()
    for _ in range(samples):
        p = rng.permutation(10)
        counts[boundary_rank_mod2(A[np.ix_(p, p)])] += 1
    dt = time.perf_counter() - start
    print(f"Sampled {samples} permutations in {dt:.3f}s.")
    print("Sampled boundary-matrix rank histogram:", dict(sorted(counts.items())))
    print("Note: sampled check only; does not constitute an exhaustive 10! proof.")
    return counts


def run_petersen_proof(progress_every: int = 500_000) -> bool:
    """Exhaustively check all 10! permutations of the Petersen graph for rank 0."""
    print("\n--- EXPERIMENT B (EXHAUSTIVE): Petersen Proof (N=10, all 3,628,800 permutations) ---")
    P = nx.petersen_graph()
    A = nx.to_numpy_array(P, dtype=np.uint8)

    start = time.perf_counter()
    found_zero = False
    for i, p in enumerate(itertools.permutations(range(10))):
        r = boundary_rank_mod2(A[np.ix_(p, p)])
        if r == 0:
            found_zero = True
            print(f"Found Rank 0 at permutation {p}!")
            break
        if progress_every > 0 and i % progress_every == 0 and i > 0:
            print(f"  Checked {i} permutations...", end="\r")

    dt = time.perf_counter() - start
    print(f"\nFinished in {dt:.2f}s.")
    if not found_zero:
        print("[EXHAUSTIVE RESULT] The Petersen graph has NO labeling with Rank 0 boundary matrix.")
    else:
        print("[EXHAUSTIVE RESULT] Petersen allows Rank 0.")
    return not found_zero


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run six-vertex cospectral boundary-rank split and Petersen check."
    )
    parser.add_argument(
        "--petersen-samples",
        type=int,
        default=None,
        help="Run a labeled random sample of Petersen permutations instead of exhaustive 10!.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261219,
        help="Random seed when --petersen-samples is specified.",
    )
    parser.add_argument(
        "--exhaustive-petersen",
        action="store_true",
        help="Run the full exhaustive 10! Petersen check.",
    )
    args = parser.parse_args(argv)

    run_cospectral_experiment()
    if args.petersen_samples is not None:
        run_petersen_sample(samples=args.petersen_samples, seed=args.seed)
    elif args.exhaustive_petersen or args.petersen_samples is None:
        run_petersen_proof()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
