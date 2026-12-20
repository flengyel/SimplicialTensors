#!/usr/bin/env python3
"""
atlas_cospectral_scan.py

Scan the NetworkX Graph Atlas for adjacency-cospectral, non-isomorphic pairs
and compute the mod-2 adjacency-boundary matrix rank distributions.

Rounded floating-point spectra group candidate buckets; exact integer
characteristic polynomials (SymPy) verify cospectrality before reporting a pair.
Boundary matrices and GF(2) ranks use the shared library implementations in
``simplicial_tensors.graph_ops`` and ``simplicial_tensors.tensor_ops``.
Vertex relabeling follows ``A^p[i, j] = A[p[i], p[j]]``.

For N <= exact_max_n (default 8), compute the EXACT distribution over all N!
labelings. For larger N, compute a clearly labeled sampled distribution.
These counts measure individual boundary-matrix ranks, not homology dimensions.

Requires: numpy, sympy, networkx
Usage examples (from the checkout root):
  python experiments/atlas_cospectral_scan.py --n 6 --max_pairs 10
  python experiments/atlas_cospectral_scan.py --n 6 --max_pairs 2 --exact_max_n 5 --samples 200 --seed 20261219
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import sympy as sp

from simplicial_tensors.graph_ops import (
    boundary_rank_mod2 as _pkg_boundary_rank_mod2,
    pack_binary_rows,
    rank_binary_rows,
)


def gf2_rank(M: np.ndarray) -> int:
    """Delegate GF(2) matrix rank to ``graph_ops.pack_binary_rows`` and ``rank_binary_rows``."""
    return rank_binary_rows(pack_binary_rows(M))


def boundary_rank_mod2(T: np.ndarray) -> int:
    """Delegate ``rank_GF2(bdry(T mod 2))`` to ``simplicial_tensors.graph_ops.boundary_rank_mod2``."""
    return _pkg_boundary_rank_mod2(T)


def exact_charpoly(A: np.ndarray) -> sp.Poly:
    """Return the exact characteristic polynomial det(xI - A) over Z[x]."""
    x = sp.Symbol("x")
    mat = sp.Matrix([[int(v) for v in row] for row in np.asarray(A)])
    return mat.charpoly(x)


def exact_rank_distribution(A: np.ndarray) -> Counter[int]:
    """Exact boundary-matrix rank counts over all N! permutations A^p[i,j]=A[p(i),p(j)]."""
    arr = np.asarray(A)
    n = int(arr.shape[0])
    counts: Counter[int] = Counter()
    for p in itertools.permutations(range(n)):
        counts[boundary_rank_mod2(arr[np.ix_(p, p)])] += 1
    return counts


def sampled_rank_distribution(A: np.ndarray, samples: int, seed: int) -> Counter[int]:
    """Sampled boundary-matrix rank counts over random permutations A^p[i,j]=A[p(i),p(j)]."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(A)
    n = int(arr.shape[0])
    counts: Counter[int] = Counter()
    for _ in range(samples):
        p = rng.permutation(n)
        counts[boundary_rank_mod2(arr[np.ix_(p, p)])] += 1
    return counts


def spec_signature(G: nx.Graph, decimals: int = 6) -> Tuple[float, ...]:
    A = nx.to_numpy_array(G, dtype=float)
    evals = np.linalg.eigvalsh(A)
    return tuple(sorted(np.round(evals, decimals)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="number of vertices N to scan in atlas")
    ap.add_argument("--max_pairs", type=int, default=10, help="max cospectral non-isomorphic pairs to report")
    ap.add_argument("--exact_max_n", type=int, default=8, help="compute exact distributions only for N<=this")
    ap.add_argument("--samples", type=int, default=20000, help="samples for N>exact_max_n")
    ap.add_argument("--seed", type=int, default=1, help="rng seed for sampling")
    args = ap.parse_args(argv)

    atlas = nx.graph_atlas_g()
    graphs = [(idx, g) for idx, g in enumerate(atlas) if len(g) == args.n]

    buckets: Dict[Tuple[float, ...], List[Tuple[int, nx.Graph]]] = defaultdict(list)
    for idx, g in graphs:
        buckets[spec_signature(g)].append((idx, g))

    found = 0
    print(f"Scanning atlas graphs with N={args.n}. Candidate spectrum buckets={len(buckets)}")

    for _, items in buckets.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                idxA, GA = items[i]
                idxB, GB = items[j]
                if nx.is_isomorphic(GA, GB):
                    continue

                A = nx.to_numpy_array(GA, dtype=np.uint8)
                B = nx.to_numpy_array(GB, dtype=np.uint8)
                polyA = exact_charpoly(A)
                polyB = exact_charpoly(B)
                if polyA != polyB:
                    continue

                if args.n <= args.exact_max_n:
                    distA = exact_rank_distribution(A)
                    distB = exact_rank_distribution(B)
                    mode = f"exact (all {args.n}! permutations, A^p[i,j]=A[p(i),p(j)])"
                else:
                    distA = sampled_rank_distribution(A, args.samples, args.seed)
                    distB = sampled_rank_distribution(B, args.samples, args.seed + 1)
                    mode = (
                        f"sampled ({args.samples} random permutations; "
                        f"seeds {args.seed}, {args.seed + 1}; A^p[i,j]=A[p(i),p(j)])"
                    )

                print("\n--- Exact cospectral non-isomorphic pair ---")
                print(f"Atlas IDs: G{idxA} vs G{idxB}   (mode: {mode})")
                print(f"Characteristic polynomial: {sp.factor(polyA.as_expr())}")
                print(f"Edges: {GA.number_of_edges()} vs {GB.number_of_edges()}")
                print("Boundary-matrix rank dist A:", dict(sorted(distA.items())))
                print("Boundary-matrix rank dist B:", dict(sorted(distB.items())))
                if distA != distB:
                    print("[SPLIT] boundary-matrix rank distributions differ")
                else:
                    print("[NO SPLIT] boundary-matrix rank distributions match (under this mode)")
                found += 1
                if found >= args.max_pairs:
                    return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
