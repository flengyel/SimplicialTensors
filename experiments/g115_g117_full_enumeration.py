#!/usr/bin/env python3
"""
Full enumeration of the mod-2 adjacency-boundary rank spectrum
for the Graph Atlas cospectral pair G115 and G117 (both on 6 vertices).

Boundary definition (mod 2):
  dT := sum_{k=0}^{N-1} d_k(T) (mod 2), where d_k deletes row and column k
  via ``simplicial_tensors.tensor_ops.face`` / ``graph_ops.binary_boundary``.

Vertex relabeling follows ``A^p[i, j] = A[p[i], p[j]]``.
Adjacency cospectrality is verified via exact integer characteristic
polynomials (SymPy) in addition to floating-point eigenvalues.
These counts measure individual boundary-matrix ranks, not homology dimensions.

Requires: numpy, sympy, networkx
Run from the checkout root:
  python experiments/g115_g117_full_enumeration.py
"""

from __future__ import annotations

from collections import Counter
import itertools
from typing import Tuple

import networkx as nx
import numpy as np
import sympy as sp

from simplicial_tensors.graph_ops import (
    binary_boundary,
    boundary_rank_mod2,
    pack_binary_rows,
    rank_binary_rows,
)
from simplicial_tensors.tensor_ops import face


def delta(k: int, idx: int) -> int:
    """Cosimplicial coface delta_k: [N-2] -> [N-1] (skip index k)."""
    return idx if idx < k else idx + 1


def face_map_adj(T: np.ndarray, k: int) -> np.ndarray:
    """Delegate principal deletion d_k(T) mod 2 to ``simplicial_tensors.tensor_ops.face``."""
    arr = np.asarray(T)
    reduced = np.asarray((arr & 1) != 0, dtype=bool) if arr.dtype != np.bool_ else arr
    return face(reduced, k).astype(np.uint8)


def boundary_mod2(T: np.ndarray) -> np.ndarray:
    """Delegate mod-2 diagonal boundary dT = sum_k d_k(T) to ``graph_ops.binary_boundary``."""
    return binary_boundary(T).astype(np.uint8)


def rank_gf2(M: np.ndarray) -> int:
    """Delegate GF(2) rank to ``graph_ops.pack_binary_rows`` and ``rank_binary_rows``."""
    return rank_binary_rows(pack_binary_rows(M))


def permute_matrix(T: np.ndarray, perm: Tuple[int, ...]) -> np.ndarray:
    """Apply vertex relabeling A^p[i, j] = A[p[i], p[j]]."""
    order = np.asarray(perm, dtype=int)
    return T[np.ix_(order, order)]


def exact_charpoly(T: np.ndarray) -> sp.Poly:
    """Return the exact characteristic polynomial det(xI - T) over Z[x]."""
    x = sp.Symbol("x")
    mat = sp.Matrix([[int(v) for v in row] for row in np.asarray(T)])
    return mat.charpoly(x)


def rank_distribution_full_enum(T: np.ndarray) -> Counter[int]:
    """Enumerate all N! labelings A^p_{ij} = A_{p(i), p(j)} and count mod-2 boundary ranks."""
    arr = np.asarray(T)
    n = int(arr.shape[0])
    counts: Counter[int] = Counter()
    for perm in itertools.permutations(range(n)):
        counts[boundary_rank_mod2(permute_matrix(arr, perm))] += 1
    return counts


def main() -> None:
    atlas = nx.graph_atlas_g()
    G115 = atlas[115]
    G117 = atlas[117]

    T115 = nx.to_numpy_array(G115, dtype=np.uint8)
    T117 = nx.to_numpy_array(G117, dtype=np.uint8)

    poly115 = exact_charpoly(T115)
    poly117 = exact_charpoly(T117)
    print("G115:", G115.name, "n=", G115.number_of_nodes(), "m=", G115.number_of_edges())
    print("G117:", G117.name, "n=", G117.number_of_nodes(), "m=", G117.number_of_edges())
    print("Exact characteristic polynomial:", sp.factor(poly115.as_expr()))
    print("Exact cospectral (charpoly equality)?", poly115 == poly117)

    print("\nEnumerating all labelings (S_6 has 720 permutations; A^p[i,j]=A[p(i),p(j)])...")
    c115 = rank_distribution_full_enum(T115)
    c117 = rank_distribution_full_enum(T117)

    print("\nBoundary-matrix rank distribution for d(A^p) over GF(2) (not homology dimensions):")
    print("G115:", dict(sorted(c115.items())))
    print("G117:", dict(sorted(c117.items())))
    print("\nTotals:", sum(c115.values()), sum(c117.values()))


if __name__ == "__main__":
    main()
