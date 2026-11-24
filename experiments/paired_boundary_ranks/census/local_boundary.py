"""Count ranks of the boundaries of ordered common-neighbor graphs over F_2.

Usage: python3 local_boundary.py sr251256.g6 > local_boundary.csv
Uses the simplicial_tensors package and NumPy. Graph6 input is in McKay's file order.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import csv
import sys

import numpy as np
from simplicial_tensors.tensor_ops import bdry
from simplicial_tensors.graph_ops import rank_binary_rows


def read_graph6(line):
    n = line[0] - 63
    graph = [set() for _ in range(n)]
    bits = "".join(f"{c-63:06b}" for c in line[1:])
    for bit, (a, b) in zip(bits, ((a,b) for b in range(n) for a in range(b))):
        if bit == "1":
            graph[a].add(b)
            graph[b].add(a)
    return graph


def boundary_rank(adjacency):
    boundary = bdry(np.asarray(adjacency, dtype=bool))
    return rank_binary_rows(
        sum(1 << j for j in np.flatnonzero(row).tolist()) for row in boundary
    )


@lru_cache(None)
def ranks_for_ordered_graph(code):
    adj = [[0] * 5 for _ in range(5)]
    inserted = [[0] * 9 for _ in range(9)]
    for k,(i,j) in enumerate(combinations(range(5),2)):
        if code & (1 << k):
            adj[i][j] = adj[j][i] = 1
            inserted[2*i][2*j] = inserted[2*j][2*i] = 1
    forward = [sum(adj[i][j] << j for j in range(i+1,5)) for i in range(5)]
    raw, padded = boundary_rank(adj), boundary_rank(inserted)
    assert padded == 2 * rank_binary_rows(forward)
    return raw, padded


def histograms(graph):
    ordinary, padded = Counter(), Counter()
    for u,neighbors in enumerate(graph):
        for v in neighbors:
            if v <= u:
                continue
            common = neighbors & graph[v]
            assert len(common) == 5
            for order in permutations(common):
                code = sum((b in graph[a]) << k for k,(a,b) in enumerate(combinations(order,2)))
                r,s = ranks_for_ordered_graph(code)
                ordinary[r] += 1
                padded[s] += 1
    assert sum(ordinary.values()) == sum(padded.values()) == 18000
    return [ordinary[k] for k in (0,2,4)] + [padded[k] for k in (0,2,4,6,8)]


if __name__ == "__main__":
    rows = [histograms(read_graph6(line))
            for line in Path(sys.argv[1]).read_bytes().splitlines()]
    assert len(rows) == len({row[2] for row in rows}) == len({row[5] for row in rows}) == len({row[6] for row in rows}) == 15
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["mckay_row","ordinary0","ordinary2","ordinary4","inserted0","inserted2",
                  "inserted4","inserted6","inserted8"])
    for i,row in enumerate(rows,1):
        out.writerow([i,*row])
