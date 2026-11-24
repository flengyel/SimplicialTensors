"""Print the degree-word census for the fifteen SRG(25,12,5,6) in McKay order."""

import csv
import itertools
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from simplicial_tensors.graph_ops import rank_binary_rows
from simplicial_tensors.tensor_ops import bdry

CENSUS = Path(__file__).resolve().parents[1] / "results" / "cospectral_degree_fibers"


def read_graph6(record):
    n = record[0] - 63
    bits = "".join(f"{b-63:06b}" for b in record[1:])
    graph = {u: set() for u in range(n)}
    for bit, (u, v) in zip(bits, ((u,v) for v in range(n) for u in range(v))):
        if bit == "1":
            graph[u].add(v)
            graph[v].add(u)
    return graph


def latin_graph(rows):
    n = len(rows)
    cells = list(itertools.product(range(n), repeat=2))
    for part in rows + list(zip(*rows)):
        assert len(set(part)) == n
    graph = {v: set() for v in cells}
    for (r, c), (s, d) in itertools.combinations(cells, 2):
        if r == s or c == d or rows[r][c] == rows[s][d]:
            graph[r,c].add((s,d))
            graph[s,d].add((r,c))
    return graph


def edge_counts(graph):
    counts = [0] * 4
    neighborhoods = [Counter() for _ in range(4)]
    adj = {u: set(graph[u]) for u in graph}
    assert len(graph) == 25
    assert all(len(adj[u]) == 12 for u in graph)
    for u, v in itertools.combinations(graph, 2):
        common = adj[u] & adj[v]
        assert len(common) == (5 if v in adj[u] else 6)
        if v not in adj[u]:
            continue
        deg = {w: len(adj[w] & common) for w in common}
        local = (len(common), sum(deg.values()), sum(x*x for x in deg.values()),
                 sum(deg[a]*deg[b] for a in common for b in adj[a] & common))
        # Directly enumerate open words, independently of the local degree formula.
        brute = sum(b in adj[a] and c in adj[b] and d in adj[c]
                    for a,b,c,d in itertools.product(common, repeat=4))
        assert brute == local[3]
        for i, value in enumerate(local):
            counts[i] += value
            neighborhoods[i][value] += 1
    return counts, neighborhoods


@lru_cache(maxsize=128)
def boundary_rank(rows):
    boundary = bdry(np.asarray(rows, dtype=bool))
    return rank_binary_rows(
        sum(1 << j for j in np.flatnonzero(row).tolist())
        for row in boundary
    )


def boundary_histogram(graph):
    counts = Counter()
    for a in graph:
        for b in graph[a]:
            for c in graph[b]:
                for d in set(graph[c]) & set(graph[a]):
                    word = [a,b,c,d,a]
                    rows = tuple(tuple(y in graph[x] for y in word) for x in word)
                    counts[boundary_rank(rows)] += 1
    return tuple(counts[r] for r in (0,2,4))


def rshec_support(graph):
    # With three steps a return in a simple graph is a triangle. Generate all
    # oriented triangles, then forget the two intermediate vertex identities.
    triangles = [(r,s,t) for r in graph for s in graph[r] for t in graph[r] & graph[s]]
    type_a = type_b = selected = 0
    for u,v in itertools.combinations(graph, 2):
        if u not in graph[v]:
            continue
        degrees = {w: len(graph[w] - {u,v}) for w in graph if w not in (u,v)}
        support = {(r, degrees[s], degrees[t], degrees[r]) for r,s,t in triangles
                   if r in degrees and s in degrees and t in degrees}
        selected += sum((i,j,k) == (10,12,10) for _,i,j,k in support)
        for _,i,j,k in support:
            if i+j+k == 32:
                if 12 in (i,j,k):
                    type_a += 1
                else:
                    type_b += 1
    return type_a, type_b, 11*type_a + 12*type_b, selected


def all_open_words_supported(graph, u, v):
    # A state is the set of possible final vertices. Starting before the first
    # letter, every remaining vertex is possible. All residual degrees are positive.
    residual = set(graph) - {u, v}
    classes = [{w for w in residual if len(graph[w] & residual) == d} for d in (10,11,12)]
    pending = [frozenset(residual)]
    seen = set(pending)
    while pending:
        state = pending.pop()
        neighborhood = set().union(*(graph[w] for w in state))
        for degree_class in classes:
            ends = frozenset(neighborhood & degree_class)
            if not ends:
                return False
            if ends not in seen:
                seen.add(ends)
                pending.append(ends)
    return True


def main():
    rows = []
    for i, record in enumerate((CENSUS / "sr251256.g6").read_bytes().splitlines(), 1):
        graph = read_graph6(record)
        ns, hist = edge_counts(graph)
        k4 = ns[1] // 12
        assert ns[1] == 12*k4
        # In an SRG the number of four-step closed walks with either specified chord is 7500.
        ranks = [6900+24*k4,24*k4,15000-48*k4]
        rows.append((i,k4,*ns,sum(x*x*n for x,n in hist[2].items()),*ranks,*rshec_support(graph)))
    assert len(rows) == len(set(r[5] for r in rows)) == 15
    assert [len({r[i] for r in rows}) for i in (2,3,4,5)] == [1,7,7,15]
    assert len({r[6] for r in rows}) == 15
    assert len({r[-1] for r in rows}) == len({r[-2] for r in rows}) == 15
    latin_squares = [
        [[(i+j)%5 for j in range(5)] for i in range(5)],
        ["01234","14320","23401","30142","42013"],
    ]
    for i, square in zip((2,1), latin_squares):
        graph = latin_graph(square)
        ns, _ = edge_counts(graph)
        assert tuple(ns) == rows[i-1][2:6]
        assert boundary_histogram(graph) == rows[i-1][7:10]
        assert all(all_open_words_supported(graph,u,v) for u in graph for v in graph[u] if u < v)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("McKay_row","four_cliques","S1","S2","S3","S4",
                     "sum_squares_length_3","boundary_rank_0","boundary_rank_2","boundary_rank_4",
                     "support_10_10_12","support_10_11_11","rshec_scaled_32_3","supports_10_12_10"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
