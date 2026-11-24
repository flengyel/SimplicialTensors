"""Verify the block elimination against the package boundary on orders of clique blocks."""
from itertools import permutations, product
from random import Random
from collections import Counter

import numpy as np
from simplicial_tensors.tensor_ops import bdry
from simplicial_tensors.graph_ops import rank_binary_rows


def direct(graph,pi):
    n=len(pi)
    ordered=[sum((v in graph[u])<<j for j,v in enumerate(pi) if i<j) for i,u in enumerate(pi)]
    return 2*rank_binary_rows(ordered)

def literal(graph, pi):
    padded = np.zeros((2*len(pi)-1, 2*len(pi)-1), dtype=bool)
    padded[::2, ::2] = [[v in graph[u] for v in pi] for u in pi]
    return rank_binary_rows(
        sum(1 << j for j in np.flatnonzero(row).tolist()) for row in bdry(padded)
    )


def compress(graph,blocks):
    reduced=[0]*len(blocks)
    for i,block in enumerate(blocks):
        carry=graph[block[-1]].copy()
        for j in range(i+1,len(blocks)):
            current=blocks[j]
            if current[0] in carry:
                reduced[i]|=1<<j
            # Cancel all but the first column by adding pivot rows in increasing order.
            for v,w in zip(current,current[1:]):
                if w in carry:
                    # Only entries past the pivot row can appear in an oriented row.
                    at=current.index(v)
                    carry^=set(current[at+1:]) | (graph[v] & set(x for c in blocks[j+1:] for x in c))
    return 2*(sum(len(b)-1 for b in blocks)+rank_binary_rows(reduced))

def graph_of(s):
    q=len(s)
    return [{v for v in range(q*q) if u!=v and (u//q==v//q or u%q==v%q or s[u//q][u%q]==s[v//q][v%q])} for u in range(q*q)]

def main():
    rng=Random(32015907)
    for square in ([(0,1,2),(1,2,0),(2,0,1)],
                   [[(r+c)%5 for c in range(5)] for r in range(5)],
                   [[int(x) for x in row] for row in ('01234','14320','23401','30142','42013')]):
        q=len(square); graph=graph_of(square)
        hist=Counter()
        def audit(blocks):
            pi=[v for block in blocks for v in block]
            r=direct(graph,pi)
            assert literal(graph,pi)==compress(graph,blocks)==r
            hist[r]+=1
        if q==3:
            for order in permutations(range(q)):
                for choices in product(permutations(range(q)),repeat=q):
                    audit([tuple(r*q+c for c in perm) for r,perm in zip(order,choices)])
        else:
            for _ in range(120):
                order=rng.sample(range(q),q)
                audit([tuple(r*q+c for c in rng.sample(range(q),q)) for r in order])
        print(q,hist)
        for sigma in permutations(range(q)):
            found=False
            for tau in permutations(range(q)):
                phi={square[r][c]:square[tau[c]][sigma[r]] for r in range(q) for c in range(q)}
                if all(phi[square[r][c]]==square[tau[c]][sigma[r]] for r in range(q) for c in range(q)):
                    print('row-to-col graph automorphism (r,c) -> (tau[c],sigma[r]):',tau,sigma)
                    found=True;break
            if found:break


if __name__ == "__main__":
    main()
