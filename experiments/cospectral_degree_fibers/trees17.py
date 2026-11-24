"""Two connected 17-vertex examples, checked by matching and walk enumeration."""
from collections import Counter
from functools import lru_cache

bases = [
    [(0,1),(0,2),(2,3),(3,4),(0,5),(5,6),(6,7),(6,8),(8,9)],
    [(0,1),(0,2),(0,3),(3,4),(3,5),(5,6),(6,7),(7,8),(8,9)],
]
tail = [(0,10)] + [(i,i+1) for i in range(10,16)]


def tree_statistics(edges):
    adj = [set() for _ in range(17)]
    for u,v in edges:
        adj[u].add(v)
        adj[v].add(u)
    deg = tuple(map(len, adj))
    matching = Counter()

    def match(i, used, size):
        if i == len(edges):
            matching[size] += 1
            return
        u,v = edges[i]
        match(i+1, used, size)
        if not used.intersection((u,v)):
            match(i+1, used | {u,v}, size+1)

    match(0, set(), 0)
    support = {(deg[u],deg[v]) for u in range(17) for v in adj[u]}

    @lru_cache(None)
    def extend(v, remaining):
        if not any(remaining):
            return 1
        total = 0
        for w in adj[v]:
            if remaining[w]:
                next_remaining = list(remaining)
                next_remaining[w] -= 1
                total += extend(w, tuple(next_remaining))
        return total

    walks = 0
    for v in range(17):
        remaining = list(deg)
        remaining[v] -= 1
        walks += extend(v, tuple(remaining))
    return tuple(matching[k] for k in sorted(matching)), (4,3) in support, walks


def main():
    results = [tree_statistics(base+tail) for base in bases]
    assert results == [((1,16,101,323,557,508,222,36),False,1680),
                       ((1,16,101,323,557,508,222,36),True,1728)]
    for record in results:
        print(record)


if __name__ == "__main__":
    main()
