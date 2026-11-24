# Six- and seven-vertex counts for four strongly regular graph families

The program computes the complete distribution of the binary boundary rank after isolated-vertex insertion on orders of six distinct vertices. It also computes the rank-two frequency on seven distinct vertices and the counts of induced cycles of lengths six and seven. Catalogue rows are numbered starting at one. The last column gives the first catalogue row with the same counts of all 156 isomorphism types of induced six-vertex subgraphs.

Run from the repository root with a C++20 compiler:

```sh
g++ -std=c++20 -O3 experiments/paired_boundary_ranks/comparison/compare.cpp -o /tmp/compare-srg
data=experiments/results/paired_boundary_ranks/comparison
/tmp/compare-srg experiments/results/cospectral_degree_fibers/sr251256.g6 12 5 6 | diff - "$data/25.csv"
/tmp/compare-srg "$data/sr261034.g6" 10 3 4 | diff - "$data/26.csv"
/tmp/compare-srg "$data/sr281264.g6" 12 6 4 | diff - "$data/28.csv"
/tmp/compare-srg "$data/sr291467.g6" 14 6 7 | diff - "$data/29.csv"
```

The arguments following the graph6 file are the expected parameters $(k,\lambda,\mu)$. The program verifies the degree and all common-neighbor counts in each input graph. For six vertices it counts the induced subgraphs of each isomorphism type and uses the ranks of all 720 orders of a representative. An independent calculation counts the orders of rank two directly. A nonzero forward adjacency matrix has binary rank one exactly when its nonzero entries form a rectangle. Thus an induced $K_{a,b}$ together with isolated vertices contributes (2s!/inom{a+b}{a}) orders on $s$ vertices, where the nonempty parts must occur in one of the two possible relative orders. Other induced graphs contribute zero. The same calculation gives the rank-two count for $s=7$.

Original graph6 files from [McKay's catalogue](https://users.cecs.anu.edu.au/~bdm/data/graphs.html): [order 25](https://users.cecs.anu.edu.au/~bdm/data/sr251256.g6), [order 26](https://users.cecs.anu.edu.au/~bdm/data/sr261034.g6), [order 28](https://users.cecs.anu.edu.au/~bdm/data/sr281264.g6), and [order 29](https://users.cecs.anu.edu.au/~bdm/data/sr291467.g6).
