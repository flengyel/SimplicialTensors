# Degree fibers of cospectral graphs

The census counts degree words in all fifteen strongly regular graphs with parameters $(25,12,5,6)$ after deleting the endpoints of an edge. One count includes every walk realizing the word. Another counts a rooted word once if any walk realizes it. For three-step returns these two conventions count different things: several triangles through the same root can give the same word. The [research note](../research/cospectral_degree_fibers.md) defines the counts and proves the occupation congruence. A [PDF edition](../research/cospectral_degree_fibers.pdf) is also available.

## Reproduce the computations

Run the commands from the repository root with Python 3.10 or later, the repository's Python dependencies, and a GNU-compatible C++17 compiler. The census file is bundled in [McKay's graph6 order](https://users.cecs.anu.edu.au/~bdm/data/sr251256.g6). The C++ computations use integer subset dynamic programming. Run the executables sequentially with at least 1.2 GiB of available memory.

```sh
study=experiments/cospectral_degree_fibers
results=experiments/results/cospectral_degree_fibers
run="$results/runs/local"
mkdir -p "$run"
PYTHONPATH=src python3 "$study/verify.py" > "$run/census.csv"
python3 "$study/trees17.py" > "$run/trees.txt"
g++ -O3 -std=c++17 "$study/degree_occupations.cpp" -o "$run/degree_occupations"
g++ -O3 -std=c++17 "$study/hamilton.cpp" -o "$run/hamilton"
"$run/degree_occupations" > "$run/occupations.txt"
"$run/hamilton" > "$run/hamilton.txt"
for file in census.csv trees.txt occupations.txt hamilton.txt; do
    diff "$results/$file" "$run/$file"
done
```

## Reading the outputs

- [census.csv](../../experiments/results/cospectral_degree_fibers/census.csv) gives the four-clique count, open degree-word realization counts $S_1$ through $S_4$, the sum of squared length-three realization counts over deleted edges, and the rank distribution of four-step returns on the original graph. The last four columns count distinct rooted degree words. The columns `support_10_10_12` and `support_10_11_11` include all permutations of the displayed degree multiset. The column `supports_10_12_10` uses just that order.
- [occupations.txt](../../experiments/results/cospectral_degree_fibers/occupations.txt) gives the signed Hamiltonian sums and the residues modulo 13 of the counts of 300-letter walks in which each vertex appears twelve times.
- [hamilton.txt](../../experiments/results/cospectral_degree_fibers/hamilton.txt) gives oriented Hamiltonian paths, unoriented Hamiltonian cycles, and counts of indexed periodic occupation words for the two Latin square graphs. An occupation word fixed by a cyclic shift of 25 positions is twelve copies of the same Hamiltonian cycle with a specified first position and direction.
- [trees.txt](../../experiments/results/cospectral_degree_fibers/trees.txt) gives the matching counts, occurrence of the degree word $(4,3)$, and counts of walks in which each vertex occurs its degree number of times for the two 17-vertex trees.

The graphs have no distinguished labeling beyond the common cell coordinates of the two Latin squares in the paired comparison. Both square definitions and the tree edge lists are explicit in the programs.
