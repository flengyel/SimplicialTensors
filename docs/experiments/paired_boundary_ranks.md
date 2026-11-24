# Reproduce the paired boundary-rank distributions

The [research note](../research/paired_boundary_ranks.md) and [PDF](../research/paired_boundary_ranks.pdf) define the vertex identifications, subgroups and order families. Each pair of ranks uses the same vertex order in the two graphs. The [reference tables](../../experiments/results/paired_boundary_ranks) and [source programs](../../experiments/paired_boundary_ranks) use the following conventions.

- cyclic_orders.csv counts free orbits under the common cyclic group of order four. Each row gives the two ordinary ranks and the two ranks after insertion.
- lines/joint.csv gives the inserted ranks on the row- or column-block orders. Its rows correspond to the Paley graph and its columns to the other Latin square graph.
- census/n6.csv contains the McKay catalogue index, number of walk steps and frequencies of ordinary ranks 0, 2, 4 and 6. The other census CSV files have headers. The fifteen graphs appear in the order of [McKay's graph6 file](../../experiments/results/cospectral_degree_fibers/sr251256.g6).
- common_walks.txt uses walks admissible in both graphs. Its second example changes the vertex identification.
- All tables except supplement/sample.csv are exact; counts distinguish order and reversal.

### Verify the checked-in tables

Run the commands below from the repository root using Python 3, the project dependencies, and a C++ compiler supporting GNU built-ins and C++20. The local-boundary and block audits call the package's `bdry` on Boolean matrices. The first check verifies census totals, marginals, orbit sizes, and subgroup intersections.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
study=experiments/paired_boundary_ranks
results=experiments/results/paired_boundary_ranks
catalogue=experiments/results/cospectral_degree_fibers/sr251256.g6
mkdir -p "$results/runs"
run_dir=$(mktemp -d "$results/runs/verify-XXXXXXXX")

python3 "$study/check_results.py"
python3 "$study/lines/check_joint_max.py"
python3 "$study/lines/audit.py"
python3 "$study/census/local_boundary.py" "$catalogue" > "$run_dir/local_boundary.csv"
diff "$results/census/local_boundary.csv" "$run_dir/local_boundary.csv"
```

### Recompute the order and walk distributions

Use the same shell for these commands. `diff` is silent when the complete output agrees.

```bash
g++ -O3 -std=c++17 "$study/lines/joint.cpp" -o "$run_dir/lines"
"$run_dir/lines" > "$run_dir/joint.txt"
diff "$results/lines/joint.txt" "$run_dir/joint.txt"

g++ -O3 -std=c++17 "$study/cyclic_orders.cpp" -o "$run_dir/cyclic"
"$run_dir/cyclic" > "$run_dir/cyclic_orders.csv"
diff "$results/cyclic_orders.csv" "$run_dir/cyclic_orders.csv"

g++ -O3 -std=c++17 "$study/affine25.cpp" -o "$run_dir/affine"
"$run_dir/affine" > "$run_dir/affine_ranks.txt"
diff "$results/affine_ranks.txt" "$run_dir/affine_ranks.txt"

g++ -O3 -std=c++17 "$study/common_walks.cpp" -o "$run_dir/common-walks"
"$run_dir/common-walks" > "$run_dir/common_walks.txt"
diff "$results/common_walks.txt" "$run_dir/common_walks.txt"

g++ -O3 -std=c++17 "$study/census/six_orders.cpp" -o "$run_dir/six-orders"
"$run_dir/six-orders" "$catalogue" > "$run_dir/six_order_ranks.csv"
"$run_dir/six-orders" "$catalogue" --ordinary > "$run_dir/six_order_ordinary.csv"
"$run_dir/six-orders" --pair > "$run_dir/six_order_pair.csv"
"$run_dir/six-orders" --pair --ordinary > "$run_dir/six_order_pair_ordinary.csv"
for table in six_order_ranks six_order_ordinary six_order_pair six_order_pair_ordinary; do
    diff "$results/census/$table.csv" "$run_dir/$table.csv"
done

g++ -O3 -std=c++20 "$study/census/walk.cpp" -o "$run_dir/walk"
"$run_dir/walk" "$catalogue" 6 > "$run_dir/n6.csv"
diff "$results/census/n6.csv" "$run_dir/n6.csv"

g++ -O3 -std=c++17 "$study/census/induced.cpp" -o "$run_dir/induced"
"$run_dir/induced" "$catalogue" > "$run_dir/induced.csv"
diff "$results/census/induced.csv" "$run_dir/induced.csv"

g++ -O3 -std=c++20 "$study/trees/tree_rank.cpp" -o "$run_dir/tree"
"$run_dir/tree" > "$run_dir/all_orders.txt"
diff "$results/trees/all_orders.txt" "$run_dir/all_orders.txt"
```

### Repeat the four-million-order sample

Each sampled order is shared by both graphs. The two marginal counts and the full four-rank table can be read from the same CSV. The seed is 20261124. The realization can depend on the standard library's implementation of `std::shuffle`.

```bash
g++ -O3 -std=c++17 "$study/supplement/sample.cpp" -o "$run_dir/sample"
"$run_dir/sample" 4000000 > "$run_dir/sample.csv"
```
