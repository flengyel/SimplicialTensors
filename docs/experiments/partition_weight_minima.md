# Minimum total weight distinguishing set partitions

This experiment minimizes the total of positive integer weights assigned to
the elements of `{1,...,n}`. For each set partition, add the weights in each
block, square these block sums, and add the squares. The weights must make
this value different for every two distinct partitions.

The [research note](../research/partition_weight_minima.md) defines the
sequence, proves existence and the search reductions, explains colorings,
and derives its Euclidean tensor interpretation. The same block matrix
algebras occur in the repository's [finite-fiber tensor study](fiber_enumeration_geometry.md).

## Results and status

The exact minima for `n=1,...,7` are `1,2,6,16,39,103,337`.
The only increasing minimizing tuple for `n=7` is
`(5,6,7,30,39,92,158)`. For `n=8`, the verified result is only
`501 <= a(8) <= 2425`.

The [result summary](../../experiments/results/partition_weight_minima/results.json)
lists every minimizing tuple through `n=7` and links the completed primary
and independent searches. The [result guide](../../experiments/results/partition_weight_minima/README.md)
describes the stored outputs and redacted public review archive. The
[review and OEIS preparation](../development/partition_weight_minima/README.md)
records the three completed reviews and distinguishes the author worksheet
from an OEIS submission. No A-number has been assigned.

## Sources and dependencies

The source files are in [experiments/partition_weight_minima](../../experiments/partition_weight_minima).

| Source | Purpose |
|---|---|
| [reference.py](../../experiments/partition_weight_minima/reference.py) | General exact Python enumeration with a proved finite bound. |
| [verify_witnesses.py](../../experiments/partition_weight_minima/verify_witnesses.py) | Directly checks a supplied tuple by enumerating its partitions. |
| [search.cpp](../../experiments/partition_weight_minima/search.cpp) | C++ search using bitsets for subset sums on proper prefixes. |
| [search_sorted_subsets.cpp](../../experiments/partition_weight_minima/search_sorted_subsets.cpp) | C++ search using sorted subset sums on proper prefixes. |
| [enumerate.cpp](../../experiments/partition_weight_minima/enumerate.cpp) | Independent C++ search evaluating squared block sums directly. |

The Python sources use only the standard library; they work with Python 3.8
or later, while the repository as a whole requires Python 3.10 or later.
The C++ sources require a C++17 compiler and its standard library.
No package installation is required for these standalone programs.
The [source guide](../../experiments/partition_weight_minima/README.md)
specifies command-line input ranges, exact arithmetic limits, and timeout
semantics.

## Reproduction from the repository root

Create a separate directory for new binaries and outputs:

```sh
partition_run=experiments/results/partition_weight_minima/runs/local
mkdir -p "$partition_run"
python3 experiments/partition_weight_minima/reference.py 6 > "$partition_run/reference_n6.txt"
```

The output is `[1, 2, 6, 16, 39, 103]`. The Python function `a(n)` is general;
the C++ searches provide faster reproduction of the larger finite cases.

```sh
g++ -O3 -std=c++17 -o "$partition_run/search_sorted" experiments/partition_weight_minima/search_sorted_subsets.cpp
"$partition_run/search_sorted" 7 400 > "$partition_run/n7_sorted.json" 2> "$partition_run/n7_sorted.log"
```

The completed run reports `search_complete: true`, `minimum_total: 337`,
and the unique tuple `[5,6,7,30,39,92,158]`. An independent formulation
gives the same minimum without the subset-sum pruning rule:

```sh
g++ -O3 -std=c++17 -o "$partition_run/enumerate" experiments/partition_weight_minima/enumerate.cpp
"$partition_run/enumerate" 7 355 > "$partition_run/n7_direct.json" 2> "$partition_run/n7_direct.log"
```

To reproduce the lower bound for eight elements:

```sh
g++ -O3 -std=c++17 -o "$partition_run/search" experiments/partition_weight_minima/search.cpp
"$partition_run/search" 8 500 > "$partition_run/n8_cap500.json" 2> "$partition_run/n8_cap500.log"
```

The completed run reports no witness and `proven_lower_bound: 501`.
Omit the optional time limit when proving a minimum or lower bound.
A time-limited incomplete run does not prove an exclusion.

The witnesses can be checked independently without repeating the searches:

```sh
python3 experiments/partition_weight_minima/verify_witnesses.py 5 6 7 30 39 92 158 > "$partition_run/witness_n7.json"
python3 experiments/partition_weight_minima/verify_witnesses.py 46 88 159 203 385 480 527 537 --csv "$partition_run/witness_n8.csv" > "$partition_run/witness_n8.json"
```

These checks report respectively 877 and 4140 distinct values, equal to
the corresponding numbers of partitions. They prove feasibility only;
minimality comes from the completed exhaustive searches.

All enumeration and feasibility decisions use exact integers. No random
choice or floating-point logarithm enters the proof searches. The historical
heuristic that found the eight-element witness is unnecessary for checking
that witness or reproducing either stated bound.

The original reviewed runs used Python 3.12.16 and GCC 14.2.0. The primary
seven-element search took about 82 seconds, the independent search at cap
355 about 334 seconds, and the bitset eight-element exclusion about 92 seconds
on that environment. Runtime varies with hardware; the integer results and
completion status are the reproducibility criteria.
