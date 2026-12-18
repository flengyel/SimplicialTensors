# C++ search programs

For positive integer weights `w[1],...,w[n]`, these programs minimize their total subject to distinct values of

```text
N_w(pi) = sum over blocks B of pi of (sum of w[i] for i in B)^2
```

on all set partitions of `{1,...,n}`. Each run searches through a supplied total cap. A completed run with a witness proves the minimum and lists all minimizing tuples up to permutation. A completed run without a witness proves only that the minimum exceeds the supplied cap.

## Inputs

| Source | Dimension | Total cap | Optional input |
|---|---|---|---|
| `search.cpp` | `1 <= n <= 10` | `1 <= cap <= 10000` | Finite, nonnegative time limit in seconds |
| `search_sorted_subsets.cpp` | `1 <= n <= 10` | `1 <= cap <= 10000` | Finite, nonnegative time limit in seconds |
| `enumerate.cpp` | `3 <= n <= 12` | `1 <= cap <= 10000` | None |

Supply `n` and the cap as decimal integer tokens. Invalid dimensions, out-of-range caps, oversized integers, and trailing characters are rejected with exit status 2 and an error message. Validation precedes the large search allocations and any conversion of the cap to an unsigned type. The primary programs also reject negative or nonfinite time limits.

Omit the time limit, or use zero, to run until completion. A positive time limit is checked periodically; it is not a hard process deadline. When a primary search stops on its time limit, `search_complete` is false and neither `minimum_total` nor `proven_lower_bound` is asserted. Any reported witness still gives an upper bound. The direct evaluator has no internal timeout and produces its final JSON only after the search completes.

The primary programs handle the bases n=1 and n=2, including equal weights. For n at least three, every feasible tuple has distinct entries, so all three programs enumerate strictly increasing tuples.

## Algorithms

The primary programs evaluate the equivalent pair score

```text
R_w(pi) = sum of w[i]*w[j] over i<j in a common block of pi,
N_w(pi) = sum_i w[i]^2 + 2*R_w(pi).
```

They generate each partition once by adding a new element either as a singleton or to one existing block. A collision on a prefix persists after appending singleton elements, so that prefix can be discarded. Every proper prefix must also have distinct subset sums. This condition is tested with bitsets in `search.cpp` and sorted lists in `search_sorted_subsets.cpp`; it is not imposed on the full tuple.

The direct evaluator `enumerate.cpp` generates block-mask partitions and evaluates the defining squared-block-sum expression. It uses hereditary partition collisions but omits the proper-prefix subset-sum condition. The two arithmetic formulations give separate ways to reproduce the same minima.

If r increasing weights remain and the next one is x, their sum is at least `r*x+r*(r-1)/2`. Each program uses this bound to limit its next-weight loop. A total bound decreases only after a full feasible tuple is found, and equal-total branches remain eligible. The first weight is not fixed.

## Arithmetic and memory

For cap C, every weight and block sum is at most C, every direct score is at most `C*C`, and every pair score is at most `C*C/2`. With the supported cap these are at most 100,000,000 and 50,000,000, respectively. Also `n*C <= 120000`. The direct evaluator requires a signed integer type that represents scores and the array-size calculation; its compile-time assertion enforces this requirement. Pair products use unsigned 64-bit arithmetic. No floating-point value affects feasibility or a search bound.

The dense stamp array uses `floor(C*C/2)+1` unsigned entries in the primary programs and `C*C+1` unsigned entries in the direct evaluator. With four-byte unsigned integers, at cap 10,000 these arrays alone use approximately 200 MB and 400 MB, respectively. Partition tables use additional memory that grows with the Bell number. Supported arithmetic ranges do not imply practical running times or memory requirements at every allowed input.

## Compilation and reproduction

These sources require a C++17 compiler and its standard library. The [experiment guide](../../docs/experiments/partition_weight_minima.md) gives commands from the repository root and writes new outputs under `experiments/results/partition_weight_minima/runs/`.

The six-element searches return 103 and the two increasing minimizers `(1,2,5,15,26,54)` and `(1,2,5,15,28,52)`. The seven-element searches return 337 and the unique increasing minimizer `(5,6,7,30,39,92,158)`. The eight-element search in the experiment guide returns no witness and proves a lower bound of 501.

The C++ sources have the finite input ranges stated above. The general Python reference program and the proof of `a(n) <= n*B_n^2` in the accompanying mathematical note specify a finite algorithm for every positive n.
