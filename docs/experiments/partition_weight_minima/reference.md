# Reference search for partition weights

The [Python reference search](../../../experiments/partition_weight_minima/reference.py)
enumerates candidate tuples of positive integers in order of increasing total
weight. It uses arbitrary-precision arithmetic and the Python standard library.
The optional argument is the largest set size to examine, with default 6.

```bash
python experiments/partition_weight_minima/reference.py 4
```

The output is `[1, 2, 6, 16]`. Each entry is the least total weight for
which distinct set partitions give distinct sums of squared block weights.
The script writes no files. The [study guide](../partition_weight_minima.md)
explains the search reductions and the independent C++ calculations.
