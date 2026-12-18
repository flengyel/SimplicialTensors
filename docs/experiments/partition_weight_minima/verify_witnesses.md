# Checking a partition-weight witness

The [independent checker](../../../experiments/partition_weight_minima/verify_witnesses.py)
takes a tuple of positive integer weights. It uses only the Python standard
library and enumerates the set partitions directly, computing the sum of
squared block weights for each one.

```bash
python experiments/partition_weight_minima/verify_witnesses.py 1 2 3
```

For this tuple the JSON output reports five partitions and five different
readings from 14 through 36. A collision produces a nonzero exit status.
Use `--csv PATH` to save the readings. This check establishes feasibility.
The [search](reference.md) addresses minimality.
