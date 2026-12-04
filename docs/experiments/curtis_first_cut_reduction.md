# Transferring a marked coefficient to one-cut words

The script splits the first cut in the marked 35-generator component, verifies cancellation of its target coefficient, and measures forty side coefficients in ten sectors. These outputs describe the correction from this component alone.

Run from the repository root.

```sh
PYTHONPATH=src python3 experiments/curtis_first_cut_reduction.py
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#reducing-the-weight-125-cycle-in-tensor-coordinates) · [Source](../../experiments/curtis_first_cut_reduction.py)
