# The missing face of a Moore horn filler

Tests an inverse-face lift on a degree-46 cycle and computes the missing face after Moore horn correction. It compares against ordered coefficients of the actual weight-125 Curtis cycle, including a coefficient the candidate misses.

Run from the repository root.

```sh
PYTHONPATH=src python3 experiments/curtis_weight125_horn.py
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#a-horn-correction-on-a-nonzero-part-of-the-curtis-cycle) · [Source](../../experiments/curtis_weight125_horn.py)
