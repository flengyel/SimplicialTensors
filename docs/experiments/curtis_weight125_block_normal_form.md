# Testing a Lie normal form on five ordered blocks

Permutes the first five blocks of a fixed 35-generator word and computes the corrected coefficient for each of the 120 orders. A paired commutator that fits all 24 four-block orders misses 22 five-block orders.

Run from the repository root.

```sh
PYTHONPATH=src python3 experiments/curtis_weight125_block_normal_form.py
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#a-noncommutative-reduction-and-a-test-on-ordered-blocks) · [Source](../../experiments/curtis_weight125_block_normal_form.py)
