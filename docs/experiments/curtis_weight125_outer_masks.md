# Curtis coefficients for words with a common tail of cuts

The function `target_coefficients(word)` takes 125 ordered letters whose five-letter blocks share the required tail and returns the raw and corrected coefficients modulo five. The `curtis_weight125_reduced_unit.py` driver calls it on a marked word.

Run from the repository root.

```sh
PYTHONPATH=src:experiments python3 -c 'from curtis_weight125_outer_masks import target_coefficients; from curtis_weight125_reduced_unit import marked_reduced_word; print(target_coefficients(marked_reduced_word()))'
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#cancelling-the-early-faces-in-the-first-five-runs) · [Source](../../experiments/curtis_weight125_outer_masks.py)
