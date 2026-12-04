# Face coefficients from interval tensors

Applies all 48 faces of the marked degree-47 lift separately to its interval tensor factors. Eleven faces survive normalization, and only the first indexed interior face pairs nontrivially with the chosen 125-slot word, with sign $-1$.

Run from the repository root.

```sh
PYTHONPATH=src python3 experiments/curtis_weight125_tensor_readout.py
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#factorized-tensor-faces-and-bracket-trees-at-weight-125) · [Source](../../experiments/curtis_weight125_tensor_readout.py)
