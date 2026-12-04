# Coefficients on words with one terminal cut

Checks the inner shuffle on five-letter intervals and compares two candidate boundaries. Lifting through face one accounts for all 27 tested zeros and exposes four further words where that candidate has a nonzero boundary coefficient.

Run from the repository root.

```sh
PYTHONPATH=src python3 experiments/curtis_weight125_terminal_faces.py
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#the-27-coefficients-with-one-terminal-cut) · [Source](../../experiments/curtis_weight125_terminal_faces.py)
