# Integral homology of ordered finite fibers

The [study](../../experiments/integral_tensor_homology/fiber_experiments.py)
compares a finite map's incidence matrix and three-axis relation tensor.
Use Python 3.10 or later with the package installed and run from the repository root.

```bash
python -m experiments.integral_tensor_homology.fiber_experiments
```

The default run writes `experiments/results/integral_tensor_homology/runs/fiber_results.json`.
Supply `--output PATH` for a different destination or `--skip-sweep` to run the
individual examples only. The [reference JSON](../../experiments/results/integral_tensor_homology/fiber_results.json)
includes the full sweep. Its `base_commit` identifies the original tensor-geometry
study. All orders and inputs are deterministic.

For each surjection from an ordered set of size $N$ to the labels $0,\ldots,q-1$,
the generating degree is $q-1$. The incidence and relation tensors have offsets
$(0,N-q)$ and $(0,N-q,N-q)$. The study checks the integral witnesses and
cross-checks the homology with a separate calculation using SymPy normal forms.
Both calculations use the package's sparse simplicial operations.

The sweep covers all 508 surjections with $2\leq q\leq4$ and $q\leq N\leq5$.
The report contains histograms for the resulting 1,016 complexes. Detailed
fixtures include the reverse permutation on three objects, the four-cycle,
and a nonnegative count table for each $m$ in $1,2,3,4,5,7,11,23$.

For the reverse permutation the incidence complex has $H_1=\mathbb Z/2$
and the relation complex has $H_1=\mathbb Z$. Both have trivial Gram
cokernel. The [research note](../research/integral_tensor_generated_homology.md)
gives bases and explains the difference. The separate [occupancy study](occupancy_compression.md)
uses the same homology and witness checks.
