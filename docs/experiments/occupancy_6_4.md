# Full occupancy computation on six inputs and four targets

The [program](../../experiments/integral_tensor_homology/occupancy/occupancy_6_4.py)
examines all $4^6$ functions and retains the 3,480 with fiber sizes at most
three. Functions and their four-component occupancy profiles are both ordered
lexicographically. The profile fibers have sizes $(1080,480,360,1440,120)$.

Run the following command from an installed checkout with Python 3.10 or later.

```bash
python -m experiments.integral_tensor_homology.occupancy.occupancy_6_4
```

The script writes `experiments/results/integral_tensor_homology/runs/occupancy_6_4_results.json`
by default. Use `--output PATH` to select a file. Compare the
[full calculation](../../experiments/results/integral_tensor_homology/occupancy_6_4_results.json)
with the [compressed study](occupancy_compression.md) at `--m 6 --n 4`.

The incidence complex has ranks $(5,5,1)$ and the relation complex has
ranks $(5,6,3,1)$. Both have only $H_0=\mathbb Z$. The compressed input
$(4,3,3,3,3,0,1,2,3,4)$ gives the same based differentials. The
[compression theorem](../research/integral_tensor_generated_homology.md)
explains the comparison independently of the chosen bases.
