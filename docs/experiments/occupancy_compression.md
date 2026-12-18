# Occupancy homology from a lexicographic prefix

The [program](../../experiments/integral_tensor_homology/occupancy/occupancy_compression.py)
uses the exact number of functions in each profile and the first $q$ admissible
functions, where $q$ is the number of profiles. It uses Python 3.10 or later and
the installed package. Run the following commands from the repository root.

```bash
python -m experiments.integral_tensor_homology.occupancy.occupancy_compression --m 13 --n 5
python -m experiments.integral_tensor_homology.occupancy.occupancy_compression --m 6 --n 4
```

The domain size is $m\geq0$ and the target size is $n\geq1$. Each fiber has
size at most three, so $m\leq3n$. Defaults are 13 and 5. Outputs go to
`experiments/results/integral_tensor_homology/runs/compressed/occupancy_<m>_<n>_results.json`
unless `--output PATH` is given. The [reference report](../../experiments/results/integral_tensor_homology/occupancy_13_5_results.json)
records both orders, the counts, the initial functions, the compressed labels,
the integral representatives and the comparison modulo two.

For $m=13,n=5$ the deficit from capacity 15 is two. The only profiles are
$(0,0,2,3)$ and $(0,1,0,4)$. Their counts are 72,072,000 and 24,024,000.
The first two admissible functions have profile label one. Both labels occur
after that prefix, so the [compression theorem](../research/integral_tensor_generated_homology.md)
reduces the map on 96,096,000 objects to $(1,1,0,1)$.

The incidence and relation complexes have only $H_0=\mathbb Z$. The original
count vector has only $H_0=\mathbb Z/2$. Compression preserves the generated
simplicial groups of the map, while the fiber cardinalities can change.
The first profile has the two-doubleton, three-tripleton pattern associated
with $L_{23}$. The calculation uses both profiles of the bounded-fiber language.
It gives no nonrepresentation conclusion for RSHEC.

The [full six-input example](occupancy_6_4.md) checks the compression against
complete enumeration. See also the [fiber geometry study](fiber_enumeration_geometry.md).
