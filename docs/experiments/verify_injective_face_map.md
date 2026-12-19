# Distinct surviving coordinate images

[Source](../../experiments/verify_injective_face_map.py) verifies that the
diagonal face operator `face` from `simplicial_tensors.tensor_ops` is injective
on the surviving coordinate basis units (and therefore on their linear span).

For shape $(a_1,\ldots,a_k)$ and face index $0\le i<\min_r a_r$, a coordinate
unit $E_m$ is killed by $d_i$ whenever $i\in m$ and survives precisely when
$i\notin m$. On the surviving coordinate units, $d_i(E_m)$ maps bijectively to
the coordinate units of shape $(a_1-1,\ldots,a_k-1)$ by decrementing every
component of $m$ greater than $i$ by one.

## Commands

```sh
python experiments/verify_injective_face_map.py
```

Importing the module performs no filesystem I/O, produces no console output,
and leaves the root logger unchanged. Running the script executes a bounded
default check (`(3, 3)`, `(3, 4, 5)`, `(2, 3, 4)`) and writes a local run log
to `experiments/results/verify_injective_face_map/runs/injectivity_verification.log`
(creating parent directories automatically). Pass `--log-file PATH` to choose a
different log destination or `--full` to run the larger historical sweep up to
six axes.

## Programmatic check

```python
from experiments.verify_injective_face_map import verify_face_map_injectivity

assert verify_face_map_injectivity((3, 4, 5), 1)
```

On shape `(3, 4, 5)` deleting label `1`, exactly 36 of the 60 coordinate units
are killed and the 24 survivors map bijectively to the 24 coordinate units of
shape `(2, 3, 4)`. `verify_face_map_injectivity` returns `True` vacuously only
when the surviving coordinate domain itself is empty (for example, `(1, 3)`
deleting label `0`); on any nonempty surviving domain, a missing survivor or a
duplicate image (including an all-zero substitute map) fails and returns
`False`.
